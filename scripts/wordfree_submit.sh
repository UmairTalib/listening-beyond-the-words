#!/usr/bin/env bash
# wordfree_submit.sh: submit the jobs of the word-free test and show their state. The test is
# exploratory and outside the pilot: its rules are in docs/wordfree_test.md and its settings in
# configs/wordfree/wordfree.yaml.
#
# Run it on an OMNI login node, from the test's own clone (~/lbw-wordfree; the rules page,
# section "How it runs", gives the command to run from the Mac):
#   bash scripts/wordfree_submit.sh checks
#     Steps 1 and 2: the clips of every version (CPU); once they are built, the word check of
#     all versions (GPU) and the voice model on each version (CPU, one job each); once those
#     have ended, the verdict (CPU), which chooses one version or none.
#   bash scripts/wordfree_submit.sh train [--round1-only] [--launch <build job>]
#     Step 3, only if the verdict chose a version W: W's encoder cache, then its check, then
#     the scoring on W (GPU array: the untrained model and the pilot's kept runs) and B1 and
#     CPG retrained with W in x2's place (GPU array, at most 10 tasks at a time), then the
#     analysis. --round1-only retrains and reads round 1 only.
#   bash scripts/wordfree_submit.sh status [--launch <build job>]
#     The launch's jobs (sacct), the outcome lines of the verdict and of the analysis, and the
#     word-free jobs still waiting or running.
#   --dry-run, with any command, runs every check and prints each submission with fake job
#   IDs; it submits nothing and writes no record.
#
# The build job's ID names the whole test: the launch. The script records each launch in
# $LBW_WORKSPACE/derived/wordfree/launch-<launch>.json (steps 1 and 2) and
# train-launch-<launch>.json (step 3); without --launch, train and status take the newest
# launch, the highest ID. Before it submits anything it refuses a checkout off the test's
# branch, with uncommitted changes or not at origin's commit of the branch; a workspace with
# less than 2 days left; and any word-free job (lbw-wf-*) of the user still waiting or running.
# It submits through scripts/slurm/submit.sh; if a submission fails, it cancels the jobs it
# submitted before. A job that waits for another to succeed is cancelled by Slurm if that one
# fails (--kill-on-invalid-dep=yes), so the verdict and the analysis, which wait for their
# inputs to end in any state, always run and say what is missing. It prints job IDs, log
# paths, folders and outcome lines only.
set -euo pipefail
umask 077

usage() {
  cat << 'EOF'
usage: bash scripts/wordfree_submit.sh [--dry-run] checks
       bash scripts/wordfree_submit.sh [--dry-run] train [--round1-only] [--launch <build job>]
       bash scripts/wordfree_submit.sh status [--launch <build job>]
EOF
}

say() { printf '%s\n' "$*"; }
warn() { printf 'wordfree_submit.sh: warning: %s\n' "$*" >&2; }
refuse() {
  printf 'wordfree_submit.sh: refused: %s\n' "$*" >&2
  exit 1
}
usage_error() {
  printf 'wordfree_submit.sh: %s\n' "$*" >&2
  usage >&2
  exit 2
}

# The command line --------------------------------------------------------------------------

command_name=""
dry_run=0
round1_only=0
launch=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) dry_run=1 ;;
    --round1-only) round1_only=1 ;;
    --launch)
      [ $# -ge 2 ] || usage_error "--launch needs the build job's ID"
      launch="$2"
      shift
      ;;
    --launch=*) launch="${1#--launch=}" ;;
    -h | --help)
      usage
      exit 0
      ;;
    checks | train | status)
      [ -z "$command_name" ] || usage_error "give one command, not $command_name and $1"
      command_name="$1"
      ;;
    *) usage_error "unknown argument: $1" ;;
  esac
  shift
done
[ -n "$command_name" ] || usage_error "give a command: checks, train or status"
if [ "$round1_only" -eq 1 ] && [ "$command_name" != train ]; then
  usage_error "--round1-only belongs to train"
fi
if [ -n "$launch" ] && [ "$command_name" = checks ]; then
  usage_error "--launch belongs to train and status; checks starts a new launch"
fi
if [ -n "$launch" ] && ! [[ "$launch" =~ ^[0-9]+$ ]]; then
  usage_error "--launch takes the build job's Slurm ID (digits only), not '$launch'"
fi

# The clone, the workspace and Python -------------------------------------------------------

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here"
root="$(git rev-parse --show-toplevel)" || refuse "$here is not inside a git clone"
cd "$root"

if [ -z "${LBW_WORKSPACE:-}" ] && command -v ws_find > /dev/null 2>&1; then
  LBW_WORKSPACE="$(ws_find cpg-thesis 2> /dev/null || true)"
fi
[ -n "${LBW_WORKSPACE:-}" ] || refuse "LBW_WORKSPACE is not set and ws_find cpg-thesis names no workspace"
[ -d "$LBW_WORKSPACE" ] || refuse "LBW_WORKSPACE is not a folder: $LBW_WORKSPACE"
export LBW_WORKSPACE
workspace="$LBW_WORKSPACE"
records="$workspace/derived/wordfree"
python="${UV_PROJECT_ENVIRONMENT:-$LBW_WORKSPACE/env/venv}/bin/python"
[ -x "$python" ] || refuse "no Python at $python: build the environment (bash scripts/setup_omni_env.sh)"
user="${USER:-$(id -un)}"

# Small reads and writes in Python, from the clone's root: py <task> [arguments]. It imports
# scripts/wordfree_common.py, which puts this clone's src/ first on sys.path, and writes no
# byte code into the clone (-B), so the checkout stays clean for scripts/slurm/submit.sh.
py() {
  "$python" -I -B - "$@" << 'PYTHON'
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts"))
import wordfree_common as wc  # first: it puts this clone's src/ first on sys.path

from listening_beyond_words.runinfo import utc_now
from listening_beyond_words.settings import get_workspace

WORKSPACE_ID = "cpg-thesis"


def remaining_hours(text):
    """Whole hours left on the workspace cpg-thesis as ws_list prints them, or "unknown"."""
    inside = False
    for line in text.splitlines():
        found = re.match(r"\s*id\s*:\s*(\S+)\s*$", line, re.IGNORECASE)
        if found:
            inside = found.group(1) == WORKSPACE_ID
            continue
        key, _, value = line.partition(":")
        if inside and key.strip().lower() == "remaining time":
            value = value.strip().lower()
            if "expired" in value:
                return "0"
            days = re.search(r"(\d+)\s*days?\b", value)
            hours = re.search(r"(\d+)\s*hours?\b", value)
            if days is None and hours is None:
                return "unknown"
            whole_days = int(days.group(1)) if days else 0
            return str(24 * whole_days + (int(hours.group(1)) if hours else 0))
    return "unknown"


def launches():
    """The launch IDs that have a record, lowest first."""
    found = []
    for path in (get_workspace().derived / wc.FOLDER).glob("launch-*.json"):
        match = re.fullmatch(r"launch-(\d+)\.json", path.name)
        if match:
            found.append(int(match.group(1)))
    return sorted(found)


def read_json(path):
    """A JSON file's content, or None if it is missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def analysis_outcome(info):
    """The analysis's outcome: at the top of its run.json, or under results, once it is read."""
    results = info.get("results")
    nested = results.get("outcome") if isinstance(results, dict) else None
    return info.get("outcome") or nested or "none recorded yet"


def write_record(path, fields):
    """Write a launch record once: key=value fields, a.b=value nested, key[]=a,b a list."""
    record = {"note": wc.NOTE}
    for field in fields:
        key, sep, value = field.partition("=")
        if not sep:
            raise wc.StepError(f"a record field needs key=value, not {field!r}")
        *parents, name = key.split(".")
        target = record
        for parent in parents:
            target = target.setdefault(parent, {})
        if name.endswith("[]"):
            target[name[:-2]] = value.split(",")
        else:
            target[name] = value
    record["settings_sha256"] = wc.load_settings().sha256
    record["submitted_utc"] = utc_now()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:  # never over an earlier record
        handle.write(json.dumps(record, indent=2) + "\n")


def job_ids(launch):
    """The job IDs of a launch's records, steps 1 and 2 first."""
    folder = get_workspace().derived / wc.FOLDER
    ids = []
    for name in (f"launch-{launch}.json", f"train-launch-{launch}.json"):
        record = read_json(folder / name) or {}
        ids.extend(str(job) for job in (record.get("jobs") or {}).values())
    return ids


def outcome_lines(launch):
    """The verdict's and the analysis's state and outcome lines."""
    workspace = get_workspace()
    folder = workspace.derived / wc.FOLDER
    lines = []
    verdict = read_json(wc.verdict_dir(workspace, launch) / "verdict.json")
    if verdict is None:
        lines.append("Verdict (step 2): not written yet")
    else:
        lines.append(
            f"Verdict (step 2): {verdict.get('status')}; chosen: {verdict.get('chosen') or 'none'};"
            f" outcome: {verdict.get('outcome')}"
        )
    step3 = read_json(folder / f"train-launch-{launch}.json")
    if step3 is None:
        if verdict is not None and verdict.get("chosen"):
            lines.append("Step 3: not submitted (bash scripts/wordfree_submit.sh train)")
        else:
            lines.append("Step 3: not submitted")
        return lines
    job = (step3.get("jobs") or {}).get("analyse")
    info = read_json(folder / f"analysis-{job}" / "run.json")
    if info is None:
        lines.append(f"Analysis (step 3, job {job}): no run.json yet")
    else:
        lines.append(
            f"Analysis (step 3, job {job}): {info.get('status')}; outcome: {analysis_outcome(info)}"
        )
    return lines


def main(task, args):
    if task == "settings":
        settings = wc.load_settings()
        print(settings.branch, *settings.names)
    elif task == "hours":
        print(remaining_hours(args[0]))
    elif task == "newest":
        found = launches()
        print(found[-1] if found else "")
    elif task == "verdict":
        verdict = wc.read_verdict(get_workspace(), args[0], wc.load_settings())
        print(verdict["chosen"])
        print(verdict.get("outcome"))
    elif task == "record":
        write_record(Path(args[0]), args[1:])
    elif task == "ids":
        print(",".join(job_ids(args[0])))
    elif task == "outcomes":
        print("\n".join(outcome_lines(args[0])))
    else:
        raise wc.StepError(f"unknown task {task}")


try:
    main(sys.argv[1], sys.argv[2:])
except (wc.StepError, OSError, ValueError, RuntimeError) as error:
    print(f"wordfree_submit.sh: refused: {error}", file=sys.stderr)
    sys.exit(1)
PYTHON
}

# Guards before any submission ---------------------------------------------------------------

branch=""
versions=()
head=""

read_settings() {
  local text="" names=""
  text="$(py settings)" || exit 1
  read -r branch names <<< "$text"
  read -r -a versions <<< "$names"
  [ -n "$branch" ] && [ "${#versions[@]}" -gt 0 ] || refuse "configs/wordfree/wordfree.yaml names no branch or no version"
}

check_checkout() {
  local current="" remote=""
  current="$(git rev-parse --abbrev-ref HEAD)"
  [ "$current" = "$branch" ] || refuse "the checkout is on $current, not on the test's branch $branch (git checkout $branch)"
  [ -z "$(git status --porcelain)" ] || refuse "the checkout has uncommitted changes; commit them on the Mac, push, and pull here"
  git fetch -q origin "$branch" || refuse "git fetch origin $branch failed: cannot check that this checkout is the pushed one"
  head="$(git rev-parse HEAD)"
  remote="$(git rev-parse -q --verify "refs/remotes/origin/$branch^{commit}" || git rev-parse -q --verify "FETCH_HEAD^{commit}")" ||
    refuse "git fetch origin $branch gave no commit to compare this checkout with"
  [ "$head" = "$remote" ] || refuse "the checkout (${head:0:12}) is not at origin/$branch (${remote:0:12}): git pull first"
}

check_workspace_time() {
  local text="" hours=""
  if ! command -v ws_list > /dev/null 2>&1; then
    warn "ws_list is not available: check the workspace's remaining time yourself"
    return 0
  fi
  if ! text="$(ws_list 2> /dev/null)"; then
    warn "ws_list failed: check the workspace's remaining time yourself (ws_list)"
    return 0
  fi
  hours="$(py hours "$text")" || exit 1
  if [ "$hours" = unknown ]; then
    warn "could not read the remaining time of the workspace cpg-thesis from ws_list: check it yourself"
    return 0
  fi
  if [ "$hours" -lt 48 ]; then
    refuse "the workspace cpg-thesis has less than 2 days left ($hours hours): extend it: ws_extend cpg-thesis 30"
  fi
}

check_no_word_free_jobs() {
  local names="" running=""
  names="$(squeue -h -u "$user" -o %j)" || refuse "squeue failed: cannot tell whether word-free jobs are still waiting or running"
  running="$(printf '%s\n' "$names" | awk '/^lbw-wf-/ { n[$1]++ } END { for (j in n) printf "%s%s (%d)", (k++ ? ", " : ""), j, n[j] }')"
  [ -z "$running" ] || refuse "word-free jobs are still waiting or running: $running (squeue -u $user); wait until they have ended, or cancel them (scancel)"
}

# Submissions --------------------------------------------------------------------------------

submitted=() # the job IDs this call submitted, cancelled if a later step fails
finished=0
fake=0
job_id=""

cancel_on_failure() {
  local status=$?
  if [ "$status" -ne 0 ] && [ "$finished" -eq 0 ] && [ "${#submitted[@]}" -gt 0 ]; then
    printf 'wordfree_submit.sh: cancelling the jobs already submitted: %s\n' "${submitted[*]}" >&2
    scancel "${submitted[@]}" || printf 'wordfree_submit.sh: scancel failed; cancel them yourself: scancel %s\n' "${submitted[*]}" >&2
  fi
  return "$status"
}
trap cancel_on_failure EXIT
trap 'exit 130' INT TERM

# submit <short name> [sbatch options ...] -- <job> [job arguments ...]
# Submits scripts/slurm/<job>.sbatch as lbw-wf-<short name>; the job ID goes to $job_id.
submit() {
  local name="$1" output="" line=""
  local options=()
  shift
  while [ "$1" != "--" ]; do
    options+=("$1")
    shift
  done
  shift
  local command=(bash scripts/slurm/submit.sh --parsable "--job-name=lbw-wf-$name" ${options[@]+"${options[@]}"} "$@")
  if [ "$dry_run" -eq 1 ]; then
    fake=$((fake + 1))
    job_id="DRY$fake"
    say "  would run: ${command[*]}   -> fake ID $job_id"
    return 0
  fi
  output="$("${command[@]}")" || refuse "the submission of lbw-wf-$name failed (see above)"
  line="$(printf '%s\n' "$output" | awk 'NF { last = $0 } END { print last }')"
  job_id="${line%%;*}"
  job_id="${job_id//[[:space:]]/}"
  if ! [[ "$job_id" =~ ^[0-9]+$ ]]; then
    refuse "no job ID in sbatch's answer for lbw-wf-$name: '$output' (if it submitted a job, cancel it yourself)"
  fi
  submitted+=("$job_id")
}

log_of() { # log_of <job name> <job ID> [array]
  if [ -n "${3:-}" ]; then
    printf '%s' "$workspace/logs/slurm/$1-<task job ID>.log, one per task (sacct -j $2 lists them)"
  else
    printf '%s' "$workspace/logs/slurm/$1-$2.log"
  fi
}

row() { # row <job ID> <short name> [array]
  local label="lbw-wf-$2"
  [ -z "${3:-}" ] || label="$label (array $3)"
  printf '  %-10s %-28s %s\n' "$1" "$label" "$(log_of "lbw-wf-$2" "$1" "${3:-}")"
}

keep_checkout_note() {
  say "Leave this checkout as it is (no git pull) until the last job has started: a job refuses"
  say "to start if the checkout moved after it was submitted."
}

# The commands -------------------------------------------------------------------------------

run_checks() {
  local build="" wordcheck="" verdict="" after="" v="" i=0
  local voice=()
  say "Word-free test, steps 1 and 2: versions ${versions[*]}; commit ${head:0:12} of $branch"
  [ "$dry_run" -eq 0 ] || say "Dry run: nothing is submitted and nothing is written; the job IDs are fake."
  submit build -- wordfree_build
  build="$job_id"
  submit wordcheck "--dependency=afterok:$build" --kill-on-invalid-dep=yes -- wordfree_wordcheck "$build"
  wordcheck="$job_id"
  for v in "${versions[@]}"; do
    submit "voice-$v" "--dependency=afterok:$build" --kill-on-invalid-dep=yes -- wordfree_voice "$build" "$v"
    voice+=("$job_id")
  done
  after="afterany:$wordcheck$(printf ':%s' "${voice[@]}")"
  submit verdict "--dependency=$after" -- wordfree_verdict "$build" "$wordcheck" "${voice[@]}"
  verdict="$job_id"

  if [ "$dry_run" -eq 0 ]; then
    local joined=""
    joined="$(IFS=,; printf '%s' "${versions[*]}")"
    local fields=(kind=checks "launch=$build" "branch=$branch" "commit=$head" "versions[]=$joined")
    fields+=("jobs.build=$build" "jobs.wordcheck=$wordcheck")
    for i in "${!versions[@]}"; do
      fields+=("jobs.voice-${versions[$i]}=${voice[$i]}")
    done
    fields+=("jobs.verdict=$verdict")
    py record "$records/launch-$build.json" "${fields[@]}" || exit 1
  fi
  finished=1

  say ""
  say "Launch $build (job ID, name, log):"
  row "$build" build
  row "$wordcheck" wordcheck
  for i in "${!versions[@]}"; do
    row "${voice[$i]}" "voice-${versions[$i]}"
  done
  row "$verdict" verdict
  say "Output folders:"
  for v in "${versions[@]}"; do
    say "  $workspace/views/$v/run-$build/   (the clips of $v)"
  done
  say "  $workspace/derived/wordfree/listen-$build/   (listening copies; no rule reads them)"
  say "  $workspace/derived/wordcheck/run-$wordcheck/   (the word check of every version)"
  for i in "${!versions[@]}"; do
    say "  $workspace/derived/wordfree/voice_model_${versions[$i]}/run-${voice[$i]}/   (the voice model on ${versions[$i]})"
  done
  say "  $workspace/derived/wordfree/verdict-$build/   (the verdict and the choice)"
  if [ "$dry_run" -eq 0 ]; then
    say "Record: $records/launch-$build.json"
  fi
  say "Expected: the verdict about 2.5 hours after the jobs start (the voice model takes about 2.2"
  say "hours); the word check takes about 1.3 GPU-hours."
  keep_checkout_note
  say "Next: bash scripts/wordfree_submit.sh status"
  say "  then, once the verdict has chosen a version: bash scripts/wordfree_submit.sh train"
  say "  (or train --round1-only to retrain round 1 only); from the Mac:"
  say "  ssh omni 'bash -lc \"cd ~/lbw-wordfree && git pull -q --ff-only && bash scripts/wordfree_submit.sh train\"'"
}

run_train() {
  local text="" chosen="" outcome="" record="" rounds="" score_array="" train_array=""
  local runs="" estimate="" cache="" verify="" score="" train="" analyse=""
  if [ -z "$launch" ]; then
    launch="$(py newest)" || exit 1
    [ -n "$launch" ] || refuse "no launch record in $records: submit steps 1 and 2 first (bash scripts/wordfree_submit.sh checks)"
  fi
  text="$(py verdict "$launch")" || exit 1
  chosen="$(printf '%s\n' "$text" | sed -n 1p)"
  outcome="$(printf '%s\n' "$text" | sed -n '2,$p')"
  record="$records/train-launch-$launch.json"
  [ ! -e "$record" ] || refuse "step 3 of launch $launch was submitted already ($record)"
  if [ "$round1_only" -eq 1 ]; then
    rounds=1 score_array=0-3 train_array=0-9%10 runs=10 estimate=13
  else
    rounds=1,2 score_array=0-6 train_array=0-19%10 runs=20 estimate=25.5
  fi
  say "Word-free test, step 3 of launch $launch: the verdict chose $chosen ($outcome)"
  say "Rounds $rounds; commit ${head:0:12} of $branch"
  [ "$dry_run" -eq 0 ] || say "Dry run: nothing is submitted and nothing is written; the job IDs are fake."
  submit cache -- wordfree_cache cache "$launch"
  cache="$job_id"
  submit verify --time=01:00:00 "--dependency=afterok:$cache" --kill-on-invalid-dep=yes -- wordfree_cache verify "$launch" "$cache"
  verify="$job_id"
  submit score "--array=$score_array" "--dependency=afterok:$verify" --kill-on-invalid-dep=yes -- wordfree_score "$launch" "$cache" "$verify" "$rounds"
  score="$job_id"
  submit train "--array=$train_array" "--dependency=afterok:$verify" --kill-on-invalid-dep=yes -- wordfree_train "$launch" "$cache" "$verify" "$rounds"
  train="$job_id"
  submit analyse "--dependency=afterany:$score:$train" -- wordfree_analyse "$launch" "$rounds"
  analyse="$job_id"

  if [ "$dry_run" -eq 0 ]; then
    py record "$record" kind=train "launch=$launch" "chosen=$chosen" "rounds=$rounds" \
      "branch=$branch" "commit=$head" "arrays.score=$score_array" "arrays.train=$train_array" \
      "jobs.cache=$cache" "jobs.verify=$verify" "jobs.score=$score" "jobs.train=$train" \
      "jobs.analyse=$analyse" || exit 1
  fi
  finished=1

  say ""
  say "Step 3 of launch $launch (job ID, name, log):"
  row "$cache" cache
  row "$verify" verify
  row "$score" score "$score_array"
  row "$train" train "$train_array"
  row "$analyse" analyse
  say "Output folders:"
  say "  $workspace/cache/$chosen/run-$cache/   (the encoder cache of $chosen)"
  say "  $workspace/derived/cache_check/run-$verify/   (its check)"
  say "  $workspace/derived/wordfree/scores-$launch/   (the untrained model and the pilot's kept runs on $chosen)"
  say "  $workspace/runs/wordfree/wordfree-<arm>-r<round>-f<fold>-<time>/   ($runs runs of B1 and CPG with $chosen in x2's place)"
  say "  $workspace/derived/wordfree/analysis-$analyse/   (the analysis)"
  if [ "$dry_run" -eq 0 ]; then
    say "Record: $record"
  fi
  if [ "$round1_only" -eq 1 ]; then
    say "GPU-hours: about $estimate with round 1 only (about 25.5 with both rounds)."
  else
    say "GPU-hours: about $estimate with both rounds ($runs training runs at about 1.15 each, the"
    say "cache and its check about 0.6, the scoring about 1.9)."
  fi
  say "The pilot's budget is about 100 GPU-hours, of which 67.11 were used before this test."
  keep_checkout_note
  say "Next: bash scripts/wordfree_submit.sh status"
}

run_status() {
  local ids="" lines=""
  if [ -z "$launch" ]; then
    launch="$(py newest)" || exit 1
    [ -n "$launch" ] || refuse "no launch record in $records: nothing was submitted yet"
  fi
  ids="$(py ids "$launch")" || exit 1
  say "Word-free test, launch $launch"
  if [ -n "$ids" ]; then
    sacct -j "$ids" -X --format=JobID,JobName%24,State,Elapsed || warn "sacct failed: the jobs' states are unknown"
  else
    say "  no record of launch $launch in $records"
  fi
  py outcomes "$launch" || exit 1
  if lines="$(squeue -h -u "$user" -o '%i %j %T %r' 2> /dev/null)"; then
    lines="$(printf '%s\n' "$lines" | awk '$2 ~ /^lbw-wf-/')"
    if [ -n "$lines" ]; then
      say "Word-free jobs waiting or running (job ID, name, state, reason):"
      printf '%s\n' "$lines" | sed 's/^/  /'
    else
      say "No word-free job is waiting or running."
    fi
  else
    warn "squeue failed: cannot list the jobs still waiting or running"
  fi
}

case "$command_name" in
  checks | train)
    read_settings
    check_checkout
    check_workspace_time
    check_no_word_free_jobs
    if [ "$command_name" = checks ]; then
      run_checks
    else
      run_train
    fi
    ;;
  status)
    run_status
    ;;
esac
