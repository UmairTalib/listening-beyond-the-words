"""The word-free test's launcher, scripts/wordfree_submit.sh, driven through bash.

Each test runs the script in a clone of a small repository (the script, the settings,
scripts/wordfree_common.py with the package, the real scripts/slurm/submit.sh and empty job
files) that has a bare origin, with fake Slurm and workspace commands first on PATH: nothing
reaches a cluster or the network.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
SCRIPT = Path("scripts") / "wordfree_submit.sh"
SETTINGS = Path("configs") / "wordfree" / "wordfree.yaml"
SETTINGS_SHA = hashlib.sha256((REPO / SETTINGS).read_bytes()).hexdigest()
BRANCH = "exp/word-free-clips"
VERSIONS = ("shuf", "shufl", "flat")
VENV = Path(sys.executable).parent.parent  # the environment that runs the tests
JOBS = (
    "wordfree_build",
    "wordfree_wordcheck",
    "wordfree_voice",
    "wordfree_verdict",
    "wordfree_cache",
    "wordfree_score",
    "wordfree_train",
    "wordfree_analyse",
)
KILL = "--kill-on-invalid-dep=yes"

# Fake commands: each logs its arguments to $FAKE_DIR/<command>.log, one call per line,
# separated by tabs. sbatch and squeue also log to <command>.lock whether the launcher's lock
# folder exists when they are called (held or free).
LOCK_STATE = """
state=free
[ ! -d "${LBW_WORKSPACE:-}/derived/wordfree/.launcher.lock" ] || state=held
"""
FAKES = {
    "sbatch": r"""#!/usr/bin/env bash
# Answers like sbatch with increasing job IDs from 1001: with --parsable the ID alone (plus
# $FAKE_SBATCH_SUFFIX), else sbatch's sentence. FAKE_SBATCH_FAIL_AT=<n> fails call n and
# FAKE_SBATCH_GARBLE_AT=<n> answers call n without an ID. sbatch.env gets the launcher's
# LBW_WF_UPDATED_TO as the job would see it, one line per call.
set -eu
count=$(($(cat "$FAKE_DIR/sbatch.count" 2> /dev/null || echo 0) + 1))
echo "$count" > "$FAKE_DIR/sbatch.count"
(IFS=$'\t'; printf '%s\n' "$*") >> "$FAKE_DIR/sbatch.log"
printf '%s\n' "${LBW_WF_UPDATED_TO-unset}" >> "$FAKE_DIR/sbatch.env"
"""
    + LOCK_STATE
    + r"""
echo "$state" >> "$FAKE_DIR/sbatch.lock"
if [ "${FAKE_SBATCH_FAIL_AT:-0}" = "$count" ]; then
  echo "sbatch: error: Batch job submission failed: fake failure" >&2
  exit 1
fi
if [ "${FAKE_SBATCH_GARBLE_AT:-0}" = "$count" ]; then
  echo "sbatch: queued"
  exit 0
fi
parsable=0
for arg in "$@"; do
  [ "$arg" != "--parsable" ] || parsable=1
done
if [ "$parsable" -eq 1 ]; then
  echo "$((1000 + count))${FAKE_SBATCH_SUFFIX:-}"
else
  echo "Submitted batch job $((1000 + count))"
fi
""",
    "squeue": r"""#!/usr/bin/env bash
# Prints the rows of $FAKE_DIR/squeue.txt ("ID name state reason"), the names only for
# -o %j; FAKE_SQUEUE_FAIL=1 fails.
set -eu
(IFS=$'\t'; printf '%s\n' "$*") >> "$FAKE_DIR/squeue.log"
"""
    + LOCK_STATE
    + r"""
echo "$state" >> "$FAKE_DIR/squeue.lock"
if [ -n "${FAKE_SQUEUE_FAIL:-}" ]; then
  echo "squeue: error: fake failure" >&2
  exit 1
fi
format=""
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then
    format="$2"
    shift
  fi
  shift
done
[ -f "$FAKE_DIR/squeue.txt" ] || exit 0
if [ "$format" = "%j" ]; then
  awk '{ print $2 }' "$FAKE_DIR/squeue.txt"
else
  cat "$FAKE_DIR/squeue.txt"
fi
""",
    "scancel": r"""#!/usr/bin/env bash
set -eu
(IFS=$'\t'; printf '%s\n' "$*") >> "$FAKE_DIR/scancel.log"
""",
    "sacct": r"""#!/usr/bin/env bash
set -eu
(IFS=$'\t'; printf '%s\n' "$*") >> "$FAKE_DIR/sacct.log"
printf '%s\n' "JobID JobName State Elapsed" "1001 lbw-wf-build COMPLETED 00:09:41"
""",
    "ws_list": r"""#!/usr/bin/env bash
set -eu
if [ -n "${FAKE_WS_LIST_FAIL:-}" ]; then
  echo "ws_list: error: fake failure" >&2
  exit 1
fi
cat "$FAKE_DIR/ws_list.txt"
""",
    "ws_find": r"""#!/usr/bin/env bash
set -eu
[ "${1:-}" = cpg-thesis ] || exit 1
printf '%s\n' "${FAKE_WS_FIND:-}"
""",
}


def ws_list_text(remaining: str, *, ours: bool = True) -> str:
    """What ws_list prints: another workspace first, then cpg-thesis (if ``ours``)."""
    text = (
        "id: scratch\n"
        "     workspace directory  : /work/ws-tmp/g000000-scratch\n"
        "     remaining time       : 0 days 2 hours\n"
        "     available extensions : 3\n"
    )
    if ours:
        text += (
            "id: cpg-thesis\n"
            "     workspace directory  : /work/ws-tmp/g000000-cpg-thesis\n"
            f"     remaining time       : {remaining}\n"
            "     creation time        : Thu Nov 12 10:00:00 2026\n"
            "     expiration date      : Sat Dec 12 10:00:00 2026\n"
            "     filesystem name      : work\n"
            "     available extensions : 2\n"
        )
    return text


def base_env(home: Path) -> dict[str, str]:
    """A small environment: no global git configuration, a fixed author, the C locale."""
    home.mkdir(parents=True, exist_ok=True)
    return {
        "PATH": os.environ["PATH"],
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "LC_ALL": "C",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
    }


def git(cwd: Path, env: dict[str, str], *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=True
    ).stdout


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The repository that every test clones: one commit on the test's branch."""
    base = tmp_path_factory.mktemp("launcher-template")
    repo = base / "repo"
    for relative in (
        SCRIPT,
        Path("scripts") / "wordfree_common.py",
        Path("scripts") / "slurm" / "submit.sh",
        SETTINGS,
        Path(".gitignore"),
    ):
        (repo / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / relative, repo / relative)
    shutil.copytree(
        REPO / "src" / "listening_beyond_words",
        repo / "src" / "listening_beyond_words",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for job in JOBS:
        (repo / "scripts" / "slurm" / f"{job}.sbatch").write_text("", encoding="utf-8")
    env = base_env(base / "home")
    git(repo, env, "init", "-q")
    git(repo, env, "checkout", "-q", "-b", BRANCH)
    git(repo, env, "add", "-A")
    git(repo, env, "commit", "-q", "-m", "test: the launcher's repository")
    return repo


@dataclass
class Launcher:
    """A clone with a bare origin, fake commands on PATH and an empty workspace."""

    base: Path
    work: Path
    origin: Path
    workspace: Path
    fake: Path
    bin: Path
    env: dict[str, str]

    def run(
        self, *args: str, cwd: Path | None = None, unset: tuple[str, ...] = (), **extra: str
    ) -> subprocess.CompletedProcess[str]:
        env = {key: value for key, value in {**self.env, **extra}.items() if key not in unset}
        script = SCRIPT if cwd is None else self.work / SCRIPT
        return subprocess.run(
            ["bash", str(script), *args],
            cwd=cwd or self.work,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    def calls(self, command: str) -> list[list[str]]:
        path = self.fake / f"{command}.log"
        if not path.exists():
            return []
        return [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines()]

    def git(self, *args: str, cwd: Path | None = None) -> str:
        return git(cwd or self.work, self.env, *args)

    def records(self) -> Path:
        return self.workspace / "derived" / "wordfree"

    def sbatch(self, name: str, job: str, *args: str, options: tuple[str, ...] = ()) -> list[str]:
        """One sbatch call as scripts/slurm/submit.sh makes it for the launcher."""
        return [
            f"--output={self.workspace}/logs/slurm/%x-%j.log",
            "--parsable",
            f"--job-name=lbw-wf-{name}",
            *options,
            "--no-requeue",
            f"scripts/slurm/{job}.sbatch",
            *args,
        ]


@pytest.fixture
def launcher(tmp_path: Path, template: Path) -> Launcher:
    bin_dir = tmp_path / "bin"
    fake = tmp_path / "fake"
    workspace = tmp_path / "workspace"
    for folder in (bin_dir, fake, workspace):
        folder.mkdir()
    for name, text in FAKES.items():
        (bin_dir / name).write_text(text, encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    (fake / "ws_list.txt").write_text(ws_list_text("25 days 3 hours"), encoding="utf-8")
    env = {
        **base_env(tmp_path / "home"),
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "USER": "tester",
        "LBW_WORKSPACE": str(workspace),
        "UV_PROJECT_ENVIRONMENT": str(VENV),
        "FAKE_DIR": str(fake),
    }
    origin = tmp_path / "origin.git"
    work = tmp_path / "lbw-wordfree"
    git(tmp_path, env, "clone", "-q", "--bare", str(template), str(origin))
    git(tmp_path, env, "clone", "-q", "-b", BRANCH, str(origin), str(work))
    return Launcher(tmp_path, work, origin, workspace, fake, bin_dir, env)


def write_verdict(
    workspace: Path,
    launch: str,
    chosen: str | None,
    outcome: str,
    *,
    status: str = "done",
    settings_sha256: str = SETTINGS_SHA,
) -> None:
    """A verdict.json as the verdict job writes it (the keys that step 3's guard reads)."""
    folder = workspace / "derived" / "wordfree" / f"verdict-{launch}"
    folder.mkdir(parents=True, exist_ok=True)
    verdict = {
        "status": status,
        "step": "wordfree_verdict",
        "launch": launch,
        "settings_sha256": settings_sha256,
        "chosen": chosen,
        "outcome": outcome,
    }
    (folder / "verdict.json").write_text(json.dumps(verdict), encoding="utf-8")


def write_launch(workspace: Path, launch: str) -> None:
    """A launch record of steps 1 and 2, as if checks had run."""
    folder = workspace / "derived" / "wordfree"
    folder.mkdir(parents=True, exist_ok=True)
    record = {"kind": "checks", "launch": launch, "jobs": {"build": launch}}
    (folder / f"launch-{launch}.json").write_text(json.dumps(record), encoding="utf-8")


def tasks(option: str) -> int:
    """The number of tasks of an --array option such as --array=0-19%10."""
    match = re.fullmatch(r"--array=0-(\d+)(%\d+)?", option)
    assert match, option
    return int(match.group(1)) + 1


def files(folder: Path) -> list[str]:
    return sorted(str(path.relative_to(folder)) for path in folder.rglob("*"))


# Steps 1 and 2 ---------------------------------------------------------------------------------


def test_checks_submits_the_clips_then_the_checks_of_each_version_then_the_verdict(
    launcher: Launcher,
) -> None:
    result = launcher.run("checks")
    assert result.returncode == 0, result.stderr
    after_build = ("--dependency=afterok:1001", KILL)
    assert launcher.calls("sbatch") == [
        launcher.sbatch("build", "wordfree_build"),
        launcher.sbatch("wordcheck", "wordfree_wordcheck", "1001", options=after_build),
        launcher.sbatch("voice-shuf", "wordfree_voice", "1001", "shuf", options=after_build),
        launcher.sbatch("voice-shufl", "wordfree_voice", "1001", "shufl", options=after_build),
        launcher.sbatch("voice-flat", "wordfree_voice", "1001", "flat", options=after_build),
        launcher.sbatch(
            "verdict",
            "wordfree_verdict",
            *("1001", "1002", "1003", "1004", "1005"),
            options=("--dependency=afterany:1002:1003:1004:1005",),
        ),
    ]
    assert launcher.calls("scancel") == []
    assert launcher.calls("squeue") == [["-h", "-u", "tester", "-o", "%j"]]
    record = json.loads((launcher.records() / "launch-1001.json").read_text(encoding="utf-8"))
    assert record["jobs"] == {
        "build": "1001",
        "wordcheck": "1002",
        "voice-shuf": "1003",
        "voice-shufl": "1004",
        "voice-flat": "1005",
        "verdict": "1006",
    }
    assert record["kind"] == "checks"
    assert record["launch"] == "1001"
    assert record["versions"] == list(VERSIONS)
    assert record["branch"] == BRANCH
    assert record["commit"] == launcher.git("rev-parse", "HEAD").strip()
    assert record["settings_sha256"] == SETTINGS_SHA
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", record["submitted_utc"])
    logs = launcher.workspace / "logs" / "slurm"
    for job, name in (
        ("1001", "build"),
        ("1002", "wordcheck"),
        ("1003", "voice-shuf"),
        ("1004", "voice-shufl"),
        ("1005", "voice-flat"),
        ("1006", "verdict"),
    ):
        assert f"{logs}/lbw-wf-{name}-{job}.log" in result.stdout
    for folder in (
        "views/shuf/run-1001/",
        "views/flat/run-1001/",
        "derived/wordfree/listen-1001/",
        "derived/wordcheck/run-1002/",
        "derived/wordfree/voice_model_shufl/run-1004/",
        "derived/wordfree/verdict-1001/",
    ):
        assert f"{launcher.workspace}/{folder}" in result.stdout
    assert "about 2.5 hours after the jobs start" in result.stdout
    assert "up to about 5 if Whisper loops" in result.stdout
    assert "about 110 CPU core-hours" in result.stdout
    assert "bash scripts/wordfree_submit.sh train" in result.stdout
    assert "ssh omni 'bash -lc \"bash ~/lbw-wordfree/scripts/wordfree_submit.sh train\"'" in (
        result.stdout
    )
    # The script writes nothing into the clone, so its checkout stays clean for the jobs. It
    # held its lock from the job guard to the last submission, then gave it back.
    assert launcher.git("status", "--porcelain") == ""
    assert (launcher.fake / "squeue.lock").read_text(encoding="utf-8").split() == ["held"]
    assert (launcher.fake / "sbatch.lock").read_text(encoding="utf-8").split() == ["held"] * 6
    assert files(launcher.records()) == ["launch-1001.json"]


def test_the_versions_and_their_order_come_from_the_settings(launcher: Launcher) -> None:
    path = launcher.work / SETTINGS
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    content["versions"] = {
        "flat": content["versions"]["flat"],
        "shuf": content["versions"]["shuf"],
    }
    path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    launcher.git("commit", "-q", "-am", "test: two versions")
    launcher.git("push", "-q", "origin", BRANCH)
    result = launcher.run("checks")
    assert result.returncode == 0, result.stderr
    calls = launcher.calls("sbatch")
    assert [call[-1] for call in calls[2:4]] == ["flat", "shuf"]
    assert calls[4][-3:] == ["1002", "1003", "1004"]
    assert "--dependency=afterany:1002:1003:1004" in calls[4]


def test_a_job_id_followed_by_a_cluster_name_is_read_up_to_the_semicolon(
    launcher: Launcher,
) -> None:
    result = launcher.run("checks", FAKE_SBATCH_SUFFIX=";omni")
    assert result.returncode == 0, result.stderr
    calls = launcher.calls("sbatch")
    assert "--dependency=afterok:1001" in calls[1]
    assert calls[1][-1] == "1001"
    record = json.loads((launcher.records() / "launch-1001.json").read_text(encoding="utf-8"))
    assert record["jobs"]["verdict"] == "1006"


def test_a_failed_submission_cancels_the_jobs_submitted_before_it(launcher: Launcher) -> None:
    result = launcher.run("checks", FAKE_SBATCH_FAIL_AT="3")
    assert result.returncode == 1
    assert len(launcher.calls("sbatch")) == 3
    assert launcher.calls("scancel") == [["1001", "1002"]]
    assert "lbw-wf-voice-shuf failed" in result.stderr
    assert files(launcher.records()) == []  # no record, and the lock given back


def test_an_answer_without_a_job_id_stops_and_cancels_the_jobs_before_it(
    launcher: Launcher,
) -> None:
    result = launcher.run("checks", FAKE_SBATCH_GARBLE_AT="2")
    assert result.returncode == 1
    assert len(launcher.calls("sbatch")) == 2
    assert launcher.calls("scancel") == [["1001"]]
    assert "no job ID in sbatch's answer for lbw-wf-wordcheck" in result.stderr
    assert files(launcher.records()) == []


def test_a_failed_first_submission_cancels_nothing(launcher: Launcher) -> None:
    result = launcher.run("checks", FAKE_SBATCH_FAIL_AT="1")
    assert result.returncode == 1
    assert launcher.calls("scancel") == []
    assert files(launcher.records()) == []


# Step 3 ------------------------------------------------------------------------------------


def test_train_submits_the_cache_its_check_the_scoring_the_retraining_and_the_analysis(
    launcher: Launcher,
) -> None:
    assert launcher.run("checks").returncode == 0
    write_verdict(launcher.workspace, "1001", "shufl", "shufl passes and is chosen")
    result = launcher.run("train")
    assert result.returncode == 0, result.stderr
    assert launcher.calls("sbatch")[6:] == [
        launcher.sbatch("cache", "wordfree_cache", "cache", "1001"),
        launcher.sbatch(
            "verify",
            "wordfree_cache",
            *("verify", "1001", "1007"),
            options=("--time=01:00:00", "--dependency=afterok:1007", KILL),
        ),
        launcher.sbatch(
            "score",
            "wordfree_score",
            *("1001", "1007", "1008", "1,2"),
            options=("--array=0-6", "--dependency=afterok:1008", KILL),
        ),
        launcher.sbatch(
            "train",
            "wordfree_train",
            *("1001", "1007", "1008", "1,2"),
            options=("--array=0-19%10", "--dependency=afterok:1008,afterany:1009", KILL),
        ),
        launcher.sbatch(
            "analyse",
            "wordfree_analyse",
            *("1001", "1,2"),
            options=("--dependency=afterany:1009:1010",),
        ),
    ]
    assert launcher.calls("scancel") == []
    record = json.loads((launcher.records() / "train-launch-1001.json").read_text(encoding="utf-8"))
    assert record["jobs"] == {
        "cache": "1007",
        "verify": "1008",
        "score": "1009",
        "train": "1010",
        "analyse": "1011",
    }
    assert record["kind"] == "train"
    assert record["launch"] == "1001"
    assert record["chosen"] == "shufl"
    assert record["rounds"] == "1,2"
    assert record["arrays"] == {"score": "0-6", "train": "0-19%10"}
    assert record["commit"] == launcher.git("rev-parse", "HEAD").strip()
    assert "shufl passes and is chosen" in result.stdout
    logs = launcher.workspace / "logs" / "slurm"
    assert f"{logs}/lbw-wf-cache-1007.log" in result.stdout
    # An array task's log is named by its own job ID, which sacct shows as JobIDRaw.
    assert f"{logs}/lbw-wf-train-<JobIDRaw>.log, one per task" in result.stdout
    assert f"{launcher.workspace}/cache/shufl/run-1007/" in result.stdout
    assert f"{launcher.workspace}/derived/cache_check/run-1008/" in result.stdout
    assert f"{launcher.workspace}/derived/wordfree/scores-1001/" in result.stdout
    assert f"{launcher.workspace}/derived/wordfree/analysis-1011/" in result.stdout
    assert "about 26 with both rounds (20 training runs at about 1.15 each" in result.stdout
    assert "the scoring about 2.5" in result.stdout
    assert "at most 10 GPUs at once" in result.stdout
    assert "67.11" in result.stdout
    assert launcher.git("status", "--porcelain") == ""


@pytest.mark.parametrize(("flag", "rounds"), [((), (1, 2)), (("--round1-only",), (1,))])
def test_the_arrays_follow_the_task_maps_of_the_jobs(
    launcher: Launcher, flag: tuple[str, ...], rounds: tuple[int, ...]
) -> None:
    write_launch(launcher.workspace, "77")
    write_verdict(launcher.workspace, "77", "flat", "flat passes and is chosen")
    result = launcher.run("train", *flag)
    assert result.returncode == 0, result.stderr
    calls = launcher.calls("sbatch")
    score, train, analyse = calls[2], calls[3], calls[4]
    # The maps of the brief, section 3, that the jobs read from SLURM_ARRAY_TASK_ID ...
    score_tasks = 1 + len([(arm, r) for arm in ("b0", "b1", "cpg") for r in rounds])
    train_tasks = [(arm, r, f) for arm in ("b1", "cpg") for r in rounds for f in (1, 2, 3, 4, 5)]
    (score_array,) = [arg for arg in score if arg.startswith("--array=")]
    (train_array,) = [arg for arg in train if arg.startswith("--array=")]
    assert tasks(score_array) == score_tasks
    assert tasks(train_array) == len(train_tasks)
    assert train_array.endswith("%10")  # at most 10 training runs at a time
    text = ",".join(str(r) for r in rounds)
    assert score[-1] == train[-1] == analyse[-1] == text
    # ... and as the scoring and the training scripts define them, for the rounds' text.
    scripts = str(REPO / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import wordfree_common  # noqa: F401  (first: this clone's src/ first on sys.path)
    import wordfree_score
    import wordfree_train

    assert wordfree_score.ROUNDS[text] == wordfree_train.ROUNDS[text] == rounds
    assert tasks(score_array) == wordfree_score.task_count(rounds)
    assert wordfree_train.train_tasks(rounds) == train_tasks
    # The training waits for the check and for the scoring (1003) to end in any state, so that
    # at most 10 GPUs run at once.
    assert "--dependency=afterok:1002,afterany:1003" in train
    if rounds == (1,):
        assert score_array == "--array=0-3"
        assert train_array == "--array=0-9%10"
        assert "about 13.5 with round 1 only (about 26 with both rounds)" in result.stdout
    else:
        assert score_array == "--array=0-6"
        assert train_array == "--array=0-19%10"


def test_train_takes_the_newest_launch_by_its_number_unless_one_is_given(
    launcher: Launcher,
) -> None:
    for launch, chosen in (("98", "shuf"), ("120", "flat")):
        write_launch(launcher.workspace, launch)
        write_verdict(launcher.workspace, launch, chosen, f"{chosen} passes and is chosen")
    result = launcher.run("train")
    assert result.returncode == 0, result.stderr
    assert launcher.calls("sbatch")[0][-2:] == ["cache", "120"]  # 120 is newer than 98
    result = launcher.run("train", "--launch", "98")
    assert result.returncode == 0, result.stderr
    assert launcher.calls("sbatch")[5][-2:] == ["cache", "98"]
    assert (launcher.records() / "train-launch-98.json").is_file()


def test_train_refuses_unless_the_verdict_chose_a_version_and_prints_its_outcome(
    launcher: Launcher,
) -> None:
    write_launch(launcher.workspace, "300")
    outcome = "no version passes: shuf keeps the voice but not the words"
    write_verdict(launcher.workspace, "300", None, outcome)
    result = launcher.run("train")
    assert result.returncode == 1
    assert outcome in result.stderr
    assert "step 3 does not run" in result.stderr
    assert launcher.calls("sbatch") == []
    assert not (launcher.records() / "train-launch-300.json").exists()


@pytest.mark.parametrize(
    ("verdict", "message"),
    [
        (None, "step 2 has not finished"),
        ({"status": "failed"}, "did not finish"),
        ({"settings_sha256": "0" * 64}, "under other settings"),
    ],
)
def test_train_refuses_a_missing_unfinished_or_foreign_verdict(
    launcher: Launcher, verdict: dict[str, str] | None, message: str
) -> None:
    write_launch(launcher.workspace, "300")
    if verdict is not None:
        write_verdict(launcher.workspace, "300", "shuf", "shuf passes and is chosen", **verdict)
    result = launcher.run("train")
    assert result.returncode == 1
    assert message in result.stderr
    assert launcher.calls("sbatch") == []


def test_train_refuses_without_any_launch(launcher: Launcher) -> None:
    result = launcher.run("train")
    assert result.returncode == 1
    assert "no launch record" in result.stderr
    assert "wordfree_submit.sh checks" in result.stderr
    assert launcher.calls("sbatch") == []


def test_train_refuses_a_launch_whose_step3_was_submitted_already(launcher: Launcher) -> None:
    write_launch(launcher.workspace, "300")
    write_verdict(launcher.workspace, "300", "shuf", "shuf passes and is chosen")
    assert launcher.run("train").returncode == 0
    assert len(launcher.calls("sbatch")) == 5
    result = launcher.run("train", "--round1-only")
    assert result.returncode == 1
    assert "step 3 of launch 300 was submitted already" in result.stderr
    assert len(launcher.calls("sbatch")) == 5


def test_a_failed_step3_submission_cancels_its_jobs_and_writes_no_record(
    launcher: Launcher,
) -> None:
    write_launch(launcher.workspace, "300")
    write_verdict(launcher.workspace, "300", "shuf", "shuf passes and is chosen")
    result = launcher.run("train", FAKE_SBATCH_FAIL_AT="5")
    assert result.returncode == 1
    assert launcher.calls("scancel") == [["1001", "1002", "1003", "1004"]]
    assert not (launcher.records() / "train-launch-300.json").exists()
    # Nothing was recorded, so step 3 can be submitted again.
    result = launcher.run("train")
    assert result.returncode == 0, result.stderr


# Guards --------------------------------------------------------------------------------------


def make_untracked(launcher: Launcher) -> None:
    (launcher.work / "notes.txt").write_text("a note\n", encoding="utf-8")


def make_modified(launcher: Launcher) -> None:
    (launcher.work / "scripts" / "slurm" / "wordfree_build.sbatch").write_text(
        "# changed\n", encoding="utf-8"
    )


def make_other_branch(launcher: Launcher) -> None:
    launcher.git("checkout", "-q", "-b", "other")


def make_behind(launcher: Launcher) -> None:
    other = launcher.base / "other-clone"
    git(launcher.base, launcher.env, "clone", "-q", "-b", BRANCH, str(launcher.origin), str(other))
    (other / "NEWS.txt").write_text("pushed elsewhere\n", encoding="utf-8")
    launcher.git("add", "NEWS.txt", cwd=other)
    launcher.git("commit", "-q", "-m", "test: a newer commit", cwd=other)
    launcher.git("push", "-q", "origin", BRANCH, cwd=other)


def make_ahead(launcher: Launcher) -> None:
    (launcher.work / "NEWS.txt").write_text("not pushed\n", encoding="utf-8")
    launcher.git("add", "NEWS.txt")
    launcher.git("commit", "-q", "-m", "test: a commit not pushed")


@pytest.mark.parametrize("command", ["checks", "train"])
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (make_untracked, "uncommitted changes"),
        (make_modified, "uncommitted changes"),
        (make_other_branch, "not on the test's branch exp/word-free-clips"),
        (make_ahead, "lacks"),
    ],
)
def test_the_checkout_must_be_clean_on_the_branch_and_at_origin(
    launcher: Launcher, command: str, change: object, message: str
) -> None:
    write_launch(launcher.workspace, "300")
    write_verdict(launcher.workspace, "300", "shuf", "shuf passes and is chosen")
    change(launcher)  # type: ignore[operator]
    result = launcher.run(command)
    assert result.returncode == 1
    assert message in result.stderr
    assert launcher.calls("sbatch") == []


def origin_head(launcher: Launcher) -> str:
    """The commit of the test's branch on origin."""
    return git(
        launcher.base, launcher.env, "--git-dir", str(launcher.origin), "rev-parse", BRANCH
    ).strip()


def lock_folder(launcher: Launcher) -> Path:
    return launcher.records() / ".launcher.lock"


@pytest.mark.parametrize("command", ["checks", "train"])
def test_a_checkout_behind_origin_is_brought_to_it_and_the_updated_launcher_runs(
    launcher: Launcher, command: str
) -> None:
    write_launch(launcher.workspace, "300")
    write_verdict(launcher.workspace, "300", "shuf", "shuf passes and is chosen")
    before = launcher.git("rev-parse", "HEAD").strip()
    make_behind(launcher)
    new = origin_head(launcher)
    result = launcher.run(command)
    assert result.returncode == 0, result.stderr
    assert f"Updated this checkout from {before[:12]} to {new[:12]}" in result.stdout
    assert launcher.git("rev-parse", "HEAD").strip() == new
    assert launcher.git("status", "--porcelain") == ""
    # The updated launcher checked for waiting jobs again, submitted once, from the new commit,
    # and kept its own variable out of the jobs' environment.
    assert launcher.calls("squeue") == [["-h", "-u", "tester", "-o", "%j"]] * 2
    assert len(launcher.calls("sbatch")) == (6 if command == "checks" else 5)
    assert set((launcher.fake / "sbatch.env").read_text(encoding="utf-8").split()) == {"unset"}
    record = "launch-1001.json" if command == "checks" else "train-launch-300.json"
    assert json.loads((launcher.records() / record).read_text(encoding="utf-8"))["commit"] == new
    assert f"commit {new[:12]} of {BRANCH}" in result.stdout
    assert not lock_folder(launcher).exists()  # held across the restart, then given back


@pytest.mark.parametrize("command", ["checks", "train"])
def test_a_checkout_behind_origin_stays_where_it_is_while_a_word_free_job_waits(
    launcher: Launcher, command: str
) -> None:
    write_launch(launcher.workspace, "300")
    write_verdict(launcher.workspace, "300", "shuf", "shuf passes and is chosen")
    before = launcher.git("rev-parse", "HEAD").strip()
    (launcher.fake / "squeue.txt").write_text(
        "1006 lbw-wf-verdict PENDING Dependency\n", encoding="utf-8"
    )
    make_behind(launcher)
    result = launcher.run(command)
    assert result.returncode == 1
    assert "still waiting or running" in result.stderr
    assert launcher.git("rev-parse", "HEAD").strip() == before  # the waiting job's commit
    assert launcher.calls("sbatch") == []
    assert not lock_folder(launcher).exists()


def test_origin_moving_again_after_the_update_is_refused_not_followed(
    launcher: Launcher,
) -> None:
    before = launcher.git("rev-parse", "HEAD").strip()
    make_behind(launcher)
    # As in the run that an update started, when origin moved once more in between.
    result = launcher.run("checks", LBW_WF_UPDATED_TO="0" * 40)
    assert result.returncode == 1
    assert "moved again" in result.stderr
    assert "run the command again" in result.stderr
    assert launcher.git("rev-parse", "HEAD").strip() == before
    assert launcher.calls("sbatch") == []
    assert not lock_folder(launcher).exists()


def test_a_dry_run_never_updates_the_checkout(launcher: Launcher) -> None:
    before = launcher.git("rev-parse", "HEAD").strip()
    make_behind(launcher)
    result = launcher.run("--dry-run", "checks")
    assert result.returncode == 0, result.stderr
    assert "a real run updates it first" in result.stderr
    assert "would run:" in result.stdout
    assert launcher.git("rev-parse", "HEAD").strip() == before
    assert launcher.calls("sbatch") == []


def test_the_launcher_that_runs_after_an_update_is_the_pushed_one(launcher: Launcher) -> None:
    other = launcher.base / "other-clone"
    git(launcher.base, launcher.env, "clone", "-q", "-b", BRANCH, str(launcher.origin), str(other))
    path = other / SCRIPT
    text = path.read_text(encoding="utf-8")
    line = 'say "Next: bash scripts/wordfree_submit.sh status"'
    marked = text.replace(line, f'say "a mark of the pushed launcher"; {line}', 1)
    assert marked != text
    path.write_text(marked, encoding="utf-8")
    launcher.git("commit", "-q", "-am", "test: a newer launcher", cwd=other)
    launcher.git("push", "-q", "origin", BRANCH, cwd=other)
    result = launcher.run("checks")
    assert result.returncode == 0, result.stderr
    assert "a mark of the pushed launcher" in result.stdout


def test_a_failing_fetch_is_refused(launcher: Launcher) -> None:
    shutil.rmtree(launcher.origin)
    result = launcher.run("checks")
    assert result.returncode == 1
    assert f"git fetch origin {BRANCH} failed" in result.stderr
    assert launcher.calls("sbatch") == []


@pytest.mark.parametrize("command", ["checks", "train"])
def test_a_second_launcher_run_is_refused_while_the_first_holds_the_lock(
    launcher: Launcher, command: str
) -> None:
    write_launch(launcher.workspace, "300")
    write_verdict(launcher.workspace, "300", "shuf", "shuf passes and is chosen")
    lock_folder(launcher).mkdir(parents=True)
    (lock_folder(launcher) / "holder").write_text("login1:4242\n", encoding="utf-8")
    result = launcher.run(command)
    assert result.returncode == 1
    assert f"holds the lock {lock_folder(launcher)} (login1:4242)" in result.stderr
    assert f"rm -r {lock_folder(launcher)}" in result.stderr
    assert launcher.calls("squeue") == []  # refused before the job guard
    # Not even a run that an update started takes a lock that another run holds.
    result = launcher.run(command, LBW_WF_UPDATED_TO="0" * 40)
    assert result.returncode == 1
    assert "holds the lock" in result.stderr
    assert launcher.calls("sbatch") == []
    # The lock is left to its holder; a dry run, which submits nothing, needs none.
    assert (lock_folder(launcher) / "holder").read_text(encoding="utf-8") == "login1:4242\n"
    assert launcher.run("--dry-run", command).returncode == 0


@pytest.mark.parametrize(
    "remaining",
    ["1 days 23 hours", "0 days 5 hours", "expired", "45 minutes", "1 day 23 hours 59 minutes"],
)
def test_a_workspace_with_less_than_two_days_left_is_refused(
    launcher: Launcher, remaining: str
) -> None:
    (launcher.fake / "ws_list.txt").write_text(ws_list_text(remaining), encoding="utf-8")
    result = launcher.run("checks")
    assert result.returncode == 1
    assert "less than 2 days left" in result.stderr
    assert "ws_extend cpg-thesis 30" in result.stderr
    assert launcher.calls("sbatch") == []


@pytest.mark.parametrize(
    ("here", "by_id", "linked", "refused"),
    [
        ("1 days 2 hours", "25 days 3 hours", False, True),
        ("1 days 2 hours", "25 days 3 hours", True, True),
        ("25 days 3 hours", "0 days 5 hours", False, False),
    ],
)
def test_the_remaining_time_is_read_from_the_block_of_this_workspace(
    launcher: Launcher, here: str, by_id: str, linked: bool, refused: bool
) -> None:
    # A block of another ID whose directory is LBW_WORKSPACE (as after a move to a new
    # workspace) is read in place of the block of the ID cpg-thesis.
    text = ws_list_text(by_id) + (
        "id: cpg-thesis-2\n"
        f"     workspace directory  : {launcher.workspace}\n"
        f"     remaining time       : {here}\n"
    )
    (launcher.fake / "ws_list.txt").write_text(text, encoding="utf-8")
    extra = {}
    if linked:  # LBW_WORKSPACE names the workspace through a link
        link = launcher.base / "workspace-link"
        link.symlink_to(launcher.workspace)
        extra["LBW_WORKSPACE"] = str(link)
    result = launcher.run("checks", **extra)
    if refused:
        assert result.returncode == 1
        assert "the workspace cpg-thesis-2 has less than 2 days left (26 hours)" in result.stderr
        assert "ws_extend cpg-thesis-2 30" in result.stderr
        assert launcher.calls("sbatch") == []
    else:
        assert result.returncode == 0, result.stderr
        assert "warning" not in result.stderr


def test_two_days_left_are_enough(launcher: Launcher) -> None:
    (launcher.fake / "ws_list.txt").write_text(ws_list_text("2 days 0 hours"), encoding="utf-8")
    result = launcher.run("checks")
    assert result.returncode == 0, result.stderr
    assert "warning" not in result.stderr
    assert len(launcher.calls("sbatch")) == 6


@pytest.mark.parametrize("problem", ["no block", "fails", "missing", "no number"])
def test_a_remaining_time_that_cannot_be_read_gives_a_warning_only(
    launcher: Launcher, problem: str
) -> None:
    extra: dict[str, str] = {}
    if problem == "no block":
        text = ws_list_text("", ours=False)
        (launcher.fake / "ws_list.txt").write_text(text, encoding="utf-8")
    elif problem == "fails":
        extra["FAKE_WS_LIST_FAIL"] = "1"
    elif problem == "missing":
        (launcher.bin / "ws_list").unlink()
    else:
        text = ws_list_text("soon")
        (launcher.fake / "ws_list.txt").write_text(text, encoding="utf-8")
    result = launcher.run("checks", **extra)
    assert result.returncode == 0, result.stderr
    assert "warning" in result.stderr
    assert "remaining time" in result.stderr
    assert len(launcher.calls("sbatch")) == 6


@pytest.mark.parametrize("command", ["checks", "train"])
def test_word_free_jobs_still_waiting_or_running_are_refused(
    launcher: Launcher, command: str
) -> None:
    write_launch(launcher.workspace, "300")
    write_verdict(launcher.workspace, "300", "shuf", "shuf passes and is chosen")
    (launcher.fake / "squeue.txt").write_text(
        "1201 lbw-wf-voice-flat RUNNING None\n"
        "1202 lbw-wf-verdict PENDING Dependency\n"
        "1300 lbw-train-cpg RUNNING None\n",
        encoding="utf-8",
    )
    result = launcher.run(command)
    assert result.returncode == 1
    assert "still waiting or running" in result.stderr
    assert "lbw-wf-voice-flat (1)" in result.stderr
    assert "lbw-wf-verdict (1)" in result.stderr
    assert "lbw-train-cpg" not in result.stderr
    assert launcher.calls("sbatch") == []


def test_other_jobs_of_the_user_do_not_stop_a_launch(launcher: Launcher) -> None:
    (launcher.fake / "squeue.txt").write_text(
        "1300 lbw-train-cpg RUNNING None\n1301 bash RUNNING None\n", encoding="utf-8"
    )
    result = launcher.run("checks")
    assert result.returncode == 0, result.stderr


def test_a_failing_squeue_is_refused(launcher: Launcher) -> None:
    result = launcher.run("checks", FAKE_SQUEUE_FAIL="1")
    assert result.returncode == 1
    assert "squeue failed" in result.stderr
    assert launcher.calls("sbatch") == []


def test_the_workspace_comes_from_ws_find_when_lbw_workspace_is_unset(
    launcher: Launcher,
) -> None:
    result = launcher.run("checks", unset=("LBW_WORKSPACE",), FAKE_WS_FIND=str(launcher.workspace))
    assert result.returncode == 0, result.stderr
    assert (launcher.records() / "launch-1001.json").is_file()
    assert launcher.calls("sbatch")[0][0] == f"--output={launcher.workspace}/logs/slurm/%x-%j.log"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"unset": ("LBW_WORKSPACE",)}, "names no workspace"),
        ({"LBW_WORKSPACE": "/nonexistent/lbw-workspace"}, "not a folder"),
        ({"UV_PROJECT_ENVIRONMENT": "/nonexistent/venv"}, "no Python at /nonexistent/venv"),
    ],
)
def test_a_missing_workspace_or_environment_is_refused(
    launcher: Launcher, change: dict[str, object], message: str
) -> None:
    unset = change.get("unset", ())
    extra = {key: value for key, value in change.items() if key != "unset"}
    result = launcher.run("checks", unset=unset, **extra)  # type: ignore[arg-type]
    assert result.returncode == 1
    assert message in result.stderr
    assert launcher.calls("sbatch") == []


def test_the_script_runs_in_its_own_clone_from_any_folder(launcher: Launcher) -> None:
    result = launcher.run("checks", "--dry-run", cwd=launcher.base)
    assert result.returncode == 0, result.stderr
    assert "would run: bash scripts/slurm/submit.sh" in result.stdout


# Dry runs ------------------------------------------------------------------------------------


def test_a_dry_run_of_checks_prints_every_submission_and_submits_and_writes_nothing(
    launcher: Launcher,
) -> None:
    before = files(launcher.workspace)
    result = launcher.run("--dry-run", "checks")
    assert result.returncode == 0, result.stderr
    assert launcher.calls("sbatch") == []
    assert files(launcher.workspace) == before  # not even a lock: a dry run takes none
    assert (launcher.fake / "squeue.lock").read_text(encoding="utf-8").split() == ["free"]
    assert launcher.git("status", "--porcelain") == ""
    shown = [line for line in result.stdout.splitlines() if "would run:" in line]
    assert len(shown) == 6
    build = "bash scripts/slurm/submit.sh --parsable --job-name=lbw-wf-build wordfree_build "
    assert build in shown[0]
    assert (
        "--job-name=lbw-wf-voice-flat --dependency=afterok:DRY1 --kill-on-invalid-dep=yes"
        " wordfree_voice DRY1 flat"
    ) in shown[4]
    assert (
        "--dependency=afterany:DRY2:DRY3:DRY4:DRY5 wordfree_verdict DRY1 DRY2 DRY3 DRY4 DRY5"
    ) in shown[5]
    assert "Dry run" in result.stdout


def test_a_dry_run_of_train_prints_every_submission_and_submits_and_writes_nothing(
    launcher: Launcher,
) -> None:
    write_launch(launcher.workspace, "300")
    write_verdict(launcher.workspace, "300", "shuf", "shuf passes and is chosen")
    before = files(launcher.workspace)
    result = launcher.run("train", "--round1-only", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert launcher.calls("sbatch") == []
    assert files(launcher.workspace) == before
    shown = [line for line in result.stdout.splitlines() if "would run:" in line]
    assert len(shown) == 5
    assert "--job-name=lbw-wf-cache wordfree_cache cache 300 " in shown[0]
    assert (
        "--job-name=lbw-wf-train --array=0-9%10 --dependency=afterok:DRY2,afterany:DRY3"
        " --kill-on-invalid-dep=yes wordfree_train 300 DRY1 DRY2 1 "
    ) in shown[3]
    assert "--dependency=afterany:DRY3:DRY4 wordfree_analyse 300 1 " in shown[4]


def test_a_dry_run_still_applies_every_guard(launcher: Launcher) -> None:
    make_untracked(launcher)
    result = launcher.run("checks", "--dry-run")
    assert result.returncode == 1
    assert "uncommitted changes" in result.stderr


# Status ----------------------------------------------------------------------------------------


def test_status_lists_the_jobs_of_both_records_and_the_outcome_lines(launcher: Launcher) -> None:
    assert launcher.run("checks").returncode == 0
    write_verdict(launcher.workspace, "1001", "shufl", "shufl passes and is chosen")
    assert launcher.run("train").returncode == 0
    write_analysis(
        launcher.workspace,
        "1011",
        {"launch": "1001", "status": "done", "results": {"outcome": "Grey: no visible use"}},
    )
    (launcher.fake / "squeue.txt").write_text(
        "1010_7 lbw-wf-train PENDING JobArrayTaskLimit\n1300 lbw-train-cpg RUNNING None\n",
        encoding="utf-8",
    )
    result = launcher.run("status")
    assert result.returncode == 0, result.stderr
    ids = ",".join(str(job) for job in range(1001, 1012))
    assert launcher.calls("sacct") == [["-j", ids, "-X", SACCT_FORMAT]]
    assert "Word-free test, launch 1001" in result.stdout
    assert "lbw-wf-build" in result.stdout  # sacct's table
    # An array task's log is named by its own job ID, which sacct shows as JobIDRaw.
    logs = launcher.workspace / "logs" / "slurm"
    assert f"Logs: {logs}/<JobName>-<JobIDRaw>.log" in result.stdout
    assert (
        "Verdict (step 2): done; chosen: shufl; outcome: shufl passes and is chosen"
        in result.stdout
    )
    assert "Analysis (step 3, job 1011): done; outcome: Grey: no visible use\n" in result.stdout
    assert "To complete" not in result.stdout  # nothing failed
    assert "1010_7 lbw-wf-train PENDING JobArrayTaskLimit" in result.stdout
    assert "lbw-train-cpg" not in result.stdout


SACCT_FORMAT = "--format=JobID,JobIDRaw,JobName%24,State,Elapsed"


def write_analysis(workspace: Path, job: str, run: dict[str, object]) -> None:
    """The run.json of the analysis job <job>, which names its launch at the top level."""
    folder = workspace / "derived" / "wordfree" / f"analysis-{job}"
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")


@pytest.mark.parametrize(
    ("run", "shown"),
    [
        (  # done: the outcome at the top level wins over the verdict's, copied among the inputs
            {
                "status": "done",
                "outcome": "Amber",
                "inputs": {"verdict": {"outcome": "shufl passes and is chosen"}},
                "results": {"outcome": "Amber"},
            },
            "done; outcome: Amber",
        ),
        (  # running: only the verdict's outcome among the inputs, which is not the analysis's
            {"status": "running", "inputs": {"verdict": {"outcome": "shufl passes"}}},
            "running; outcome: none recorded yet",
        ),
        (None, "no run.json yet"),  # the analysis has not started
    ],
)
def test_status_reads_the_analysis_outcome_only_where_the_analysis_writes_it(
    launcher: Launcher, run: dict[str, object] | None, shown: str
) -> None:
    write_launch(launcher.workspace, "300")
    write_verdict(launcher.workspace, "300", "shufl", "shufl passes and is chosen")
    assert launcher.run("train").returncode == 0
    if run is not None:
        write_analysis(launcher.workspace, "1005", {"launch": "300", **run})
    result = launcher.run("status")
    assert result.returncode == 0, result.stderr
    assert f"Analysis (step 3, job 1005): {shown}\n" in result.stdout


NOT_READ = "not read: 1 problem with step 3's runs or scores (all in run.json, results.reasons)"


def test_status_shows_the_newest_analysis_of_the_launch_and_lists_the_earlier_ones(
    launcher: Launcher,
) -> None:
    write_launch(launcher.workspace, "300")
    write_verdict(launcher.workspace, "300", "shufl", "shufl passes and is chosen")
    assert launcher.run("train").returncode == 0  # the analysis is job 1005
    write_analysis(
        launcher.workspace, "1005", {"launch": "300", "status": "done", "outcome": NOT_READ}
    )
    write_analysis(launcher.workspace, "998", {"launch": "300", "status": "failed"})
    write_analysis(
        launcher.workspace, "1200", {"launch": "300", "status": "done", "outcome": "Grey"}
    )
    write_analysis(
        launcher.workspace, "1300", {"launch": "299", "status": "done", "outcome": "Red"}
    )
    write_analysis(launcher.workspace, "1400", {"status": "done", "outcome": "Green"})  # no launch
    result = launcher.run("status")
    assert result.returncode == 0, result.stderr
    assert "Analysis (step 3, job 1200): done; outcome: Grey\n" in result.stdout
    assert "  earlier analyses of launch 300: 998, 1005\n" in result.stdout
    assert "Red" not in result.stdout
    assert "Green" not in result.stdout
    assert "To complete" not in result.stdout  # the newest analysis read the numbers


@pytest.mark.parametrize(
    "run",
    [{"status": "done", "outcome": NOT_READ}, {"status": "failed"}],
)
def test_status_shows_how_to_complete_step_3_when_the_newest_analysis_read_nothing(
    launcher: Launcher, run: dict[str, object]
) -> None:
    write_launch(launcher.workspace, "300")
    write_verdict(launcher.workspace, "300", "shufl", "shufl passes and is chosen")
    assert launcher.run("train", "--round1-only").returncode == 0  # cache 1001, check 1002
    write_analysis(launcher.workspace, "1005", {"launch": "300", **run})
    result = launcher.run("status")
    assert result.returncode == 0, result.stderr
    assert f"Analysis (step 3, job 1005): {run['status']}; outcome: " in result.stdout
    assert 'To complete step 3 (docs/wordfree_test.md, section "If a job fails")' in result.stdout
    for line in (
        "scripts/slurm/submit.sh --array=<task> wordfree_score 300 1001 1002 1",
        "scripts/slurm/submit.sh --array=<task> wordfree_train 300 1001 1002 1",
        "scripts/slurm/submit.sh --dependency=afterany:<new IDs, joined by :> wordfree_analyse 300 1",
    ):
        assert f"    {line}\n" in result.stdout


def test_status_shows_the_newest_incomplete_verdict_and_how_to_complete_step_2(
    launcher: Launcher,
) -> None:
    assert launcher.run("checks").returncode == 0  # build 1001, word check 1002, voice 1003-1005
    folder = launcher.records() / "verdict-1001"
    folder.mkdir(parents=True)
    for job, outcome in (
        ("1010", "incomplete: the word check did not finish"),
        ("998", "incomplete: the voice model of flat did not finish"),
    ):
        incomplete = {"status": "done", "chosen": None, "outcome": outcome}
        (folder / f"incomplete-{job}.json").write_text(json.dumps(incomplete), encoding="utf-8")
    result = launcher.run("status")
    assert result.returncode == 0, result.stderr
    assert (
        "Verdict (step 2): incomplete, verdict job 1010 (incomplete-1010.json); outcome:"
        " incomplete: the word check did not finish\n"
    ) in result.stdout
    assert 'To complete step 2 (docs/wordfree_test.md, section "If a job fails")' in result.stdout
    for line in (
        "scripts/slurm/submit.sh wordfree_wordcheck 1001",
        "scripts/slurm/submit.sh wordfree_voice 1001 <version>",
        "scripts/slurm/submit.sh --dependency=afterany:<new IDs, joined by :> wordfree_verdict"
        " 1001 1002 1003 1004 1005",
    ):
        assert f"    {line}\n" in result.stdout
    assert "Step 3: not submitted\n" in result.stdout
    # A later verdict job of the launch wrote verdict.json: that is the verdict, and step 2 is
    # complete.
    write_verdict(launcher.workspace, "1001", "flat", "flat passes and is chosen")
    result = launcher.run("status")
    assert (
        "Verdict (step 2): done; chosen: flat; outcome: flat passes and is chosen" in result.stdout
    )
    assert "To complete" not in result.stdout
    assert "Step 3: not submitted (bash scripts/wordfree_submit.sh train)" in result.stdout


def test_status_before_the_verdict_and_before_step3(launcher: Launcher) -> None:
    assert launcher.run("checks").returncode == 0
    result = launcher.run("status")
    assert result.returncode == 0, result.stderr
    assert "Verdict (step 2): not written yet" in result.stdout
    assert "Step 3: not submitted" in result.stdout
    assert "No word-free job is waiting or running." in result.stdout
    write_verdict(launcher.workspace, "1001", "flat", "flat passes and is chosen")
    result = launcher.run("status", "--launch", "1001")
    assert "Step 3: not submitted (bash scripts/wordfree_submit.sh train)" in result.stdout


def test_status_needs_no_clean_checkout_and_refuses_without_a_launch(launcher: Launcher) -> None:
    make_untracked(launcher)
    result = launcher.run("status")
    assert result.returncode == 1
    assert "no launch record" in result.stderr
    write_launch(launcher.workspace, "300")
    result = launcher.run("status")
    assert result.returncode == 0, result.stderr
    assert launcher.calls("sacct") == [["-j", "300", "-X", SACCT_FORMAT]]


# The command line ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((), "give a command"),
        (("launch",), "unknown argument: launch"),
        (("checks", "train"), "give one command"),
        (("checks", "--round1-only"), "--round1-only belongs to train"),
        (("status", "--round1-only"), "--round1-only belongs to train"),
        (("checks", "--launch", "300"), "--launch belongs to train and status"),
        (("train", "--launch", "12a"), "digits only"),
        (("train", "--launch=../300"), "digits only"),
        (("train", "--launch"), "--launch needs the build job's ID"),
    ],
)
def test_a_wrong_command_line_is_a_usage_error(
    launcher: Launcher, args: tuple[str, ...], message: str
) -> None:
    result = launcher.run(*args)
    assert result.returncode == 2
    assert message in result.stderr
    assert "usage: bash scripts/wordfree_submit.sh" in result.stderr
    assert launcher.calls("sbatch") == []


def test_help_prints_the_usage(launcher: Launcher) -> None:
    result = launcher.run("--help")
    assert result.returncode == 0
    assert "usage: bash scripts/wordfree_submit.sh [--dry-run] checks" in result.stdout


# The script in the repository ----------------------------------------------------------------


def test_the_launcher_submits_exactly_the_jobs_of_the_test() -> None:
    text = (REPO / SCRIPT).read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail\n" in text
    submitted = set(re.findall(r" -- (wordfree_[a-z]+)", text))
    assert submitted == set(JOBS)


# The command of each job file (the brief, section 3): the launcher's arguments reach Python.
JOB_COMMANDS = {
    "wordfree_build": "python scripts/wordfree_views.py",
    "wordfree_wordcheck": 'python scripts/wordfree_checks.py wordcheck "$@"',
    "wordfree_voice": 'python scripts/wordfree_checks.py voice "$@"',
    "wordfree_verdict": 'python scripts/wordfree_checks.py verdict "$@"',
    "wordfree_cache": 'python scripts/wordfree_train.py "$@"',
    "wordfree_score": 'python scripts/wordfree_score.py "$@"',
    "wordfree_train": 'python scripts/wordfree_train.py train "$@"',
    "wordfree_analyse": 'python scripts/wordfree_analyse.py "$@"',
}


@pytest.mark.parametrize("job", JOBS)
def test_each_submitted_job_file_runs_the_agreed_command(job: str) -> None:
    text = (REPO / "scripts" / "slurm" / f"{job}.sbatch").read_text(encoding="utf-8")
    assert text.splitlines()[-1] == JOB_COMMANDS[job]
    assert "set -euo pipefail\nsource scripts/slurm/common.sh\n" in text


# The resources of the two job files of step 3 that no other test pins (the brief, section 3).
# Their 4 CPUs are the 4 threads of encoder_cache.cpu_threads, so that the numeric settings
# are the ones that the pilot's caches recorded; no #SBATCH line sets an array, which only the
# launcher sets.
GPU = {"partition": "gpu", "gres": "gpu:1", "nodes": "1", "ntasks": "1", "cpus-per-task": "4"}
JOB_RESOURCES = {
    "wordfree_cache": ({"job-name": "lbw-wf-cache", **GPU, "mem": "32G", "time": "02:00:00"}, ()),
    "wordfree_train": (
        {"job-name": "lbw-wf-train", **GPU, "mem": "48G", "time": "02:30:00"},
        (': "${SLURM_ARRAY_TASK_ID:?submit this job as an array}"',),
    ),
}


@pytest.mark.parametrize("job", sorted(JOB_RESOURCES))
def test_the_job_files_of_the_cache_and_the_training_ask_for_their_resources(job: str) -> None:
    path = REPO / "scripts" / "slurm" / f"{job}.sbatch"
    text = path.read_text(encoding="utf-8")
    resources, guards = JOB_RESOURCES[job]
    options = dict(re.findall(r"^#SBATCH --([a-z-]+)=(\S+)$", text, re.MULTILINE))
    assert options == resources
    assert len(re.findall(r"^#SBATCH", text, re.MULTILINE)) == len(resources)
    data = yaml.safe_load((REPO / "configs" / "pilot" / "data.yaml").read_text(encoding="utf-8"))
    assert int(options["cpus-per-task"]) == data["encoder_cache"]["cpu_threads"]
    commands = [line for line in text.splitlines() if line and not line.startswith("#")]
    assert commands == [
        "set -euo pipefail",
        "source scripts/slurm/common.sh",
        *guards,
        "nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv",
        JOB_COMMANDS[job],
    ]
    assert text.startswith("#!/usr/bin/env bash\n# Slurm job (GPU")
    assert "Submitted by scripts/wordfree_submit.sh" in text
    subprocess.run(["bash", "-n", str(path)], check=True)


# The rules page ---------------------------------------------------------------------------------


PAGE = REPO / "docs" / "wordfree_test.md"


def test_the_rules_page_runs_the_launcher_with_no_pull_before_its_guard() -> None:
    script = "bash ~/lbw-wordfree/scripts/wordfree_submit.sh"
    commands = [
        line for line in PAGE.read_text(encoding="utf-8").splitlines() if line.startswith("ssh ")
    ]
    assert commands == [
        "ssh omni 'bash -lc \"test -d ~/lbw-wordfree || git clone -q -b exp/word-free-clips"
        " https://github.com/UmairTalib/listening-beyond-the-words.git ~/lbw-wordfree;"
        f" {script} checks\"'",
        f"ssh omni 'bash -lc \"{script} train\"'",
        f"ssh omni 'bash -lc \"{script} status\"'",
    ]


# The arguments of each job after its name, as the launcher passes them (cache: cache or verify).
JOB_ARGUMENTS = {
    "wordfree_wordcheck": {1},
    "wordfree_voice": {2},
    "wordfree_verdict": {2 + len(VERSIONS)},
    "wordfree_cache": {2, 3},
    "wordfree_score": {4},
    "wordfree_train": {4},
    "wordfree_analyse": {2},
}


def test_the_rules_page_submits_failed_jobs_again_as_submit_sh_reads_them() -> None:
    text = PAGE.read_text(encoding="utf-8")
    section = text[text.index("\n## If a job fails\n") :]
    lines = [line for line in section.splitlines() if line.startswith("scripts/slurm/submit.sh ")]
    jobs = []
    for line in lines:
        words = re.sub(r"<[^>]*>", "ID", line).split()[1:]  # a placeholder is one word
        options = [word for word in words if word.startswith("--")]
        assert words[: len(options)] == options, line  # every option before the job
        assert all(re.fullmatch(r"--[a-z-]+=\S+", option) for option in options), line
        job, arguments = words[len(options)], words[len(options) + 1 :]
        assert len(arguments) in JOB_ARGUMENTS[job], line
        jobs.append(job)
    assert set(jobs) == set(JOB_ARGUMENTS)
