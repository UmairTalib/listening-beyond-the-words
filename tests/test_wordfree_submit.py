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
# separated by tabs.
FAKES = {
    "sbatch": r"""#!/usr/bin/env bash
# Answers like sbatch with increasing job IDs from 1001: with --parsable the ID alone (plus
# $FAKE_SBATCH_SUFFIX), else sbatch's sentence. FAKE_SBATCH_FAIL_AT=<n> fails call n and
# FAKE_SBATCH_GARBLE_AT=<n> answers call n without an ID.
set -eu
count=$(($(cat "$FAKE_DIR/sbatch.count" 2> /dev/null || echo 0) + 1))
echo "$count" > "$FAKE_DIR/sbatch.count"
(IFS=$'\t'; printf '%s\n' "$*") >> "$FAKE_DIR/sbatch.log"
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
    assert "bash scripts/wordfree_submit.sh train" in result.stdout
    # The script writes nothing into the clone, so its checkout stays clean for the jobs.
    assert launcher.git("status", "--porcelain") == ""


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
    assert not launcher.records().exists()


def test_an_answer_without_a_job_id_stops_and_cancels_the_jobs_before_it(
    launcher: Launcher,
) -> None:
    result = launcher.run("checks", FAKE_SBATCH_GARBLE_AT="2")
    assert result.returncode == 1
    assert len(launcher.calls("sbatch")) == 2
    assert launcher.calls("scancel") == [["1001"]]
    assert "no job ID in sbatch's answer for lbw-wf-wordcheck" in result.stderr
    assert not launcher.records().exists()


def test_a_failed_first_submission_cancels_nothing(launcher: Launcher) -> None:
    result = launcher.run("checks", FAKE_SBATCH_FAIL_AT="1")
    assert result.returncode == 1
    assert launcher.calls("scancel") == []
    assert not launcher.records().exists()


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
            options=("--array=0-19%10", "--dependency=afterok:1008", KILL),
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
    assert f"{logs}/lbw-wf-train-<task job ID>.log, one per task" in result.stdout
    assert f"{launcher.workspace}/cache/shufl/run-1007/" in result.stdout
    assert f"{launcher.workspace}/derived/cache_check/run-1008/" in result.stdout
    assert f"{launcher.workspace}/derived/wordfree/scores-1001/" in result.stdout
    assert f"{launcher.workspace}/derived/wordfree/analysis-1011/" in result.stdout
    assert "about 25.5 with both rounds" in result.stdout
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
    if rounds == (1,):
        assert score_array == "--array=0-3"
        assert train_array == "--array=0-9%10"
        assert "about 13 with round 1 only" in result.stdout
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
        (make_behind, "git pull first"),
        (make_ahead, "git pull first"),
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


@pytest.mark.parametrize("remaining", ["1 days 23 hours", "0 days 5 hours", "expired"])
def test_a_workspace_with_less_than_two_days_left_is_refused(
    launcher: Launcher, remaining: str
) -> None:
    (launcher.fake / "ws_list.txt").write_text(ws_list_text(remaining), encoding="utf-8")
    result = launcher.run("checks")
    assert result.returncode == 1
    assert "less than 2 days left" in result.stderr
    assert "ws_extend cpg-thesis 30" in result.stderr
    assert launcher.calls("sbatch") == []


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
    assert files(launcher.workspace) == before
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
        "--job-name=lbw-wf-train --array=0-9%10 --dependency=afterok:DRY2"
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
    analysis = launcher.records() / "analysis-1011"
    analysis.mkdir(parents=True)
    run = {"status": "done", "results": {"outcome": "Grey: no visible use of the voice"}}
    (analysis / "run.json").write_text(json.dumps(run), encoding="utf-8")
    (launcher.fake / "squeue.txt").write_text(
        "1010_7 lbw-wf-train PENDING JobArrayTaskLimit\n1300 lbw-train-cpg RUNNING None\n",
        encoding="utf-8",
    )
    result = launcher.run("status")
    assert result.returncode == 0, result.stderr
    ids = ",".join(str(job) for job in range(1001, 1012))
    assert launcher.calls("sacct") == [["-j", ids, "-X", "--format=JobID,JobName%24,State,Elapsed"]]
    assert "Word-free test, launch 1001" in result.stdout
    assert "lbw-wf-build" in result.stdout  # sacct's table
    assert (
        "Verdict (step 2): done; chosen: shufl; outcome: shufl passes and is chosen"
        in result.stdout
    )
    assert (
        "Analysis (step 3, job 1011): done; outcome: Grey: no visible use of the voice"
        in result.stdout
    )
    assert "1010_7 lbw-wf-train PENDING JobArrayTaskLimit" in result.stdout
    assert "lbw-train-cpg" not in result.stdout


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
        analysis = launcher.records() / "analysis-1005"
        analysis.mkdir(parents=True)
        (analysis / "run.json").write_text(json.dumps(run), encoding="utf-8")
    result = launcher.run("status")
    assert result.returncode == 0, result.stderr
    assert f"Analysis (step 3, job 1005): {shown}\n" in result.stdout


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
    assert launcher.calls("sacct") == [
        ["-j", "300", "-X", "--format=JobID,JobName%24,State,Elapsed"]
    ]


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
