"""Step 3 of the word-free test: the wrappers of the cache, check and train jobs.

scripts/wordfree_train.py runs the pilot's scripts/build_caches.py and scripts/train.py on the
clip version W that step 2 chose, by setting their module globals. The fast tests check the
array's task map, every global that the wrapper sets or wraps (it exists in the pilot's job, with
the signature the wrapper assumes, and the job reads it by that name), each stand-in on fakes, a
run of the study "wordfree" finishing on planted metrics, and the preparation of each mode on a
fake launch. The slow test runs the three modes end to end on the training workspace of
tests/test_train.py with the tiny Voxtral on the CPU: W's cache (W a copy of x0's clips), its
check, and B1 and CPG trained with W in x2's place, each scoring x0 and W.
"""

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import contextlib  # noqa: E402
import dataclasses  # noqa: E402
import importlib  # noqa: E402
import inspect  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable  # noqa: E402
from types import ModuleType, SimpleNamespace  # noqa: E402
from typing import Any  # noqa: E402

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import wordfree_common  # noqa: E402  (first of the project: this clone's src/ first)
import wordfree_train  # noqa: E402
import yaml  # noqa: E402

from listening_beyond_words.cache import CacheRun, PinnedCache  # noqa: E402
from listening_beyond_words.config import load_arm  # noqa: E402
from listening_beyond_words.models import load_pins  # noqa: E402
from listening_beyond_words.runinfo import StepError, sha256_file  # noqa: E402
from listening_beyond_words.settings import Workspace  # noqa: E402
from x1_fakes import REPO, load_script  # noqa: E402

CONFIGS = REPO / "configs" / "pilot"
VOXTRAL = load_pins(CONFIGS / "models.yaml")["voxtral"]
SETTINGS = wordfree_common.load_settings()
CHOSEN = "shuf"
BUILD, CACHE_JOB, VERIFY_JOB = "6001", "6002", "6003"
CACHE_RUN = f"cache/{CHOSEN}/run-{CACHE_JOB}"
CHECK_RUN = f"derived/cache_check/run-{VERIFY_JOB}"
GIT = {
    "commit": "c" * 40,
    "dirty": False,
    "describe": "v0.1.6-3-gcccccccc",
    "tags": [],
    "release_tags": ["v0.1.5", "v0.1.6"],
    "branch": SETTINGS.branch,
}
RECORD = {"note": "a stand-in for the exploratory record", "launch": BUILD}


def parameters(function: Callable[..., Any]) -> list[tuple[str, Any, Any]]:
    """A function's parameters as names, kinds and defaults (the annotations aside)."""
    return [
        (value.name, value.kind, value.default)
        for value in inspect.signature(function).parameters.values()
    ]


def names_read(function: Callable[..., Any]) -> set[str]:
    """The global names (and attributes) that a function's code reads, nested code included."""
    found: set[str] = set()
    codes = [function.__code__]
    while codes:
        code = codes.pop()
        found |= set(code.co_names)
        codes += [const for const in code.co_consts if inspect.iscode(const)]
    return found


# The array's tasks -------------------------------------------------------------------------------


def test_the_task_map_trains_b1_then_cpg_each_round_folds_1_to_5() -> None:
    both = wordfree_train.train_tasks((1, 2))
    assert len(both) == 20
    assert both[:5] == [("b1", 1, fold) for fold in range(1, 6)]
    assert both[5:10] == [("b1", 2, fold) for fold in range(1, 6)]
    assert both[10:15] == [("cpg", 1, fold) for fold in range(1, 6)]
    assert both[15:] == [("cpg", 2, fold) for fold in range(1, 6)]
    assert len(set(both)) == 20
    first = wordfree_train.train_tasks((1,))
    assert first == [(arm, 1, fold) for arm in ("b1", "cpg") for fold in range(1, 6)]
    assert wordfree_train.train_task(0, (1, 2)) == ("b1", 1, 1)
    assert wordfree_train.train_task(10, (1, 2)) == ("cpg", 1, 1)
    assert wordfree_train.train_task(19, (1, 2)) == ("cpg", 2, 5)
    assert wordfree_train.train_task(5, (1,)) == ("cpg", 1, 1)
    assert wordfree_train.train_task(9, (1,)) == ("cpg", 1, 5)


@pytest.mark.parametrize(("task", "rounds"), [(20, (1, 2)), (10, (1,)), (-1, (1, 2)), (True, (1,))])
def test_a_task_outside_the_map_is_refused(task: int, rounds: tuple[int, ...]) -> None:
    with pytest.raises(StepError, match="none of the"):
        wordfree_train.train_task(task, rounds)


def test_the_rounds_are_1_2_or_1_and_the_task_comes_from_slurm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert wordfree_train.parse_rounds("1,2") == (1, 2)
    assert wordfree_train.parse_rounds("1") == (1,)
    for text in ("2", "2,1", "1,2,3", "", "1, 2"):
        with pytest.raises(StepError, match="<rounds>"):
            wordfree_train.parse_rounds(text)
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
    with pytest.raises(StepError, match="array job"):
        wordfree_train.array_task()
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "x1")
    with pytest.raises(StepError, match="array job"):
        wordfree_train.array_task()
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "13")
    assert wordfree_train.array_task() == 13


# The pilot's jobs: what the wrapper sets exists, as it assumes ------------------------------------


@pytest.fixture(scope="module")
def train_job() -> ModuleType:
    """scripts/train.py as the pilot runs it, never patched by these tests."""
    return load_script("train")


def patched_train(config: Path = Path("data.yaml")) -> ModuleType:
    """A fresh scripts/train.py with the word-free globals set."""
    module = load_script("train")
    wordfree_train.patch_train_job(module, CHOSEN, GIT, config, RECORD)
    return module


def test_the_globals_that_the_wrapper_sets_in_train_exist_with_the_assumed_signatures(
    train_job: ModuleType,
) -> None:
    module = train_job
    assert Path("configs/pilot/data.yaml") == module.CONFIG
    assert (
        "pilot",
        "pilot2",
        Path("configs/pilot"),
    ) == (module.STUDY, module.PILOT2, module.CONFIGS)
    assert tuple(module.CLIP_VERSIONS) == ("x0", "x1", "x2", "rev")
    assert parameters(module.start)[:2] == parameters(lambda state, started: None)
    assert [name for name, *_ in parameters(module.release_guard)] == [
        "git",
        "arm",
        "round_number",
        "fold",
        "study",
    ]
    assert [name for name, *_ in parameters(module.pinned_cache)] == [
        "workspace",
        "config",
        "view",
        "voxtral",
    ]
    assert [name for name, *_ in parameters(module.read_pins)] == ["run"]
    assert [name for name, *_ in parameters(module.check_config_folder)] == ["config"]
    assert [name for name, *_ in parameters(module.rules_lines)] == [
        "measures",
        "readings",
        "rules_fold_run",
        "withheld",
        "study",
    ]
    assert parameters(module.main) == []
    # The job reads each of them by its global name, where the wrapper's stand-in is found.
    assert {"start", "read_pins"} <= names_read(module.train_job)
    assert {"check_config_folder", "release_guard", "CONFIG", "MODELS"} <= names_read(module.start)
    assert {"pinned_cache", "CLIP_VERSIONS"} <= names_read(module.read_pins)
    assert "rules_lines" in names_read(module.finish)
    assert "scoring" in names_read(module.score)  # run.arm.shared.scoring.views
    # What the stand-ins read and write on the job's own objects.
    assert {"arm", "info", "study"} <= {field.name for field in dataclasses.fields(module.Run)}
    assert callable(module.Run.save)
    assert "caches" in {field.name for field in dataclasses.fields(module.Pins)}
    assert {"view", "run", "pin", "check"} <= {
        field.name for field in dataclasses.fields(PinnedCache)
    }
    assert "view" in {field.name for field in dataclasses.fields(CacheRun)}
    assert callable(module.logger.info)


def test_every_stand_in_keeps_the_signature_of_what_it_replaces(train_job: ModuleType) -> None:
    patched = patched_train()
    for name in (
        "start",
        "read_pins",
        "pinned_cache",
        "rules_lines",
        "release_guard",
        "check_config_folder",
    ):
        assert getattr(patched, name) is not getattr(train_job, name)
        assert parameters(getattr(patched, name)) == parameters(getattr(train_job, name)), name
    assert Path("data.yaml") == patched.CONFIG


def test_the_globals_that_the_wrapper_sets_in_build_caches_exist_as_it_assumes() -> None:
    module = load_script("build_caches")
    assert Path("configs/pilot/data.yaml") == module.CONFIG
    assert [name for name, *_ in parameters(module.start)] == ["state"]
    assert parameters(module.main) == []
    assert "start" in names_read(module.cache_job)
    assert {"CONFIG", "parse_mode"} <= names_read(module.start)
    assert {"info"} <= {field.name for field in dataclasses.fields(module.Run)}
    assert callable(module.Run.save)
    assert module.parse_mode(["--view", CHOSEN]).record() == {"name": "view", "view": CHOSEN}
    assert module.parse_mode(["--verify", CACHE_RUN]).record() == {
        "name": "verify",
        "runs": [CACHE_RUN],
    }


def test_load_job_imports_the_pilots_jobs_of_this_checkout() -> None:
    for name in ("build_caches", "train"):
        module = wordfree_train.load_job(name)
        assert Path(module.__file__).resolve() == REPO / "scripts" / f"{name}.py"


# The stand-ins -----------------------------------------------------------------------------------


def test_check_config_folder_after_patching_accepts_b1_and_cpg_of_the_checkout_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO)
    module = patched_train()
    assert module.check_config_folder(Path("configs/pilot/b1.yaml")) == "wordfree"
    assert module.check_config_folder(Path("configs/pilot/cpg.yaml")) == "wordfree"
    assert module.check_config_folder(REPO / "configs" / "pilot" / "cpg.yaml") == "wordfree"
    copy = tmp_path / "configs" / "pilot" / "b1.yaml"
    copy.parent.mkdir(parents=True)
    shutil.copyfile(CONFIGS / "b1.yaml", copy)
    for refused in (
        Path("configs/pilot/b0.yaml"),
        Path("configs/pilot/cpg_noref.yaml"),
        Path("configs/pilot2/cpg.yaml"),
        copy,
    ):
        with pytest.raises(StepError, match=r"b1\.yaml or"):
            module.check_config_folder(refused)


@pytest.mark.parametrize("arm", ["b1", "cpg"])
def test_the_scored_views_become_x0_and_w_and_nothing_else_of_the_arm_changes(arm: str) -> None:
    pilot = load_arm(CONFIGS / f"{arm}.yaml")
    assert pilot.shared.scoring.views == ("x0", "rev")
    found = wordfree_train.scoring_views(pilot, CHOSEN)
    assert found.shared.scoring.views == ("x0", CHOSEN)
    assert found.views == ("x1", "x0", "x2")
    assert found.shared.scoring.format == pilot.shared.scoring.format
    assert dataclasses.replace(found.shared, scoring=pilot.shared.scoring) == pilot.shared
    assert dataclasses.replace(found, shared=pilot.shared) == pilot
    assert (found.sha256, found.lambda_g, found.reference) == (
        pilot.sha256,
        pilot.lambda_g,
        pilot.reference,
    )


def pinned(view: str, cached: str) -> PinnedCache:
    """A pinned cache named ``view`` that holds the cache run of ``cached``."""
    run = CacheRun(
        f"cache/{cached}/run-1",
        Path(f"/w/cache/{cached}"),
        cached,
        {},
        pd.DataFrame(),
        "m",
        pd.DataFrame(),
    )
    return PinnedCache(view, {"run": run.run}, run, pd.DataFrame(), "derived/cache_check/run-2", ())


def test_the_pinned_cache_stand_in_gives_ws_cache_in_x2s_place_and_passes_the_rest() -> None:
    calls: list[tuple[Any, ...]] = []

    def original(workspace: Any, config: Any, view: str, voxtral: Any) -> PinnedCache:
        calls.append((workspace, config, view, voxtral))
        return pinned(view, view)

    shim = wordfree_train.x2_slot_of(original, CHOSEN)
    found = shim("workspace", {"a": 1}, "x2", "voxtral")
    assert calls == [("workspace", {"a": 1}, CHOSEN, "voxtral")]
    assert (found.view, found.run.view, found.pin) == (
        "x2",
        CHOSEN,
        {"run": f"cache/{CHOSEN}/run-1"},
    )
    for view in ("x0", "x1", "rev", CHOSEN):
        assert shim("workspace", {}, view, "voxtral").view == view
        assert calls[-1][2] == view


def test_the_read_pins_wrapper_names_ws_cache_and_refuses_an_x2_slot_of_another_cache(
    train_job: ModuleType,
) -> None:
    caches = {view: pinned(view, view) for view in ("x0", "x1", "rev")} | {
        "x2": pinned("x2", CHOSEN)
    }
    pins = train_job.Pins(pd.DataFrame(), pd.DataFrame(), dict(caches), None, None)
    found = wordfree_train.read_pins_of(lambda run: pins, CHOSEN)("run")
    assert found is pins
    assert list(found.caches) == ["x0", "x1", "rev", "x2", CHOSEN]
    assert found.caches[CHOSEN] == dataclasses.replace(caches["x2"], view=CHOSEN)
    assert found.caches[CHOSEN].run is caches["x2"].run
    assert found.caches["x2"] is caches["x2"]
    pilot = train_job.Pins(pd.DataFrame(), pd.DataFrame(), {"x2": pinned("x2", "x2")}, None, None)
    with pytest.raises(StepError, match="holds the cache of x2"):
        wordfree_train.read_pins_of(lambda run: pilot, CHOSEN)("run")


def test_the_start_wrapper_sets_the_scored_views_and_the_exploratory_record() -> None:
    saved: list[dict[str, Any]] = []
    logged: list[str] = []

    def fake_start(arm: str, study: str = "wordfree") -> Callable[[Any, float], Any]:
        def start(state: Any, started: float) -> Any:
            run = SimpleNamespace(study=study, arm=load_arm(CONFIGS / f"{arm}.yaml"), info={})
            run.save = lambda: saved.append(json.loads(json.dumps(run.info)))
            return run

        return start

    run = wordfree_train.start_of(fake_start("cpg"), CHOSEN, RECORD, logged.append)("state", 0.0)
    assert run.arm.shared.scoring.views == ("x0", CHOSEN)
    assert run.arm.views == ("x1", "x0", "x2")
    # The record names the views that the run scores, as the arm that scores holds them.
    record = {**RECORD, "scoring_views": ["x0", CHOSEN]}
    assert run.info == {"exploratory": record}
    assert saved == [{"exploratory": record}]
    assert logged[0] == wordfree_common.NOTE
    assert f"{CHOSEN} takes the place of x2" in logged[1]
    for arm, study in (("cpg", "pilot"), ("b0", "wordfree")):
        with pytest.raises(StepError, match="a word-free run trains B1 or CPG"):
            wordfree_train.start_of(fake_start(arm, study), CHOSEN, RECORD, logged.append)("s", 0.0)


def test_the_release_guard_stand_in_names_the_branch_and_refuses_a_moved_checkout() -> None:
    guard = wordfree_train.release_guard_of(GIT, "pilot")
    note = guard(dict(GIT), "cpg", 1, 1, "wordfree")
    assert note == wordfree_common.release_note(GIT)
    assert SETTINGS.branch in note
    assert GIT["commit"][:12] in note
    with pytest.raises(StepError, match="moved"):
        guard({**GIT, "commit": "d" * 40}, "b1", 2, 5, "wordfree")
    with pytest.raises(StepError, match="study"):
        guard(dict(GIT), "b1", 1, 1)  # the pilot's study, the default


# A run of the study "wordfree" ends with F1 and, for CPG, F2 ---------------------------------------


@pytest.fixture(scope="module")
def trainer() -> ModuleType:
    """The training job's own tests (tests/test_train.py), for their workspace and fakes."""
    return importlib.import_module("test_train")


@pytest.mark.parametrize("arm", ["b1", "cpg"])
def test_a_wordfree_run_of_round_1_fold_1_finishes_with_f1_and_f2_and_no_rule(
    trainer: ModuleType, tmp_path: Path, arm: str
) -> None:
    """CPG's round 1, fold 1 is the pilot's rules run; a word-free run of it reads no rule.

    An unreadable run.json of the pilot's CPG round 1, fold 1 stops a pilot run of it; a
    word-free run never looks.
    """
    module = patched_train()
    pilot = tmp_path / "runs" / "pilot" / "pilot-cpg-r1-f1-20261126-000000"
    pilot.mkdir(parents=True)
    (pilot / "run.json").write_text("{not json", encoding="utf-8")
    folder = tmp_path / "runs" / "wordfree" / f"wordfree-{arm}-r1-f1-20261206-120000"
    folder.mkdir(parents=True)
    lines = trainer.cpg_metric_lines()
    (folder / "metrics.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    info: dict[str, Any] = {
        "status": "running",
        "git": dict(GIT),
        "allow_dirty": False,
        "results": {"hours": {"training": 1.25}, "sampler": {"max_segments_per_epoch": 16}},
        "outputs": {},
    }
    args = module.Arguments(Path(f"configs/pilot/{arm}.yaml"), 1, 1, False, False, False)
    pilot_arm = wordfree_train.scoring_views(load_arm(CONFIGS / f"{arm}.yaml"), CHOSEN)
    run = module.Run(
        args,
        "6004",
        pilot_arm,
        Workspace(tmp_path),
        {},
        VOXTRAL,
        folder,
        info,
        time.monotonic(),
        "wordfree",
    )
    log = io.StringIO()
    handler = logging.StreamHandler(log)
    module.logger.addHandler(handler)
    module.logger.setLevel(logging.INFO)
    try:
        module.finish(run, lines)
    finally:
        module.logger.removeHandler(handler)
    found = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert found["status"] == "done"
    assert found["results"]["rule_readings"] == {
        "reads_f2": arm == "cpg",
        "reads_rules": False,
        "reads_f5": False,
        "made_on": None,
        "f5_read_on": None,
        "cannot_tell": None,
    }
    rules = found["results"]["rules"]
    assert rules["f1"]["passes"] is True
    assert rules["alive"]["share"] == 0.5
    assert rules["alive"].get("f2_passes") is (True if arm == "cpg" else None)
    assert "margin_if_read" not in rules["alive"]
    assert "fires" not in rules["falling"]
    assert rules["f5"] == {"training_hours": 1.25}
    text = log.getvalue()
    assert wordfree_train.OWN_STUDY in text
    assert "second pilot" not in text
    assert "F1: passes" in text
    assert ("F2 passes on this CPG run" in text) is (arm == "cpg")


# Preparing each mode on a fake launch -----------------------------------------------------------


def write_run(folder: Path, info: dict[str, Any], manifest: bool = True) -> str | None:
    """A run folder with its run.json and, if asked, a manifest whose SHA-256 the run.json lists."""
    folder.mkdir(parents=True, exist_ok=True)
    sha = None
    if manifest:
        pd.DataFrame({"file": [f"{folder.name}.npy"], "chunks": [1]}).to_parquet(
            folder / "manifest.parquet", index=False
        )
        sha = sha256_file(folder / "manifest.parquet")
        info = {**info, "outputs": {"manifest.parquet": sha}}
    (folder / "run.json").write_text(json.dumps(info), encoding="utf-8")
    return sha


def make_launch(
    root: Path, *, chosen: str | None = CHOSEN, cache_launch: str = BUILD
) -> dict[str, Any]:
    """A launch whose verdict chose W, W's clips, W's cache and its check (run.json and manifests)."""
    views = write_run(
        root / "views" / CHOSEN / f"run-{BUILD}",
        {"step": wordfree_common.BUILD_STEP, "view": CHOSEN, "status": "done"},
    )
    verdict = wordfree_common.verdict_dir(Workspace(root), BUILD)
    verdict.mkdir(parents=True)
    (verdict / "verdict.json").write_text(
        json.dumps(
            {
                "status": "done",
                "step": "wordfree_verdict",
                "launch": BUILD,
                "settings_sha256": SETTINGS.sha256,
                "chosen": chosen,
                "outcome": f"chosen: {chosen}" if chosen else "no version passes: shuf leaks words",
            }
        ),
        encoding="utf-8",
    )
    cache = write_run(
        root / CACHE_RUN,
        {
            "step": "build_caches",
            "mode": {"name": "view", "view": CHOSEN},
            "status": "done",
            "exploratory": {"launch": cache_launch},
        },
    )
    write_run(
        root / CHECK_RUN,
        {
            "step": "build_caches",
            "mode": {"name": "verify", "runs": [CACHE_RUN]},
            "status": "done",
            "exploratory": {"launch": BUILD},
        },
        manifest=False,
    )
    return {
        "view": {"run": f"views/{CHOSEN}/run-{BUILD}", "sha256": views},
        "cache": {"run": CACHE_RUN, "sha256": cache, "verified_by": CHECK_RUN},
    }


@pytest.fixture
def launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any]]:
    """A fake launch in the test's workspace, from a clean checkout of the branch, in a job."""
    root = tmp_path / "workspace"
    pins = make_launch(root)
    monkeypatch.setenv("LBW_WORKSPACE", str(root))
    monkeypatch.setenv("SLURM_JOB_ID", "6010")
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(wordfree_train, "check_checkout", lambda settings: dict(GIT))
    monkeypatch.setattr(sys, "argv", ["wordfree_train.py"])
    return root.resolve(), pins


def fake_cache_job(calls: list[str]) -> SimpleNamespace:
    """A stand-in for scripts/build_caches.py: what the wrapper sets, and a start and a main."""

    def start(state: Any) -> Any:
        run = SimpleNamespace(info={"step": "build_caches"})
        run.save = lambda: calls.append("save")
        return run

    return SimpleNamespace(
        CONFIG=Path("configs/pilot/data.yaml"), start=start, main=lambda: calls.append("main")
    )


def written_config(root: Path, job: str = "6010") -> dict[str, Any]:
    return yaml.safe_load(
        (root / "derived" / "wordfree" / "configs" / f"data-{job}.yaml").read_text()
    )


def assert_pilot_pins_unchanged(config: dict[str, Any]) -> None:
    pilot = wordfree_common.read_data_config()
    for key in ("view_runs", "cache_runs"):
        assert {view: config[key][view] for view in pilot[key]} == pilot[key]
    rest = {key: value for key, value in config.items() if key not in ("view_runs", "cache_runs")}
    assert rest == {
        key: value for key, value in pilot.items() if key not in ("view_runs", "cache_runs")
    }


@pytest.mark.parametrize("mode", ["cache", "verify"])
def test_cache_and_verify_run_the_pilots_cache_job_on_w_with_their_own_data_config(
    launch: tuple[Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    root, pins = launch
    calls: list[str] = []
    module = fake_cache_job(calls)
    monkeypatch.setattr(
        wordfree_train, "load_job", lambda name: module if name == "build_caches" else None
    )
    args = ["cache", BUILD] if mode == "cache" else ["verify", BUILD, CACHE_JOB]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        job = wordfree_train.prepare(args)
    assert job is module.main
    path = root / "derived" / "wordfree" / "configs" / "data-6010.yaml"
    assert path == module.CONFIG
    config = written_config(root)
    assert config["view_runs"][CHOSEN] == pins["view"]
    assert CHOSEN not in config["cache_runs"]
    assert_pilot_pins_unchanged(config)
    expected = ["--view", CHOSEN] if mode == "cache" else ["--verify", CACHE_RUN]
    assert sys.argv == ["build_caches.py", *expected]
    with contextlib.redirect_stdout(out):
        run = module.start("state")
    record = run.info["exploratory"]
    assert record["step"] == f"wordfree_{mode}"
    assert (record["launch"], record["chosen"], record["branch"]) == (
        BUILD,
        CHOSEN,
        SETTINGS.branch,
    )
    assert record["data_config"] == "derived/wordfree/configs/data-6010.yaml"
    assert record["settings"] == {
        "file": "configs/wordfree/wordfree.yaml",
        "sha256": SETTINGS.sha256,
    }
    assert calls == ["save"]
    assert wordfree_common.NOTE in out.getvalue()


def test_verify_refuses_a_cache_of_another_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "other"
    make_launch(root, cache_launch="5999")
    monkeypatch.setenv("LBW_WORKSPACE", str(root))
    monkeypatch.setenv("SLURM_JOB_ID", "6010")
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(wordfree_train, "check_checkout", lambda settings: dict(GIT))
    with pytest.raises(StepError, match=f"not a run of the word-free launch {BUILD}"):
        wordfree_train.prepare(["verify", BUILD, CACHE_JOB])
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    with pytest.raises(StepError, match=f"not a run of the word-free launch {BUILD}"):
        wordfree_train.prepare(["train", BUILD, CACHE_JOB, VERIFY_JOB, "1,2"])


@pytest.mark.parametrize(
    ("task", "rounds", "arm", "number", "fold"),
    [("0", "1,2", "b1", 1, 1), ("17", "1,2", "cpg", 2, 3), ("9", "1", "cpg", 1, 5)],
)
def test_train_runs_the_pilots_train_job_on_its_task_with_ws_pins(
    launch: tuple[Path, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    task: str,
    rounds: str,
    arm: str,
    number: int,
    fold: int,
) -> None:
    root, pins = launch
    module = load_script("train")
    originals = {name: getattr(module, name) for name in ("start", "read_pins", "pinned_cache")}
    monkeypatch.setattr(
        wordfree_train, "load_job", lambda name: module if name == "train" else None
    )
    patched: dict[str, Any] = {}
    real_patch = wordfree_train.patch_train_job

    def patch_train_job(*args: Any) -> None:
        patched["args"] = args
        real_patch(*args)

    monkeypatch.setattr(wordfree_train, "patch_train_job", patch_train_job)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", task)
    with contextlib.redirect_stdout(io.StringIO()):
        job = wordfree_train.prepare(["train", BUILD, CACHE_JOB, VERIFY_JOB, rounds])
    assert job is module.main
    assert sys.argv == [
        "train.py",
        "--config",
        f"configs/pilot/{arm}.yaml",
        "--round",
        str(number),
        "--fold",
        str(fold),
    ]
    assert module.parse_arguments(sys.argv[1:]).config == Path(f"configs/pilot/{arm}.yaml")
    assert module.check_config_folder(Path(sys.argv[2])) == "wordfree"
    path = root / "derived" / "wordfree" / "configs" / "data-6010.yaml"
    assert path == module.CONFIG
    config = written_config(root)
    assert config["view_runs"][CHOSEN] == pins["view"]
    assert config["cache_runs"][CHOSEN] == pins["cache"]
    assert_pilot_pins_unchanged(config)
    assert module.release_guard(
        dict(GIT), arm, number, fold, "wordfree"
    ) == wordfree_common.release_note(GIT)
    for name, original in originals.items():
        assert getattr(module, name) is not original
    # The record that the start wrapper puts into run.json.
    patched_module, chosen, git, config_path, found = patched["args"]
    assert (patched_module, chosen, git, config_path) == (module, CHOSEN, GIT, path)
    assert found["step"] == "wordfree_train"
    assert (found["launch"], found["chosen"], found["x2_slot"]) == (BUILD, CHOSEN, CHOSEN)
    assert found["scoring_views"] == ["x0", CHOSEN]
    assert found["cache"] == pins["cache"]
    assert found["rounds"] == [int(text) for text in rounds.split(",")]
    assert found["task"] == int(task)
    assert found["data_config"] == "derived/wordfree/configs/data-6010.yaml"


def test_main_runs_the_prepared_job_and_reports_its_own_refusals(
    launch: tuple[Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)  # main() replaces it
    calls: list[str] = []
    monkeypatch.setattr(wordfree_train, "load_job", lambda name: fake_cache_job(calls))
    monkeypatch.setattr(sys, "argv", ["wordfree_train.py", "cache", BUILD])
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        wordfree_train.main()
    assert calls == ["main"]
    for argv, said in (
        (["bogus"], "usage: wordfree_train.py cache"),
        (["cache", "61x"], "must be a Slurm job ID"),
        (["cache", "5999"], "no verdict of launch 5999"),
        (["train", BUILD, CACHE_JOB, VERIFY_JOB, "1,2"], "SLURM_ARRAY_TASK_ID is not set"),
    ):
        monkeypatch.setattr(sys, "argv", ["wordfree_train.py", *argv])
        out = io.StringIO()
        with contextlib.redirect_stdout(out), pytest.raises(SystemExit) as stopped:
            wordfree_train.main()
        assert stopped.value.code == 1
        assert out.getvalue().startswith("FAILED: StepError")
        assert said in out.getvalue()


def test_no_mode_runs_when_the_verdict_chose_no_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "none"
    make_launch(root, chosen=None)
    monkeypatch.setenv("LBW_WORKSPACE", str(root))
    monkeypatch.setenv("SLURM_JOB_ID", "6010")
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(wordfree_train, "check_checkout", lambda settings: dict(GIT))
    with pytest.raises(StepError, match="chose no version"):
        wordfree_train.prepare(["cache", BUILD])
    assert not (root / "derived" / "wordfree" / "configs").exists()


def test_the_jobs_run_from_the_checkouts_root_only(
    launch: tuple[Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(StepError, match="checkout's root"):
        wordfree_train.prepare(["cache", BUILD])


# End to end: the cache of W, its check, and B1 and CPG with W in x2's place ------------------------

TRAIN_JOBS = {"b1": ("6004", "0"), "cpg": ("6005", "10")}  # task 10 is CPG's round 1, fold 1


@dataclasses.dataclass
class Ended:
    """What a mode wrote to its two streams, and the cache files that training read."""

    out: str
    err: str
    reads: list[Path]


def add_version(trainer: ModuleType, workspace: Any) -> None:
    """W, a copy of x0's clips, built by the launch, and a verdict that chose it."""
    x0 = workspace.root / workspace.config["view_runs"]["x0"]["run"]
    folder = workspace.root / "views" / CHOSEN / f"run-{BUILD}"
    shutil.copytree(x0, folder)
    info = {
        "step": wordfree_common.BUILD_STEP,
        "view": CHOSEN,
        "status": "done",
        "outputs": {"manifest.parquet": sha256_file(folder / "manifest.parquet")},
        "exploratory": {"launch": BUILD},
    }
    (folder / "run.json").write_text(json.dumps(info), encoding="utf-8")
    verdict = wordfree_common.verdict_dir(Workspace(workspace.root), BUILD)
    verdict.mkdir(parents=True)
    (verdict / "verdict.json").write_text(
        json.dumps({"status": "done", "chosen": CHOSEN, "settings_sha256": SETTINGS.sha256}),
        encoding="utf-8",
    )
    # A run.json of the pilot's CPG round 1, fold 1 that cannot be read stops a pilot run of
    # that fold-run before it starts (train.earlier_readings); a word-free run never looks.
    pilot = workspace.root / "runs" / "pilot" / "pilot-cpg-r1-f1-20261126-000000"
    pilot.mkdir(parents=True)
    (pilot / "run.json").write_text("{not json", encoding="utf-8")


def run_mode(
    trainer: ModuleType, workspace: Any, job: str, args: list[str], task: str | None = None
) -> Ended:
    """Run one mode of the wrapper on the workspace, the pilot's jobs on the CPU; it must end done."""
    out, err = io.StringIO(), io.StringIO()
    reads: list[Path] = []
    with pytest.MonkeyPatch.context() as monkeypatch, trainer.kept_state():

        def load_job(name: str) -> ModuleType:
            module = load_script(name)
            if name == "build_caches":
                trainer.patch_machine(module, monkeypatch, trainer.CLEAN)
                monkeypatch.setattr(module, "MODELS", CONFIGS / "models.yaml")
                monkeypatch.setattr(module, "load_model", trainer.load_on_cpu)
                return module
            trainer.patch_train(module, workspace, monkeypatch)
            real = module.read_file

            def read_file(path: Path, row: Any, width: int) -> Any:
                reads.append(Path(path))
                return real(path, row, width)

            monkeypatch.setattr(module, "read_file", read_file)
            return module

        monkeypatch.setattr(wordfree_train, "load_job", load_job)
        monkeypatch.setattr(
            wordfree_train,
            "check_checkout",
            lambda settings: {**trainer.CLEAN, "branch": settings.branch},
        )
        monkeypatch.setattr(wordfree_train, "ARM_FILES", trainer.configs_of(workspace))
        monkeypatch.setattr(
            wordfree_common,
            "read_data_config",
            lambda path=None: yaml.safe_load(workspace.config_path.read_text(encoding="utf-8")),
        )
        monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)
        monkeypatch.setattr(sys, "argv", ["wordfree_train.py", *args])
        monkeypatch.setenv("LBW_WORKSPACE", str(workspace.root))
        monkeypatch.setenv("SLURM_JOB_ID", job)
        if task is None:
            monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
        else:
            monkeypatch.setenv("SLURM_ARRAY_TASK_ID", task)
        monkeypatch.chdir(REPO)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                wordfree_train.main()
            except SystemExit as stopped:
                raise AssertionError(out.getvalue() + err.getvalue()) from stopped
    return Ended(out.getvalue(), err.getvalue(), reads)


@pytest.fixture(scope="module")
def ended(trainer: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The training workspace with W, then the cache, the check and B1 and CPG of round 1, fold 1."""
    with trainer.kept_state():
        workspace = trainer.make_training_workspace(tmp_path_factory.mktemp("wordfree"))
        trainer.one_epoch(workspace)
        add_version(trainer, workspace)
        found: dict[str, Any] = {"workspace": workspace}
        found["cache"] = run_mode(trainer, workspace, CACHE_JOB, ["cache", BUILD])
        found["verify"] = run_mode(trainer, workspace, VERIFY_JOB, ["verify", BUILD, CACHE_JOB])
        for arm, (job, task) in TRAIN_JOBS.items():
            args = ["train", BUILD, CACHE_JOB, VERIFY_JOB, "1,2"]
            found[arm] = run_mode(trainer, workspace, job, args, task)
    return found


def cache_pin(root: Path) -> dict[str, str]:
    return {
        "run": CACHE_RUN,
        "sha256": sha256_file(root / CACHE_RUN / "manifest.parquet"),
        "verified_by": CHECK_RUN,
    }


@pytest.mark.slow
def test_the_cache_of_w_and_its_check_end_done_as_the_pilots(
    trainer: ModuleType, ended: dict[str, Any]
) -> None:
    workspace = ended["workspace"]
    root = workspace.root.resolve()
    built = trainer.info_of(root / CACHE_RUN)
    assert (built["status"], built["mode"]) == ("done", {"name": "view", "view": CHOSEN})
    assert built["config"]["file"] == str(
        root / "derived" / "wordfree" / "configs" / f"data-{CACHE_JOB}.yaml"
    )
    assert built["inputs"]["view"] == {
        "run": f"views/{CHOSEN}/run-{BUILD}",
        "sha256": sha256_file(root / "views" / CHOSEN / f"run-{BUILD}" / "manifest.parquet"),
    }
    assert built["exploratory"]["step"] == "wordfree_cache"
    assert (built["exploratory"]["launch"], built["exploratory"]["chosen"]) == (BUILD, CHOSEN)
    # W is a copy of x0's clips: the encoder gives the same bytes, segment by segment.
    mine = pd.read_parquet(root / CACHE_RUN / "manifest.parquet").set_index("segment")
    x0 = trainer.cache_manifest(workspace, "x0").set_index("segment")
    assert mine["sha256"].sort_index().equals(x0["sha256"].sort_index())
    check = trainer.info_of(root / CHECK_RUN)
    assert (check["status"], check["mode"]) == ("done", {"name": "verify", "runs": [CACHE_RUN]})
    result = check["results"]["runs"][CACHE_RUN]
    assert result["segments"] == result["features_equal"] == result["outputs_equal"] > 0
    assert result["lm_watch"]["flagged"] == []
    assert check["exploratory"]["step"] == "wordfree_verify"
    assert check["exploratory"]["cache_run"] == CACHE_RUN
    for mode, run in (("cache", CACHE_RUN), ("verify", CHECK_RUN)):
        streams = ended[mode].out + ended[mode].err
        trainer.assert_only_aggregates_leave(root / run / "run.json", streams)
    # The pilot's own pins and caches stay as they were.
    assert wordfree_common.built_cache_pin(
        Workspace(root), CHOSEN, CACHE_JOB, VERIFY_JOB
    ) == cache_pin(root)


@pytest.mark.slow
@pytest.mark.parametrize("arm", ["b1", "cpg"])
def test_b1_and_cpg_train_with_w_in_x2s_place_score_x0_and_w_and_end_done(
    trainer: ModuleType, ended: dict[str, Any], arm: str
) -> None:
    workspace = ended["workspace"]
    root = workspace.root.resolve()
    run = root / "runs" / "wordfree" / f"wordfree-{arm}-r1-f1-{trainer.STAMP}"
    info = trainer.info_of(run)
    streams = ended[arm].out + ended[arm].err
    assert info["status"] == "done", streams
    assert (info["study"], info["arm"], info["round"], info["fold"]) == ("wordfree", arm, 1, 1)
    assert info["release"] == wordfree_common.release_note(
        {**trainer.CLEAN, "branch": SETTINGS.branch}
    )
    job = TRAIN_JOBS[arm][0]
    assert info["data_config"]["file"] == str(
        root / "derived" / "wordfree" / "configs" / f"data-{job}.yaml"
    )
    record = info["exploratory"]
    assert record["step"] == "wordfree_train"
    assert (record["launch"], record["chosen"], record["x2_slot"]) == (BUILD, CHOSEN, CHOSEN)
    assert record["scoring_views"] == ["x0", CHOSEN]
    assert record["cache"] == cache_pin(root)
    assert (record["rounds"], record["task"]) == ([1, 2], int(TRAIN_JOBS[arm][1]))
    # The arm file is the pilot's: the resolved config still names rev; the run scored W.
    assert info["config"]["resolved"]["scoring"]["views"] == ["x0", "rev"]
    assert info["inputs"]["caches"]["x2"] == cache_pin(root)
    assert info["inputs"]["caches"]["x0"] == workspace.config["cache_runs"]["x0"]
    assert info["inputs"]["caches"]["x1"] == workspace.config["cache_runs"]["x1"]
    # Training read W's cache in x2's place, and never the pilot's x2 cache.
    read = {path.resolve().relative_to(root).parts[:3] for path in ended[arm].reads}
    assert ("cache", CHOSEN, f"run-{CACHE_JOB}") in read
    assert not any(parts[1] == "x2" for parts in read)
    assert {parts[1] for parts in read} == {"x0", "x1", CHOSEN}
    # Checks F1 and, for CPG, F2; no rule and no F5 of the pilot's.
    readings = info["results"]["rule_readings"]
    assert (readings["reads_f2"], readings["reads_rules"], readings["reads_f5"]) == (
        arm == "cpg",
        False,
        False,
    )
    assert readings["cannot_tell"] is None
    rules = info["results"]["rules"]
    assert rules["f1"]["passes"] is True
    assert rules["alive"]["share"] is not None
    assert ("f2_passes" in rules["alive"]) is (arm == "cpg")
    assert info["results"]["hours"]["training"] > 0
    # The test fold scored on x0 and W, every z finite; W is x0's copy, so its z are x0's.
    assert set(info["results"]["z"]) == {"x0", CHOSEN}
    scores = pd.read_parquet(run / "scores.parquet")
    assert info["outputs"]["scores.parquet"] == sha256_file(run / "scores.parquet")
    assert set(scores["view"]) == {"x0", CHOSEN}
    test = trainer.fold_sessions(workspace, 1, 1)
    assert set(scores["session"]) == test
    by_view = {
        view: part.set_index("segment")["z"].sort_index() for view, part in scores.groupby("view")
    }
    assert list(by_view["x0"].index) == list(by_view[CHOSEN].index)
    assert by_view[CHOSEN].equals(by_view["x0"])
    assert scores["z"].notna().all()
    assert "word-free test: shuf takes the place of x2 in training" in streams
    assert wordfree_train.OWN_STUDY in streams
    trainer.assert_only_aggregates_leave(run / "run.json", streams)
