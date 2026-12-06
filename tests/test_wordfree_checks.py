"""Step 2 of the word-free test (scripts/wordfree_checks.py): its two wrappers and the verdict.

The word check and the voice model run end to end on the synthetic workspaces of their own
tests (wordcheck_fakes, voicemodel_fakes), set by the wrappers exactly as on OMNI; the
verdict reads fixture run.json files built with the pilot's own verdict code, and the word
check's real run.json.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))  # scripts import by name

import contextlib
import copy
import dataclasses
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import time
import tomllib
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import wordfree_checks
import wordfree_common
import yaml
from wordfree_checks import (
    NO_READING,
    VERDICT_STEP,
    VOICE_STEP,
    WORDCHECK_STEP,
)
from wordfree_common import BUILD_STEP, exploratory_record

from listening_beyond_words.config import read_settings
from listening_beyond_words.probe import target_settings
from listening_beyond_words.runinfo import StepError, sha256_file, write_json
from listening_beyond_words.settings import Workspace
from listening_beyond_words.voicemodel import VoiceModelSettings
from listening_beyond_words.wordcheck import Rules, f4_verdict
from voicemodel_fakes import FakeAffect, VoiceWorkspace, make_voice_workspace
from wordcheck_fakes import (
    Ears,
    WordcheckWorkspace,
    assert_only_aggregates_leave,
    info_of,
    make_wordcheck_workspace,
    patch_job,
    run_job,
)
from x1_fakes import REPO, load_script

SETTINGS = wordfree_common.load_settings()
NAMES = SETTINGS.names  # shuf, shufl, flat
BUILD = "880"
WORD_JOB = "881"
VOICE_JOBS = {"shuf": "882", "shufl": "883", "flat": "884"}
VERDICT_JOB = "885"
GIT = {
    "commit": "c" * 40,  # the commit that wordcheck_fakes.patch_job gives the word check
    "dirty": False,
    "describe": "c" * 7,
    "tags": [],
    "release_tags": ["v0.1.6"],
    "branch": SETTINGS.branch,
}
# The fakes hear a clip by its samples: copies of rev's clips as "thank you for watching",
# copies of x2's as their words. So shuf and flat hide the words, and shufl does not.
SOURCES = {"shuf": "rev", "shufl": "x2", "flat": "rev"}
RULES = Rules.from_config(wordfree_common.read_data_config())
HIDDEN = (0.9431, 0.9876, 0.5127, 0.4871)  # WER whisper, WER wav2vec2, leakage whisper, wav2vec2
HEARD = (0.1502, 0.2213, 0.8314, 0.7902)
with (REPO / "pyproject.toml").open("rb") as _pyproject:
    BRANCH_VERSION = tomllib.load(_pyproject)["project"]["version"]  # this branch's version
OTHER_VERSION = "0.1.5"  # an environment built at another release than the branch's
WARNING = (
    f"warning: the environment holds version {OTHER_VERSION} of the code, not this branch's"
    f" {BRANCH_VERSION} (pyproject.toml): the code runs from this checkout, but the packages"
    " around it are those of the environment"
)


@contextlib.contextmanager
def kept_umask() -> Iterator[None]:
    """The jobs' main() sets the umask of the process; the tests put it back."""
    old = os.umask(0o077)
    os.umask(old)
    try:
        yield
    finally:
        os.umask(old)


def make_versions(root: Path, sources: Mapping[str, str]) -> dict[str, dict[str, str]]:
    """Each version as the build job leaves it: a copy of a pilot view's clips, done."""
    pins = {}
    for name, source in sources.items():
        folder = root / "views" / name / f"run-{BUILD}"
        shutil.copytree(root / "views" / source / "run-1", folder)
        sha = sha256_file(folder / "manifest.parquet")
        info = {
            "step": BUILD_STEP,
            "view": name,
            "status": "done",
            "outputs": {"manifest.parquet": sha},
        }
        write_json(folder / "run.json", info)
        pins[name] = {"run": f"views/{name}/run-{BUILD}", "sha256": sha}
    return pins


def config_reader(config: Mapping[str, Any]) -> Callable[..., dict[str, Any]]:
    """read_data_config of a synthetic workspace, with the block that write_data_config needs."""

    def read(*args: Any, **kwargs: Any) -> dict[str, Any]:
        found = copy.deepcopy(dict(config))
        found.setdefault("cache_runs", {})
        return found

    return read


# What the wrappers set or wrap exists, with the signature they assume --------------------------


@pytest.fixture(scope="module")
def check_views() -> ModuleType:
    return load_script("check_views")


@pytest.fixture(scope="module")
def voice_model() -> ModuleType:
    return load_script("fit_voice_model")


def test_the_word_check_has_what_the_wrapper_sets_and_wraps(check_views: ModuleType) -> None:
    assert Path("configs/pilot/data.yaml") == check_views.CONFIG
    assert list(inspect.signature(check_views.start).parameters) == ["state"]
    assert list(inspect.signature(check_views.main).parameters) == []
    assert {field.name for field in dataclasses.fields(check_views.Run)} >= {"info", "run_dir"}
    assert callable(check_views.Run.save)
    # Looked up by name when they run, so that the module globals set by the wrapper count.
    assert "CONFIG" in check_views.start.__code__.co_names
    assert "start" in check_views.check.__code__.co_names
    assert "check" in check_views.main.__code__.co_names
    # The step and the mode that the verdict reads in its run.json.
    assert check_views.STEP == wordfree_checks.CHECK_VIEWS_STEP
    assert check_views.VIEWS == wordfree_checks.VIEWS_MODE


def test_the_word_check_reads_the_versions_as_named_views_in_the_settings_order(
    check_views: ModuleType,
) -> None:
    mode = check_views.parse_mode(["--views", *NAMES])
    assert mode == check_views.Mode(check_views.VIEWS, views=NAMES)
    assert mode.record() == {"name": "views", "views": list(NAMES)}
    assert check_views.in_reading_order(NAMES) == NAMES
    pilot = {
        *check_views.READING_ORDER,
        *check_views.RULE_VIEWS,
        *check_views.INTERVAL_VIEWS,
        *check_views.VOICE_VIEWS,
        *check_views.RERUN_VIEWS,
    }
    assert not set(NAMES) & pilot  # no rule of the pilot's views applies to a version


def test_the_voice_model_has_what_the_wrapper_sets_and_wraps(voice_model: ModuleType) -> None:
    assert Path("configs/pilot/data.yaml") == voice_model.CONFIG
    assert (voice_model.VIEW, voice_model.FOLDER, voice_model.STEP) == (
        "x0",
        "voice_model",
        "fit_voice_model",
    )
    guard = ["git", "installed", "what", "source"]
    assert list(inspect.signature(voice_model.release_guard).parameters) == guard
    assert list(inspect.signature(wordfree_checks.branch_guard(GIT)).parameters) == guard
    assert list(inspect.signature(voice_model.start).parameters) == ["state"]
    assert list(inspect.signature(voice_model.read_rows).parameters) == ["job", "rows"]
    assert list(inspect.signature(voice_model.main).parameters) == []
    time_guard = ["job", "done", "total", "clip_seconds"]
    assert list(inspect.signature(voice_model.check_time).parameters) == time_guard
    assert {"info", "run_dir", "settings"} <= {f.name for f in dataclasses.fields(voice_model.Job)}
    # Every global that the wrapper sets is looked up by name where it is used.
    assert {"CONFIG", "FOLDER", "STEP", "release_guard"} <= set(voice_model.start.__code__.co_names)
    assert "VIEW" in voice_model.read_pins.__code__.co_names
    assert {"VIEW", "check_time"} <= set(voice_model.measure_clips.__code__.co_names)
    assert {"start", "read_rows"} <= set(voice_model.voice_model_job.__code__.co_names)
    assert "voice_model_job" in voice_model.main.__code__.co_names
    # The two rows of step 2 are rows that the job fits, by these names; one is read by it.
    assert set(SETTINGS.voice_rows) <= set(voice_model.ROWS)
    assert "in_clips_109" in voice_model.READ
    content, _ = read_settings(REPO / voice_model.SETTINGS)
    named = {row for rows in content["rows"].values() for row in rows}
    assert set(SETTINGS.voice_rows) <= named
    row = voice_model.Row(
        "affect_6", voice_model.MODEL, 6, [Fraction(1, 3)] * 2, [1, 2], None, 0, (0, 0)
    )
    assert row.mean() == Fraction(1, 3)


def test_the_data_config_of_a_job_is_the_pilots_with_the_versions_pins_added(
    tmp_path: Path, check_views: ModuleType
) -> None:
    pins = {name: {"run": f"views/{name}/run-{BUILD}", "sha256": "a" * 64} for name in NAMES}
    path, written = wordfree_common.write_data_config(Workspace(tmp_path), WORD_JOB, pins)
    pilot = wordfree_common.read_data_config()
    expected = copy.deepcopy(pilot)
    expected["view_runs"].update(pins)
    assert written == expected
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == expected
    # What the two jobs read from it is what they read from the pilot's.
    for name in ("daicwoz_cut", "x0_cut"):  # compared as JSON with the segments' run.json
        assert json.dumps(written[name]) == json.dumps(pilot[name])
    assert check_views.read_settings(written) == check_views.read_settings(pilot)
    assert target_settings(written, 40) == target_settings(pilot, 40)


# The word check, end to end ----------------------------------------------------------------------


@dataclass
class WordRun:
    workspace: WordcheckWorkspace
    ears: Ears
    config: Path
    argv: list[str]
    pins: dict[str, dict[str, str]]
    out: str
    err: str

    @property
    def run(self) -> Path:
        return self.workspace.run_dir(WORD_JOB)

    @property
    def info(self) -> dict[str, Any]:
        return info_of(self.run)


@pytest.fixture(scope="module")
def word_run(tmp_path_factory: pytest.TempPathFactory) -> WordRun:
    """The pilot's word check on the sample, pinned; then the wrapper on the three versions."""
    workspace = make_wordcheck_workspace(tmp_path_factory.mktemp("words") / "workspace")
    with (
        pytest.MonkeyPatch.context() as monkeypatch,
        kept_umask(),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        first = run_job(workspace, monkeypatch, Ears(workspace))
    workspace.config["wordcheck_run"] = {
        "run": first.relative_to(workspace.root).as_posix(),
        "sha256": info_of(first)["outputs"]["transcripts.parquet"],
    }
    workspace.write_config()
    pins = make_versions(workspace.root, SOURCES)
    ears = Ears(workspace)
    out, err = io.StringIO(), io.StringIO()
    with pytest.MonkeyPatch.context() as monkeypatch, kept_umask():
        module = load_script("check_views")
        patch_job(module, workspace, monkeypatch, ears)
        monkeypatch.setattr(wordfree_common, "read_data_config", config_reader(workspace.config))
        monkeypatch.setattr(wordfree_checks, "installed_version", lambda: BRANCH_VERSION)
        monkeypatch.setenv("SLURM_JOB_ID", WORD_JOB)
        monkeypatch.setattr(sys, "argv", list(sys.argv))
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            config = wordfree_checks.prepare_word_check(
                module, Workspace(workspace.root), SETTINGS, GIT, BUILD, WORD_JOB
            )
            argv = list(sys.argv)
            module.main()
    return WordRun(workspace, ears, config, argv, pins, out.getvalue(), err.getvalue())


def test_the_word_check_runs_check_views_on_the_versions_and_records_the_launch(
    word_run: WordRun,
) -> None:
    info = word_run.info
    assert word_run.argv == ["check_views.py", "--views", "shuf", "shufl", "flat"]
    assert info["status"] == "done"
    assert info["step"] == "check_views"
    assert info["mode"] == {"name": "views", "views": list(NAMES)}
    relative = f"derived/wordfree/configs/data-{WORD_JOB}.yaml"
    assert word_run.config == word_run.workspace.root / relative
    assert info["exploratory"] == exploratory_record(
        WORDCHECK_STEP,
        GIT,
        BUILD,
        SETTINGS,
        versions=list(NAMES),
        data_config=relative,
        package={"installed": BRANCH_VERSION, "branch": BRANCH_VERSION},
    )
    assert "warning" not in word_run.out  # the environment holds the branch's version
    assert info["config"] == {"file": str(word_run.config), "sha256": sha256_file(word_run.config)}
    assert info["inputs"]["views"] == {
        name: {"file": pin["run"], "sha256": pin["sha256"]} for name, pin in word_run.pins.items()
    }
    assert info["inputs"]["wordcheck_run"]["file"] == "derived/wordcheck/run-700"
    assert "leakage_rerun" not in info["inputs"]
    assert {name: info["verdicts"][name]["verdict"] for name in NAMES} == {
        "shuf": "PASS",
        "shufl": "FAIL",
        "flat": "PASS",
    }
    assert {name: info["verdicts"][name]["view"] for name in NAMES} == {n: n for n in NAMES}
    for name in NAMES:
        assert f"F4 ({name}): {info['verdicts'][name]['verdict']}  " in word_run.out
    assert "word-free test, launch 880: the word check of shuf, shufl, flat; exploratory" in (
        word_run.out
    )
    assert sorted(info["outputs"]) == ["scores.parquet", "transcripts.parquet"]


def test_the_word_check_reads_every_version_on_the_sample_in_the_settings_order(
    word_run: WordRun,
) -> None:
    segments = sorted(str(segment) for segment in word_run.workspace.sample["segment"])
    reads = [(SOURCES[name], segment) for name in NAMES for segment in segments]
    reads += [(SOURCES[name], segment) for name in NAMES for segment in segments[:5]]
    assert word_run.ears.reads("whisper") == word_run.ears.reads("wav2vec2") == reads
    leakage = word_run.info["results"]["leakage"]
    assert {leakage[name]["whisper"]["segments"] for name in NAMES} == {len(segments)}


def test_the_word_checks_data_config_is_the_pilots_with_the_versions_pinned(
    word_run: WordRun,
) -> None:
    written = yaml.safe_load(word_run.config.read_text(encoding="utf-8"))
    expected = config_reader(word_run.workspace.config)()
    expected["view_runs"].update(word_run.pins)
    assert written == expected
    assert oct(word_run.config.stat().st_mode & 0o777) == oct(0o600)


def test_the_word_check_leaves_only_aggregates_outside_its_run_folder(word_run: WordRun) -> None:
    assert_only_aggregates_leave(word_run.run / "run.json", word_run.out + word_run.err)


def test_the_verdict_reads_what_the_word_check_wrote(word_run: WordRun) -> None:
    found = wordfree_checks.word_check_numbers(word_run.info, SETTINGS, BUILD, word_run.pins)
    results = word_run.info["results"]
    for name in NAMES:
        assert found[name].wer == results["wer"][name]
        assert found[name].leakage == {
            recogniser: results["leakage"][name][recogniser]["mean"]
            for recogniser in ("whisper", "wav2vec2")
        }
    assert [found[name].verdict for name in NAMES] == ["PASS", "FAIL", "PASS"]
    with pytest.raises(StepError, match="belongs to launch 880, not to launch 999"):
        wordfree_checks.word_check_numbers(word_run.info, SETTINGS, "999", word_run.pins)
    other = {**word_run.pins, "flat": {"run": f"views/flat/run-{BUILD}", "sha256": "0" * 64}}
    with pytest.raises(StepError, match="read other clips than those of build job 880"):
        wordfree_checks.word_check_numbers(word_run.info, SETTINGS, BUILD, other)


# The voice model, end to end ---------------------------------------------------------------------


@dataclass
class VoiceRun:
    workspace: VoiceWorkspace
    config: Path
    argv: list[str]
    pin: dict[str, str]
    read_from: list[Path]
    out: str
    err: str
    ended: str
    check_time: Callable[[Any, int, int, float], None]  # the time guard that the job ran with

    @property
    def run(self) -> Path:
        return self.workspace.root / "derived" / "wordfree" / "voice_model_shuf" / "run-882"

    @property
    def info(self) -> dict[str, Any]:
        return json.loads((self.run / "run.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def voice_run(tmp_path_factory: pytest.TempPathFactory) -> VoiceRun:
    """The wrapper on one version, a copy of the synthetic workspace's x0 clips.

    The environment holds another version of the code than the branch: a line warns of it,
    and the job runs.
    """
    workspace = make_voice_workspace(tmp_path_factory.mktemp("voice"))
    pins = make_versions(workspace.root, {"shuf": "x0"})
    smile = workspace.smile()
    read_from: list[Path] = []
    out, err = io.StringIO(), io.StringIO()
    ended = "done"
    with pytest.MonkeyPatch.context() as monkeypatch, kept_umask():
        module = load_script("fit_voice_model")
        real_read = module.read_view_clip

        def read_view_clip(run_dir: Path, row: Any) -> Any:
            read_from.append(run_dir)
            return real_read(run_dir, row)

        checkout = {key: value for key, value in GIT.items() if key != "branch"}
        monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)  # main() replaces it
        monkeypatch.setattr(module, "SETTINGS", workspace.settings_path)
        monkeypatch.setattr(module, "MODELS", REPO / "configs" / "pilot" / "models_followup.yaml")
        monkeypatch.setattr(module, "git_state", lambda: dict(checkout))
        monkeypatch.setattr(module, "installed_version", lambda: OTHER_VERSION)
        monkeypatch.setattr(wordfree_checks, "installed_version", lambda: OTHER_VERSION)
        monkeypatch.setattr(module, "stop_on_sigterm", lambda: None)
        monkeypatch.setattr(module, "Smile", SimpleNamespace(load=lambda: smile))
        monkeypatch.setattr(module, "set_threads", lambda threads: threads)
        monkeypatch.setattr(module, "Wav2Vec2Affect", SimpleNamespace(load=lambda _: FakeAffect()))
        monkeypatch.setattr(module, "read_view_clip", read_view_clip)
        monkeypatch.setattr(wordfree_common, "read_data_config", config_reader(workspace.config))
        monkeypatch.setenv("LBW_WORKSPACE", str(workspace.root))
        monkeypatch.setenv("SLURM_JOB_ID", VOICE_JOBS["shuf"])
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
        monkeypatch.delenv("LBW_TIME_LIMIT", raising=False)
        monkeypatch.setattr(sys, "argv", ["wordfree_checks.py", "voice", BUILD, "shuf"])
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            config = wordfree_checks.prepare_voice_model(
                module, Workspace(workspace.root), SETTINGS, GIT, BUILD, VOICE_JOBS["shuf"], "shuf"
            )
            argv = list(sys.argv)
            try:
                module.main()
            except SystemExit:
                ended = "failed"
    return VoiceRun(
        workspace,
        config,
        argv,
        pins["shuf"],
        read_from,
        out.getvalue(),
        err.getvalue(),
        ended,
        module.check_time,
    )


def test_the_voice_model_runs_on_the_version_from_the_branch(voice_run: VoiceRun) -> None:
    assert voice_run.ended == "done", voice_run.out
    info = voice_run.info
    assert voice_run.argv == ["fit_voice_model.py"]
    assert info["status"] == "done"
    assert info["step"] == VOICE_STEP
    assert info["release"] == wordfree_common.release_note(GIT)
    assert info["release"].startswith("no release: the exploratory branch exp/word-free-clips at")
    relative = f"derived/wordfree/configs/data-{VOICE_JOBS['shuf']}.yaml"
    assert voice_run.config == voice_run.workspace.root / relative
    assert info["data_config"]["file"] == str(voice_run.config)
    assert info["exploratory"] == exploratory_record(
        VOICE_STEP,
        GIT,
        BUILD,
        SETTINGS,
        version="shuf",
        data_config=relative,
        package={"installed": OTHER_VERSION, "branch": BRANCH_VERSION},
    )
    # Another version of the code in the environment is warned of and recorded, not refused.
    assert voice_run.out.startswith(f"{WARNING}\n")
    assert info["installed_version"] == OTHER_VERSION
    assert info["inputs"]["clips"] == {"shuf": voice_run.pin}
    folder = (voice_run.workspace.root / voice_run.pin["run"]).resolve()
    assert set(voice_run.read_from) == {folder}  # every clip measured is the version's
    assert len(voice_run.read_from) == len(voice_run.workspace.manifest())
    assert "segments of shuf measured" in voice_run.out
    assert (voice_run.run / "voice_model.csv").is_file()


def test_the_voice_model_records_the_bar_of_step_2_exactly_and_no_reading(
    voice_run: VoiceRun,
) -> None:
    reading = voice_run.info["results"]["reading"]
    for name in ("all_119", "in_clips_109"):
        assert reading[name]["band"] == "not read: exploratory, on shuf"
        assert f"reading: {name} has a mean AUROC of " in voice_run.out
    assert reading["statement"] == NO_READING
    assert f"reading: {NO_READING}" in voice_run.out
    table = pd.read_csv(voice_run.run / "voice_model.csv", dtype=str, keep_default_na=False)
    rows = table.set_index("model")
    record = reading["wordfree_voice"]
    assert set(record) == {"affect_6", "in_clips_109", "min_auroc", "keeps_voice"}
    means = {}
    for name in SETTINGS.voice_rows:
        means[name] = Fraction(record[name]["exact"])
        assert record[name]["mean"] == float(means[name]) == float(rows.at[name, "mean"])
    assert record["in_clips_109"]["exact"] == rows.at["in_clips_109", "mean_exact"]
    assert record["min_auroc"] == 0.65
    assert record["keeps_voice"] is (max(means.values()) >= Fraction(13, 20))
    assert "word-free test, shuf: mean AUROC affect_6 " in voice_run.out


def test_the_verdict_reads_what_the_voice_model_wrote(voice_run: VoiceRun) -> None:
    found = wordfree_checks.voice_numbers(voice_run.info, SETTINGS, BUILD, "shuf", voice_run.pin)
    record = voice_run.info["results"]["reading"]["wordfree_voice"]
    assert found.means == {name: Fraction(record[name]["exact"]) for name in SETTINGS.voice_rows}
    assert found.kept is record["keeps_voice"]
    with pytest.raises(StepError, match="measured another version"):
        wordfree_checks.voice_numbers(voice_run.info, SETTINGS, BUILD, "flat", None)


def test_the_voice_model_leaves_only_aggregates_outside_its_run_folder(
    voice_run: VoiceRun,
) -> None:
    assert_only_aggregates_leave(voice_run.run / "run.json", voice_run.out + voice_run.err)


# The voice model's rows read for step 2 ------------------------------------------------------------


def rows_of(module: ModuleType, means: Mapping[str, Fraction]) -> list[Any]:
    """Every row of the voice model's table, as fit_rows gives them, with the given means."""
    rows = []
    for name in module.ROWS:
        mean = means.get(name, Fraction(11, 20))
        folds = [mean + Fraction(1, 100), mean - Fraction(1, 100)] * 5  # 10 fold-runs
        rounds = [1] * 5 + [2] * 5
        rows.append(module.Row(name, module.MODEL, 1, folds, rounds, np.zeros(3), 0, (0, 0)))
    return rows


@pytest.mark.parametrize(
    ("affect", "clips", "kept"),
    [
        (Fraction(13, 20), Fraction(3, 5), True),  # exactly the bar: at least includes it
        (Fraction(3, 5), Fraction(13, 20), True),
        (Fraction(7, 10), Fraction(1, 2), True),
        (Fraction(1299, 2000), Fraction(3, 5), False),  # 0.6495
    ],
)
def test_the_rows_keep_their_means_and_lose_their_bands(
    voice_model: ModuleType, affect: Fraction, clips: Fraction, kept: bool
) -> None:
    content, _ = read_settings(REPO / voice_model.SETTINGS)
    job = SimpleNamespace(settings=VoiceModelSettings.from_config(content))
    rows = rows_of(voice_model, {"affect_6": affect, "in_clips_109": clips})
    expected = voice_model.read_rows(job, rows)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        found = wordfree_checks.voice_reading(
            voice_model.read_rows, voice_model.READ, "flat", SETTINGS
        )(job, rows)
    for name in voice_model.READ:
        assert found[name] == {**expected[name], "band": "not read: exploratory, on flat"}
    assert found["statement"] == NO_READING
    assert found["bounds"] == expected["bounds"]
    assert found["wordfree_voice"] == {
        "affect_6": {"mean": float(affect), "exact": f"{affect.numerator}/{affect.denominator}"},
        "in_clips_109": {"mean": float(clips), "exact": f"{clips.numerator}/{clips.denominator}"},
        "min_auroc": 0.65,
        "keeps_voice": kept,
    }
    verdict = "flat keeps the voice" if kept else "flat does not keep the voice"
    assert out.getvalue().endswith(f"{verdict}\n")


def test_a_row_that_the_voice_model_did_not_fit_stops_the_job(voice_model: ModuleType) -> None:
    rows = [row for row in rows_of(voice_model, {}) if row.name != "affect_6"]
    with pytest.raises(StepError, match="the voice model fitted no row affect_6"):
        wordfree_checks.voice_record(rows, SETTINGS)
    rounded = [SimpleNamespace(name=name, mean=lambda: 0.7) for name in SETTINGS.voice_rows]
    with pytest.raises(StepError, match="is not an exact fraction"):
        wordfree_checks.voice_record(rounded, SETTINGS)


def test_the_release_guard_gives_the_branchs_state_for_the_checkout_it_checked() -> None:
    guard = wordfree_checks.branch_guard(GIT)
    assert guard(GIT, "0.1.6", "the voice model", "a rule") == wordfree_common.release_note(GIT)
    with pytest.raises(StepError, match="the checkout moved after this job checked it"):
        guard({**GIT, "commit": "d" * 40}, "0.1.6", "the voice model", "a rule")


def test_the_time_guard_sends_the_versions_voice_job_again_never_the_pilots(
    voice_run: VoiceRun, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    job = SimpleNamespace(started=time.monotonic() - 300 * 60)  # 300 min into the job
    monkeypatch.setenv("LBW_TIME_LIMIT", "20:00:00")
    voice_run.check_time(job, 500, 1000, 300 * 60)  # the clips end at about 600 min: room left
    assert "of 1,000 measured after 300 min" in capsys.readouterr().out
    monkeypatch.setenv("LBW_TIME_LIMIT", "6:00:00")
    with pytest.raises(StepError) as stopped:
        voice_run.check_time(job, 500, 1000, 300 * 60)
    message = str(stopped.value)
    assert re.fullmatch(
        r"at this pace the clips end at about 60\d min, which leaves less than 20 min for the"
        r" fits before the job's limit of 360 min: the job stops now\. Submit this version's"
        r" voice job again with a longer limit, then a new verdict job with its new ID"
        r' \(docs/wordfree_test\.md, section "If a job fails"\): scripts/slurm/submit\.sh'
        r" --partition=medium --time=20:00:00 wordfree_voice 880 shuf",
        message,
    )
    assert "fit_voice_model" not in message
    assert stopped.value.__context__ is None  # nothing chains to the guard's own error


@pytest.mark.parametrize("installed", [BRANCH_VERSION, OTHER_VERSION])
def test_the_environments_version_of_the_code_is_recorded_and_another_only_warned_of(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], installed: str
) -> None:
    monkeypatch.setattr(wordfree_checks, "installed_version", lambda: installed)
    assert wordfree_checks.code_versions() == {"installed": installed, "branch": BRANCH_VERSION}
    expected = "" if installed == BRANCH_VERSION else f"{WARNING}\n"
    assert capsys.readouterr().out == expected


# The verdict -------------------------------------------------------------------------------------


def word_check_info(
    pins: Mapping[str, Mapping[str, str]],
    numbers: Mapping[str, tuple[float, float, float, float]],
    said: Mapping[str, str],
) -> dict[str, Any]:
    """The word check's run.json as check_views.py writes it, its verdicts from the pilot's code."""
    verdicts, wers, leakages = {}, {}, {}
    for name in NAMES:
        wer_whisper, wer_wav2vec2, leak_whisper, leak_wav2vec2 = numbers[name]
        wer = {"whisper": wer_whisper, "wav2vec2": wer_wav2vec2}
        leakage = {"whisper": leak_whisper, "wav2vec2": leak_wav2vec2}
        verdicts[name] = f4_verdict(wer, leakage, RULES, rerun_pending=False, view=name)
        if name in said:
            verdicts[name]["verdict"] = said[name]
        wers[name] = wer
        leakages[name] = {
            recogniser: {"segments": 943, "folds": [value] * 5, "mean": value}
            for recogniser, value in leakage.items()
        }
    return {
        "step": "check_views",
        "mode": {"name": "views", "views": list(NAMES)},
        "status": "done",
        "exploratory": exploratory_record(
            WORDCHECK_STEP,
            GIT,
            BUILD,
            SETTINGS,
            versions=list(NAMES),
            data_config=f"derived/wordfree/configs/data-{WORD_JOB}.yaml",
        ),
        "inputs": {
            "views": {
                name: {"file": pin["run"], "sha256": pin["sha256"]} for name, pin in pins.items()
            }
        },
        "results": {"wer": wers, "leakage": leakages},
        "verdicts": verdicts,
    }


def voice_info(
    name: str, pin: Mapping[str, str], affect: Fraction, clips: Fraction, status: str = "done"
) -> dict[str, Any]:
    """A voice model's run.json as the wrapper leaves it, its record from the wrapper's code."""
    rows = [
        SimpleNamespace(name=row, mean=lambda mean=mean: mean)
        for row, mean in (("affect_6", affect), ("in_clips_109", clips))
    ]
    record = wordfree_checks.voice_record(rows, SETTINGS)
    band = f"not read: exploratory, on {name}"
    return {
        "step": VOICE_STEP,
        "status": status,
        "exploratory": exploratory_record(
            VOICE_STEP,
            GIT,
            BUILD,
            SETTINGS,
            version=name,
            data_config=f"derived/wordfree/configs/data-{VOICE_JOBS[name]}.yaml",
        ),
        "inputs": {"clips": {name: dict(pin)}},
        "results": {
            "reading": {
                "all_119": {"mean": 0.7, "exact": "7/10", "band": band, "printed": "0.7000"},
                "in_clips_109": {**record["in_clips_109"], "band": band, "printed": "x"},
                "statement": NO_READING,
                "bounds": {"as_reported_at_least": 0.68, "not_seen_below": 0.6},
                "wordfree_voice": record,
            }
        },
    }


def build_inputs(root: Path) -> dict[str, dict[str, str]]:
    """Each version's build run, done, with a manifest whose SHA-256 it lists."""
    pins = {}
    for name in NAMES:
        folder = root / "views" / name / f"run-{BUILD}"
        folder.mkdir(parents=True)
        (folder / "manifest.parquet").write_bytes(f"the manifest of {name}".encode())
        sha = sha256_file(folder / "manifest.parquet")
        info = {
            "step": BUILD_STEP,
            "view": name,
            "status": "done",
            "outputs": {"manifest.parquet": sha},
        }
        write_json(folder / "run.json", info)
        pins[name] = {"run": f"views/{name}/run-{BUILD}", "sha256": sha}
    return pins


def write_word_check(root: Path, info: Mapping[str, Any]) -> None:
    folder = root / "derived" / "wordcheck" / f"run-{WORD_JOB}"
    folder.mkdir(parents=True)
    write_json(folder / "run.json", dict(info))


def write_voice(root: Path, name: str, info: Mapping[str, Any], job: str | None = None) -> None:
    """A voice run of the launch; ``job`` for one submitted again by hand."""
    run = f"run-{job or VOICE_JOBS[name]}"
    folder = root / "derived" / "wordfree" / f"voice_model_{name}" / run
    folder.mkdir(parents=True)
    write_json(folder / "run.json", dict(info))


def step2_inputs(
    root: Path,
    words: Mapping[str, tuple[float, float, float, float]],
    voices: Mapping[str, tuple[Fraction, Fraction] | None],
    said: Mapping[str, str] | None = None,
) -> dict[str, dict[str, str]]:
    """A workspace with every input of the verdict; a voice run given as None is left out."""
    pins = build_inputs(root)
    write_word_check(root, word_check_info(pins, words, said or {}))
    for name, means in voices.items():
        if means is not None:
            write_voice(root, name, voice_info(name, pins[name], *means))
    return pins


@dataclass
class Verdict:
    code: int
    out: str
    err: str
    folder: Path  # derived/wordfree/verdict-<build>/
    job: str

    @property
    def verdict(self) -> dict[str, Any]:
        """The complete verdict, which step 3 reads."""
        return json.loads((self.folder / "verdict.json").read_text(encoding="utf-8"))

    @property
    def incomplete(self) -> dict[str, Any]:
        """This job's incomplete verdict."""
        path = self.folder / f"incomplete-{self.job}.json"
        return json.loads(path.read_text(encoding="utf-8"))

    @property
    def run_dir(self) -> Path:
        return self.folder / f"run-{self.job}"

    @property
    def run(self) -> dict[str, Any]:
        return json.loads((self.run_dir / "run.json").read_text(encoding="utf-8"))

    def table(self) -> pd.DataFrame:
        return pd.read_csv(self.run_dir / "verdict.csv", dtype=str, keep_default_na=False)


def run_verdict(
    root: Path, monkeypatch: pytest.MonkeyPatch, *args: str, job: str = VERDICT_JOB
) -> Verdict:
    """The verdict's job, as its job file runs it; it may fail."""
    jobs = args or (BUILD, WORD_JOB, *VOICE_JOBS.values())
    monkeypatch.setenv("LBW_WORKSPACE", str(root))
    monkeypatch.setenv("SLURM_JOB_ID", job)
    monkeypatch.setattr(wordfree_checks, "check_checkout", lambda settings: dict(GIT))
    monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)
    monkeypatch.setattr(sys, "argv", ["wordfree_checks.py", "verdict", *jobs])
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with kept_umask(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            wordfree_checks.main()
        except SystemExit as stop:
            code = int(stop.code or 0)
    folder = root.resolve() / "derived" / "wordfree" / f"verdict-{BUILD}"
    return Verdict(code, out.getvalue(), err.getvalue(), folder, job)


def verdict_files(folder: Path) -> list[str]:
    """What the verdict folder holds: the verdicts and each verdict job's run folder."""
    return sorted(path.name for path in folder.iterdir())


def chosen_by_step3(root: Path) -> str:
    """The version that step 3 reads from the verdict (wordfree_common.read_verdict)."""
    return str(wordfree_common.read_verdict(Workspace(root.resolve()), BUILD, SETTINGS)["chosen"])


VERDICT_FIELDS = {  # of verdict.json and of incomplete-<job>.json alike
    "status",
    "step",
    "launch",
    "settings_sha256",
    "exploratory",
    "inputs",
    "versions",
    "chosen",
    "outcome",
    "job",
    "finished_utc",
}


def test_one_version_passes_and_is_chosen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    voices = {
        "shuf": (Fraction(7, 10), Fraction(33, 50)),
        "shufl": (Fraction(3, 4), Fraction(7, 10)),  # keeps the voice, but the words are heard
        "flat": (Fraction(3, 5), Fraction(31, 50)),  # hides the words, but loses the voice
    }
    step2_inputs(tmp_path, {"shuf": HIDDEN, "shufl": HEARD, "flat": HIDDEN}, voices)
    ran = run_verdict(tmp_path, monkeypatch)
    assert ran.code == 0, ran.out
    verdict = ran.verdict
    assert set(verdict) == VERDICT_FIELDS
    assert (verdict["status"], verdict["step"], verdict["launch"]) == ("done", VERDICT_STEP, BUILD)
    assert (verdict["settings_sha256"], verdict["job"]) == (SETTINGS.sha256, VERDICT_JOB)
    assert verdict["exploratory"] == exploratory_record(
        VERDICT_STEP, GIT, BUILD, SETTINGS, word_check_job=WORD_JOB, voice_jobs=VOICE_JOBS
    )
    assert verdict["chosen"] == "shuf"
    assert verdict["outcome"] == (
        "shuf chosen: 1 of 3 versions pass (shuf), and shuf has the highest voice mean, 0.7000"
    )
    shuf = verdict["versions"]["shuf"]
    assert shuf == {
        "wer": {"whisper": 0.9431, "wav2vec2": 0.9876},
        "leakage": {"whisper": 0.5127, "wav2vec2": 0.4871},
        "words_hidden": True,
        "word_check_verdict": "PASS",
        "affect_6": {"mean": 0.7, "exact": "7/10"},
        "in_clips_109": {"mean": 0.66, "exact": "33/50"},
        "voice_mean": 0.7,
        "voice_kept": True,
        "passes": True,
        "failed": [],
    }
    shufl, flat = verdict["versions"]["shufl"], verdict["versions"]["flat"]
    assert (shufl["words_hidden"], shufl["voice_kept"], shufl["passes"]) == (False, True, False)
    assert shufl["failed"] == ["whisper WER", "wav2vec2 WER", "whisper leakage", "wav2vec2 leakage"]
    assert (flat["words_hidden"], flat["voice_kept"], flat["passes"]) == (True, False, False)
    assert flat["failed"] == ["voice"]
    inputs = verdict["inputs"]
    assert inputs["word_check"]["run"] == f"derived/wordcheck/run-{WORD_JOB}"
    assert (
        inputs["voice"]["flat"]["run"]
        == f"derived/wordfree/voice_model_flat/run-{VOICE_JOBS['flat']}"
    )
    assert {inputs["builds"][name]["status"] for name in NAMES} == {"done"}
    table = ran.table()
    assert list(table["version"]) == list(NAMES)
    assert list(table["chosen"]) == ["True", "False", "False"]
    assert list(table["passes"]) == ["True", "False", "False"]
    assert table.loc[2, "failed"] == "voice"
    assert table.loc[0, "failed"] == "none"
    assert table.loc[0, "affect_6_exact"] == "7/10"
    run = ran.run
    assert run["status"] == "done"
    assert run["job"] == VERDICT_JOB
    assert (run["chosen"], run["complete"]) == ("shuf", True)
    assert run["outputs"] == {"verdict.csv": sha256_file(ran.run_dir / "verdict.csv")}
    assert run["verdict"] == {
        "file": f"derived/wordfree/verdict-{BUILD}/verdict.json",
        "sha256": sha256_file(ran.folder / "verdict.json"),
    }
    assert verdict_files(ran.folder) == [f"run-{VERDICT_JOB}", "verdict.json"]
    assert sorted(path.name for path in ran.run_dir.iterdir()) == ["run.json", "verdict.csv"]
    line = r"^shuf +0\.9431 +0\.9876 +0\.5127 +0\.4871 +yes +0\.7000 +0\.6600 +yes +yes$"
    assert re.search(line, ran.out, flags=re.MULTILINE)
    assert f"step 3 runs on shuf: bash scripts/wordfree_submit.sh train --launch {BUILD}" in ran.out
    assert ran.out.endswith(f"verdict: derived/wordfree/verdict-{BUILD}/verdict.json\n")
    assert chosen_by_step3(tmp_path) == "shuf"


def test_of_two_versions_that_pass_the_higher_voice_mean_is_chosen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices = {
        "shuf": (Fraction(68, 100), Fraction(66, 100)),
        "shufl": (Fraction(9, 10), Fraction(9, 10)),
        "flat": (Fraction(60, 100), Fraction(71, 100)),  # its higher row is the 109 measures
    }
    step2_inputs(tmp_path, {"shuf": HIDDEN, "shufl": HEARD, "flat": HIDDEN}, voices)
    ran = run_verdict(tmp_path, monkeypatch)
    assert ran.code == 0
    assert ran.verdict["chosen"] == "flat"
    assert ran.verdict["outcome"].startswith("flat chosen: 2 of 3 versions pass (shuf, flat)")
    assert chosen_by_step3(tmp_path) == "flat"


def test_a_tie_goes_to_the_earlier_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    voices = {
        "shuf": (Fraction(7, 10), Fraction(65, 100)),
        "shufl": (Fraction(1, 2), Fraction(1, 2)),
        "flat": (Fraction(66, 100), Fraction(7, 10)),
    }
    step2_inputs(tmp_path, dict.fromkeys(NAMES, HIDDEN), voices)
    ran = run_verdict(tmp_path, monkeypatch)
    assert ran.code == 0
    assert ran.verdict["chosen"] == "shuf"
    assert ran.verdict["versions"]["shufl"]["failed"] == ["voice"]


def test_when_no_version_passes_the_verdict_says_which_bars_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lost = (Fraction(3, 5), Fraction(31, 50))
    words = {"shuf": HIDDEN, "shufl": HEARD, "flat": (0.95, 0.79, 0.55, 0.61)}
    step2_inputs(
        tmp_path, words, {"shuf": lost, "shufl": lost, "flat": (Fraction(7, 10), Fraction(1, 2))}
    )
    ran = run_verdict(tmp_path, monkeypatch)
    assert ran.code == 0  # a result, not a fault
    verdict = ran.verdict
    assert verdict["chosen"] is None
    assert verdict["outcome"] == (
        "no version passes: shuf fails voice; shufl fails whisper WER, wav2vec2 WER, whisper"
        " leakage, wav2vec2 leakage, voice; flat fails wav2vec2 WER, wav2vec2 leakage"
    )
    assert "step 3 does not run\n" in ran.out
    assert "If a job fails" not in ran.out  # a result: nothing to finish
    assert list(ran.table()["chosen"]) == ["False", "False", "False"]
    assert verdict_files(ran.folder) == [f"run-{VERDICT_JOB}", "verdict.json"]
    with pytest.raises(StepError, match="step 2 chose no version in launch 880"):
        chosen_by_step3(tmp_path)


@pytest.mark.parametrize(
    ("words", "voice", "passes"),
    [
        ((0.8, 0.8, 0.6, 0.6), (Fraction(13, 20), Fraction(1, 2)), True),  # every bound exactly
        ((0.7999999999999999, 0.9, 0.5, 0.5), (Fraction(7, 10), Fraction(7, 10)), False),
        ((0.9, 0.9, 0.6000000000000001, 0.5), (Fraction(7, 10), Fraction(7, 10)), False),
        ((0.9, 0.9, 0.5, 0.5), (Fraction(1299, 2000), Fraction(1299, 2000)), False),
    ],
)
def test_the_bars_include_their_bounds_and_are_compared_exactly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    words: tuple[float, float, float, float],
    voice: tuple[Fraction, Fraction],
    passes: bool,
) -> None:
    lost = (Fraction(1, 2), Fraction(1, 2))
    step2_inputs(
        tmp_path,
        {"shuf": words, "shufl": HEARD, "flat": HEARD},
        {"shuf": voice, "shufl": lost, "flat": lost},
    )
    ran = run_verdict(tmp_path, monkeypatch)
    assert ran.code == 0, ran.out  # the pilot's word check judged every bound as the verdict does
    assert ran.verdict["versions"]["shuf"]["passes"] is passes
    assert ran.verdict["chosen"] == ("shuf" if passes else None)


def test_a_word_check_whose_verdict_disagrees_with_the_bars_is_a_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = (Fraction(7, 10), Fraction(7, 10))
    step2_inputs(
        tmp_path, dict.fromkeys(NAMES, HIDDEN), dict.fromkeys(NAMES, kept), said={"shufl": "FAIL"}
    )
    ran = run_verdict(tmp_path, monkeypatch)
    assert ran.code == 1
    message = (
        "the word check judged shufl FAIL, but the bars of the settings give PASS: a fault, so no"
        " verdict is given"
    )
    assert f"FAILED: StepError: {message}" in ran.out
    # A fault writes no verdict, complete or incomplete: only the job's own failed record.
    assert verdict_files(ran.folder) == [f"run-{VERDICT_JOB}"]
    assert ran.run["status"] == "failed"
    assert ran.run["error"]["message"] == message
    assert (ran.run_dir / "errors.log").is_file()
    with pytest.raises(StepError, match=r"no verdict of launch 880: step 2 has not finished$"):
        chosen_by_step3(tmp_path)


def incomplete_on_step3(job: str = VERDICT_JOB) -> str:
    """Step 3's refusal when step 2 has only incomplete verdicts (wordfree_common.read_verdict)."""
    return re.escape(
        f"no verdict of launch {BUILD}: step 2 has not finished (incomplete verdicts:"
        f" incomplete-{job}.json in derived/wordfree/verdict-{BUILD}/; docs/wordfree_test.md,"
        ' section "If a job fails")'
    )


def recovery_lines(again: list[str], verdict_args: str) -> str:
    """The lines with which an incomplete verdict says how to finish it."""
    return "".join(
        [
            "step 3 does not run yet: the verdict is incomplete\n",
            'to finish it (docs/wordfree_test.md, section "If a job fails"): submit each job that'
            " did not finish again, with the same job file and arguments (a voice job that its"
            " time guard stopped also gets --partition=medium --time=20:00:00); each gets a new"
            " ID:\n",
            *(f"  scripts/slurm/submit.sh {line}\n" for line in again),
            "then a new verdict job, with the new IDs in place of the old ones:\n",
            "  scripts/slurm/submit.sh --dependency=afterany:<new IDs, joined by :>"
            f" wordfree_verdict {verdict_args}\n",
        ]
    )


@pytest.mark.parametrize("how", ["missing", "failed"])
def test_a_missing_or_failed_voice_run_makes_the_verdict_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    kept = (Fraction(7, 10), Fraction(7, 10))
    pins = step2_inputs(
        tmp_path, dict.fromkeys(NAMES, HIDDEN), {"shuf": kept, "shufl": kept, "flat": None}
    )
    if how == "failed":
        write_voice(tmp_path, "flat", voice_info("flat", pins["flat"], *kept, status="failed"))
    ran = run_verdict(tmp_path, monkeypatch)
    assert ran.code == 0
    # No verdict.json: this job's incomplete verdict, with the fields of a verdict.
    assert verdict_files(ran.folder) == [f"incomplete-{VERDICT_JOB}.json", f"run-{VERDICT_JOB}"]
    verdict = ran.incomplete
    assert set(verdict) == VERDICT_FIELDS
    assert (verdict["status"], verdict["job"], verdict["chosen"]) == ("done", VERDICT_JOB, None)
    run = f"derived/wordfree/voice_model_flat/run-{VOICE_JOBS['flat']}"
    reason = (
        f"has no run.json ({run})"
        if how == "missing"
        else f"did not finish: its run.json says 'failed' ({run})"
    )
    assert verdict["outcome"] == f"incomplete: the voice model of flat (job 884) {reason}"
    assert verdict["inputs"]["voice"]["flat"]["status"] == how
    # What exists is still shown, and no version is chosen.
    assert verdict["versions"]["shuf"]["passes"] is True
    assert verdict["versions"]["flat"]["words_hidden"] is True
    assert verdict["versions"]["flat"]["passes"] is None
    assert ran.table().loc[2, "affect_6"] == "not available"
    assert re.search(r"^flat +0\.9431 .* n/a +n/a +n/a +n/a$", ran.out, flags=re.MULTILINE)
    assert (ran.run["status"], ran.run["complete"], ran.run["chosen"]) == ("done", False, None)
    assert ran.run["verdict"] == {
        "file": f"derived/wordfree/verdict-{BUILD}/incomplete-{VERDICT_JOB}.json",
        "sha256": sha256_file(ran.folder / f"incomplete-{VERDICT_JOB}.json"),
    }
    # The job says how to finish the verdict: the voice job again, then a new verdict job.
    assert ran.out.endswith(
        recovery_lines(
            [f"wordfree_voice {BUILD} flat"], f"{BUILD} 881 882 883 <new voice job of flat>"
        )
        + f"verdict: derived/wordfree/verdict-{BUILD}/incomplete-{VERDICT_JOB}.json\n"
    )
    with pytest.raises(StepError, match=incomplete_on_step3()):
        chosen_by_step3(tmp_path)


def test_a_missing_word_check_makes_the_verdict_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = (Fraction(7, 10), Fraction(7, 10))
    pins = build_inputs(tmp_path)
    for name in NAMES:
        write_voice(tmp_path, name, voice_info(name, pins[name], *kept))
    ran = run_verdict(tmp_path, monkeypatch)
    assert ran.code == 0
    assert not (ran.folder / "verdict.json").exists()
    assert ran.incomplete["outcome"] == (
        f"incomplete: the word check (job {WORD_JOB}) has no run.json"
        f" (derived/wordcheck/run-{WORD_JOB})"
    )
    assert ran.incomplete["versions"]["shuf"]["voice_kept"] is True
    assert ran.incomplete["versions"]["shuf"]["words_hidden"] is None
    assert (
        recovery_lines([f"wordfree_wordcheck {BUILD}"], f"{BUILD} <new word-check job> 882 883 884")
        in ran.out
    )


def test_clips_that_did_not_finish_need_a_new_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_inputs(tmp_path)  # the word check and the voice jobs never ran (Slurm cancelled them)
    folder = tmp_path / "views" / "flat" / f"run-{BUILD}"
    write_json(folder / "run.json", {"step": BUILD_STEP, "view": "flat", "status": "failed"})
    ran = run_verdict(tmp_path, monkeypatch)
    assert ran.code == 0
    assert ran.incomplete["outcome"].startswith(
        "incomplete: the clips of flat did not finish: its run.json says 'failed'"
        f" (views/flat/run-{BUILD}); the word check (job {WORD_JOB}) has no run.json"
    )
    assert ran.out.endswith(
        "step 3 does not run yet: the verdict is incomplete\n"
        f"the clips of flat did not finish, so no job of launch {BUILD} can read them: launch"
        " steps 1 and 2 again, bash scripts/wordfree_submit.sh checks (docs/wordfree_test.md,"
        ' section "If a job fails")\n'
        f"verdict: derived/wordfree/verdict-{BUILD}/incomplete-{VERDICT_JOB}.json\n"
    )


def test_after_an_incomplete_verdict_a_later_verdict_job_writes_the_verdict_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = (Fraction(7, 10), Fraction(7, 10))
    words = {"shuf": HIDDEN, "shufl": HEARD, "flat": HIDDEN}
    pins = step2_inputs(tmp_path, words, {"shuf": kept, "shufl": kept, "flat": None})
    write_voice(tmp_path, "flat", voice_info("flat", pins["flat"], *kept, status="failed"))
    first = run_verdict(tmp_path, monkeypatch)
    assert first.code == 0
    incomplete = (first.folder / f"incomplete-{VERDICT_JOB}.json").read_bytes()
    # The failed voice job of flat, submitted again by hand as job 890, then a verdict job.
    write_voice(tmp_path, "flat", voice_info("flat", pins["flat"], *kept), job="890")
    jobs = (BUILD, WORD_JOB, VOICE_JOBS["shuf"], VOICE_JOBS["shufl"], "890")
    second = run_verdict(tmp_path, monkeypatch, *jobs, job="891")
    assert second.code == 0, second.out
    verdict = second.verdict
    assert (verdict["job"], verdict["chosen"]) == ("891", "shuf")
    assert verdict["outcome"].startswith("shuf chosen: 2 of 3 versions pass (shuf, flat)")
    assert verdict["exploratory"]["voice_jobs"] == {"shuf": "882", "shufl": "883", "flat": "890"}
    assert verdict["inputs"]["voice"]["flat"]["run"] == "derived/wordfree/voice_model_flat/run-890"
    assert second.run["verdict"]["file"] == f"derived/wordfree/verdict-{BUILD}/verdict.json"
    assert "If a job fails" not in second.out
    assert chosen_by_step3(tmp_path) == "shuf"
    # Each job's record stays, the incomplete verdict unchanged; a third job is refused.
    assert verdict_files(second.folder) == [
        f"incomplete-{VERDICT_JOB}.json",
        f"run-{VERDICT_JOB}",
        "run-891",
        "verdict.json",
    ]
    assert (first.folder / f"incomplete-{VERDICT_JOB}.json").read_bytes() == incomplete
    assert first.run["status"] == "done"
    written = (second.folder / "verdict.json").read_bytes()
    third = run_verdict(tmp_path, monkeypatch, *jobs, job="892")
    assert third.code == 1
    assert (
        "FAILED: StepError: the verdict of launch 880 exists already"
        f" (derived/wordfree/verdict-{BUILD}/verdict.json): a verdict is written once"
    ) in third.out
    assert (second.folder / "verdict.json").read_bytes() == written
    assert not third.run_dir.exists()


def test_the_verdict_is_written_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kept = (Fraction(7, 10), Fraction(7, 10))
    step2_inputs(tmp_path, dict.fromkeys(NAMES, HIDDEN), dict.fromkeys(NAMES, kept))
    first = run_verdict(tmp_path, monkeypatch)
    assert first.code == 0
    written = (first.folder / "verdict.json").read_bytes()
    again = run_verdict(tmp_path, monkeypatch, job="886")
    assert again.code == 1
    assert (
        "FAILED: StepError: the verdict of launch 880 exists already"
        f" (derived/wordfree/verdict-{BUILD}/verdict.json): a verdict is written once"
    ) in again.out
    assert (first.folder / "verdict.json").read_bytes() == written
    assert first.run["status"] == "done"
    assert verdict_files(first.folder) == [f"run-{VERDICT_JOB}", "verdict.json"]  # nothing new


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("count", "one voice job for each of the 3 versions (shuf, shufl, flat): 4 arguments"),
        ("not an ID", "the voice job of flat must be a Slurm job ID (digits only), not '88x'"),
        ("launch", "the voice model of shufl belongs to launch 999, not to launch 880"),
        ("settings", "the voice model of shufl ran under other settings"),
        ("clips", "the voice model of shufl read other clips than those of build job 880"),
        ("mode", "the word check is not scripts/check_views.py --views shuf shufl flat"),
        ("verdict missing", "the word check gives no verdict of check F4 on flat"),
        ("record", "the voice model of shufl recorded another answer to the bar of step 2"),
        ("mean", "the voice model of shufl records no exact mean of affect_6"),
        ("manifest", "views/flat/run-880: its manifest.parquet does not match its run.json"),
    ],
)
def test_the_verdict_refuses_inputs_that_it_cannot_trust(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str, message: str
) -> None:
    kept = (Fraction(7, 10), Fraction(7, 10))
    pins = step2_inputs(tmp_path, dict.fromkeys(NAMES, HIDDEN), dict.fromkeys(NAMES, kept))
    args: tuple[str, ...] = ()
    voice = voice_info("shufl", pins["shufl"], *kept)
    words = word_check_info(pins, dict.fromkeys(NAMES, HIDDEN), {})
    if change == "count":
        args = (BUILD, WORD_JOB, "882", "883")
    elif change == "not an ID":
        args = (BUILD, WORD_JOB, "882", "883", "88x")
    elif change == "launch":
        voice["exploratory"]["launch"] = "999"
    elif change == "settings":
        voice["exploratory"]["settings"]["sha256"] = "0" * 64
    elif change == "clips":
        voice["inputs"]["clips"]["shufl"]["sha256"] = "0" * 64
    elif change == "mode":
        words["mode"]["views"] = ["shuf", "flat", "shufl"]
    elif change == "verdict missing":
        del words["verdicts"]["flat"]
    elif change == "record":
        voice["results"]["reading"]["wordfree_voice"]["keeps_voice"] = False
    elif change == "mean":
        voice["results"]["reading"]["wordfree_voice"]["affect_6"]["exact"] = "0.7"
    elif change == "manifest":
        (tmp_path / "views" / "flat" / f"run-{BUILD}" / "manifest.parquet").write_bytes(b"other")
    shutil.rmtree(tmp_path / "derived" / "wordcheck")
    shutil.rmtree(tmp_path / "derived" / "wordfree" / "voice_model_shufl")
    write_word_check(tmp_path, words)
    write_voice(tmp_path, "shufl", voice)
    ran = run_verdict(tmp_path, monkeypatch, *args)
    assert ran.code == 1
    assert "FAILED: StepError: " in ran.out
    assert message in ran.out
    assert not list(ran.folder.glob("*.json"))  # no verdict, complete or incomplete


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("bounds", "the word check judged shuf with other bounds than the settings'"),
        ("results", "the word check: its verdict on shuf and its results hold other numbers"),
        ("two means", "the voice model of shufl records two different means of in_clips_109"),
    ],
)
def test_the_verdict_refuses_records_that_disagree_with_themselves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str, message: str
) -> None:
    kept = (Fraction(7, 10), Fraction(7, 10))
    pins = step2_inputs(tmp_path, dict.fromkeys(NAMES, HIDDEN), dict.fromkeys(NAMES, kept))
    voice = voice_info("shufl", pins["shufl"], *kept)
    words = word_check_info(pins, dict.fromkeys(NAMES, HIDDEN), {})
    if change == "bounds":  # F4 judged with another bound than the settings'
        words["verdicts"]["shuf"]["min_wer"] = 0.7
    elif change == "results":  # the verdict's numbers are not its results'
        words["results"]["wer"]["shuf"]["whisper"] = 0.5
    else:  # the voice model's own reading and the bar's record of in_clips_109 differ
        voice["results"]["reading"]["in_clips_109"]["exact"] = "1/2"
    shutil.rmtree(tmp_path / "derived" / "wordcheck")
    shutil.rmtree(tmp_path / "derived" / "wordfree" / "voice_model_shufl")
    write_word_check(tmp_path, words)
    write_voice(tmp_path, "shufl", voice)
    ran = run_verdict(tmp_path, monkeypatch)
    assert ran.code == 1
    assert f"FAILED: StepError: {message}" in ran.out
    assert not list(ran.folder.glob("*.json"))  # no verdict, complete or incomplete
    assert ran.run["status"] == "failed"


# The command line and the job files ------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "usage: wordfree_checks.py wordcheck <build job>"),
        (["check"], "usage: wordfree_checks.py wordcheck <build job>"),
        (["wordcheck"], "usage: wordfree_checks.py wordcheck <build job>"),
        (["voice", BUILD], "usage: wordfree_checks.py wordcheck <build job>"),
        (["voice", BUILD, "x2"], "'x2' is none of the versions shuf, shufl, flat"),
        (["wordcheck", "12a"], "the build job must be a Slurm job ID (digits only), not '12a'"),
        (["wordcheck", BUILD], "submit this as a Slurm job: bash scripts/wordfree_submit.sh"),
    ],
)
def test_the_command_line_is_refused_before_anything_is_written(
    monkeypatch: pytest.MonkeyPatch, args: list[str], message: str
) -> None:
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(wordfree_checks, "check_checkout", lambda settings: dict(GIT))
    monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)
    monkeypatch.setattr(sys, "argv", ["wordfree_checks.py", *args])
    out = io.StringIO()
    with kept_umask(), contextlib.redirect_stdout(out), pytest.raises(SystemExit) as stop:
        wordfree_checks.main()
    assert stop.value.code == 1
    assert f"FAILED: StepError: {message}" in out.getvalue()
    assert not any(Path(os.environ["LBW_WORKSPACE"]).iterdir())


@pytest.mark.parametrize("command", ["wordcheck", "voice"])
def test_a_build_that_did_not_finish_stops_the_check_before_its_job_starts(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    root = Path(os.environ["LBW_WORKSPACE"])
    folder = root / "views" / "shuf" / f"run-{BUILD}"
    folder.mkdir(parents=True)
    write_json(folder / "run.json", {"step": BUILD_STEP, "view": "shuf", "status": "failed"})
    monkeypatch.setenv("SLURM_JOB_ID", "886")
    monkeypatch.setattr(wordfree_checks, "check_checkout", lambda settings: dict(GIT))
    monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)
    args = [BUILD] if command == "wordcheck" else [BUILD, "shuf"]
    monkeypatch.setattr(sys, "argv", ["wordfree_checks.py", command, *args])
    out = io.StringIO()
    with kept_umask(), contextlib.redirect_stdout(out), pytest.raises(SystemExit):
        wordfree_checks.main()
    assert (
        f"FAILED: StepError: views/shuf/run-{BUILD} did not finish: its run.json says 'failed'"
        in out.getvalue()
    )
    assert not (root / "derived").exists()  # no data config, no run folder


JOB_FILES = {
    "wordfree_wordcheck": (
        [
            "#SBATCH --job-name=lbw-wf-wordcheck",
            "#SBATCH --partition=gpu",
            "#SBATCH --gres=gpu:1",
            "#SBATCH --cpus-per-task=8",
            "#SBATCH --mem=32G",
            "#SBATCH --time=12:00:00",  # as check_views.sbatch: a job killed at its limit is lost
            "nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv",
        ],
        'python scripts/wordfree_checks.py wordcheck "$@"',
    ),
    "wordfree_voice": (
        [
            "#SBATCH --job-name=lbw-wf-voice",
            "#SBATCH --partition=short",
            "#SBATCH --cpus-per-task=16",
            "#SBATCH --mem=16G",
            "#SBATCH --time=06:00:00",
            'LBW_TIME_LIMIT="$(squeue -h -j "${SLURM_JOB_ID:-}" -o %l 2> /dev/null || true)"',
            "export LBW_TIME_LIMIT",
        ],
        'python scripts/wordfree_checks.py voice "$@"',
    ),
    "wordfree_verdict": (
        [
            "#SBATCH --job-name=lbw-wf-verdict",
            "#SBATCH --partition=short",
            "#SBATCH --cpus-per-task=1",
            "#SBATCH --mem=4G",
            "#SBATCH --time=00:20:00",
        ],
        'python scripts/wordfree_checks.py verdict "$@"',
    ),
}


@pytest.mark.parametrize("job", sorted(JOB_FILES))
def test_the_job_files_ask_for_their_resources_and_run_their_command(job: str) -> None:
    path = REPO / "scripts" / "slurm" / f"{job}.sbatch"
    text = path.read_text(encoding="utf-8")
    lines, command = JOB_FILES[job]
    assert text.startswith("#!/usr/bin/env bash\n# Slurm job (")
    assert "Submitted by scripts/wordfree_submit.sh" in text
    assert "#SBATCH --nodes=1\n#SBATCH --ntasks=1\n" in text
    for line in lines:
        assert f"\n{line}\n" in text
    assert "\nset -euo pipefail\nsource scripts/slurm/common.sh\n" in text
    assert text.index("source scripts/slurm/common.sh") < text.index(command)
    assert text.endswith(f"\n{command}\n")
    subprocess.run(["bash", "-n", str(path)], check=True)


def test_the_verdict_reads_the_word_checks_own_run_json(
    word_run: WordRun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "workspace"
    for name in NAMES:
        source = word_run.workspace.root / "views" / name / f"run-{BUILD}"
        target = root / "views" / name / f"run-{BUILD}"
        target.mkdir(parents=True)
        for file in ("run.json", "manifest.parquet"):
            shutil.copy2(source / file, target / file)
    write_word_check(root, word_run.info)
    kept, lost = (Fraction(7, 10), Fraction(66, 100)), (Fraction(1, 2), Fraction(1, 2))
    for name, means in {"shuf": lost, "shufl": kept, "flat": kept}.items():
        write_voice(root, name, voice_info(name, word_run.pins[name], *means))
    ran = run_verdict(root, monkeypatch)
    assert ran.code == 0, ran.out
    verdict = ran.verdict
    assert verdict["chosen"] == "flat"
    assert [verdict["versions"][name]["word_check_verdict"] for name in NAMES] == [
        "PASS",
        "FAIL",
        "PASS",
    ]
    assert verdict["versions"]["flat"]["wer"] == word_run.info["results"]["wer"]["flat"]
    assert verdict["inputs"]["word_check"]["run_json_sha256"] == sha256_file(
        root / "derived" / "wordcheck" / f"run-{WORD_JOB}" / "run.json"
    )
