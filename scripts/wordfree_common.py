"""Shared pieces of the word-free test, an exploratory test outside the pilot.

The rules are in docs/wordfree_test.md and the settings in configs/wordfree/wordfree.yaml.

Import this module before anything of ``listening_beyond_words``: it puts this checkout's
``src/`` and ``scripts/`` first on ``sys.path``. On OMNI the environment holds the package in
editable mode from the main clone (``~/listening-beyond-the-words``), which may stand at
another commit; the word-free jobs run from their own clone of the branch and must use its
code. The branch adds files only, so its ``src/`` is that of release v0.1.6.

Every output is found from Slurm job IDs, which the launcher (scripts/wordfree_submit.sh)
knows when it submits, so no job needs shared state:
  views/<version>/run-<build job>/                     the clips of each version
  derived/wordfree/listen-<build job>/                 a few listening copies (no rule reads them)
  derived/wordcheck/run-<word-check job>/              scripts/check_views.py --views <versions>
  derived/wordfree/voice_model_<version>/run-<job>/    the voice model on one version
  derived/wordfree/verdict-<build job>/                step 2's verdict and the choice: verdict.json
                                                       once every input is done, or
                                                       incomplete-<verdict job>.json; and the
                                                       run-<verdict job>/ of each verdict job
  cache/<chosen>/run-<cache job>/                      the encoder cache of the chosen version
  derived/cache_check/run-<verify job>/                its check (build_caches.py --verify)
  derived/wordfree/scores-<build job>/                 the untrained model and the pilot's kept
                                                       runs, scored on the chosen version
  runs/wordfree/wordfree-<arm>-r<round>-f<fold>-<time>/  B1 and CPG retrained (train.py's layout)
  derived/wordfree/analysis-<job>/                     step 3's analysis
  derived/wordfree/configs/data-<job>.yaml             the data config a job reads: the pilot's
                                                       data.yaml with this test's pins added
  derived/wordfree/launch-<build job>.json             the launcher's record of steps 1 and 2
  derived/wordfree/train-launch-<build job>.json       the launcher's record of step 3
The build job's ID names the whole test: it is the launch ID.
"""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
for _path in (REPO / "scripts", REPO / "src"):  # src ends up first, then scripts
    if str(_path) in sys.path:
        sys.path.remove(str(_path))
    sys.path.insert(0, str(_path))

import json  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from fractions import Fraction  # noqa: E402
from typing import Any  # noqa: E402

import yaml  # noqa: E402

from listening_beyond_words.runinfo import (  # noqa: E402
    StepError,
    git_state,
    sha256_file,
    utc_now,
    write_json,
)
from listening_beyond_words.settings import Workspace  # noqa: E402

SETTINGS = REPO / "configs" / "wordfree" / "wordfree.yaml"
DATA = REPO / "configs" / "pilot" / "data.yaml"
FOLDER = "wordfree"  # derived/wordfree/ and runs/wordfree/
STUDY = "wordfree"  # the study name of the retrained runs (runs/wordfree/wordfree-...)
BUILD_STEP = "wordfree_build"
# The pilot's clip versions; a version never takes their names.
PILOT_VIEWS = ("x0", "x1", "x2", "rev")
METHODS = ("shuffle", "flatten")
SAMPLING_RATE = 16_000
NOTE = (
    "exploratory, outside the pilot (asked for on 2026-12-05): clip versions that hide the words"
    " and keep the voice; rules in docs/wordfree_test.md, fixed before any number of this test"
    " existed; no rule of the pilot reads it"
)


# The settings -------------------------------------------------------------------------------


@dataclass(frozen=True)
class ShuffleSettings:
    """Random splicing: pieces of ``low`` to ``high`` samples, joined by equal-power crossfades."""

    low: int  # shortest piece, samples
    high: int  # longest piece, samples (inclusive)
    crossfade: int  # samples of each crossfade, centred on the join
    seed: int


@dataclass(frozen=True)
class FlattenSettings:
    """Formants flattened: each STFT frame divided by its LPC envelope, times its tilt."""

    frame: int
    hop: int
    lpc_order: int
    tilt_order: int
    lag_window_hz: float
    noise_floor: float


@dataclass(frozen=True)
class Version:
    """One word-free clip version."""

    name: str
    method: str
    shuffle: ShuffleSettings | None = None
    flatten: FlattenSettings | None = None


@dataclass(frozen=True)
class Step3Settings:
    """Step 3: what is retrained and scored, and the bars of the analysis (exact fractions)."""

    arms: tuple[str, ...]
    rounds: tuple[int, ...]
    scored_pilot_arms: tuple[str, ...]
    check_segments: int
    check_tolerance: float
    bootstrap_seed: int
    resamples: int
    levels: tuple[float, ...]
    visible: Fraction
    worse: Fraction
    uses_voice: Fraction


@dataclass(frozen=True)
class Settings:
    """configs/wordfree/wordfree.yaml, checked."""

    branch: str
    source_view: str
    versions: tuple[Version, ...]
    peak_limit: float
    listening_segments: int
    listening_seed: int
    min_wer: Fraction
    max_leakage_auroc: Fraction
    voice_rows: tuple[str, ...]
    min_voice_auroc: Fraction
    choice: str
    step3: Step3Settings
    content: dict[str, Any]
    sha256: str

    @property
    def names(self) -> tuple[str, ...]:
        """The versions' names, in their order (the tie-break of the choice)."""
        return tuple(version.name for version in self.versions)

    def version(self, name: str) -> Version:
        """The version of this name; anything else is refused."""
        for version in self.versions:
            if version.name == name:
                return version
        raise StepError(f"{name!r} is none of the versions {', '.join(self.names)}")


def exact(value: Any, name: str) -> Fraction:
    """A bound as the exact decimal the file writes (0.65 is 13/20), so that bars compare exactly."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise StepError(f"wordfree.yaml: {name} must be a number")
    return Fraction(str(value))


def _keys(block: Any, expected: Sequence[str], name: str) -> Mapping[str, Any]:
    if not isinstance(block, Mapping) or set(block) != set(expected):
        found = sorted(block) if isinstance(block, Mapping) else type(block).__name__
        raise StepError(f"wordfree.yaml: {name} needs exactly {sorted(expected)}, not {found}")
    return block


def _whole(value: Any, name: str, low: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise StepError(f"wordfree.yaml: {name} must be a whole number of at least {low}")
    return value


def _samples(ms: Any, name: str) -> int:
    """Milliseconds as whole samples at 16 kHz; a value that is not whole in samples is refused."""
    if isinstance(ms, bool) or not isinstance(ms, int | float) or ms <= 0:
        raise StepError(f"wordfree.yaml: {name} must be a positive number of milliseconds")
    samples = Fraction(str(ms)) * SAMPLING_RATE / 1000
    if samples.denominator != 1:
        raise StepError(f"wordfree.yaml: {name} ({ms} ms) is not a whole number of samples")
    return int(samples)


def _version(name: str, block: Any) -> Version:
    if name in PILOT_VIEWS or not name.isalnum() or not name.islower():
        raise StepError(f"wordfree.yaml: {name!r} cannot name a version")
    method = (block or {}).get("method") if isinstance(block, Mapping) else None
    if method == "shuffle":
        _keys(block, ("method", "piece_ms", "crossfade_ms", "seed"), f"versions.{name}")
        pieces = block["piece_ms"]
        if not isinstance(pieces, list) or len(pieces) != 2:
            raise StepError(f"wordfree.yaml: versions.{name}.piece_ms needs [shortest, longest]")
        low = _samples(pieces[0], f"versions.{name}.piece_ms")
        high = _samples(pieces[1], f"versions.{name}.piece_ms")
        cross = _samples(block["crossfade_ms"], f"versions.{name}.crossfade_ms")
        if not (cross % 2 == 0 and 2 * cross <= low <= high):
            raise StepError(
                f"wordfree.yaml: versions.{name} needs an even crossfade of at most half the"
                " shortest piece, and the shortest piece at most the longest"
            )
        seed = _whole(block["seed"], f"versions.{name}.seed")
        return Version(name, method, shuffle=ShuffleSettings(low, high, cross, seed))
    if method == "flatten":
        keys = ("method", "frame", "hop", "lpc_order", "tilt_order", "lag_window_hz", "noise_floor")
        _keys(block, keys, f"versions.{name}")
        frame = _whole(block["frame"], f"versions.{name}.frame", 16)
        hop = _whole(block["hop"], f"versions.{name}.hop")
        lpc = _whole(block["lpc_order"], f"versions.{name}.lpc_order")
        tilt = _whole(block["tilt_order"], f"versions.{name}.tilt_order")
        lag = block["lag_window_hz"]
        floor = block["noise_floor"]
        if frame % hop or frame // hop < 4 or not tilt < lpc < frame // 4:
            raise StepError(
                f"wordfree.yaml: versions.{name} needs a hop that divides the frame at least 4"
                " times and tilt_order < lpc_order < frame / 4"
            )
        if not all(isinstance(v, int | float) and not isinstance(v, bool) for v in (lag, floor)):
            raise StepError(
                f"wordfree.yaml: versions.{name}: lag window and noise floor are numbers"
            )
        if not (0 <= float(lag) < SAMPLING_RATE / 2 and 0 <= float(floor) < 1):
            raise StepError(
                f"wordfree.yaml: versions.{name}: lag window or noise floor out of range"
            )
        return Version(
            name,
            method,
            flatten=FlattenSettings(frame, hop, lpc, tilt, float(lag), float(floor)),
        )
    raise StepError(f"wordfree.yaml: versions.{name}.method must be one of {', '.join(METHODS)}")


def load_settings(path: Path = SETTINGS) -> Settings:
    """Read and check configs/wordfree/wordfree.yaml."""
    data = path.read_bytes()
    content = yaml.safe_load(data.decode("utf-8"))
    top = (
        "branch",
        "source_view",
        "versions",
        "level",
        "listening",
        "words",
        "voice",
        "choice",
        "step3",
    )
    _keys(content, top, "the file")
    if content["source_view"] != "x0":
        raise StepError("wordfree.yaml: every version is made from x0")
    blocks = content["versions"]
    if not isinstance(blocks, Mapping) or not 1 <= len(blocks) <= 4:
        raise StepError("wordfree.yaml: versions needs one to four versions")
    versions = tuple(_version(str(name), block) for name, block in blocks.items())
    seeds = [v.shuffle.seed for v in versions if v.shuffle is not None]
    if len(set(seeds)) != len(seeds):
        raise StepError("wordfree.yaml: two versions share a seed")
    level = _keys(content["level"], ("rms", "peak_limit"), "level")
    if level["rms"] != "x0" or not 0 < float(level["peak_limit"]) < 1:
        raise StepError("wordfree.yaml: level sets x0's RMS and a peak limit below 1")
    listening = _keys(content["listening"], ("segments", "seed"), "listening")
    words = _keys(content["words"], ("min_wer", "max_leakage_auroc"), "words")
    voice = _keys(content["voice"], ("rows", "min_auroc"), "voice")
    if list(voice["rows"]) != ["affect_6", "in_clips_109"]:
        raise StepError("wordfree.yaml: voice.rows are affect_6 and in_clips_109")
    if content["choice"] != "highest_voice":
        raise StepError("wordfree.yaml: choice is highest_voice")
    block = _keys(
        content["step3"],
        (
            "arms",
            "rounds",
            "scored_pilot_arms",
            "check_segments",
            "check_tolerance",
            "bootstrap",
            "bars",
        ),
        "step3",
    )
    boot = _keys(block["bootstrap"], ("seed", "resamples", "levels"), "step3.bootstrap")
    bars = _keys(block["bars"], ("visible", "worse", "uses_voice"), "step3.bars")
    if list(block["arms"]) != ["b1", "cpg"] or list(block["rounds"]) != [1, 2]:
        raise StepError("wordfree.yaml: step 3 retrains b1 and cpg in rounds 1 and 2")
    if list(block["scored_pilot_arms"]) != ["b0", "b1", "cpg"]:
        raise StepError("wordfree.yaml: step 3 scores the pilot's b0, b1 and cpg")
    step3 = Step3Settings(
        arms=tuple(block["arms"]),
        rounds=tuple(int(r) for r in block["rounds"]),
        scored_pilot_arms=tuple(block["scored_pilot_arms"]),
        check_segments=_whole(block["check_segments"], "step3.check_segments"),
        check_tolerance=float(block["check_tolerance"]),
        bootstrap_seed=_whole(boot["seed"], "step3.bootstrap.seed"),
        resamples=_whole(boot["resamples"], "step3.bootstrap.resamples"),
        levels=tuple(float(level) for level in boot["levels"]),
        visible=exact(bars["visible"], "step3.bars.visible"),
        worse=exact(bars["worse"], "step3.bars.worse"),
        uses_voice=exact(bars["uses_voice"], "step3.bars.uses_voice"),
    )
    return Settings(
        branch=str(content["branch"]),
        source_view="x0",
        versions=versions,
        peak_limit=float(level["peak_limit"]),
        listening_segments=_whole(listening["segments"], "listening.segments"),
        listening_seed=_whole(listening["seed"], "listening.seed"),
        min_wer=exact(words["min_wer"], "words.min_wer"),
        max_leakage_auroc=exact(words["max_leakage_auroc"], "words.max_leakage_auroc"),
        voice_rows=tuple(voice["rows"]),
        min_voice_auroc=exact(voice["min_auroc"], "voice.min_auroc"),
        choice=str(content["choice"]),
        step3=step3,
        content=content,
        sha256=sha256_file(path),
    )


def read_data_config(path: Path = DATA) -> dict[str, Any]:
    """The pilot's data config as committed (configs/pilot/data.yaml)."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise StepError(f"{path.name} is not a mapping")
    return config


# The job and the checkout ------------------------------------------------------------------


def job_id() -> str:
    """This Slurm job's ID; every word-free step runs as a job."""
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        raise StepError("submit this as a Slurm job: bash scripts/wordfree_submit.sh")
    return job


def whole_id(value: str, name: str) -> str:
    """A job ID given on the command line: digits only, so that it can name a folder safely."""
    if not value.isdigit():
        raise StepError(f"{name} must be a Slurm job ID (digits only), not {value!r}")
    return value


def branch_name() -> str:
    """The checked-out branch (HEAD when detached)."""
    return subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def check_checkout(settings: Settings) -> dict[str, Any]:
    """Refuse a checkout with uncommitted changes or off the test's branch; return its state."""
    git = dict(git_state())
    if git["dirty"]:
        raise StepError("the checkout has uncommitted changes; commit them on the Mac and pull")
    branch = branch_name()
    if branch != settings.branch:
        raise StepError(f"the checkout is on {branch}, not on the test's branch {settings.branch}")
    git["branch"] = branch
    return git


def release_note(git: Mapping[str, Any]) -> str:
    """What a word-free run records where a pilot run records its release tag."""
    return (
        f"no release: the exploratory branch {git.get('branch', '?')} at"
        f" {str(git.get('commit', '?'))[:12]} (the user's request of 2026-12-05: a separate"
        " branch, not part of the main work)"
    )


def exploratory_record(
    step: str, git: Mapping[str, Any], launch: str, settings: Settings, **extra: Any
) -> dict[str, Any]:
    """The block that every word-free run.json carries under the key ``exploratory``.

    ``launch`` is the build job's ID, which names the whole test; step 3's analysis finds
    the retrained runs of a launch by it.
    """
    return {
        "note": NOTE,
        "step": step,
        "launch": launch,
        "branch": git.get("branch"),
        "commit": git.get("commit"),
        "settings": {"file": str(SETTINGS.relative_to(REPO)), "sha256": settings.sha256},
        **extra,
    }


# Outputs of earlier jobs ------------------------------------------------------------------


def view_run(version: str, build_job: str) -> str:
    return f"views/{version}/run-{build_job}"


def cache_run(version: str, cache_job: str) -> str:
    return f"cache/{version}/run-{cache_job}"


def cache_check_run(verify_job: str) -> str:
    return f"derived/cache_check/run-{verify_job}"


def wordcheck_run(job: str) -> str:
    return f"derived/wordcheck/run-{job}"


def voice_folder(version: str) -> str:
    """The voice model's FOLDER below derived/ for one version."""
    return f"{FOLDER}/voice_model_{version}"


def voice_run(version: str, job: str) -> str:
    return f"derived/{voice_folder(version)}/run-{job}"


def verdict_dir(workspace: Workspace, build_job: str) -> Path:
    return workspace.derived / FOLDER / f"verdict-{build_job}"


def scores_dir(workspace: Workspace, build_job: str) -> Path:
    return workspace.derived / FOLDER / f"scores-{build_job}"


def read_done(workspace: Workspace, run: str, step: str | None = None) -> dict[str, Any]:
    """The run.json of a run folder (relative to the workspace) that says done."""
    path = workspace.root / run / "run.json"
    if not path.is_file():
        raise StepError(f"{run} has no run.json")
    info = json.loads(path.read_text(encoding="utf-8"))
    if info.get("status") != "done":
        raise StepError(f"{run} did not finish: its run.json says {info.get('status')!r}")
    if step is not None and info.get("step") != step:
        raise StepError(f"{run} is not a run of {step}")
    return info


def built_view_pins(
    workspace: Workspace, build_job: str, versions: Sequence[str]
) -> dict[str, dict[str, str]]:
    """The pin of each version that the build job made: its run and its manifest's SHA-256.

    The build job's run.json must say done, name the version and list the manifest's
    SHA-256, and the file must still match it.
    """
    pins: dict[str, dict[str, str]] = {}
    for version in versions:
        run = view_run(version, build_job)
        info = read_done(workspace, run, BUILD_STEP)
        if info.get("view") != version:
            raise StepError(f"{run} holds {info.get('view')!r}, not {version}")
        listed = (info.get("outputs") or {}).get("manifest.parquet")
        found = sha256_file(workspace.root / run / "manifest.parquet")
        if not listed or listed != found:
            raise StepError(f"{run}: its manifest.parquet does not match its run.json")
        pins[version] = {"run": run, "sha256": found}
    return pins


def built_cache_pin(
    workspace: Workspace, version: str, cache_job: str, verify_job: str
) -> dict[str, str]:
    """The pin of the chosen version's cache: run, manifest SHA-256 and the check that verified it.

    cache.pinned_cache then checks the check itself (done, the run, its sample all equal).
    """
    run = cache_run(version, cache_job)
    info = read_done(workspace, run)
    mode = info.get("mode") or {}
    if mode.get("name") != "view" or mode.get("view") != version:
        raise StepError(f"{run} is not the cache of {version}")
    listed = (info.get("outputs") or {}).get("manifest.parquet")
    found = sha256_file(workspace.root / run / "manifest.parquet")
    if not listed or listed != found:
        raise StepError(f"{run}: its manifest.parquet does not match its run.json")
    read_done(workspace, cache_check_run(verify_job))
    return {"run": run, "sha256": found, "verified_by": cache_check_run(verify_job)}


def write_data_config(
    workspace: Workspace,
    job: str,
    view_runs: Mapping[str, Mapping[str, str]],
    cache_runs: Mapping[str, Mapping[str, str]] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Write the data config that this job reads: the pilot's data.yaml with the given pins added.

    Nothing of the pilot's pins changes: a version that takes the name of a pilot view or of
    any pin already there is refused. The file is written once, named by the job's ID.

    Returns:
        The file's path and the config as written.
    """
    config = read_data_config()
    for key, extra in (("view_runs", view_runs), ("cache_runs", cache_runs or {})):
        block = config[key]
        for name, pin in extra.items():
            if name in PILOT_VIEWS or name in block:
                raise StepError(f"{key}.{name} is a pin of the pilot; a version cannot replace it")
            block[name] = dict(pin)
    folder = workspace.derived / FOLDER / "configs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"data-{job}.yaml"
    if path.exists():
        raise StepError(f"{path.name} exists already: a job writes its data config once")
    header = (
        f"# Written by a job of the word-free test ({utc_now()}): configs/pilot/data.yaml of"
        f" this checkout with the test's pins added. {NOTE}.\n"
    )
    path.write_text(header + yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    path.chmod(0o600)
    return path, yaml.safe_load(path.read_text(encoding="utf-8"))


def read_verdict(workspace: Workspace, build_job: str, settings: Settings) -> dict[str, Any]:
    """Step 2's verdict of a launch; step 3 refuses unless it chose a version.

    Only verdict.json is read, which the verdict writes once every input of step 2 is done.
    A verdict job that found an input missing or failed wrote ``incomplete-<job>.json``
    instead; that file is never read as a verdict, only named in the refusal.
    """
    folder = verdict_dir(workspace, build_job)
    path = folder / "verdict.json"
    if not path.is_file():
        found = sorted(file.name for file in folder.glob("incomplete-*.json"))
        named = (
            f" (incomplete verdicts: {', '.join(found)} in derived/{FOLDER}/{folder.name}/;"
            ' docs/wordfree_test.md, section "If a job fails")'
            if found
            else ""
        )
        raise StepError(f"no verdict of launch {build_job}: step 2 has not finished{named}")
    verdict = json.loads(path.read_text(encoding="utf-8"))
    if verdict.get("status") != "done":
        raise StepError(f"the verdict of launch {build_job} did not finish")
    chosen = verdict.get("chosen")
    if chosen not in settings.names:
        raise StepError(
            f"step 2 chose no version in launch {build_job} ({verdict.get('outcome')}): step 3"
            " does not run"
        )
    if verdict.get("settings_sha256") != settings.sha256:
        raise StepError(
            "the verdict was read under other settings than configs/wordfree/wordfree.yaml"
        )
    return verdict


__all__ = [
    "BUILD_STEP",
    "DATA",
    "FOLDER",
    "NOTE",
    "PILOT_VIEWS",
    "REPO",
    "SETTINGS",
    "STUDY",
    "FlattenSettings",
    "Settings",
    "ShuffleSettings",
    "Step3Settings",
    "StepError",
    "Version",
    "branch_name",
    "built_cache_pin",
    "built_view_pins",
    "cache_check_run",
    "cache_run",
    "check_checkout",
    "exploratory_record",
    "job_id",
    "load_settings",
    "read_data_config",
    "read_done",
    "read_verdict",
    "release_note",
    "scores_dir",
    "verdict_dir",
    "view_run",
    "voice_folder",
    "voice_run",
    "whole_id",
    "wordcheck_run",
    "write_data_config",
    "write_json",
]
