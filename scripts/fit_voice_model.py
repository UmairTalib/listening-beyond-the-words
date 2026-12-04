"""Fit the voice model: does the voice carry the label in the pilot's data at all? (CPU job).

Submit from an OMNI login node, from a checkout at the newest v0.1.x tag with its environment
built at that tag (git checkout v0.1.x, then bash scripts/setup_omni_env.sh), once the affect
model is fetched there (scripts/fetch_models.py configs/pilot/models_followup.yaml):
    scripts/slurm/submit.sh fit_voice_model
The job takes no option: everything it reads is pinned.

docs/pilot_followup.md, section "The voice model", fixes the model, and
configs/pilot/voice_model.yaml holds its settings (voicemodel.VoiceModelSettings). The
labels, partitions, word times, x0 clips and DAIC-WOZ transcripts with the cut settings are
pinned in configs/pilot/data.yaml, which also holds the opensmile settings of the voice
measures, and the affect model in configs/pilot/models_followup.yaml. The voice model is one
of the pilot's follow-up checks, chosen after its results; it is descriptive, and no rule of
the pilot reads it.

Stages, in one process:
  1. Guards: a Slurm job, offline; a clean checkout at the newest v0.1.x tag of the clone;
     the installed code of that tag's version (runinfo.release_guard); voice_model.yaml
     read, a key given twice refused (config.read_settings), every value checked. Then the
     run folder and run.json (running).
  2. The pinned labels with their PHQ-8 totals, before anything else of the workspace is
     read: every participant one of the 189 pilot sessions and every label a total of 10
     or more (evaluation.checked_labels); then the pinned partitions of both rounds.
  3. The bootstrap's draws (evaluation.draw_counts), by the pilot analysis's rule from the
     voice model's own stream of seed 112; they need only the labels and the partitions.
     run.json records their SHA-256 and the redraws.
  4. The other pins, before any clip is read: the word times (clips.load_cut_words,
     segments.segment_parts) and the x0 clips' manifest (cache.pinned_clips), checked
     against each other (probe.check_words); the DAIC-WOZ transcripts, of which only the
     turns' times and speakers are read (daicwoz.load_transcripts, cut.all_turns); and the
     affect model's snapshot (models.local_snapshot).
  5. The affect model, loaded offline with every weight from its file
     (voicemodel.Wav2Vec2Affect.load); it must give its published ratings of one second
     of silence before any clip is read (voicemodel.check_silence).
  6. Every x0 clip, read against its manifest row (clips.read_view_clip) and measured
     once: the 88 eGeMAPS measures, the speech rate, the pause ratio and the stored level
     by the probe's rules (probe.segment_targets), its pauses of at least 250 ms
     (voicemodel.pause_lengths), and the affect model's three ratings of the whole clip.
  7. Every session's reply delays and own gaps from its turn times
     (voicemodel.turn_measures), and each participant's numbers by group
     (voicemodel.Measures): the means of the 88 measures, the mean and SD of the three
     ratings, five statistics of each timing measure, and the mean and SD of the level.
  8. The fixed classifier of each row of the table on the 10 fold-runs of both rounds
     (voicemodel.fold_runs), a missing number filled with the training participants' mean;
     every fold's AUROC, the means, their intervals on the draws with the fitted models
     fixed, the paired differences, and the bands and the reading of the two rows that are
     read (voicemodel.band, voicemodel.reading).
  9. voice_model.csv (reports.write_table), the reading and its limits printed, then
     run.json (done).

Writes $LBW_WORKSPACE/derived/voice_model/run-<job id>/ with
  voice_model.csv  per model or difference: the numbers it reads, its AUROC in each of the
                   10 fold-runs, the mean of each round and of both, the 80% and 95%
                   percentile intervals, a difference's standard error, the most numbers
                   dropped in a fold-run, the values and participants filled, and, for the
                   two rows that are read, the exact mean and its band
  run.json         commit and tags, the release and the installed version, the configs and
                   their SHA-256, the pins, the draws' seed, stream, redraws and SHA-256,
                   the environment and the Slurm job, and aggregate results: the counts of
                   participants, segments, parts and what was left out or filled, the
                   affect model's ratings of silence, the time of each stage, the reading
                   and the table's SHA-256
Measures, ratings and scores stay in memory: no file holds a number per segment or
participant. A cell that cannot exist reads "not applicable". A job that fails also leaves
errors.log there: traceback frames and error types, never a message. The job prints and
records aggregate numbers only: no participant ID and no number per participant or
segment. A refusal names a rule, a file and counts; a clip that does not match its manifest
row is named by its segment, on the one failure line.
"""

import contextlib
import hashlib
import os
import socket
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from listening_beyond_words.cache import pinned_clips
from listening_beyond_words.clips import (
    load_cut_words,
    load_pinned_labels,
    load_pinned_partitions,
    read_view_clip,
)
from listening_beyond_words.config import read_settings
from listening_beyond_words.cut import CutRule, Turns, all_turns
from listening_beyond_words.daicwoz import load_transcripts
from listening_beyond_words.evaluation import (
    checked_labels,
    draw_counts,
    draws_sha256,
    interval,
    printed,
    standard_error,
)
from listening_beyond_words.labels import GENDERS, PHQ8_CUTOFF
from listening_beyond_words.models import ModelPin, load_pins, local_snapshot, snapshot_record
from listening_beyond_words.probe import (
    LOUDNESS,
    PAUSES,
    RATE,
    TargetSettings,
    check_words,
    part_words,
    participant_means,
    segment_targets,
    target_settings,
)
from listening_beyond_words.reports import write_table
from listening_beyond_words.runinfo import (
    PACKAGE,
    Progress,
    StepError,
    environment,
    git_state,
    installed_version,
    item_seed,
    quiet_unraisable,
    record_failure,
    release_guard,
    sha256_file,
    stop_on_sigterm,
    utc_now,
    write_json,
)
from listening_beyond_words.segments import segment_parts
from listening_beyond_words.settings import Workspace, get_workspace
from listening_beyond_words.voicecheck import FEMALE, FUNCTIONAL_NAMES, Smile
from listening_beyond_words.voicemodel import (
    AFFECT,
    ALL,
    BOOTSTRAP_KEYS,
    CLIPS,
    EGEMAPS,
    GENDER,
    LEVEL,
    OWN_GAP,
    PAUSE_LENGTH,
    RATINGS,
    READ,
    REPLY_DELAY,
    ROUNDS,
    ROWS,
    TIMING_IN,
    TIMING_OUT,
    VIEW,
    Affect,
    FoldRun,
    Measures,
    VoiceModelSettings,
    Wav2Vec2Affect,
    band,
    check_silence,
    fold_auroc,
    fold_runs,
    mean_auroc,
    pause_lengths,
    reading,
    resampled_means,
    row_size,
    summary,
    turn_measures,
)

CONFIG = Path("configs/pilot/data.yaml")
SETTINGS = Path("configs/pilot/voice_model.yaml")
MODELS = Path("configs/pilot/models_followup.yaml")
STEP = "fit_voice_model"
FOLDER = "voice_model"  # derived/voice_model/run-<job id>/
TABLE = "voice_model.csv"
PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "torch",
    "transformers",
    "safetensors",
    "opensmile",
    "soundfile",
    "pyarrow",
    "pyyaml",
    PACKAGE,
)
USAGE = "usage: fit_voice_model.py (no arguments)"
WHAT = "the voice model"
# The rule that the voice model runs only from its release (runinfo.release_guard).
ORDER = 'pilot follow-up checks, section "Order"'
NOT_APPLICABLE = "not applicable"
SE_CELL = "not computed: differences only"  # as in the pilot analysis, section "Intervals"
PROGRESS_EVERY = 500  # clips between two progress lines
TIME_LIMIT = "LBW_TIME_LIMIT"  # the job's time limit as squeue prints it (%l); the job file sets it
FIT_MINUTES = 20  # kept free before the limit for what follows the clips: the fits and the table
MODEL = "model"
DIFFERENCE = "difference"
MINUS = "_minus_"  # a difference: the first row minus the second
# Printed with the table (pilot follow-up checks, section "The voice model", bullet "Limits").
LIMITS = (
    "limits: the model is adapted, not the paper's: its timing measures and extraction rules"
    " are this study's (Perez-Toro et al. 2026, https://arxiv.org/abs/2610.06465, lists"
    " neither)",
    "limits: the paper has 140 participants and its own folds; here there are {participants}"
    " in the pilot's folds",
    "limits: the intervals cover the sampling of test participants, not the fitted models or"
    " the choice of measures",
    "limits: the bands are read on point estimates; in the pilot, the 95% intervals of such"
    " AUROCs reach about 0.08 to 0.09 to each side",
    "post hoc: the voice model was chosen after the pilot's results were read; no rule of the"
    " pilot reads it, and the pilot's outcome and decision stand",
)


def limit_minutes(text: str | None) -> float | None:
    """The job's time limit in minutes, from squeue's %l; None if unknown or unlimited.

    squeue prints a limit as [days-]hours:minutes:seconds, minutes:seconds or a word such
    as UNLIMITED.
    """
    if not text or not text.strip():
        return None
    value = text.strip()
    days = 0
    if "-" in value:
        first, value = value.split("-", 1)
        if not first.isdigit():
            return None
        days = int(first)
    parts = value.split(":")
    if not 1 <= len(parts) <= 3 or not all(part.isdigit() for part in parts):
        return None
    numbers = [0] * (3 - len(parts)) + [int(part) for part in parts]
    hours, minutes, seconds = numbers if len(parts) > 1 else (0, numbers[2], 0)
    return days * 1440 + hours * 60 + minutes + seconds / 60


def check_time(job: "Job", done: int, total: int, clip_seconds: float) -> None:
    """Print where the clips stand; stop the job if they would end too close to its limit.

    The clips are measured at the pace so far; the fits and the table after them need up to
    ``FIT_MINUTES`` more. Where the job's limit (``TIME_LIMIT``, which the job file sets
    from squeue) leaves no room for both, the job stops at once rather than at the limit,
    so that it can run once more, from the same release into a new folder, with a longer
    limit (pilot follow-up checks, section "Order", point 4). Times are minutes since the
    job's start, so that no time zone enters.
    """
    minutes = (time.monotonic() - job.started) / 60
    projected = minutes + clip_seconds / done * (total - done) / 60
    limit = limit_minutes(os.environ.get(TIME_LIMIT))
    known = "no known limit" if limit is None else f"a limit of {limit:.0f} min"
    print(
        f"clips: {done:,} of {total:,} measured after {minutes:.0f} min of the job; at this"
        f" pace the last one is measured at about {projected:.0f} min ({known})"
    )
    if limit is not None and projected + FIT_MINUTES > limit:
        raise StepError(
            f"at this pace the clips end at about {projected:.0f} min, which leaves less than"
            f" {FIT_MINUTES} min for the fits before the job's limit of {limit:.0f} min: the"
            " job stops now. Submit it once more from the same release with a longer limit"
            ' (pilot follow-up checks, section "Order", point 4), such as'
            " scripts/slurm/submit.sh --partition=medium --time=20:00:00 fit_voice_model"
        )


def level_name(level: float) -> str:
    """A level as the columns name it: 80 for 0.8."""
    return f"{level * 100:g}"


def refused(what: str, error: Exception) -> StepError:
    """A reader's refusal as the job's: a plain ValueError keeps its message, others their type."""
    # The readers' own checks raise a plain ValueError, with a message of rules, counts and
    # session IDs; any other error is named by its type.
    reason = str(error) if type(error) is ValueError else type(error).__name__
    return StepError(f"{what} do not hold: {reason}")


# Stage 1: the job ---------------------------------------------------------------------------------


@dataclass
class Job:
    """The voice model being made: its settings, inputs, folder and record."""

    job: str
    workspace: Workspace
    config: dict[str, Any]
    settings: VoiceModelSettings
    targets: TargetSettings
    affect: ModelPin
    threads: int
    run_dir: Path
    info: dict[str, Any]
    started: float

    def save(self) -> None:
        """Write run.json as it stands."""
        write_json(self.run_dir / "run.json", self.info)

    @property
    def results(self) -> dict[str, Any]:
        """The results recorded so far."""
        return self.info["results"]

    @property
    def relative(self) -> str:
        """The run folder, relative to the workspace."""
        return self.run_dir.relative_to(self.workspace.root).as_posix()

    def stage(self, name: str, began: float) -> float:
        """Record how long a stage took; return its minutes."""
        minutes = (time.monotonic() - began) / 60
        self.results.setdefault("minutes", {})[name] = round(minutes, 2)
        self.save()
        return minutes


def cpu_threads() -> int:
    """The CPUs that Slurm gives the job, which the affect model's threads use; 1 if unset."""
    value = os.environ.get("SLURM_CPUS_PER_TASK", "")
    return int(value) if value.isdigit() and int(value) > 0 else 1


def start(state: Progress) -> Job:
    """Stage 1: refuse to run outside a clean offline Slurm job at the newest release; the folder."""
    stop_on_sigterm()
    # Before transformers loads, which reads it for its own progress bars too.
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    if sys.argv[1:]:
        raise StepError(USAGE)
    started = time.monotonic()
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        raise StepError("submit this as a job: scripts/slurm/submit.sh fit_voice_model")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise StepError(
            "HF_HUB_OFFLINE is not 1: the job must run offline (scripts/slurm/common.sh)"
        )
    git = git_state()
    if git["dirty"]:
        raise StepError(
            f"the checkout has uncommitted changes: {WHAT} runs only from a release ({ORDER})"
        )
    installed = installed_version()
    release = release_guard(git, installed, WHAT, ORDER)
    content, settings_sha256 = read_settings(SETTINGS)
    settings = VoiceModelSettings.from_config(content)
    data = CONFIG.read_bytes()
    config = yaml.safe_load(data.decode("utf-8"))
    measured = target_settings(config, settings.words)
    pins = load_pins(MODELS)
    if settings.affect_pin not in pins:
        raise StepError(
            f"{MODELS.name} pins no model {settings.affect_pin!r} (voice_model.yaml, affect.model)"
        )
    workspace = get_workspace()
    threads = cpu_threads()
    run_dir = workspace.derived / FOLDER / f"run-{job}"
    run_dir.mkdir(parents=True, exist_ok=False)
    state.run_dir = run_dir
    machine = environment(PACKAGES)
    info: dict[str, Any] = {
        "run_id": run_dir.name,
        "step": STEP,
        "status": "running",
        "started_utc": utc_now(),
        "git": git,
        "release": release,
        "installed_version": installed,
        "config": {"file": str(SETTINGS), "sha256": settings_sha256, "content": content},
        "data_config": {"file": str(CONFIG), "sha256": hashlib.sha256(data).hexdigest()},
        "models_config": {"file": str(MODELS), "sha256": sha256_file(MODELS)},
        "settings": {"targets": measured._asdict(), "affect_threads": threads},
        "slurm": {
            "job_id": job,
            "node": socket.gethostname(),
            "cpu": machine["cpu"],
            "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        },
        "seeds": {},
        "inputs": {},
        "environment": {**machine, "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE")},
        "results": {},
        "outputs": {},
    }
    state.info = info
    run = Job(
        job,
        workspace,
        config,
        settings,
        measured,
        pins[settings.affect_pin],
        threads,
        run_dir,
        info,
        started,
    )
    run.save()
    print(
        f"{WHAT} at the release tag {release} (installed version {installed}), commit"
        f" {str(git['commit'])[:12]}; job {job} on {socket.gethostname()}; CPU {machine['cpu']};"
        f" {threads} threads for the affect model"
    )
    return run


# Stage 2: the participants ------------------------------------------------------------------


@dataclass(frozen=True)
class People:
    """The pilot's participants: labels, gender and partitions, checked.

    Attributes:
        labels: Each participant's label, 0 or 1, by session ID in ascending order.
        female: Whether each participant is a woman, in the same order.
        partitions: One row per participant and round: ``session``, ``round``, ``fold``.
        folds: For each round, each participant's test fold, in the same order.
    """

    labels: pd.Series
    female: np.ndarray
    partitions: pd.DataFrame
    folds: dict[int, np.ndarray]


def read_people(job: Job) -> People:
    """Stage 2: the labels with their totals, checked first; then the partitions."""
    for name in ("labels", "partitions"):
        pin = job.config.get(name)
        if not isinstance(pin, Mapping) or not pin.get("run") or not pin.get("sha256"):
            raise StepError(f"no {name} are pinned ({name} in data.yaml)")
    error: Exception | None = None
    try:
        table = load_pinned_labels(job.workspace, dict(job.config), phq8_total=True)
    except (ValueError, OSError, KeyError) as caught:
        error = caught
    if error is not None:  # raised here, so that nothing chains to the reader's error
        raise refused("the pinned labels", error)
    labels, _ = checked_labels(table)  # before anything else of the workspace is read
    genders = table["gender"].set_axis(table.index.astype(np.int64)).reindex(labels.index)
    unknown = int((~genders.isin(sorted(GENDERS))).sum())
    if unknown:
        raise StepError(f"{unknown} participants have a gender other than {sorted(GENDERS)}")
    try:
        partitions = load_pinned_partitions(job.workspace, dict(job.config))
    except (ValueError, OSError, KeyError) as caught:
        error = caught
    if error is not None:
        raise refused("the pinned partitions", error)
    folds: dict[int, np.ndarray] = {}
    for number in ROUNDS:
        chosen = partitions[partitions["round"] == number]
        if not len(chosen):
            raise StepError(f"the pinned partitions hold no round {number}")
        folds[number] = (
            chosen.set_index("session")["fold"].reindex(labels.index).to_numpy(dtype=np.int64)
        )
    people = People(labels, (genders == FEMALE).to_numpy(dtype=bool), partitions, folds)
    job.info["inputs"].update(
        labels=dict(job.config["labels"]), partitions=dict(job.config["partitions"])
    )
    label = labels.to_numpy(dtype=np.int64)
    positives = int(label.sum())
    record: dict[str, Any] = {
        "participants": len(label),
        "positives": positives,
        "negatives": len(label) - positives,
        "women": int(people.female.sum()),
        "fold_runs": sum(len(set(fold.tolist())) for fold in folds.values()),
        "folds": {
            f"r{number}": {
                f"f{fold}": {
                    "positives": int(label[fold_of == fold].sum()),
                    "negatives": int((label[fold_of == fold] == 0).sum()),
                }
                for fold in sorted(set(fold_of.tolist()))
            }
            for number, fold_of in folds.items()
        },
    }
    job.results["counts"] = record
    job.save()
    print(
        f"participants: {record['participants']} in all, {positives} positive and"
        f" {record['negatives']} negative, {record['women']} women; every label is a PHQ-8"
        f" total of {PHQ8_CUTOFF} or more; {record['fold_runs']} fold-runs in rounds"
        f" {' and '.join(str(number) for number in ROUNDS)}"
    )
    return people


# Stage 3: the draws -------------------------------------------------------------------------


def draw(job: Job, people: People) -> np.ndarray:
    """Stage 3: the bootstrap's draws, from the labels and the partitions only."""
    settings = job.settings
    try:
        counts, redraws = draw_counts(
            people.labels, people.partitions, settings.rng(), settings.resamples
        )
    except ValueError as error:
        raise StepError(f"the bootstrap cannot draw: {error}") from None
    digest = draws_sha256(counts)
    job.info["seeds"]["bootstrap"] = {
        "seed": settings.seed,
        "stream": settings.stream,
        "item_seed": item_seed(settings.seed, *BOOTSTRAP_KEYS),
        "resamples": settings.resamples,
        "redraws": redraws,
        "draws_sha256": digest,
    }
    job.save()
    positives = int(people.labels.sum())
    print(
        f"bootstrap: {settings.resamples} resamples of {positives} positive and"
        f" {len(people.labels) - positives} negative draws within the PHQ-8 classes, from"
        f" {settings.stream}; {redraws} resamples drawn again (a test fold without one"
        f" class); draws' SHA-256 {digest}"
    )
    # One column per participant in ascending session ID, as the labels (draw_counts).
    return counts.to_numpy(dtype=np.int64)


# Stage 4: the pins ----------------------------------------------------------------------------


@dataclass
class Inputs:
    """The pinned inputs of the measures, checked against each other.

    Attributes:
        segments: Every segment of x0's clips, in ascending order.
        owners: Each segment's participant, as a place among the labelled participants.
        clips: x0's manifest rows by segment.
        words: Each segment's word times, per part in clip order: starts and ends.
        turns: Each labelled participant's turns, by session.
        snapshot: The folder of the affect model's pinned snapshot.
    """

    segments: list[str]
    owners: np.ndarray
    clips: dict[str, Any]
    words: dict[str, list[tuple[np.ndarray, np.ndarray]]]
    turns: dict[int, Turns]
    snapshot: Path


def read_turns(job: Job, sessions: Sequence[int]) -> dict[int, Turns]:
    """The labelled participants' turns, from the pinned DAIC-WOZ transcripts and the cut rule."""
    config = job.config
    pin, cut = config.get("daicwoz_transcripts"), config.get("daicwoz_cut")
    if not isinstance(pin, Mapping) or not pin.get("run") or not pin.get("sha256"):
        raise StepError("no DAIC-WOZ transcripts are pinned (daicwoz_transcripts in data.yaml)")
    if not isinstance(cut, Mapping):
        raise StepError("data.yaml holds no cut settings (daicwoz_cut), which the turns need")
    error: Exception | None = None
    turns: dict[int, Turns] = {}
    try:
        transcripts = load_transcripts(job.workspace, pin, sessions)
        turns = all_turns(transcripts, CutRule.from_config(cut))
    except (ValueError, OSError, KeyError) as caught:
        error = caught
    if error is not None:  # raised here, so that nothing chains to the reader's error
        raise refused("the pinned DAIC-WOZ transcripts and the cut settings", error)
    job.info["inputs"]["daicwoz_transcripts"] = {key: pin[key] for key in ("run", "sha256")}
    return {session: turns[session] for session in sessions}


def read_pins(job: Job, people: People) -> Inputs:
    """Stage 4: the word times, x0's clips, the turns and the affect model's snapshot."""
    workspace, config, settings = job.workspace, job.config, job.settings
    pin = config.get("segments")
    if not isinstance(pin, Mapping) or not pin.get("run") or not pin.get("sha256"):
        raise StepError("no segments are pinned (segments in data.yaml), whose word times it reads")
    error: Exception | None = None
    try:
        words = load_cut_words(workspace, dict(config))
        parts = segment_parts(words, settings.words)
    except (ValueError, OSError, KeyError) as caught:
        error = caught
    if error is not None:  # raised here, so that nothing chains to the reader's error
        raise refused("the pinned word times", error)
    clips = pinned_clips(workspace, config, VIEW).sort_values("segment", ignore_index=True)
    segments = [str(segment) for segment in clips["segment"]]
    if len(set(segments)) != len(segments):
        raise StepError(f"the manifest of the clips of {VIEW} holds a segment twice")
    sessions = [int(session) for session in clips["session"]]
    place = {int(session): index for index, session in enumerate(people.labels.index)}
    outside = sum(session not in place for session in sessions)
    if outside:
        raise StepError(
            f"the clips of {VIEW} hold {outside} segments of sessions outside the pilot's"
            " labelled participants"
        )
    without = len(set(place) - set(sessions))
    if without:
        raise StepError(f"{without} labelled participants have no segment in the clips of {VIEW}")
    rows = {str(row.segment): row for row in clips.itertuples(index=False)}
    check_words(parts, rows, segments, settings.words)
    turns = read_turns(job, sorted(place))
    try:
        snapshot = local_snapshot(job.affect, workspace.hf_home)
    except FileNotFoundError:
        raise StepError(
            f"the affect model ({job.affect.repo_id} at {job.affect.revision[:8]}) is not in the"
            " workspace: fetch it on a login node with scripts/fetch_models.py"
            f" {MODELS.as_posix()}"
        ) from None
    inputs = Inputs(
        segments,
        np.array([place[session] for session in sessions], dtype=np.int64),
        rows,
        part_words(words, parts),
        turns,
        snapshot,
    )
    job.info["inputs"].update(
        segments=dict(pin),
        clips={VIEW: dict(config["view_runs"][VIEW])},
        affect=snapshot_record(job.affect, snapshot),
    )
    without_interviewer = sum(not len(found.interviewer) for found in turns.values())
    job.results["counts"].update(
        segments=len(segments),
        parts=len(parts),
        sessions_without_interviewer_turns=without_interviewer,
    )
    job.save()
    print(
        f"pins: {len(segments):,} segments of {len(place)} participants, each of"
        f" {settings.words} words, in {len(parts):,} parts; turn times of every participant,"
        f" {without_interviewer} of them without interviewer turns; the affect model"
        f" {job.affect.repo_id} at {job.affect.revision[:8]}"
    )
    return inputs


# Stage 5: the affect model ----------------------------------------------------------------------


def set_threads(threads: int) -> int:
    """Give PyTorch the job's CPUs for the affect model; return the threads it then uses."""
    import torch

    torch.set_num_threads(threads)
    return int(torch.get_num_threads())


def load_affect(job: Job, inputs: Inputs) -> Affect:
    """Stage 5: the affect model, loaded offline; its ratings of silence before any clip."""
    began = time.monotonic()
    threads = set_threads(job.threads)
    affect = Wav2Vec2Affect.load(inputs.snapshot)
    settings = job.settings
    found = check_silence(
        affect, settings.silence_seconds, settings.silence_ratings, settings.silence_tolerance
    )
    job.results["affect"] = {
        "silence_ratings": dict(zip(RATINGS, (float(value) for value in found), strict=True)),
        "torch_threads": threads,
    }
    job.stage("affect_model", began)
    shown = ", ".join(
        f"{name} {value:.4f}" for name, value in zip(RATINGS, found.tolist(), strict=True)
    )
    print(
        f"affect model: every weight loaded from its file; {settings.silence_seconds:g} s of"
        f" silence rated {shown}, each within {settings.silence_tolerance:g} of its published"
        " value"
    )
    return affect


# Stage 6: the clips -----------------------------------------------------------------------------


@dataclass
class ClipMeasures:
    """Every segment's measures of its x0 clip, and what was left out of them.

    Attributes:
        egemaps: The 88 eGeMAPS measures of each segment, shape (segments, 88); NaN where
            no part has a value.
        rate: Each segment's speech rate; NaN where it has none.
        pauses: Each segment's pause ratio; NaN where it has none.
        level: Each segment's stored level in dBFS; NaN where its parts are silent.
        ratings: The affect model's three ratings of each clip, shape (segments, 3).
        pause_lengths: Each segment's pauses, in seconds.
        short: Parts under the shortest length that opensmile measures.
        unmeasured: Parts that opensmile could not measure.
        overlaps: Pairs of consecutive words of a part that overlap: no gap.
    """

    egemaps: np.ndarray
    rate: np.ndarray
    pauses: np.ndarray
    level: np.ndarray
    ratings: np.ndarray
    pause_lengths: list[np.ndarray]
    short: int
    unmeasured: int
    overlaps: int


def measure_clips(job: Job, inputs: Inputs, affect: Affect, state: Progress) -> ClipMeasures:
    """Stage 6: every x0 clip read once and measured: opensmile, word times and the affect model."""
    began = time.monotonic()
    extractor = Smile.load()
    run_dir = job.workspace.resolve(job.config["view_runs"][VIEW]["run"])
    total = len(inputs.segments)
    egemaps = np.full((total, len(FUNCTIONAL_NAMES)), np.nan)
    rate, pauses, level = (np.full(total, np.nan) for _ in range(3))
    ratings = np.full((total, len(RATINGS)), np.nan)
    lengths: list[np.ndarray] = []
    short = unmeasured = overlaps = 0
    seconds = {"opensmile": 0.0, "affect": 0.0}
    for index, segment in enumerate(inputs.segments):
        state.segment = segment
        clip = read_view_clip(run_dir, inputs.clips[segment])
        clock = time.monotonic()
        found = segment_targets(
            clip.samples,
            clip.part_starts,
            clip.part_ends,
            inputs.words[segment],
            extractor,
            job.targets,
            segment=segment,
        )
        seconds["opensmile"] += time.monotonic() - clock
        egemaps[index] = found.measures.to_numpy(dtype=np.float64)
        rate[index], pauses[index] = found.values[RATE], found.values[PAUSES]
        level[index] = found.values[LOUDNESS]
        short += found.short
        unmeasured += found.unmeasured
        overlaps += found.overlaps
        lengths.append(pause_lengths(inputs.words[segment], job.settings.pause_min_ms))
        clock = time.monotonic()
        ratings[index] = affect.ratings(clip.audio)
        seconds["affect"] += time.monotonic() - clock
        done = index + 1
        if done % PROGRESS_EVERY == 0 and done < total:
            check_time(job, done, total, time.monotonic() - began)
    state.segment = None
    del extractor
    found_pauses = sum(len(values) for values in lengths)
    job.results["clips"] = {
        "parts_short": short,
        "parts_unmeasured": unmeasured,
        "word_overlaps": overlaps,
        "segments_without_any_measure": int(np.isnan(egemaps).all(axis=1).sum()),
        "segments_without_a_speech_rate": int(np.isnan(rate).sum()),
        "segments_without_a_level": int(np.isnan(level).sum()),
        "pauses": found_pauses,
        "opensmile_minutes": round(seconds["opensmile"] / 60, 2),
        "affect_minutes": round(seconds["affect"] / 60, 2),
        "affect_seconds_per_clip": round(seconds["affect"] / total, 4),
    }
    minutes = job.stage("clips", began)
    print(
        f"clips: {total:,} segments of {VIEW} measured in {minutes:.1f} min (opensmile"
        f" {seconds['opensmile'] / 60:.1f}, the affect model {seconds['affect'] / 60:.1f}); the"
        f" 88 measures on copies at RMS {job.targets.level_rms}; parts left out of them:"
        f" {short} under {job.targets.min_samples} samples, {unmeasured} that opensmile could"
        f" not measure; consecutive words that overlap: {overlaps}; pauses of at least"
        f" {job.settings.pause_min_ms} ms: {found_pauses:,}"
    )
    return ClipMeasures(egemaps, rate, pauses, level, ratings, lengths, short, unmeasured, overlaps)


# Stage 7: the participants' numbers ------------------------------------------------------------


def grouped(values: Sequence[np.ndarray] | np.ndarray, owners: np.ndarray, count: int) -> list[Any]:
    """Each participant's items of a per-segment sequence, in segment order."""
    found: list[list[Any]] = [[] for _ in range(count)]
    for owner, value in zip(owners.tolist(), values, strict=True):
        found[owner].append(value)
    return found


def participant_numbers(job: Job, people: People, inputs: Inputs, clips: ClipMeasures) -> Measures:
    """Stage 7: each participant's numbers by group, from their segments and their turns."""
    began = time.monotonic()
    count = len(people.labels)
    owners = inputs.owners
    sessions = [int(session) for session in people.labels.index]
    delays: list[np.ndarray] = []
    gaps: list[np.ndarray] = []
    for session in sessions:
        own_delays, own_gaps = turn_measures(inputs.turns[session])
        delays.append(own_delays)
        gaps.append(own_gaps)
    per_measure: dict[str, list[np.ndarray]] = {
        RATE: [np.asarray(values) for values in grouped(clips.rate, owners, count)],
        PAUSES: [np.asarray(values) for values in grouped(clips.pauses, owners, count)],
        PAUSE_LENGTH: [
            np.concatenate(values) for values in grouped(clips.pause_lengths, owners, count)
        ],
        REPLY_DELAY: delays,
        OWN_GAP: gaps,
    }
    finite = {
        name: [values[np.isfinite(values)] for values in found]
        for name, found in per_measure.items()
    }
    timing_in = np.array(
        [
            np.concatenate([summary(finite[name][place]) for name in (RATE, PAUSES, PAUSE_LENGTH)])
            for place in range(count)
        ]
    )
    timing_out = np.array(
        [
            np.concatenate([summary(finite[name][place]) for name in (REPLY_DELAY, OWN_GAP)])
            for place in range(count)
        ]
    )
    ratings = grouped(clips.ratings, owners, count)
    affect = np.array(
        [
            np.column_stack([np.mean(found, axis=0), np.std(found, axis=0)]).ravel()
            for found in ratings
        ]
    )
    levels = [np.asarray(values) for values in grouped(clips.level, owners, count)]
    level = np.array(
        [
            [values[np.isfinite(values)].mean(), values[np.isfinite(values)].std()]
            if np.isfinite(values).any()
            else [np.nan, np.nan]
            for values in levels
        ]
    )
    measures = Measures(
        {
            EGEMAPS: participant_means(clips.egemaps, owners, count),
            AFFECT: affect,
            TIMING_IN: timing_in,
            TIMING_OUT: timing_out,
            LEVEL: level,
            GENDER: people.female.astype(np.float64)[:, None],
        }
    )
    job.results["timing"] = {
        name: {
            "values": int(sum(len(values) for values in found)),
            "participants_without_a_value": int(sum(not len(values) for values in found)),
        }
        for name, found in finite.items()
    }
    job.results["missing"] = {
        group: {
            "values": int(np.isnan(matrix).sum()),
            "participants": int(np.isnan(matrix).any(axis=1).sum()),
        }
        for group, matrix in measures.groups.items()
    }
    job.stage("participants", began)
    shown = "; ".join(
        f"{name} {record['values']:,} values, {record['participants_without_a_value']} without"
        for name, record in job.results["timing"].items()
    )
    print(f"timing measures (values in all, participants without a value): {shown}")
    missing = "; ".join(
        f"{group} {record['values']} numbers of {record['participants']}"
        for group, record in job.results["missing"].items()
    )
    print(
        "missing numbers, each filled with the training participants' mean in every fold-run"
        f" (numbers, of how many participants): {missing}"
    )
    return measures


# Stage 8: the models ----------------------------------------------------------------------------


@dataclass
class Row:
    """One row of the table: a model or a paired difference, with its numbers.

    Attributes:
        name: The row of ``voicemodel.ROWS``, or the first minus the second of two.
        kind: ``MODEL`` or ``DIFFERENCE``.
        measures: The numbers that the model reads per participant, or "not applicable".
        folds: The AUROC, or the difference, in each fold-run, round by round and fold by
            fold, exact.
        rounds: The round of each fold-run, in the same order.
        resampled: The mean over the fold-runs in each resample, shape (R,).
        dropped: The most numbers dropped in a fold-run, or "not applicable".
        filled: The values and the participants filled, or "not applicable" for both.
    """

    name: str
    kind: str
    measures: Any
    folds: list[Fraction]
    rounds: list[int]
    resampled: np.ndarray
    dropped: Any
    filled: tuple[Any, Any]

    def mean(self, round_number: int | None = None) -> Fraction:
        """The mean over all fold-runs, or over those of one round, exact."""
        chosen = [
            value
            for value, own in zip(self.folds, self.rounds, strict=True)
            if round_number is None or own == round_number
        ]
        return sum(chosen, Fraction(0)) / len(chosen)


def model_row(name: str, matrix: np.ndarray, runs: Sequence[FoldRun], counts: np.ndarray) -> Row:
    """A model's row: every fold-run's AUROC, exact, and the mean in each resample."""
    folds = [fold_auroc(run.scores, run.truth) for run in runs]
    if sum(folds, Fraction(0)) / len(folds) != mean_auroc(runs):
        raise StepError(f"the mean AUROC of {name} does not equal the mean of its fold AUROCs")
    return Row(
        name,
        MODEL,
        row_size(name),
        folds,
        [run.round for run in runs],
        resampled_means(runs, counts),
        max(run.dropped for run in runs),
        (int(np.isnan(matrix).sum()), int(np.isnan(matrix).any(axis=1).sum())),
    )


def difference(first: Row, second: Row) -> Row:
    """The paired difference of two models, on the same fold-runs and the same draws."""
    if first.rounds != second.rounds:
        raise StepError("two rows of a difference do not hold the same fold-runs")
    return Row(
        f"{first.name}{MINUS}{second.name}",
        DIFFERENCE,
        NOT_APPLICABLE,
        [a - b for a, b in zip(first.folds, second.folds, strict=True)],
        list(first.rounds),
        first.resampled - second.resampled,
        NOT_APPLICABLE,
        (NOT_APPLICABLE, NOT_APPLICABLE),
    )


def fit_rows(job: Job, people: People, measures: Measures, counts: np.ndarray) -> list[Row]:
    """Stage 8: the fixed classifier of every row on every fold-run, and every number."""
    began = time.monotonic()
    settings = job.settings
    labels = people.labels.to_numpy(dtype=np.int64)
    models: dict[str, Row] = {}
    for name in ROWS:
        matrix = measures.matrix(name)
        runs = fold_runs(matrix, labels, people.folds, settings.c, settings.max_iter, name)
        models[name] = model_row(name, matrix, runs, counts)
    rows = list(models.values())
    rows += [difference(models[first], models[second]) for first, second in settings.differences]
    minutes = job.stage("models", began)
    print(
        f"models: {len(models)} rows fitted on {job.results['counts']['fold_runs']} fold-runs"
        f" each, with their {len(counts):,} resamples and {len(settings.differences)} paired"
        f" differences: {minutes:.1f} min"
    )
    return rows


def read_rows(job: Job, rows: Sequence[Row]) -> dict[str, Any]:
    """The bands of the two rows that are read, and the reading that they give."""
    settings = job.settings
    by_name = {row.name: row for row in rows}
    bounds = (settings.as_reported_at_least, settings.not_seen_below)
    record: dict[str, Any] = {}
    for name in READ:
        mean = by_name[name].mean()
        record[name] = {
            "mean": float(mean),
            "exact": f"{mean.numerator}/{mean.denominator}",
            "band": band(mean, settings),
            "printed": printed(mean, bounds),
        }
    record["statement"] = reading(record[ALL]["band"], record[CLIPS]["band"])
    record["bounds"] = {
        "as_reported_at_least": float(settings.as_reported_at_least),
        "not_seen_below": float(settings.not_seen_below),
    }
    return record


# Stage 9: the table -----------------------------------------------------------------------------


def fold_columns(people: People) -> list[tuple[int, int]]:
    """The fold-runs in the table's order: round by round, fold by fold."""
    return [
        (number, fold)
        for number in sorted(people.folds)
        for fold in sorted(set(people.folds[number].tolist()))
    ]


def table_of(
    rows: Sequence[Row], people: People, settings: VoiceModelSettings, read: Mapping[str, Any]
) -> pd.DataFrame:
    """voice_model.csv: one row per model or difference; a cell that cannot exist says so."""
    names = fold_columns(people)
    records = []
    for row in rows:
        cells: dict[str, Any] = {"model": row.name, "kind": row.kind, "measures": row.measures}
        cells.update(
            {
                f"round_{number}_fold_{fold}": float(value)
                for (number, fold), value in zip(names, row.folds, strict=True)
            }
        )
        for number in sorted(people.folds):
            cells[f"round_{number}"] = float(row.mean(number))
        cells["mean"] = float(row.mean())
        for level in settings.levels:
            low, high = interval(row.resampled, level)
            cells[f"low_{level_name(level)}"] = low
            cells[f"high_{level_name(level)}"] = high
        cells["se"] = standard_error(row.resampled) if row.kind == DIFFERENCE else SE_CELL
        cells["dropped_most"] = row.dropped
        cells["values_filled"], cells["participants_filled"] = row.filled
        own = read.get(row.name)
        cells["mean_exact"] = own["exact"] if own else NOT_APPLICABLE
        cells["band"] = own["band"] if own else NOT_APPLICABLE
        records.append(cells)
    return pd.DataFrame(records)


def print_rows(table: pd.DataFrame, settings: VoiceModelSettings, rounds: Sequence[int]) -> None:
    """Each row's mean, its rounds and its intervals, at 4 decimals."""
    for row in table.itertuples(index=False):
        ends = "; ".join(
            f"{level_name(level)}% interval {getattr(row, f'low_{level_name(level)}'):.4f} to"
            f" {getattr(row, f'high_{level_name(level)}'):.4f}"
            for level in settings.levels
        )
        by_round = ", ".join(
            f"round {number} {getattr(row, f'round_{number}'):.4f}" for number in rounds
        )
        what = "AUROC" if row.kind == MODEL else "difference of AUROCs"
        size = ""
        if row.kind == MODEL:
            size = f" ({row.measures} measure{'' if row.measures == 1 else 's'})"
        print(f"{row.model}{size}: {what} {row.mean:.4f} ({by_round}; {ends})")


def voice_model_job(state: Progress) -> None:
    """The job: stages 1 to 9."""
    job = start(state)  # 1
    people = read_people(job)  # 2
    counts = draw(job, people)  # 3
    inputs = read_pins(job, people)  # 4
    affect = load_affect(job, inputs)  # 5
    clips = measure_clips(job, inputs, affect, state)  # 6
    del affect
    measures = participant_numbers(job, people, inputs, clips)  # 7
    rows = fit_rows(job, people, measures, counts)  # 8
    read = read_rows(job, rows)
    table = table_of(rows, people, job.settings, read)  # 9
    print_rows(table, job.settings, sorted(people.folds))
    for name in READ:
        print(f"reading: {name} has a mean AUROC of {read[name]['printed']}: {read[name]['band']}")
    print(f"reading: {read['statement']}")
    limits = [line.format(participants=len(people.labels)) for line in LIMITS]
    for line in limits:
        print(line)
    job.results["rows"] = len(table)
    job.results["reading"] = read
    job.results["limits"] = limits
    job.info["outputs"][TABLE] = write_table(table, job.run_dir / TABLE)
    minutes = (time.monotonic() - job.started) / 60
    job.info.update(status="done", finished_utc=utc_now(), minutes=round(minutes, 2))
    job.save()
    print(f"table: {TABLE} ({len(table)} rows) in {job.relative}")
    print(f"done in {minutes:.1f} min")


def main() -> None:
    os.umask(0o077)
    sys.unraisablehook = quiet_unraisable  # a finaliser's message could hold anything
    progress = Progress()
    try:
        voice_model_job(progress)
        return
    except BaseException as caught:
        error = caught  # reported below, outside this clause, so that nothing chains to it
    with contextlib.suppress(BaseException):  # nothing here may print the error's message
        failure = record_failure(error, progress)
        print(failure.line)
        if failure.frames is not None:  # no errors.log holds them: frames and types only
            print(failure.frames, end="", file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
