"""Exploratory, not fixed in advance: does Voxtral's encoder pass the voice on? (CPU jobs).

Asked for on 2026-12-05, after the pilot's follow-up checks: the voice carries the label in
the pilot's clips (the voice model: 0.6958 with the 109 measures in the clips, 0.7278 with the
6 affect measures), yet neither the untrained model nor any trained arm loses anything when
the voice is swapped for a synthetic one (the x0-against-x1 test). This asks the link between
the two: does the frozen audio encoder's output, which the language model receives through a
small adapter, hold depression-relevant information from the voice at all, beyond the words?

Design. Each of the 5,883 segments has a pinned encoder output of its original clip (x0) and
of its re-voiced clip (x1: the same words, read by a synthetic voice of the same gender). Each
output is pooled over the vectors inside the clip's parts, as the step-12b probe pools it (the
mean and the population SD of each of the 1,280 numbers: 2,560 features). Ridge maps, fitted
only on the training participants and cross-fitted so that no segment is predicted by a map
that saw its participant, take out of x0's features what x1's features predict: the words.
What is left is the voice part (with the rhythm and the fillers, which x1 lacks).
  A. Label probes (logistic regression, the penalty chosen inside each training set, the
     probe's grid) on the participant means, on the pilot's 10 fold-runs (rounds 1 and 2):
     probe_x0 and probe_x1 on the pooled outputs; voice_only_x0, the PRIMARY number, on x0's
     residuals after x1's prediction, centred within gender; leak_control_x1, the mirror (x1's
     residuals after x0's prediction), a check for word information that the residuals keep.
     It leans low: x1's synthetic voices are balanced against the label over all participants
     but not within the folds, so a probe that sees them learns each training set's tilt,
     which its test fold reverses (the reference row ref_tts_voice shows the size of this
     pull on the pinned folds).
  B. The voice model's strongest measures, the affect model's three ratings of each x0 clip,
     rebuilt from the encoder output of x0 and of x1 by the same cross-fitted maps, then the
     voice model's fixed classifier on each participant's mean and SD of the rebuilt ratings.
References, computed here: gender alone and the real affect measures (the voice model's own
rows, which must come out again), and, reported only, the x1 voice alone (ref_tts_voice).

The bar, fixed and posted before any number existed (2026-12-05), as the code applies it:
  Main number: voice_only_x0, the mean AUROC over the 10 fold-runs, compared exactly.
  - 0.60 or more: "yes: the encoder passes depression-relevant voice information on"
  - 0.55 or less: "no sign that the encoder passes depression-relevant voice information on"
  - in between: "unclear"
  - If probe_x0's round 1 misses the step-12b probe by more than 0.02 (check P "failed"), the
    main number is "not readable: the x0 features do not reproduce the step 12b probe"; this
    comes first. Otherwise, if leak_control_x1 reaches 0.60, it is "not readable: the
    word-leak control reaches 0.60".
  Second check: D = rebuilt_affect_x0 minus rebuilt_affect_x1. +0.03 or more: "the encoder
  carries the affect signal's depression information beyond the words"; -0.03 or less: "the
  words-only version does better"; otherwise "no visible difference".
  Verdict: main "yes" gives YES; main "no sign" with D of +0.03 or more gives MIXED; main "no
  sign" otherwise gives NO; "unclear" gives UNCLEAR and "not readable" gives NOT READABLE,
  each with the second check's reading. Every other row is reported only. Read on point
  estimates; 80% and 95% intervals from 10,000 draws beside.
Built-in checks: the kept x0 vectors (in all, fewest, most), gender alone (0.5599) and the
real affect measures (0.7278, within 0.002) must come out as before, or the job stops before
any probe; probe_x0's round 1 is "exact", "close" (its mean within 0.02 of step 12b's 0.6600:
still read) or "failed" (the main number is not read).

Limits: a linear probe on pooled outputs is a lower bound, as the language model reads every
vector, so a "no" is weaker than a "yes"; the adapter between the encoder and the language
model is not probed; x1 differs from x0 in more than the voice (no fillers, its own timing),
so "the voice" here is voice, rhythm and fillers together, and recording conditions count as
voice too; the residual maps are linear, so word information that one version cannot
linearly explain in the other can stay; x1's synthetic voices are balanced against the label
but not within the pinned folds, so the rows that see them (probe_x1, leak_control_x1,
rebuilt_affect_x1) lean below 0.5: the leak check is lenient, and probe_x0 minus probe_x1 and
the second check lean upward; 189 participants and wide intervals; exploratory, chosen after
many looks at the data.

Per-segment ratings and features stay in $LBW_WORKSPACE/derived/encoder_voice/prep/; the job
prints and writes aggregates only. Each prep part records PREP_VERSION; the analysis takes
parts of this version only (change it whenever the prep's numbers would change), and a prep
task never replaces a part that is not whole: such a part is moved aside by hand, with the
user's OK.

Usage, on OMNI from a clean checkout of the branch exp/encoder-voice-probe:
    srun ... python scripts/explore_encoder_voice.py dry                (3 segments, writes nothing)
    scripts/slurm/submit.sh --output=$LBW_WORKSPACE/logs/slurm/%x-%A_%a.log \\
        explore_encoder_voice_prep                                      (CPU array: 8 tasks)
    scripts/slurm/submit.sh --dependency=afterok:<array id> explore_encoder_voice_analyse
"""

import contextlib
import hashlib
import io
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from listening_beyond_words.cache import PinnedCache, pinned_cache, read_file
from listening_beyond_words.clips import load_pinned_labels, load_pinned_partitions, read_view_clip
from listening_beyond_words.config import read_settings
from listening_beyond_words.evaluation import (
    checked_labels,
    draw_counts,
    draws_sha256,
    interval,
    standard_error,
)
from listening_beyond_words.labels import GENDERS
from listening_beyond_words.models import load_pins, local_snapshot
from listening_beyond_words.probe import (
    Choice,
    ConvergenceError,
    ProbeSettings,
    bounds_of,
    fit_logistic,
    fit_ridge,
    fold_r2,
    inner_choice,
    kept_vectors,
    logistic_folds,
    participant_means,
    pooled,
    resampled_auroc,
    resampled_r2,
)
from listening_beyond_words.reports import write_table
from listening_beyond_words.revoice import assign_voices
from listening_beyond_words.runinfo import (
    Progress,
    StepError,
    item_seed,
    quiet_unraisable,
    record_failure,
    stop_on_sigterm,
    utc_now,
    write_json,
)
from listening_beyond_words.settings import Workspace, get_workspace
from listening_beyond_words.voicecheck import FEMALE
from listening_beyond_words.voicemodel import (
    RATINGS,
    FoldRun,
    VoiceModelSettings,
    Wav2Vec2Affect,
    check_silence,
    fit_fixed,
    fold_auroc,
    fold_runs,
    resampled_means,
)
from listening_beyond_words.voicemodel import ConvergenceError as FixedConvergenceError

CONFIG = Path("configs/pilot/data.yaml")
PROBE = Path("configs/pilot/probe.yaml")
VOICE = Path("configs/pilot/voice_model.yaml")
MODELS = Path("configs/pilot/models.yaml")
FOLLOWUP_MODELS = Path("configs/pilot/models_followup.yaml")
STEP = "explore_encoder_voice"
FOLDER = "encoder_voice"  # derived/encoder_voice/
PREP = "prep"  # derived/encoder_voice/prep/part-<task>.npz and .json
TABLE = "encoder_voice.csv"
VIEWS = ("x0", "x1")
TASKS = 8  # the prep array's tasks: np.array_split of the sorted segments
ROUNDS = (1, 2)  # the 10 fold-runs of both rounds
PREP_VERSION = 1  # what the prep's numbers are; a part without the field is of version 1
PROGRESS_EVERY = 100  # segments between two progress lines of a prep task
DRY_SEGMENTS = 3
SEED, RESAMPLES, LEVELS = 116, 10_000, (0.8, 0.95)  # seed 116: no other step uses it
USAGE = "usage: explore_encoder_voice.py prep <task 0-7> | dry | analyse"
NOTE = (
    "exploratory, not fixed in advance (asked for on 2026-12-05): does the encoder pass the"
    " voice on; the bar was posted before any number existed"
)

# The bar (posted before any number existed); compared exactly, as fractions.
YES_AT = Fraction(3, 5)  # voice_only_x0 at least this: yes
NO_AT = Fraction(11, 20)  # voice_only_x0 at most this: no sign
LEAK_AT = Fraction(3, 5)  # leak_control_x1 at least this: the main number is not read
VISIBLE = Fraction(3, 100)  # the second check's step, the pilot's own threshold

# Reference values: step 12b (reports/pilot/probe.csv; run 12633359) and step 15
# (reports/pilot/voice_model.csv; run 12703323).
# Kept x0 vectors in all (mean 688.1373448920618), fewest and most, as step 12b's run.json
# records them; the first analysis (job 12709093) passed this check.
KEPT_X0 = (4_048_312, 320, 1_841)
GENDER_FOLDS = (
    0.569023569023569,
    0.5505050505050505,
    0.5801282051282052,
    0.5384615384615384,
    0.5611888111888111,
) * 2  # the same five values in both rounds
GENDER_MEAN = 0.5598614348614349
AFFECT_FOLDS = (
    0.7171717171717171,
    0.5723905723905723,
    0.7211538461538461,
    0.9102564102564102,
    0.7517482517482518,
    0.8047138047138047,
    0.6363636363636364,
    0.6506410256410257,
    0.8493589743589743,
    0.6643356643356644,
)
AFFECT_MEAN = 0.7278133903133903
AFFECT_TOLERANCE = 0.002  # the ratings are computed again; a larger gap stops the job
PROBE_FOLDS = (
    0.6868686868686869,
    0.696969696969697,
    0.5256410256410257,
    0.6666666666666666,
    0.7237762237762237,
)  # the step-12b label probe on x0, round 1's folds 1-5
PROBE_MEAN = 0.65998445998446
PROBE_CS = (0.01, 0.01, 0.001, 0.001, 0.01)
PROBE_CLOSE = 0.02  # round 1's mean within this: "close"; further: "failed"
EXACT = 1e-12
IN_CLIPS_109 = 0.6958268583268583  # the voice model's 109 measures in the clips: cited only

READ_YES = "yes: the encoder passes depression-relevant voice information on"
READ_NO = "no sign that the encoder passes depression-relevant voice information on"
READ_UNCLEAR = "unclear"
READ_LEAK = "not readable: the word-leak control reaches 0.60"
READ_BROKEN = "not readable: the x0 features do not reproduce the step 12b probe"
READ_BEYOND = "the encoder carries the affect signal's depression information beyond the words"
READ_WORDS = "the words-only version does better"
READ_NONE = "no visible difference"
REPORTED = "reported only"
SE_CELL = "not computed: differences only"
NOT_APPLICABLE = "not applicable"
LIMITS = (
    "a linear probe on pooled outputs is a lower bound, as the language model reads every"
    " vector, so a 'no' is weaker than a 'yes'",
    "the adapter between the encoder and the language model is not probed",
    "x1 differs from x0 in more than the voice (no fillers, its own timing): 'the voice' here is"
    " voice, rhythm and fillers together, and recording conditions count as voice too",
    "the residual maps are linear: word information that one version cannot linearly explain in"
    " the other can stay (the leak check looks for it)",
    "x1's synthetic voices are balanced against the label but not within the pinned folds, so the"
    " rows that see them (probe_x1, leak_control_x1, rebuilt_affect_x1) lean below 0.5: the leak"
    " check is lenient, and probe_x0 minus probe_x1 and the second check lean upward"
    " (ref_tts_voice shows the pull)",
    "189 participants and wide intervals; exploratory, chosen after many looks at the data",
)

PROGRESS = Progress()


def say(line: str) -> None:
    print(line, flush=True)


def utc_in(seconds: float) -> str:
    return (datetime.now(UTC) + timedelta(seconds=seconds)).strftime("%H:%M UTC")


# Inputs ------------------------------------------------------------------------------------


@dataclass
class People:
    """The pilot's participants, checked; every array in ascending session ID.

    Attributes:
        labels: Each participant's label, by session ID in ascending order.
        y: The labels as int64.
        female: Whether each participant is a woman.
        partitions: The pinned partitions (``session``, ``round``, ``fold``).
        folds: For each round, each participant's test fold.
        genders: Each participant's gender as the labels give it.
    """

    labels: pd.Series
    y: np.ndarray
    female: np.ndarray
    partitions: pd.DataFrame
    folds: dict[int, np.ndarray]
    genders: pd.Series


def load_people(workspace: Workspace, config: Mapping[str, Any]) -> People:
    """The checked labels with their PHQ-8 totals first, then gender and the partitions."""
    table = load_pinned_labels(workspace, dict(config), phq8_total=True)
    labels, _ = checked_labels(table)  # before anything else of the workspace is read
    genders = table["gender"].set_axis(table.index.astype(np.int64)).reindex(labels.index)
    unknown = int((~genders.isin(sorted(GENDERS))).sum())
    if unknown:
        raise StepError(f"{unknown} participants have a gender other than {sorted(GENDERS)}")
    partitions = load_pinned_partitions(workspace, dict(config))
    folds: dict[int, np.ndarray] = {}
    for number in ROUNDS:
        chosen = partitions[partitions["round"] == number].set_index("session")["fold"]
        found = chosen.reindex(labels.index)
        if not len(chosen) or found.isna().any() or len(chosen) != len(labels):
            raise StepError(f"round {number} of the pinned partitions does not hold the 189 once")
        folds[number] = found.to_numpy(dtype=np.int64)
    y = labels.to_numpy(dtype=np.int64)
    female = (genders == FEMALE).to_numpy(dtype=bool)
    return People(labels, y, female, partitions, folds, genders.astype(str))


def tts_second_voice(people: People, config: Mapping[str, Any]) -> np.ndarray:
    """Whether each participant's x1 clips use the second synthetic voice of their gender.

    By the x1 build's own rule (revoice.assign_voices with the pinned labels and the voices
    of data.yaml): within each gender, by PHQ-8 class and then ID, the voices in turn.
    """
    voices = {str(name): list(names) for name, names in config["views"]["x1"]["voices"].items()}
    frame = pd.DataFrame(
        {"label": people.y, "gender": people.genders.to_numpy()},
        index=pd.Index([int(session) for session in people.labels.index], dtype=np.int64),
    )
    chosen = assign_voices(frame, voices)
    return np.array(
        [
            float(chosen[int(session)] == voices[str(gender)][1])
            for session, gender in zip(frame.index, frame["gender"], strict=True)
        ]
    )


@dataclass
class Context:
    """The pinned caches of x0 and x1 with their clips' rows, checked against each other.

    Attributes:
        caches: The pinned cache of each view.
        width: The encoder's width W.
        segments: Every segment, ascending: the same in both views.
        cache_rows: Each view's cache manifest rows by segment.
        clip_rows: Each view's clip manifest rows by segment (the part bounds).
        sessions: Each segment's session, in the order of ``segments``.
    """

    caches: dict[str, PinnedCache]
    width: int
    segments: list[str]
    cache_rows: dict[str, dict[str, Any]]
    clip_rows: dict[str, dict[str, Any]]
    sessions: np.ndarray


def load_context(workspace: Workspace, config: Mapping[str, Any], people: People) -> Context:
    """The pinned caches of x0 and x1 (pins and checks of cache.pinned_cache)."""
    voxtral = load_pins(MODELS)["voxtral"]
    caches = {view: pinned_cache(workspace, config, view, voxtral) for view in VIEWS}
    widths = {
        view: cache.run.info.get("settings", {}).get("width") for view, cache in caches.items()
    }
    width = widths[VIEWS[0]]
    if (
        isinstance(width, bool)
        or not isinstance(width, int)
        or width < 1
        or any(value != width for value in widths.values())
    ):
        raise StepError(f"the cache runs of x0 and x1 do not record one encoder width: {widths}")
    cache_rows: dict[str, dict[str, Any]] = {}
    clip_rows: dict[str, dict[str, Any]] = {}
    for view, cache in caches.items():
        cache_rows[view] = {str(row.segment): row for row in cache.manifest.itertuples(index=False)}
        clip_rows[view] = {str(row.segment): row for row in cache.run.clips.itertuples(index=False)}
        if len(cache_rows[view]) != len(cache.manifest) or len(clip_rows[view]) != len(
            cache.run.clips
        ):
            raise StepError(f"the manifests of {view} hold a segment twice")
    segments = sorted(cache_rows[VIEWS[0]])
    if any(set(rows) != set(segments) for rows in (*cache_rows.values(), *clip_rows.values())):
        raise StepError("the caches and clips of x0 and x1 do not hold the same segments")
    sessions = np.array([int(cache_rows["x0"][segment].session) for segment in segments])
    for view in VIEWS:
        own = np.array([int(clip_rows[view][segment].session) for segment in segments])
        if not np.array_equal(own, sessions):
            raise StepError(f"the clips of {view} give some segments another session than x0")
    labelled = {int(session) for session in people.labels.index}
    outside = int(sum(int(session) not in labelled for session in sessions))
    if outside:
        raise StepError(f"{outside} segments belong to sessions outside the 189 participants")
    without = len(labelled - {int(session) for session in sessions})
    if without:
        raise StepError(f"{without} labelled participants have no segment in the caches")
    return Context(caches, int(width), segments, cache_rows, clip_rows, sessions)


def probe_settings() -> ProbeSettings:
    return ProbeSettings.from_config(read_settings(PROBE)[0])


def voice_settings() -> VoiceModelSettings:
    return VoiceModelSettings.from_config(read_settings(VOICE)[0])


def read_config() -> dict[str, Any]:
    return dict(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))


# Prep (CPU array): the affect ratings of x0 and the pooled outputs of x0 and x1 ---------------


def load_affect(workspace: Workspace, voice: VoiceModelSettings) -> tuple[Any, list[float], int]:
    """The affect model, offline, with the job's CPUs; it must rate silence as published."""
    import torch

    threads = int(os.environ.get("SLURM_CPUS_PER_TASK") or 1)
    torch.set_num_threads(threads)
    pin = load_pins(FOLLOWUP_MODELS)[voice.affect_pin]
    try:
        snapshot = local_snapshot(pin, workspace.hf_home)
    except FileNotFoundError:
        raise StepError(
            f"the affect model ({pin.repo_id} at {pin.revision[:8]}) is not in the workspace:"
            f" fetch it on a login node with scripts/fetch_models.py {FOLLOWUP_MODELS.as_posix()}"
        ) from None
    affect = Wav2Vec2Affect.load(snapshot)
    silence = check_silence(
        affect, voice.silence_seconds, voice.silence_ratings, voice.silence_tolerance
    )
    return affect, [float(value) for value in silence], int(torch.get_num_threads())


@dataclass
class Measured:
    """The prep's numbers of some segments, in the order given."""

    segments: list[str]
    ratings: np.ndarray
    features: dict[str, np.ndarray]
    kept: dict[str, np.ndarray]
    seconds: dict[str, float] = field(default_factory=dict)


def measure(
    workspace: Workspace,
    config: Mapping[str, Any],
    context: Context,
    segments: Sequence[str],
    affect: Any,
    report: Callable[[int, int, float], None] | None = None,
) -> Measured:
    """Each segment's ratings (x0 clip) and pooled encoder outputs (x0 and x1)."""
    x0_dir = workspace.resolve(config["view_runs"]["x0"]["run"])
    total = len(segments)
    ratings = np.full((total, len(RATINGS)), np.nan)
    features = {view: np.full((total, 2 * context.width), np.nan) for view in VIEWS}
    kept = {view: np.zeros(total, dtype=np.int64) for view in VIEWS}
    seconds = {"affect": 0.0, "pooling": 0.0}
    began = time.monotonic()
    for index, segment in enumerate(segments):
        PROGRESS.segment = segment
        clip = read_view_clip(x0_dir, context.clip_rows["x0"][segment])
        clock = time.monotonic()
        ratings[index] = affect.ratings(clip.audio)
        seconds["affect"] += time.monotonic() - clock
        clock = time.monotonic()
        for view in VIEWS:
            row = context.cache_rows[view][segment]
            output = read_file(
                Path(context.caches[view].run.folder) / str(row.file), row, context.width
            )
            starts, ends = bounds_of(context.clip_rows[view][segment])
            places = kept_vectors(starts, ends, int(row.chunks))
            features[view][index] = pooled(output.numpy(), places)
            kept[view][index] = len(places)
        seconds["pooling"] += time.monotonic() - clock
        if report is not None:
            report(index + 1, total, time.monotonic() - began)
    PROGRESS.segment = None
    bad = int((~np.isfinite(ratings)).any(axis=1).sum())
    bad += sum(int((~np.isfinite(matrix)).any(axis=1).sum()) for matrix in features.values())
    if bad:
        raise StepError(f"{bad} ratings or pooled outputs are not finite")
    return Measured(list(segments), ratings, features, kept, seconds)


def part_paths(workspace: Workspace, task: int) -> tuple[Path, Path]:
    folder = workspace.derived / FOLDER / PREP
    return folder / f"part-{task}.npz", folder / f"part-{task}.json"


def part_done(workspace: Workspace, task: int) -> bool:
    """Whether a task's part exists whole: its record says done and the npz matches it."""
    data_path, record_path = part_paths(workspace, task)
    if not (data_path.is_file() and record_path.is_file()):
        return False
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    return bool(
        record.get("status") == "done"
        and record.get("task") == task
        and record.get("tasks") == TASKS
        and record.get("prep_version", 1) == PREP_VERSION
        and record.get("npz_sha256") == digest
    )


def task_segments(context: Context, task: int) -> list[str]:
    return [str(segment) for segment in np.array_split(np.array(context.segments), TASKS)[task]]


def prep(task: int) -> None:
    """One task's slice of the segments: ratings and pooled outputs, saved in the workspace."""
    if not 0 <= task < TASKS:
        raise StepError(f"task {task} is none of the {TASKS} tasks")
    stop_on_sigterm()
    workspace, config = get_workspace(), read_config()
    people = load_people(workspace, config)
    context = load_context(workspace, config, people)
    data_path, record_path = part_paths(workspace, task)
    if part_done(workspace, task):
        say(f"{NOTE}\ntask {task}: its part is done already and matches its record; kept")
        return
    if data_path.exists() or record_path.exists():
        raise StepError(
            f"task {task}: its part exists but is not whole or is of another prep version; a job"
            " never replaces earlier output, so move it aside by hand (with the user's OK) first"
        )
    data_path.parent.mkdir(parents=True, exist_ok=True)
    segments = task_segments(context, task)
    affect, silence, threads = load_affect(workspace, voice_settings())
    say(
        f"{NOTE}\ntask {task} of {TASKS}: {len(segments):,} of {len(context.segments):,}"
        f" segments; encoder width {context.width}; affect model on {threads} threads, silence"
        f" rated {', '.join(f'{value:.6f}' for value in silence)}"
    )

    def report(done: int, total: int, elapsed: float) -> None:
        if done % PROGRESS_EVERY == 0 and done < total:
            say(
                f"{done:,} of {total:,} segments; projected end {utc_in(elapsed / done * (total - done))}"
            )

    found = measure(workspace, config, context, segments, affect, report)
    temporary = data_path.with_name(f".{data_path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.savez(
            handle,
            segments=np.array(found.segments, dtype=str),
            ratings=found.ratings,
            e0=found.features["x0"],
            e1=found.features["x1"],
            kept0=found.kept["x0"],
            kept1=found.kept["x1"],
        )
    temporary.replace(data_path)
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    kept = {
        view: {
            "sum": int(values.sum()),
            "min": int(values.min()),
            "max": int(values.max()),
        }
        for view, values in found.kept.items()
    }
    write_json(
        record_path,
        {
            "step": STEP,
            "mode": "prep",
            "status": "done",
            "task": task,
            "tasks": TASKS,
            "prep_version": PREP_VERSION,
            "segments": len(found.segments),
            "width": context.width,
            "kept": kept,
            "silence": silence,
            "threads": threads,
            "seconds": {name: round(value, 1) for name, value in found.seconds.items()},
            "npz_sha256": digest,
            "commit": os.environ.get("LBW_COMMIT"),
            "job": os.environ.get("SLURM_JOB_ID"),
            "finished_utc": utc_now(),
            "note": NOTE,
        },
    )
    say(
        f"task {task}: {len(found.segments):,} segments in"
        f" {sum(found.seconds.values()) / 60:.1f} min (affect {found.seconds['affect'] / 60:.1f},"
        f" pooling {found.seconds['pooling'] / 60:.1f}); kept vectors x0 {kept['x0']['sum']:,}, x1"
        f" {kept['x1']['sum']:,}; every number finite; part saved in the workspace"
    )


def dry() -> None:
    """The prep's whole path on a few segments of task 0's slice; writes nothing."""
    workspace, config = get_workspace(), read_config()
    people = load_people(workspace, config)
    rng = np.random.default_rng(item_seed(SEED, FOLDER, "bootstrap"))
    counts, redraws = draw_counts(people.labels, people.partitions, rng, 100)
    say(
        f"dry: {len(people.y)} participants ({int(people.y.sum())} positive, {int(people.female.sum())}"
        f" women); rounds {list(people.folds)}; 100 test draws, {redraws} drawn again"
    )
    context = load_context(workspace, config, people)
    segments = task_segments(context, 0)[:DRY_SEGMENTS]
    affect, silence, threads = load_affect(workspace, voice_settings())
    found = measure(workspace, config, context, segments, affect)
    kept_any = all(bool((values > 0).all()) for values in found.kept.values())
    say(
        f"dry: caches checked, {len(context.segments):,} segments, width {context.width};"
        f" affect on {threads} threads, silence {', '.join(f'{value:.6f}' for value in silence)};"
        f" {len(segments)} segments: ratings {found.ratings.shape}, features"
        f" {found.features['x0'].shape} and {found.features['x1'].shape}, all finite; kept vectors"
        f" in every segment of both views: {'yes' if kept_any else 'no'}; seconds per segment:"
        f" affect {found.seconds['affect'] / len(segments):.2f}, pooling"
        f" {found.seconds['pooling'] / len(segments):.2f}; draws {counts.shape}"
    )


# The analysis core (arrays only; no workspace) ---------------------------------------------


@dataclass
class Arrays:
    """Everything the analysis reads, one row per segment or participant.

    Attributes:
        e0: x0's pooled encoder outputs, shape (S, p).
        e1: x1's pooled encoder outputs, shape (S, p).
        ratings: The affect ratings of each x0 clip, shape (S, 3).
        owner: Each segment's participant, as a place 0 to P - 1, shape (S,).
        y: Each participant's label, shape (P,).
        female: Whether each participant is a woman, shape (P,).
        folds: For each round, each participant's test fold, shape (P,).
        tts: Whether each participant's x1 clips use the second synthetic voice of their
            gender, shape (P,); None leaves out the reference row ref_tts_voice.
    """

    e0: np.ndarray
    e1: np.ndarray
    ratings: np.ndarray
    owner: np.ndarray
    y: np.ndarray
    female: np.ndarray
    folds: dict[int, np.ndarray]
    tts: np.ndarray | None = None


@dataclass(frozen=True)
class Settings:
    """The grids and the fixed classifier's settings."""

    alphas: tuple[float, ...]
    cs: tuple[float, ...]
    max_iter: int
    c_fixed: float
    max_iter_fixed: int


@dataclass(frozen=True)
class CrossFit:
    """A cross-fitted ridge map in one fold-run.

    Attributes:
        train_rows: The training segments, ascending.
        test_rows: The test segments, ascending.
        train_pred: Each training segment's prediction by the map fitted without its inner
            fold, at each target's chosen penalty, shape (len(train_rows), q).
        test_pred: The test segments' predictions by the map fitted on all training
            segments, at the same penalties, shape (len(test_rows), q).
        chosen: Each target's penalty, as a place in the grid, shape (q,).
    """

    train_rows: np.ndarray
    test_rows: np.ndarray
    train_pred: np.ndarray
    test_pred: np.ndarray
    chosen: np.ndarray


def at_chosen(predicted: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    """Each target's predictions at its chosen penalty: (A, m, q) and (q,) to (m, q)."""
    return np.asarray(predicted[chosen, :, np.arange(predicted.shape[2])].T)


def crossfit(
    features: np.ndarray,
    targets: np.ndarray,
    seg_fold: np.ndarray,
    outer: int,
    alphas: Sequence[float],
) -> CrossFit:
    """Ridge maps from features to targets, cross-fitted inside one fold-run's training set.

    Each inner fold of the training segments is predicted by a map fitted on the other
    inner folds (probe.fit_ridge, every penalty of the grid at once); each target's penalty
    is the one with the best mean inner R² (probe.fold_r2), a tie going to the larger
    penalty; the test segments are predicted by the map fitted on all training segments.
    """
    train = seg_fold != outer
    test = seg_fold == outer
    train_rows, test_rows = np.flatnonzero(train), np.flatnonzero(test)
    inner = sorted(set(seg_fold[train].tolist()))
    if len(inner) < 2 or not len(test_rows):
        raise StepError(f"fold {outer}: a cross-fit needs a test fold and two inner folds")
    count = targets.shape[1]
    scores = np.empty((len(inner), len(alphas), count))
    held: dict[int, np.ndarray] = {}
    for place, fold in enumerate(inner):
        fit_rows = train & (seg_fold != fold)
        check_rows = seg_fold == fold
        predicted = fit_ridge(features[fit_rows], targets[fit_rows], alphas).predict(
            features[check_rows]
        )
        scores[place] = fold_r2(targets[check_rows].T, predicted.transpose(0, 2, 1))
        held[fold] = predicted
    means = scores.mean(axis=0)
    tied = means == means.max(axis=0)
    chosen = len(alphas) - 1 - np.argmax(tied[::-1], axis=0)  # the last tie: the larger penalty
    train_pred = np.empty((len(train_rows), count))
    position = np.full(len(seg_fold), -1, dtype=np.int64)
    position[train_rows] = np.arange(len(train_rows))
    for fold, predicted in held.items():
        train_pred[position[np.flatnonzero(seg_fold == fold)]] = at_chosen(predicted, chosen)
    del held
    final = fit_ridge(features[train], targets[train], alphas).predict(features[test])
    return CrossFit(train_rows, test_rows, train_pred, at_chosen(final, chosen), chosen)


def group_means(values: np.ndarray, owners: np.ndarray, places: np.ndarray) -> np.ndarray:
    """Each participant's mean over their rows, in the order of ``places`` (ascending)."""
    means = pd.DataFrame(values).groupby(owners, sort=True).mean()
    if list(means.index) != [int(place) for place in places]:
        raise StepError("the rows of a fold-run do not hold exactly its participants")
    return means.to_numpy(dtype=np.float64)


def mean_and_sd(values: np.ndarray, owners: np.ndarray, places: np.ndarray) -> np.ndarray:
    """Each participant's mean and population SD of each column, side by side per column.

    The order of the voice model's affect measures: [mean 1, SD 1, mean 2, SD 2, ...]
    (fit_voice_model.participant_numbers).
    """
    rows = []
    for place in places:
        found = values[owners == place]
        if not len(found):
            raise StepError("a participant of a fold-run has no segment")
        rows.append(np.column_stack([np.mean(found, axis=0), np.std(found, axis=0)]).ravel())
    return np.array(rows, dtype=np.float64)


def gender_centred(
    train: np.ndarray, test: np.ndarray, female_train: np.ndarray, female_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Take each gender's mean over the training participants off both sets."""
    train, test = train.copy(), test.copy()
    for flag in (True, False):
        own = female_train == flag
        if not own.any():
            raise StepError("a gender has no training participant, so no training mean")
        centre = train[own].mean(axis=0)
        train[own] -= centre
        test[female_test == flag] -= centre
    return train, test


def auroc_of(scores: np.ndarray, labels: np.ndarray) -> float:
    """A fold's AUROC, ties one half, as the probe's inner choice reads it."""
    once = np.ones((1, len(scores)), dtype=np.int64)
    return float(resampled_auroc(scores, labels, once)[0])


def label_probe(
    train_x: np.ndarray,
    train_y: np.ndarray,
    inner_of: np.ndarray,
    test_x: np.ndarray,
    settings: Settings,
    what: str,
) -> tuple[np.ndarray, Choice]:
    """The probe's logistic regression with C chosen inside the training set (probe.logistic_folds' rule)."""
    inner = sorted(set(inner_of.tolist()))
    scores = np.full((len(inner), len(settings.cs)), np.nan)
    for place, held in enumerate(inner):
        fit_rows, check_rows = inner_of != held, inner_of == held
        for column, c in enumerate(settings.cs):
            try:
                model = fit_logistic(train_x[fit_rows], train_y[fit_rows], c, settings.max_iter)
            except ConvergenceError:
                continue
            scores[place, column] = auroc_of(model.scores(train_x[check_rows]), train_y[check_rows])
    choice = inner_choice(scores, settings.cs, stronger_last=False)
    try:
        final = fit_logistic(train_x, train_y, choice.value, settings.max_iter)
    except ConvergenceError:
        raise StepError(
            f"{what}: the final fit did not converge in {settings.max_iter} iterations at C"
            f" {choice.value:g}, so the job stops"
        ) from None
    return final.scores(test_x), choice


@dataclass
class Core:
    """The analysis core's results: fold-runs, R² and what each fit chose."""

    runs: dict[str, list[FoldRun]] = field(default_factory=dict)
    r2: dict[str, list[tuple[float, np.ndarray]]] = field(default_factory=dict)
    choices: dict[str, list[float]] = field(default_factory=dict)
    map_r2: dict[str, list[float]] = field(default_factory=dict)
    alphas_chosen: dict[str, dict[str, list[int]]] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)


def references(arrays: Arrays, settings: Settings) -> dict[str, list[FoldRun]]:
    """Gender alone and the real affect measures, with the voice model's fixed classifier."""
    places = np.arange(len(arrays.y))
    gender = arrays.female.astype(np.float64)[:, None]
    affect = mean_and_sd(arrays.ratings, arrays.owner, places)
    found = {
        "ref_gender": fold_runs(
            gender,
            arrays.y,
            arrays.folds,
            settings.c_fixed,
            settings.max_iter_fixed,
            "gender alone",
        ),
        "ref_affect_real": fold_runs(
            affect,
            arrays.y,
            arrays.folds,
            settings.c_fixed,
            settings.max_iter_fixed,
            "the real affect measures",
        ),
    }
    if arrays.tts is not None:
        found["ref_tts_voice"] = fold_runs(
            np.asarray(arrays.tts, dtype=np.float64)[:, None],
            arrays.y,
            arrays.folds,
            settings.c_fixed,
            settings.max_iter_fixed,
            "the x1 voice alone",
        )
    return found


def plain_probes(arrays: Arrays, settings: Settings, core: Core) -> None:
    """probe_x0 and probe_x1: probe.logistic_folds on the participant means, per round."""
    count = len(arrays.y)
    for name, matrix in (("probe_x0", arrays.e0), ("probe_x1", arrays.e1)):
        clock = time.monotonic()
        means = participant_means(matrix, arrays.owner, count)
        runs, cs = [], []
        for number in sorted(arrays.folds):
            fits = logistic_folds(
                means,
                arrays.y,
                arrays.folds[number],
                settings.cs,
                settings.max_iter,
                f"{name}, round {number}",
            )
            for fit in fits:
                runs.append(FoldRun(number, fit.fold, fit.rows, fit.truth, fit.predictions, 0))
                cs.append(fit.choice.value)
        core.runs[name], core.choices[name] = runs, cs
        core.seconds[name] = time.monotonic() - clock


def cross_probes(
    arrays: Arrays,
    settings: Settings,
    counts: np.ndarray,
    core: Core,
    report: Callable[[str], None] = say,
) -> None:
    """voice_only_x0, leak_control_x1 and the rebuilt affect, fold-run by fold-run.

    Direction x1_to_x0 maps x1's features to [x0's features | ratings]: its residuals give
    voice_only_x0 and its rating predictions rebuilt_affect_x1; direction x0_to_x1 maps x0's
    features to [x1's features | ratings]: leak_control_x1 and rebuilt_affect_x0.
    """
    width = arrays.e0.shape[1]
    directions = {
        "x1_to_x0": (arrays.e1, np.hstack([arrays.e0, arrays.ratings])),
        "x0_to_x1": (arrays.e0, np.hstack([arrays.e1, arrays.ratings])),
    }
    names = {
        "x1_to_x0": ("voice_only_x0", "rebuilt_affect_x1", "x1"),
        "x0_to_x1": ("leak_control_x1", "rebuilt_affect_x0", "x0"),
    }
    for direction in directions:
        probe_name, affect_name, view = names[direction]
        core.runs[probe_name], core.runs[affect_name], core.choices[probe_name] = [], [], []
        core.map_r2[direction] = []
        core.alphas_chosen[direction] = {
            "features": [0] * len(settings.alphas),
            "ratings": [0] * len(settings.alphas),
        }
        for rating in RATINGS:
            core.r2[f"r2_{rating}_{view}"] = []
    clock = time.monotonic()
    for number in sorted(arrays.folds):
        part_fold = arrays.folds[number]
        seg_fold = part_fold[arrays.owner]
        for outer in sorted(set(part_fold.tolist())):
            train_places = np.flatnonzero(part_fold != outer)
            test_places = np.flatnonzero(part_fold == outer)
            inner_of = part_fold[train_places]
            train_y, test_y = arrays.y[train_places], arrays.y[test_places]
            for direction, (features, targets) in directions.items():
                probe_name, affect_name, view = names[direction]
                fit = crossfit(features, targets, seg_fold, outer, settings.alphas)
                train_owner = arrays.owner[fit.train_rows]
                test_owner = arrays.owner[fit.test_rows]
                # A: the residuals of the other version's features, per participant, within gender
                train_x = group_means(
                    targets[fit.train_rows, :width] - fit.train_pred[:, :width],
                    train_owner,
                    train_places,
                )
                test_x = group_means(
                    targets[fit.test_rows, :width] - fit.test_pred[:, :width],
                    test_owner,
                    test_places,
                )
                train_x, test_x = gender_centred(
                    train_x, test_x, arrays.female[train_places], arrays.female[test_places]
                )
                scores, choice = label_probe(
                    train_x,
                    train_y,
                    inner_of,
                    test_x,
                    settings,
                    f"{probe_name}, round {number}, fold {outer}",
                )
                core.runs[probe_name].append(FoldRun(number, outer, test_places, test_y, scores, 0))
                core.choices[probe_name].append(choice.value)
                core.map_r2[direction].append(
                    float(
                        np.mean(
                            fold_r2(targets[fit.test_rows, :width].T, fit.test_pred[:, :width].T)
                        )
                    )
                )
                tally = core.alphas_chosen[direction]
                for part, chosen in (
                    ("features", fit.chosen[:width]),
                    ("ratings", fit.chosen[width:]),
                ):
                    for place in chosen.tolist():
                        tally[part][place] += 1
                # B: the rebuilt affect measures and the fixed classifier
                train_f = mean_and_sd(fit.train_pred[:, width:], train_owner, train_places)
                test_f = mean_and_sd(fit.test_pred[:, width:], test_owner, test_places)
                try:
                    fixed = fit_fixed(train_f, train_y, settings.c_fixed, settings.max_iter_fixed)
                except FixedConvergenceError:
                    raise StepError(
                        f"{affect_name}, round {number}, fold {outer}: the fixed classifier did"
                        f" not converge in {settings.max_iter_fixed} iterations, so the job stops"
                    ) from None
                core.runs[affect_name].append(
                    FoldRun(number, outer, test_places, test_y, fixed.scores(test_f), fixed.dropped)
                )
                members, local = np.unique(test_owner, return_inverse=True)
                for column, rating in enumerate(RATINGS):
                    truth = arrays.ratings[fit.test_rows, column]
                    guess = fit.test_pred[:, width + column]
                    core.r2[f"r2_{rating}_{view}"].append(
                        (
                            float(fold_r2(truth, guess)),
                            resampled_r2(truth, guess, local, counts[:, members]),
                        )
                    )
            report(
                f"round {number}, fold {outer}: both maps and probes done;"
                f" {(time.monotonic() - clock) / 60:.1f} min so far"
            )
    core.seconds["cross"] = time.monotonic() - clock


# Rows, readings and the verdict ------------------------------------------------------------


@dataclass
class Row:
    """One row of the table: its fold values (in run order), its resamples and its reading."""

    name: str
    part: str
    kind: str
    folds: list[Any]
    resampled: np.ndarray
    keys: list[tuple[int, int]]
    difference: bool = False
    reading: str = REPORTED

    @property
    def mean(self) -> Any:
        return sum(self.folds, Fraction(0) if isinstance(self.folds[0], Fraction) else 0.0) / len(
            self.folds
        )

    def round_mean(self, number: int) -> Any:
        own = [value for key, value in zip(self.keys, self.folds, strict=True) if key[0] == number]
        start = Fraction(0) if isinstance(own[0], Fraction) else 0.0
        return sum(own, start) / len(own)


def run_keys(runs: Sequence[FoldRun]) -> list[tuple[int, int]]:
    return [(int(run.round), int(run.fold)) for run in runs]


def auroc_row(name: str, part: str, runs: Sequence[FoldRun], counts: np.ndarray) -> Row:
    folds = [fold_auroc(run.scores, run.truth) for run in runs]
    return Row(name, part, "auroc", folds, resampled_means(runs, counts), run_keys(runs))


def r2_row(
    name: str, part: str, values: Sequence[tuple[float, np.ndarray]], keys: list[tuple[int, int]]
) -> Row:
    resampled = np.mean(np.stack([value[1] for value in values]), axis=0)
    return Row(name, part, "r2", [value[0] for value in values], resampled, keys)


def difference_row(name: str, part: str, first: Row, second: Row) -> Row:
    if first.keys != second.keys or first.kind != second.kind:
        raise StepError(f"{name}: a difference needs the same fold-runs and kind on both sides")
    folds = [a - b for a, b in zip(first.folds, second.folds, strict=True)]
    return Row(
        name,
        part,
        f"{first.kind} difference",
        folds,
        first.resampled - second.resampled,
        list(first.keys),
        difference=True,
    )


def read_primary(primary: Fraction, leak: Fraction, reproduced: str) -> tuple[str, str]:
    """The main number's reading: (band, text); the checks first, as the bar says."""
    if reproduced == "failed":
        return "not readable", READ_BROKEN
    if leak >= LEAK_AT:
        return "not readable", READ_LEAK
    if primary >= YES_AT:
        return "yes", READ_YES
    if primary <= NO_AT:
        return "no", READ_NO
    return "unclear", READ_UNCLEAR


def read_affect(difference: Fraction) -> tuple[str, str]:
    if difference >= VISIBLE:
        return "beyond", READ_BEYOND
    if difference <= -VISIBLE:
        return "words", READ_WORDS
    return "none", READ_NONE


def verdict(primary: tuple[str, str], affect: tuple[str, str]) -> str:
    band, text = primary
    if band == "yes":
        return (
            "YES: the listener passes depression-relevant voice information on to the language part"
        )
    if band == "no" and affect[0] == "beyond":
        return (
            "MIXED: the voice-only probe finds no depression signal, but the affect check finds"
            " it beyond the words"
        )
    if band == "no":
        return "NO: no sign that the listener passes depression-relevant voice information on"
    if band == "unclear":
        return f"UNCLEAR (the affect check: {affect[1]})"
    reason = text.removeprefix("not readable: ")
    return f"NOT READABLE ({reason}; the affect check: {affect[1]})"


def build_rows(
    core: Core, references_runs: Mapping[str, list[FoldRun]], counts: np.ndarray
) -> dict[str, Row]:
    rows: dict[str, Row] = {}
    for name in ("ref_gender", "ref_affect_real", "ref_tts_voice"):
        if name in references_runs:
            rows[name] = auroc_row(name, "reference", references_runs[name], counts)
    for name in ("probe_x0", "probe_x1", "voice_only_x0", "leak_control_x1"):
        rows[name] = auroc_row(name, "A", core.runs[name], counts)
    for name in ("rebuilt_affect_x0", "rebuilt_affect_x1"):
        rows[name] = auroc_row(name, "B", core.runs[name], counts)
    keys = rows["probe_x0"].keys
    if any(row.keys != keys for row in rows.values()):
        raise StepError("the rows do not share one order of fold-runs")
    for first, second, part in (
        ("probe_x0", "probe_x1", "A"),
        ("voice_only_x0", "leak_control_x1", "A"),
        ("rebuilt_affect_x0", "rebuilt_affect_x1", "B"),
        ("ref_affect_real", "rebuilt_affect_x0", "B"),
    ):
        name = f"{first}_minus_{second}"
        rows[name] = difference_row(name, part, rows[first], rows[second])
    for view in ("x0", "x1"):
        for rating in RATINGS:
            name = f"r2_{rating}_{view}"
            rows[name] = r2_row(name, "B", core.r2[name], keys)
    for rating in RATINGS:
        name = f"r2_{rating}_x0_minus_x1"
        rows[name] = difference_row(name, "B", rows[f"r2_{rating}_x0"], rows[f"r2_{rating}_x1"])
    return rows


def row_record(row: Row) -> dict[str, Any]:
    exact = isinstance(row.folds[0], Fraction)
    record: dict[str, Any] = {"number": row.name, "part": row.part, "kind": row.kind}
    for (number, fold), value in zip(row.keys, row.folds, strict=True):
        record[f"round_{number}_fold_{fold}"] = float(value)
    for number in ROUNDS:
        record[f"round_{number}"] = float(row.round_mean(number))
    record["mean"] = float(row.mean)
    record["mean_exact"] = str(row.mean) if exact else NOT_APPLICABLE
    means = row.resampled
    for level in LEVELS:
        low, high = interval(means, level)
        record[f"low_{round(level * 100)}"] = low
        record[f"high_{round(level * 100)}"] = high
    record["se"] = standard_error(means) if row.difference else SE_CELL
    record["reading"] = row.reading
    return record


def say_row(record: Mapping[str, Any]) -> None:
    se = record["se"]
    shown = f"; SE {se:.4f}" if isinstance(se, float) else ""
    say(
        f"{record['number']}: mean {record['mean']:.4f} (round 1 {record['round_1']:.4f}, round 2"
        f" {record['round_2']:.4f}); 80% {record['low_80']:.4f} to {record['high_80']:.4f}, 95%"
        f" {record['low_95']:.4f} to {record['high_95']:.4f}{shown}; {record['reading']}"
    )


# Checks -------------------------------------------------------------------------------------


def check_kept(kept0: np.ndarray) -> dict[str, int]:
    found = (int(kept0.sum()), int(kept0.min()), int(kept0.max()))
    if found != KEPT_X0:
        raise StepError(
            f"the kept x0 vectors ({found[0]:,} in all, {found[1]} to {found[2]}) are not step"
            f" 12b's ({KEPT_X0[0]:,}, {KEPT_X0[1]} to {KEPT_X0[2]}): the pooling's inputs differ"
        )
    return {"sum": found[0], "min": found[1], "max": found[2]}


def check_gender(runs: Sequence[FoldRun]) -> dict[str, Any]:
    folds = [float(fold_auroc(run.scores, run.truth)) for run in runs]
    mean = float(sum((fold_auroc(run.scores, run.truth) for run in runs), Fraction(0)) / len(runs))
    if (
        len(folds) != len(GENDER_FOLDS)
        or abs(mean - GENDER_MEAN) > EXACT
        or any(abs(a - b) > EXACT for a, b in zip(folds, GENDER_FOLDS, strict=True))
    ):
        raise StepError(
            f"gender alone gives {mean:.10f}, not the voice model's {GENDER_MEAN:.10f} on the same"
            " folds: the participants, labels or folds differ"
        )
    return {"mean": mean, "status": "exact"}


def check_affect(runs: Sequence[FoldRun]) -> dict[str, Any]:
    folds = [float(fold_auroc(run.scores, run.truth)) for run in runs]
    mean = float(sum((fold_auroc(run.scores, run.truth) for run in runs), Fraction(0)) / len(runs))
    gap = mean - AFFECT_MEAN
    if len(folds) != len(AFFECT_FOLDS) or abs(gap) > AFFECT_TOLERANCE:
        raise StepError(
            f"the real affect measures give {mean:.6f}, not the voice model's {AFFECT_MEAN:.6f}"
            f" within {AFFECT_TOLERANCE}: the ratings do not reproduce step 15"
        )
    exact = all(abs(a - b) <= EXACT for a, b in zip(folds, AFFECT_FOLDS, strict=True))
    return {"mean": mean, "gap": gap, "status": "exact" if exact else "close", "folds": folds}


def check_probe(runs: Sequence[FoldRun], cs: Sequence[float]) -> dict[str, Any]:
    first = [(run, c) for run, c in zip(runs, cs, strict=True) if int(run.round) == 1]
    folds = [float(fold_auroc(run.scores, run.truth)) for run, _ in first]
    chosen = [float(c) for _, c in first]
    mean = float(sum(folds) / len(folds)) if folds else float("nan")
    same = len(folds) == len(PROBE_FOLDS) and all(
        abs(a - b) <= EXACT for a, b in zip(folds, PROBE_FOLDS, strict=True)
    )
    if same and chosen == list(PROBE_CS):
        status = "exact"
    elif abs(mean - PROBE_MEAN) <= PROBE_CLOSE:
        status = "close"
    else:
        status = "failed"
    return {"mean": mean, "folds": folds, "cs": chosen, "status": status}


# Analysis (CPU job) ------------------------------------------------------------------------


@dataclass
class Parts:
    """The prep's parts, merged and sorted by segment."""

    segments: list[str]
    ratings: np.ndarray
    e0: np.ndarray
    e1: np.ndarray
    kept0: np.ndarray
    kept1: np.ndarray
    records: list[dict[str, Any]]


def load_parts(workspace: Workspace, context: Context) -> Parts:
    pieces: dict[str, list[np.ndarray]] = {
        name: [] for name in ("segments", "ratings", "e0", "e1", "kept0", "kept1")
    }
    records = []
    for task in range(TASKS):
        data_path, record_path = part_paths(workspace, task)
        if not (data_path.is_file() and record_path.is_file()):
            raise StepError(f"the prep's part {task} is missing: run the prep array first")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        data = data_path.read_bytes()
        if (
            record.get("status") != "done"
            or record.get("task") != task
            or record.get("tasks") != TASKS
            or record.get("width") != context.width
            or hashlib.sha256(data).hexdigest() != record.get("npz_sha256")
        ):
            raise StepError(f"the prep's part {task} does not match its record")
        if record.get("prep_version", 1) != PREP_VERSION:
            raise StepError(
                f"the prep's part {task} is of prep version {record.get('prep_version', 1)}, not"
                f" {PREP_VERSION}: run the prep again (move the old parts aside first)"
            )
        with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
            for name in pieces:
                pieces[name].append(np.array(arrays[name]))
        records.append(record)
    segments = np.concatenate(pieces["segments"]).astype(str)
    if len(set(segments.tolist())) != len(segments) or set(segments.tolist()) != set(
        context.segments
    ):
        raise StepError(
            f"the prep's parts hold {len(segments):,} segments, not each of the"
            f" {len(context.segments):,} of the caches once"
        )
    order = np.argsort(segments, kind="stable")
    merged = {name: np.concatenate(values)[order] for name, values in pieces.items()}
    width = 2 * context.width
    shapes_ok = (
        merged["ratings"].shape == (len(segments), len(RATINGS))
        and merged["e0"].shape == (len(segments), width)
        and merged["e1"].shape == (len(segments), width)
    )
    if not shapes_ok:
        raise StepError(
            "the prep's parts do not hold 3 ratings and the pooled outputs of both views"
        )
    if not all(np.isfinite(merged[name]).all() for name in ("ratings", "e0", "e1")):
        raise StepError("the prep's parts hold a number that is not finite")
    sorted_segments = [str(segment) for segment in segments[order]]
    if sorted_segments != context.segments:
        raise StepError("the prep's segments do not sort into the caches' order")
    return Parts(
        sorted_segments,
        merged["ratings"].astype(np.float64),
        merged["e0"].astype(np.float64),
        merged["e1"].astype(np.float64),
        merged["kept0"].astype(np.int64),
        merged["kept1"].astype(np.int64),
        records,
    )


def analyse() -> None:
    """The references and their checks, the probes, the rows, the readings and the verdict."""
    stop_on_sigterm()
    job = os.environ.get("SLURM_JOB_ID", "login")
    began = time.monotonic()
    workspace, config = get_workspace(), read_config()
    run_dir = workspace.derived / FOLDER / f"analysis-{job}"
    run_dir.mkdir(parents=True, exist_ok=False)
    info: dict[str, Any] = {
        "step": STEP,
        "mode": "analyse",
        "status": "running",
        "note": NOTE,
        "job": job,
        "commit": os.environ.get("LBW_COMMIT"),
        "started_utc": utc_now(),
        "inputs": {},
        "results": {},
    }
    PROGRESS.run_dir, PROGRESS.info = run_dir, info
    write_json(run_dir / "run.json", info)
    probe, voice = probe_settings(), voice_settings()
    settings = Settings(
        tuple(probe.ridge_alphas),
        tuple(probe.logistic_cs),
        int(probe.max_iter),
        float(voice.c),
        int(voice.max_iter),
    )
    people = load_people(workspace, config)
    rng = np.random.default_rng(item_seed(SEED, FOLDER, "bootstrap"))
    table_counts, redraws = draw_counts(people.labels, people.partitions, rng, RESAMPLES)
    if [int(column) for column in table_counts.columns] != [int(s) for s in people.labels.index]:
        raise StepError("the draws' columns are not the participants in ascending session ID")
    counts = table_counts.to_numpy(dtype=np.int64)
    context = load_context(workspace, config, people)
    parts = load_parts(workspace, context)
    place = {int(session): index for index, session in enumerate(people.labels.index)}
    owner = np.array([place[int(session)] for session in context.sessions], dtype=np.int64)
    affect_pin = load_pins(FOLLOWUP_MODELS)[voice.affect_pin]
    info["inputs"].update(
        labels=dict(config["labels"]),
        partitions=dict(config["partitions"]),
        clips_x0=dict(config["view_runs"]["x0"]),
        clips_x1=dict(config["view_runs"]["x1"]),
        caches={view: dict(cache.pin) for view, cache in context.caches.items()},
        affect={"repo_id": affect_pin.repo_id, "revision": affect_pin.revision},
        prep_parts=[
            {
                "task": record["task"],
                "npz_sha256": record["npz_sha256"],
                "job": record.get("job"),
                "commit": record.get("commit"),
                "prep_version": record.get("prep_version", 1),
            }
            for record in parts.records
        ],
        prep_commits=sorted({str(record.get("commit")) for record in parts.records}),
    )
    info["settings"] = {
        "ridge_alphas": list(settings.alphas),
        "logistic_cs": list(settings.cs),
        "max_iter": settings.max_iter,
        "fixed_c": settings.c_fixed,
        "fixed_max_iter": settings.max_iter_fixed,
        "bootstrap": {
            "seed": SEED,
            "keys": [FOLDER, "bootstrap"],
            "resamples": RESAMPLES,
            "redraws": redraws,
            "draws_sha256": draws_sha256(table_counts),
        },
        "bar": {
            "yes_at": str(YES_AT),
            "no_at": str(NO_AT),
            "leak_at": str(LEAK_AT),
            "visible": str(VISIBLE),
        },
    }
    checks: dict[str, Any] = {"kept_x0": check_kept(parts.kept0)}
    info["results"]["checks"] = checks
    write_json(run_dir / "run.json", info)
    prep_commits = ", ".join(commit[:7] for commit in info["inputs"]["prep_commits"])
    say(
        f"{NOTE}\npeople: {len(people.y)} participants ({int(people.y.sum())} positive,"
        f" {int(people.female.sum())} women); {RESAMPLES:,} draws, {redraws} drawn again;"
        f" {len(parts.segments):,} segments from {TASKS} prep parts of prep version"
        f" {PREP_VERSION} (made at {prep_commits}; this job at"
        f" {str(info['commit'])[:7]}); kept x0 vectors as step 12b"
    )
    arrays = Arrays(
        parts.e0,
        parts.e1,
        parts.ratings,
        owner,
        people.y,
        people.female,
        people.folds,
        tts_second_voice(people, config),
    )
    refs = references(arrays, settings)
    checks["gender"] = check_gender(refs["ref_gender"])
    checks["affect"] = check_affect(refs["ref_affect_real"])
    write_json(run_dir / "run.json", info)
    say(
        f"checks: gender alone {checks['gender']['mean']:.4f} (exact); the real affect measures"
        f" {checks['affect']['mean']:.4f} ({checks['affect']['status']}, gap"
        f" {checks['affect']['gap']:+.2e})"
    )
    core = Core()
    plain_probes(arrays, settings, core)
    checks["probe_x0"] = check_probe(core.runs["probe_x0"], core.choices["probe_x0"])
    write_json(run_dir / "run.json", info)
    say(
        f"check: probe_x0 round 1 {checks['probe_x0']['mean']:.4f} against step 12b's"
        f" {PROBE_MEAN:.4f}: {checks['probe_x0']['status']}; plain probes in"
        f" {(core.seconds['probe_x0'] + core.seconds['probe_x1']) / 60:.1f} min"
    )
    cross_probes(arrays, settings, counts, core)
    rows = build_rows(core, refs, counts)
    primary = read_primary(
        rows["voice_only_x0"].mean, rows["leak_control_x1"].mean, checks["probe_x0"]["status"]
    )
    affect = read_affect(rows["rebuilt_affect_x0_minus_rebuilt_affect_x1"].mean)
    rows["voice_only_x0"].reading = primary[1]
    rows["rebuilt_affect_x0_minus_rebuilt_affect_x1"].reading = affect[1]
    final = verdict(primary, affect)
    records = [row_record(row) for row in rows.values()]
    for record in records:
        say_row(record)
    table = pd.DataFrame(records)
    digest = write_table(table, run_dir / TABLE)
    say(
        "the residual maps' test R² (mean over the targets and the 10 fold-runs): x1 explains"
        f" {np.mean(core.map_r2['x1_to_x0']):.4f} of x0's pooled output, x0 explains"
        f" {np.mean(core.map_r2['x0_to_x1']):.4f} of x1's"
    )
    say(
        f"the x1 voice alone (ref_tts_voice) {float(rows['ref_tts_voice'].mean):.4f}: how far the"
        " folds pull the rows that see x1's voice (probe_x1, leak_control_x1, rebuilt_affect_x1)"
        " from 0.5"
    )
    say(f"cited, not computed here: the voice model's 109 measures in the clips {IN_CLIPS_109:.4f}")
    say(f"reading: {primary[1]}; the affect check: {affect[1]}")
    say(f"VERDICT: {final}")
    say("limits:\n" + "\n".join(f"- {line}" for line in LIMITS))
    info["results"].update(
        rows={
            record["number"]: {"mean": record["mean"], "mean_exact": record["mean_exact"]}
            for record in records
        },
        readings={"primary": primary[1], "affect": affect[1]},
        verdict=final,
        map_r2={
            direction: {"mean": float(np.mean(values)), "min": min(values), "max": max(values)}
            for direction, values in core.map_r2.items()
        },
        alphas_chosen=core.alphas_chosen,
        logistic_c=core.choices,
        seconds={name: round(value, 1) for name, value in core.seconds.items()},
    )
    info.update(
        status="done",
        finished_utc=utc_now(),
        minutes=round((time.monotonic() - began) / 60, 2),
        outputs={TABLE: digest},
        limits=list(LIMITS),
    )
    write_json(run_dir / "run.json", info)
    say(f"table {TABLE} and run.json in {run_dir.relative_to(workspace.root)}")


def main() -> None:
    os.umask(0o077)
    sys.unraisablehook = quiet_unraisable
    args = sys.argv[1:]
    try:
        if args[:1] == ["prep"] and len(args) == 2 and args[1].isdigit():
            prep(int(args[1]))
        elif args == ["dry"]:
            dry()
        elif args == ["analyse"]:
            analyse()
        else:
            raise StepError(USAGE)
        return
    except BaseException as caught:
        error = caught
    with contextlib.suppress(BaseException):
        failure = record_failure(error, PROGRESS)
        print(failure.line, flush=True)
        if failure.frames is not None:
            print(failure.frames, end="", file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
