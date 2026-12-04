"""The analyses of the pilot's follow-up checks: ``cpg_noref`` and the second pilot.

``docs/pilot_followup.md``, section "CPG without its reference", bullets "Analysis" and
"Reading", fixes the analysis of the arm ``cpg_noref``; it follows the pilot analysis
(``docs/pilot_analysis.md``) wherever the page names it. The settings are in
``configs/pilot/noref.yaml`` (``NorefSettings``), which also pins the arm's 10 runs; the
pilot's 30 kept runs are read by their pins in ``configs/pilot/evaluate.yaml``. This module
holds:

- the settings and the pins of the follow-up runs (``NorefSettings``, ``followup_pins``);
- a kept run read by its pin (``pinned_run``) and its scores, exactly its test fold's
  segments of each view (``read_scores``), as the pilot analysis reads them;
- the numbers: each fold's AUROC, exact, ties one half, from the participants' exact
  scores (``evaluation.person_scores``, ``evaluation.fold_auroc``); the same on every
  resample of the pilot analysis's draws, each participant counted as often as drawn
  (``evaluation.weighted_aurocs`` on the scores' dense ranks); differences fold by fold on
  the same resamples, so they are paired (``Number``);
- the reading of ``cpg_noref``, on the point estimates on ``x0``, compared exactly
  (``noref_reading``);
- the settings of the second pilot's analysis (``Pilot2Settings``, from
  ``configs/pilot2/evaluate.yaml``; section "The second pilot", bullets "Checks first",
  "Rule", "Reading" and "Also reported"), the stopping point with the untrained model as a
  fourth candidate (``stopping_point``) and the reading of its outcome (``pilot2_reading``).

Nothing here prints, and a refusal names rules, runs, folds and counts, never a
participant's ID, score or label.
"""

import hashlib
import io
import json
import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import pandas as pd

from listening_beyond_words.evaluation import RunPin as RunPin
from listening_beyond_words.evaluation import (
    _dense_ranks,
    fold_auroc,
    interval,
    kept_run,
    pair_wins,
    person_scores,
    pinned_record_data,
    record_object,
    run_order,
    standard_error,
    weighted_aurocs,
)
from listening_beyond_words.partitions import N_FOLDS
from listening_beyond_words.runinfo import StepError, item_seed, release_number
from listening_beyond_words.zeroshot import SCORE_COLUMNS, SCORES

ROUNDS: Final = (1, 2)
NOREF_FILE: Final = "noref.yaml"
NOREF_ARM: Final = "cpg_noref"
NOREF_KEYS: Final = ("noref", "bootstrap")  # the draws' stream: item_seed(seed, *NOREF_KEYS)
AUROC: Final = "auroc"
DIFFERENCE: Final = "difference"
SE_CELL: Final = "not computed: differences only"  # pilot analysis, section "Intervals"
SHA256: Final = re.compile(r"[0-9a-f]{64}")
_ROUND_KEY: Final = re.compile(r"r([1-9][0-9]*)")
_FOLD_KEY: Final = re.compile(r"f([1-9][0-9]*)")
_PIN_KEYS: Final = ("run", "scores_sha256", "record_sha256")
_TOP_KEYS: Final = (
    "arm",
    "pilot_arms",
    "views",
    "differences",
    "bootstrap",
    "reading",
    "runs",
)
PILOT_ARMS: Final = ("zeroshot", "b0", "b1", "cpg")  # the pilot's arms, as evaluate.yaml reads them
VIEWS: Final = ("x0", "rev")
# The values that the rules page fixes (pilot follow-up checks, sections "CPG without its
# reference" and "The second pilot"); only the number of resamples is left to the file, so
# that the tests can draw fewer.
LEVELS: Final = (0.8, 0.95)
NOREF_SEED: Final = 113
PILOT2_SEED: Final = 114
VISIBLE: Final = Fraction(3, 100)
NOREF_DIFFERENCES: Final = (("cpg", "cpg_noref"), ("cpg_noref", "b1"), ("cpg_noref", "b0"))

# The reading of cpg_noref (pilot follow-up checks, section "CPG without its reference",
# bullet "Reading"), word for word.
NOREF_ADDS: Final = "the comparison with the re-voiced clip adds to CPG's result"
NOREF_MARGIN: Final = (
    "a margin on the real clip alone gives the gain, so the pilot's gain does not come from"
    " that comparison"
)
NOREF_UNREAD: Final = "no reading; the numbers are reported"
NOREF_COSTS: Final = "the reference costs accuracy"


# Settings and pins ---------------------------------------------------------------------------


def _block(value: Any, keys: Sequence[str], where: str) -> Mapping[str, Any]:
    """A config block, refused unless it is a mapping with exactly the expected keys."""
    if not isinstance(value, Mapping):
        raise StepError(f"{where} must be a mapping, not {type(value).__name__}")
    missing = sorted(set(keys) - set(value))
    unknown = sorted(str(key) for key in set(value) - set(keys))
    if missing or unknown:
        raise StepError(f"{where}: missing keys {missing}, unknown keys {unknown}")
    return value


def _bootstrap(boot: Mapping[str, Any], file: str, seed: int) -> tuple[int, int, tuple[float, ...]]:
    """The bootstrap block: at least 2 resamples, the page's seed and its two levels."""
    resamples = boot["resamples"]
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 2:
        raise StepError(f"{file}: bootstrap.resamples must be a whole number of at least 2")
    if type(boot["seed"]) is not int or boot["seed"] != seed:
        raise StepError(f"{file}: bootstrap.seed must be {seed}, the page's")
    if boot["levels"] != list(LEVELS):
        raise StepError(f"{file}: bootstrap.levels must be {list(LEVELS)}")
    return resamples, seed, LEVELS


def _decimal(value: Any, where: str) -> Fraction:
    """A float of the config as the exact decimal that the file writes: 0.03 is 3/100."""
    if not isinstance(value, float) or not math.isfinite(value):
        raise StepError(f"{where} must be a finite float, such as 0.03, not {value!r}")
    return Fraction(repr(value))


def followup_pins(
    value: Any, *, file: str, study: str, arms: Collection[str]
) -> Mapping[tuple[str, int, int], RunPin]:
    """Read the pins of a follow-up check's runs: arm, then r<round>, then f<fold>, then the pin.

    Each pin names the run folder ``runs/<study>/<study>-<arm>-r<round>-f<fold>-<time>`` of
    its own fold-run and the SHA-256 of its ``scores.parquet`` and of its ``run.json``, as
    the pilot analysis pins its runs (section "Runs and pins"). An empty mapping pins no run.

    Args:
        value: The ``runs`` block.
        file: The settings file, for the messages.
        study: The runs' study: ``pilot`` for ``cpg_noref``, ``pilot2`` for the second pilot.
        arms: The arms whose runs may be pinned.

    Returns:
        The pins by (arm, round, fold).

    Raises:
        StepError: If a key, a folder or a SHA-256 is not of this form.
    """
    where = f"{file}: runs"
    if not isinstance(value, Mapping):
        raise StepError(f"{where} must be a mapping, not {type(value).__name__}")
    named = re.compile(
        rf"runs/{study}/{study}-({'|'.join(map(re.escape, arms))})-r([0-9]+)-f([0-9]+)"
        r"-[0-9]{8}-[0-9]{6}"
    )
    pins: dict[tuple[str, int, int], RunPin] = {}
    for arm, rounds in value.items():
        if arm not in arms:
            raise StepError(f"{where}: {arm!r} is not an arm of this check ({', '.join(arms)})")
        if not isinstance(rounds, Mapping) or not rounds:
            raise StepError(f"{where}.{arm} must map r<round> to its folds")
        for round_key, folds in rounds.items():
            found = _ROUND_KEY.fullmatch(round_key) if isinstance(round_key, str) else None
            round_number = int(found.group(1)) if found else 0
            if round_number not in ROUNDS:
                raise StepError(f"{where}.{arm}: the rounds are r1 and r2, not {round_key!r}")
            if not isinstance(folds, Mapping) or not folds:
                raise StepError(f"{where}.{arm}.{round_key} must map f<fold> to a pin")
            for fold_key, pin in folds.items():
                found = _FOLD_KEY.fullmatch(fold_key) if isinstance(fold_key, str) else None
                fold = int(found.group(1)) if found else 0
                if not 1 <= fold <= N_FOLDS:
                    raise StepError(
                        f"{where}.{arm}.{round_key}: the folds are f1 to f{N_FOLDS}, not"
                        f" {fold_key!r}"
                    )
                place = f"{where}.{arm}.{round_key}.{fold_key}"
                block = _block(pin, _PIN_KEYS, place)
                run = block["run"]
                match = named.fullmatch(run) if isinstance(run, str) else None
                if match is None or (
                    match.group(1),
                    int(match.group(2)),
                    int(match.group(3)),
                ) != (arm, round_number, fold):
                    raise StepError(
                        f"{place}: run must be the folder runs/{study}/{study}-{arm}"
                        f"-r{round_number}-f{fold}-<YYYYmmdd-HHMMSS> of this fold-run, not {run!r}"
                    )
                for key in ("scores_sha256", "record_sha256"):
                    if not isinstance(block[key], str) or not SHA256.fullmatch(block[key]):
                        raise StepError(f"{place}: {key} must be a SHA-256 in lowercase hex")
                pins[(arm, round_number, fold)] = RunPin(
                    run, block["scores_sha256"], block["record_sha256"]
                )
    return MappingProxyType(pins)


@dataclass(frozen=True, slots=True)
class NorefSettings:
    """The settings of the analysis of ``cpg_noref``, from ``configs/pilot/noref.yaml``.

    Attributes:
        arm: The new arm, ``cpg_noref``.
        pilot_arms: The pilot's arms, read as the pilot analysis read them.
        views: The two test views.
        differences: The paired differences, first minus second.
        resamples: The bootstrap's resamples.
        seed: The draws' seed; their stream is ``item_seed(seed, "noref", "bootstrap")``.
        levels: The levels of the percentile intervals.
        reading_view: The view on which the reading is made.
        visible: The size from which a difference counts as visible, as the exact decimal.
        runs: The pins of the arm's runs, by (arm, round, fold).
    """

    arm: str
    pilot_arms: tuple[str, ...]
    views: tuple[str, ...]
    differences: tuple[tuple[str, str], ...]
    resamples: int
    seed: int
    levels: tuple[float, ...]
    reading_view: str
    visible: Fraction
    runs: Mapping[tuple[str, int, int], RunPin] = field(default_factory=dict)

    @classmethod
    def from_config(cls, content: Mapping[str, Any]) -> "NorefSettings":
        """Read ``noref.yaml`` and check every key and value.

        Raises:
            StepError: If a key is missing or unknown, or a value is not the one that the
                rules page fixes or not of its type.
        """
        top = _block(content, _TOP_KEYS, NOREF_FILE)
        if top["arm"] != NOREF_ARM:
            raise StepError(f"{NOREF_FILE}: arm must be {NOREF_ARM!r}, not {top['arm']!r}")
        if top["pilot_arms"] != list(PILOT_ARMS):
            raise StepError(f"{NOREF_FILE}: pilot_arms must be {list(PILOT_ARMS)}")
        if top["views"] != list(VIEWS):
            raise StepError(f"{NOREF_FILE}: views must be {list(VIEWS)}")
        differences = top["differences"]
        if differences != [list(pair) for pair in NOREF_DIFFERENCES]:
            raise StepError(
                f"{NOREF_FILE}: differences must be"
                f" {[list(pair) for pair in NOREF_DIFFERENCES]}: D = CPG − cpg_noref,"
                " E = cpg_noref − B1, and cpg_noref − B0"
            )
        boot = _block(top["bootstrap"], ("resamples", "seed", "levels"), f"{NOREF_FILE}: bootstrap")
        resamples, seed, levels = _bootstrap(boot, NOREF_FILE, NOREF_SEED)
        reading = _block(top["reading"], ("view", "visible_at_least"), f"{NOREF_FILE}: reading")
        if reading["view"] != "x0":
            raise StepError(f"{NOREF_FILE}: reading.view must be 'x0', the page's")
        visible = _decimal(reading["visible_at_least"], f"{NOREF_FILE}: reading.visible_at_least")
        if visible != VISIBLE:
            raise StepError(f"{NOREF_FILE}: reading.visible_at_least must be 0.03, the pilot's")
        runs = followup_pins(top["runs"], file=NOREF_FILE, study="pilot", arms=(NOREF_ARM,))
        return cls(
            arm=NOREF_ARM,
            pilot_arms=PILOT_ARMS,
            views=VIEWS,
            differences=NOREF_DIFFERENCES,
            resamples=resamples,
            seed=seed,
            levels=levels,
            reading_view=str(reading["view"]),
            visible=visible,
            runs=runs,
        )

    def rng(self) -> np.random.Generator:
        """The draws' own stream: ``item_seed(seed, "noref", "bootstrap")``."""
        return np.random.default_rng(item_seed(self.seed, *NOREF_KEYS))


# A kept run and its scores --------------------------------------------------------------------


@dataclass(frozen=True)
class Kept:
    """A pinned training run whose pin and record were checked: it counts in the analysis.

    Attributes:
        key: Its fold-run, as (arm, round, fold).
        pin: Its pin.
        record: Its run.json, as read.
        counts_by: What lets it count (``evaluation.kept_run``).
    """

    key: tuple[str, int, int]
    pin: RunPin
    record: Mapping[str, Any]
    counts_by: str

    @property
    def run(self) -> str:
        """The run folder, relative to the workspace."""
        return self.pin.run


def pinned_run(
    root: Path,
    key: tuple[str, int, int],
    pin: RunPin,
    config: Mapping[str, Any],
    first_runs_commit: str,
    study: str = "pilot",
) -> Kept:
    """Check one pin and its run's record; return the run if it counts.

    As the pilot analysis checks its pins: the run.json and the scores.parquet by their
    SHA-256, the record a JSON object that lists that scores.parquet, and the rules of
    ``evaluation.kept_run``. A run of the second pilot must also say that it is one
    (``study``), and the first pilot's first runs' commit never lets it count.

    Raises:
        StepError: If a file does not match the pin, or the run does not count.
    """
    arm, round_number, fold = key
    data = pinned_record_data(root, pin)
    scores_path = root / pin.run / SCORES
    if not scores_path.is_file() or hashlib.sha256(scores_path.read_bytes()).hexdigest() != (
        pin.scores_sha256
    ):
        raise StepError(f"{pin.run}: its {SCORES} does not match its pin (scores_sha256)")
    record = record_object(data, pin.run)
    outputs = record.get("outputs")
    if not isinstance(outputs, Mapping) or outputs.get(SCORES) != pin.scores_sha256:
        raise StepError(f"{pin.run}: its run.json lists another {SCORES} than its pin")
    if record.get("study", "pilot") != study:
        raise StepError(f"{pin.run} is not a run of the study {study}")
    first = first_runs_commit if study == "pilot" else ""
    counts_by = kept_run(record, pin.run, arm, round_number, fold, config, first)
    return Kept(key, pin, record, counts_by)


def read_scores(
    root: Path,
    run: Kept,
    segments: Mapping[str, Mapping[str, int]],
    labelled: Collection[int],
    file: str = SCORES,
    sha256: str | None = None,
) -> dict[str, pd.Series]:
    """Read a kept run's scores: exactly its test fold's segments of each view, each z finite.

    As the pilot analysis reads them (``scripts/evaluate.py``, ``read_scores``): each
    segment of the test fold's participants on each view once, with its participant, as the
    zero-shot scores name them, and nothing else. A refusal gives counts only.

    Args:
        root: The workspace root.
        run: The kept run.
        segments: The test fold's segments of each view with their participants.
        labelled: The labelled participants.
        file: The scores file of the run folder.
        sha256: The file's SHA-256; the pin's ``scores_sha256`` if None.

    Returns:
        Each participant's exact score on each view (``evaluation.person_scores``).

    Raises:
        StepError: If the scores do not hold exactly this.
    """
    data = (root / run.run / file).read_bytes()
    if hashlib.sha256(data).hexdigest() != (sha256 or run.pin.scores_sha256):
        raise StepError(f"{run.run}: its {file} does not match its SHA-256")
    table = pd.read_parquet(io.BytesIO(data))
    if tuple(table.columns) != SCORE_COLUMNS:
        raise StepError(f"{run.run}: its {file} does not have the columns {list(SCORE_COLUMNS)}")
    if not pd.api.types.is_float_dtype(table["z"]):
        raise StepError(f"{run.run}: the z of its {file} are not floating-point numbers")
    if not pd.api.types.is_integer_dtype(table["session"]):
        raise StepError(f"{run.run}: the sessions of its {file} are not whole numbers")
    views = list(segments)
    others = int((~table["view"].isin(views)).sum())
    if others:
        raise StepError(f"{run.run}: its {file} holds {others} rows of views other than {views}")
    found: dict[str, pd.Series] = {}
    for view in views:
        rows = table.loc[table["view"] == view]
        wanted = segments[view]
        sessions = [int(session) for session in rows["session"]]
        outside = sum(session not in labelled for session in sessions)
        if outside:
            raise StepError(
                f"{run.run}: its scores of {view} hold {outside} rows of sessions outside the"
                " pilot's labelled participants"
            )
        fold = set(wanted.values())
        foreign = sum(session not in fold for session in sessions)
        if foreign:
            raise StepError(
                f"{run.run}: its scores of {view} hold {foreign} segments of participants"
                " outside its test fold"
            )
        names = [str(segment) for segment in rows["segment"]]
        twice = len(names) - len(set(names))
        if twice:
            raise StepError(f"{run.run}: its scores of {view} hold {twice} segments twice")
        unknown = sum(
            wanted.get(name) != session for name, session in zip(names, sessions, strict=True)
        )
        if unknown:
            raise StepError(
                f"{run.run}: its scores of {view} hold {unknown} segments that the pinned"
                " caches do not hold for their participant"
            )
        missing = len(set(wanted) - set(names))
        if missing:
            raise StepError(f"{run.run}: its scores of {view} lack {missing} segments of its fold")
        z = rows["z"].to_numpy(dtype=np.float64)
        non_finite = int((~np.isfinite(z)).sum())
        if non_finite:
            raise StepError(f"{run.run}: {non_finite} of its z on {view} are not finite")
        found[view] = person_scores(rows, view)
    return found


def run_folder_name(run: str) -> str:
    """A run folder's own name."""
    return PurePosixPath(run).name


# The numbers ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Fold:
    """One test fold of one round: its participants and their labels.

    Attributes:
        round_number: The round.
        fold: The fold.
        labels: Each participant's label, by session ID in ascending order.
    """

    round_number: int
    fold: int
    labels: pd.Series

    @property
    def key(self) -> tuple[int, int]:
        """The fold-run, as (round, fold)."""
        return (self.round_number, self.fold)


@dataclass
class Number:
    """One number: an arm's AUROC or a paired difference, on one view, in every fold-run.

    Attributes:
        name: ``auroc_<arm>`` or ``<first>_minus_<second>``.
        kind: ``AUROC`` or ``DIFFERENCE``.
        view: The view.
        folds: Its exact value in each fold-run, by (round, fold), in fold-run order.
        resampled: Its value in each fold-run on each resample, shape (R, F), in the same
            order.
    """

    name: str
    kind: str
    view: str
    folds: dict[tuple[int, int], Fraction]
    resampled: np.ndarray

    def _columns(self, rounds: Collection[int] | None) -> list[int]:
        columns = [
            column for column, key in enumerate(self.folds) if rounds is None or key[0] in rounds
        ]
        if not columns:
            raise ValueError("the number has no fold-run in these rounds")
        return columns

    def mean(self, rounds: Collection[int] | None = None) -> Fraction:
        """The exact mean over the fold-runs, or those of some rounds."""
        chosen = [value for key, value in self.folds.items() if rounds is None or key[0] in rounds]
        if not chosen:
            raise ValueError("the number has no fold-run in these rounds")
        return sum(chosen, Fraction(0)) / len(chosen)

    def means(self, rounds: Collection[int] | None = None) -> np.ndarray:
        """The mean over the fold-runs, or those of some rounds, on each resample."""
        return self.resampled[:, self._columns(rounds)].mean(axis=1)

    def minus(self, other: "Number") -> "Number":
        """This number minus another, fold by fold and resample by resample: paired."""
        if list(self.folds) != list(other.folds) or self.view != other.view:
            raise ValueError("a difference needs the same fold-runs and view on both sides")
        first, second = self.name.removeprefix("auroc_"), other.name.removeprefix("auroc_")
        return Number(
            f"{first}_minus_{second}",
            DIFFERENCE,
            self.view,
            {key: value - other.folds[key] for key, value in self.folds.items()},
            self.resampled - other.resampled,
        )


def auroc_number(
    arm: str,
    view: str,
    folds: Sequence[Fold],
    scores: Mapping[tuple[int, int], pd.Series],
    counts: pd.DataFrame,
) -> Number:
    """An arm's AUROC on one view in every fold-run, exact, and on every resample.

    A fold's AUROC is the share of its pairs of a positive and a negative participant in
    which the positive one scores higher, a tie counting one half, on the participants'
    exact scores (``evaluation.fold_auroc``). On a resample each participant counts as
    often as drawn (``evaluation.weighted_aurocs``) on the dense ranks of the exact scores,
    which keep their order and their ties.

    Args:
        arm: The arm.
        view: The view.
        folds: The fold-runs, in order.
        scores: Each fold-run's participants' exact scores on the view, by (round, fold).
        counts: The draw counts (``evaluation.draw_counts``), one column per session ID.

    Returns:
        The number.

    Raises:
        ValueError: If a fold-run's scores do not name its participants.
    """
    position = {int(session): column for column, session in enumerate(counts.columns)}
    table = counts.to_numpy()
    values: dict[tuple[int, int], Fraction] = {}
    resampled = np.zeros((len(table), len(folds)), dtype=np.float64)
    for column, fold in enumerate(folds):
        found = scores[fold.key]
        sessions = [int(session) for session in fold.labels.index]
        if sorted(int(session) for session in found.index) != sessions:
            raise ValueError(
                f"the scores of {arm} on {view} do not name the participants of round"
                f" {fold.round_number}, fold {fold.fold}"
            )
        ordered = found.reindex(sessions)
        values[fold.key] = fold_auroc(ordered, fold.labels)
        dense = _dense_ranks(ordered.tolist()).astype(np.float64)
        positive = fold.labels.to_numpy(dtype=np.int64) == 1
        drawn = table[:, [position[session] for session in sessions]].astype(np.float64)
        resampled[:, column] = weighted_aurocs(
            pair_wins(dense[positive], dense[~positive]), drawn[:, positive], drawn[:, ~positive]
        )
    return Number(f"{AUROC}_{arm}", AUROC, view, values, resampled)


def summary_row(number: Number, levels: Sequence[float]) -> dict[str, Any]:
    """A number's row of the summary: its means, intervals and, for a difference, its SE.

    As the pilot analysis's summary (section "The main numbers" and "Intervals"): the mean
    over the 10 fold-runs and each round's mean, the percentile intervals of the
    resampled means (NumPy's linear percentiles) and, for a difference only, the standard
    error of its resampled means (ddof 1).
    """
    mean = number.mean()
    row: dict[str, Any] = {
        "number": number.name,
        "view": number.view,
        "fold_runs": len(number.folds),
        "mean": float(mean),
        "mean_exact": f"{mean.numerator}/{mean.denominator}",
    }
    for round_number in sorted({key[0] for key in number.folds}):
        row[f"round_{round_number}"] = float(number.mean((round_number,)))
    means = number.means()
    for level in levels:
        low, high = interval(means, level)
        name = f"{level * 100:g}"
        row[f"low_{name}"], row[f"high_{name}"] = low, high
    row["se"] = standard_error(means) if number.kind == DIFFERENCE else SE_CELL
    return row


def noref_reading(d: Fraction, e: Fraction, visible: Fraction) -> str:
    """The reading of ``cpg_noref``, on the point estimates on ``x0``, compared exactly.

    Pilot follow-up checks, section "CPG without its reference", bullet "Reading": D =
    CPG − ``cpg_noref`` and E = ``cpg_noref`` − B1; a difference counts as visible from
    ``visible`` (0.03).

    - D at least +visible: the comparison with the re-voiced clip adds to CPG's result.
    - D between −visible and +visible, and E at least +visible: a margin on the real clip
      alone gives the gain.
    - D between −visible and +visible, and E below +visible: no reading.
    - D at most −visible: the reference costs accuracy.
    """
    if visible <= 0:
        raise ValueError("a difference is visible from a size above 0")
    if d >= visible:
        return NOREF_ADDS
    if d <= -visible:
        return NOREF_COSTS
    return NOREF_MARGIN if e >= visible else NOREF_UNREAD


# The second pilot ------------------------------------------------------------------------------

PILOT2_FILE: Final = "evaluate.yaml"
PILOT2: Final = "pilot2"
PILOT2_ARMS: Final = ("zeroshot", "b0", "cpg")
PILOT2_TRAINED: Final = ("b0", "cpg")
PILOT2_KEYS: Final = ("pilot2", "bootstrap")  # the draws' stream: item_seed(seed, *PILOT2_KEYS)
_PILOT2_TOP: Final = (
    "arms",
    "views",
    "differences",
    "bootstrap",
    "checks",
    "rule",
    "epochs",
    "runs",
)
# The reading of the second pilot's outcome (section "The second pilot", bullet "Reading").
PILOT2_SURVIVES: Final = "CPG's lead survives a validated stopping point"
PILOT2_GONE: Final = "it does not survive at the pilot's threshold"
PILOT2_WORSE: Final = "CPG is worse than a B0 that stops in time"


@dataclass(frozen=True, slots=True)
class Pilot2Settings:
    """The settings of the second pilot's analysis, from ``configs/pilot2/evaluate.yaml``.

    Attributes:
        arms: The zero-shot arm and the two trained arms.
        views: The two test views.
        differences: The paired differences, Δ = CPG − B0 first.
        resamples: The bootstrap's resamples.
        seed: The draws' seed; their stream is ``item_seed(seed, "pilot2", "bootstrap")``.
        levels: The levels of the percentile intervals.
        f3_min_auroc: Check F3's bound on B0's mean AUROC on ``x0``, the exact decimal.
        green_at_least: The rule's bound of "Green", the exact decimal.
        red_at_most: The rule's bound of "Red", the exact decimal.
        saved: The epochs whose weights every run saves and scores.
        untrained: The epoch number of the untrained model, the fourth candidate.
        runs: The pins of the 20 runs, by (arm, round, fold).
    """

    arms: tuple[str, ...]
    views: tuple[str, ...]
    differences: tuple[tuple[str, str], ...]
    resamples: int
    seed: int
    levels: tuple[float, ...]
    f3_min_auroc: Fraction
    green_at_least: Fraction
    red_at_most: Fraction
    saved: tuple[int, ...]
    untrained: int
    runs: Mapping[tuple[str, int, int], RunPin] = field(default_factory=dict)

    @classmethod
    def from_config(cls, content: Mapping[str, Any]) -> "Pilot2Settings":
        """Read ``configs/pilot2/evaluate.yaml`` and check every key and value.

        Raises:
            StepError: If a key is missing or unknown, or a value is not the one that the
                rules page fixes or not of its type.
        """
        where = f"pilot2/{PILOT2_FILE}"
        top = _block(content, _PILOT2_TOP, where)
        if top["arms"] != list(PILOT2_ARMS):
            raise StepError(f"{where}: arms must be {list(PILOT2_ARMS)}")
        if top["views"] != list(VIEWS):
            raise StepError(f"{where}: views must be {list(VIEWS)}")
        wanted = [["cpg", "b0"], ["b0", "zeroshot"], ["cpg", "zeroshot"]]
        if top["differences"] != wanted:
            raise StepError(f"{where}: differences must be {wanted}, Δ = CPG − B0 first")
        boot = _block(top["bootstrap"], ("resamples", "seed", "levels"), f"{where}: bootstrap")
        resamples, seed, levels = _bootstrap(boot, where, PILOT2_SEED)
        checks = _block(top["checks"], ("f3_min_auroc",), f"{where}: checks")
        f3 = _decimal(checks["f3_min_auroc"], f"{where}: checks.f3_min_auroc")
        if f3 != Fraction(3, 5):
            raise StepError(f"{where}: checks.f3_min_auroc must be 0.6, the pilot's")
        rule = _block(top["rule"], ("green_at_least", "red_at_most"), f"{where}: rule")
        green = _decimal(rule["green_at_least"], f"{where}: rule.green_at_least")
        red = _decimal(rule["red_at_most"], f"{where}: rule.red_at_most")
        if (green, red) != (Fraction(3, 100), Fraction(-4, 100)):
            raise StepError(f"{where}: the rule's bounds must be the pilot's, +0.03 and -0.04")
        epochs = _block(top["epochs"], ("saved", "untrained"), f"{where}: epochs")
        saved = epochs["saved"]
        if (
            not isinstance(saved, list)
            or [type(e) for e in saved] != [int] * 3
            or saved != [1, 2, 3]
        ):
            raise StepError(f"{where}: epochs.saved must be [1, 2, 3], the 3 epochs of every run")
        if type(epochs["untrained"]) is not int or epochs["untrained"] != 0:
            raise StepError(f"{where}: epochs.untrained must be 0, the untrained model")
        runs = followup_pins(top["runs"], file=where, study=PILOT2, arms=PILOT2_TRAINED)
        return cls(
            arms=PILOT2_ARMS,
            views=VIEWS,
            differences=tuple((str(a), str(b)) for a, b in top["differences"]),
            resamples=resamples,
            seed=seed,
            levels=levels,
            f3_min_auroc=f3,
            green_at_least=green,
            red_at_most=red,
            saved=tuple(saved),
            untrained=0,
            runs=runs,
        )

    def rng(self) -> np.random.Generator:
        """The draws' own stream: ``item_seed(seed, "pilot2", "bootstrap")``."""
        return np.random.default_rng(item_seed(self.seed, *PILOT2_KEYS))


def stopping_point(aurocs: Mapping[int, Fraction]) -> int:
    """The epoch whose held-out AUROC is highest; of epochs that tie, the earliest.

    As the training job chooses (``scripts/train.py``); with the untrained model as epoch
    0 among the candidates, it wins a tie, as the rules page fixes for the also-reported
    reading.
    """
    if not aurocs:
        raise ValueError("a stopping point needs at least one epoch")
    best = max(aurocs.values())
    return min(epoch for epoch, value in aurocs.items() if value == best)


def pilot2_reading(outcome_name: str, green_beats: str, red: str) -> str:
    """The reading of the second pilot's outcome (section "The second pilot", "Reading").

    Args:
        outcome_name: The outcome of the pilot's rule on the second pilot's Δ.
        green_beats: The name of the outcome "Green: beats B0".
        red: The name of the outcome "Red: worse on normal audio".

    Returns:
        The reading; between the bounds it also names the outcome itself.
    """
    if outcome_name == green_beats:
        return PILOT2_SURVIVES
    if outcome_name == red:
        return PILOT2_WORSE
    return f"{PILOT2_GONE} (the outcome: {outcome_name})"


# Two runs of one fold-run --------------------------------------------------------------------


def run_release(record: Mapping[str, Any]) -> int:
    """The number of the release tag that a run came from: the newest tag at its checkout.

    A run of the follow-up checks comes from the newest ``v0.1.x`` tag of its clone
    (``evaluation.kept_run``), so this is that tag's number; 0 if the record names none.

    Raises:
        StepError: If the record holds no git state, or a tag that is no release
            (``runinfo.release_number``): its release cannot be told.
    """
    git = record.get("git")
    if not isinstance(git, Mapping):
        raise StepError("a run.json without its git state: its release cannot be told")

    def tags(value: Any) -> set[str]:
        return {str(tag) for tag in value} if isinstance(value, list) else set()

    at_head = tags(git.get("release_tags")) & tags(git.get("tags"))
    return max((release_number(tag) for tag in at_head), default=0)


def newer_or_unknown(record: Mapping[str, Any], release: int) -> bool:
    """Whether a run comes from a newer release than this one, or from one that cannot be told."""
    try:
        return run_release(record) > release
    except StepError:
        return True


def rival_order(record: Mapping[str, Any], run: str, rival: Mapping[str, Any], name: str) -> str:
    """How another done run of a pinned run's fold-run, one that counts, stands to it.

    The rules page lets a rerun from a newer release, after a code fault, replace the
    first run (section "Order", point 4); between runs of one release the earlier one
    counts, as in the pilot analysis (section "Runs and pins"). So a rival from an older
    release is ``"replaced"``, one from a newer release ``"newer"`` (it should be pinned
    instead), and one of the same release ``"earlier"`` or ``"later"`` by
    ``evaluation.run_order``.
    """
    own, other = run_release(record), run_release(rival)
    if other < own:
        return "replaced"
    if other > own:
        return "newer"
    return "earlier" if run_order(rival, name) < run_order(record, run) else "later"


REPLACED: Final = (
    "{run}: replaced by the pinned rerun of its fold-run from a newer release, after a code"
    ' fault (pilot follow-up checks, section "Order", point 4); the result line names the fix'
)


def replaced_runs(others: Mapping[str, Sequence[Mapping[str, str]]]) -> list[str]:
    """A line for each first run that a pinned rerun from a newer release replaces.

    The jobs print them, so that such a replacement never passes silently.
    """
    return [
        REPLACED.format(run=item["run"])
        for found in others.values()
        for item in found
        if item["status"] == "replaced"
    ]


def other_runs(
    root: Path,
    run: Kept,
    config: Mapping[str, Any],
    first_runs_commit: str,
    study: str = "pilot",
) -> list[dict[str, str]]:
    """The other runs of a pinned run's fold-run that count; refuse a pin that should not be.

    Only the run.json of each other folder of the fold-run is read, never a score. Of a
    run that counts, ``rival_order`` says whether the pinned run still counts: a run of the
    same release that ended earlier, or a rerun from a newer release, refuses the pin. A
    run that does not count (``evaluation.kept_run``) is reported, unless it comes from a
    newer release than the pinned run, or one that cannot be told: then it may be a rerun
    after a code fault that failed or still runs, whose numbers will replace the first
    run's (section "Order", point 4), so the pin is refused and the fold-run waits. A
    record that cannot be read refuses the pin too: which run counts cannot be told.

    Args:
        root: The workspace root.
        run: The pinned run.
        config: The data config, as ``evaluation.kept_run`` reads it.
        first_runs_commit: The pilot's first runs' commit; never used for the second pilot.
        study: The study of the run, ``pilot`` or ``pilot2``: its folder of runs.

    Returns:
        Each other run of the fold-run: ``later`` or ``replaced`` (``rival_order``'s word)
        if it counts, ``does not count`` with the reason (``why``) if not.

    Raises:
        StepError: If another run that counts should be pinned instead, or if it cannot be
            ordered beside the pinned run, so that which of them counts cannot be told; if
            a record cannot be read; if a run from a newer release, or one that cannot be
            told, does not count (yet).
    """
    arm, number, fold = run.key
    first = first_runs_commit if study == "pilot" else ""
    own = run_release(run.record)
    found: list[dict[str, str]] = []
    # The training job's folders of this fold-run: <study>-<arm>-r<round>-f<fold>-<time>.
    named = re.compile(rf"{re.escape(f'{study}-{arm}-r{number}-f{fold}-')}[0-9]{{8}}-[0-9]{{6}}")
    for folder in sorted((root / "runs" / study).glob(f"{study}-{arm}-r{number}-f{fold}-*")):
        name = folder.relative_to(root).as_posix()
        if name == run.run or not folder.is_dir() or not named.fullmatch(folder.name):
            continue
        try:
            record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = None
        if not isinstance(record, dict):
            raise StepError(
                f"{run.run} is pinned, but the run.json of {name}, of the same fold-run, is"
                " missing or cannot be read, so which run counts cannot be told"
            )
        if record.get("study", "pilot") != study:
            found.append({"run": name, "status": "does not count", "why": f"not a run of {study}"})
            continue
        try:
            kept_run(record, name, arm, number, fold, config, first)
        except StepError as error:
            if newer_or_unknown(record, own):
                raise StepError(
                    f"{run.run} is pinned, but {name} of the same fold-run comes from a newer"
                    " release, or one that cannot be told, and does not count (yet): a rerun"
                    " after a code fault replaces the first run, so the fold-run waits for it"
                    ' (pilot follow-up checks, section "Order", point 4)'
                ) from None
            why = str(error).removeprefix(f"{name}: ").removeprefix(f"{name} ")
            found.append({"run": name, "status": "does not count", "why": why})
            continue
        try:
            order = rival_order(run.record, run.run, record, name)
        except StepError:
            raise StepError(
                f"{run.run} is pinned, but {name} of the same fold-run counts and the two cannot"
                " be ordered, so which of them counts cannot be told"
            ) from None
        if order == "earlier":
            raise StepError(
                f"{run.run} is pinned, but {name} of the same fold-run counts and ended earlier:"
                ' the earlier run counts (pilot analysis, section "Runs and pins")'
            )
        if order == "newer":
            raise StepError(
                f"{run.run} is pinned, but {name} of the same fold-run counts and comes from a"
                " newer release: its numbers replace the first ones (pilot follow-up checks,"
                ' section "Order", point 4)'
            )
        found.append({"run": name, "status": order})
    return found
