"""The voice model: does the voice carry the label in the pilot's data at all?

``docs/pilot_followup.md``, section "The voice model", fixes the model, and
``configs/pilot/voice_model.yaml`` holds its settings (``VoiceModelSettings``). It is a
logistic regression from 119 voice measures per participant to the label, adapted from the
model of Perez-Toro et al. 2026 (https://arxiv.org/abs/2610.06465), whose paper names its
three groups of measures and its classifier but lists neither its timing measures nor how
any measure is extracted. This module holds:

- the timing measures of the study's own: the pauses of a segment's parts
  (``pause_lengths``) beside the probe's speech rate and pause ratio
  (``probe.timing_targets``), and a session's reply delays and own gaps from its turn
  times (``turn_measures``); each measure is summarised per participant by five statistics
  (``summary``);
- the affect model that the paper names (``Wav2Vec2Affect``), a wav2vec 2.0 model that
  rates arousal, dominance and valence, with the check of its ratings of silence
  (``check_silence``);
- the participants' numbers by group and the groups of each row of the table
  (``Measures``, ``ROWS``);
- the paper's fixed classifier (``fit_fixed``) on the pilot's folds (``fold_runs``), with a
  participant's missing number filled with the training participants' mean
  (``probe.training_fill``);
- the numbers: each fold's AUROC as an exact fraction (``fold_auroc``), the mean over the
  fold-runs (``mean_auroc``) and in each resample of the participants
  (``resampled_means``), and the reading of the two rows that are read (``band``,
  ``reading``).

The 88 eGeMAPS measures are the probe's (``probe.segment_targets``), and the draws and
intervals are the pilot analysis's (``evaluation.draw_counts``, ``evaluation.interval``).
Every fit sees only its own training participants. Nothing here prints. A refusal names
rules, folds and counts, never a participant's ID, measure, score, label or PHQ-8 total.

transformers and PyTorch are imported inside the functions that use them.
"""

import functools
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, NamedTuple, Protocol

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from listening_beyond_words.cut import Turns, to_ms
from listening_beyond_words.evaluation import pair_wins
from listening_beyond_words.probe import resampled_auroc, training_fill
from listening_beyond_words.runinfo import StepError, item_seed
from listening_beyond_words.views import SAMPLING_RATE
from listening_beyond_words.voicecheck import FUNCTIONAL_NAMES

VIEW: Final = "x0"  # every measure of the audio is taken on the pinned x0 clips
ROUNDS: Final = (1, 2)  # the 10 fold-runs of both rounds
RATINGS: Final = ("arousal", "dominance", "valence")  # the affect model's outputs, in its order
AFFECT_STATISTICS: Final = ("mean", "sd")
STATISTICS: Final = ("mean", "sd", "p10", "p50", "p90")  # of each timing measure
RATE: Final = "speech_rate"
PAUSES: Final = "pause_ratio"
PAUSE_LENGTH: Final = "pause_length"
REPLY_DELAY: Final = "reply_delay"
OWN_GAP: Final = "own_gap"
IN_CLIPS: Final = (RATE, PAUSES, PAUSE_LENGTH)  # from the pinned word times
OUTSIDE_CLIPS: Final = (REPLY_DELAY, OWN_GAP)  # from the DAIC-WOZ turn times
LEVEL_STATISTICS: Final = ("mean", "sd")
# The groups of numbers, as ``Measures`` names them.
EGEMAPS: Final = "egemaps"
AFFECT: Final = "affect"
TIMING_IN: Final = "timing_in_clips"
TIMING_OUT: Final = "timing_outside_clips"
LEVEL: Final = "level"
GENDER: Final = "gender"
# How many numbers each group holds per participant.
SIZES: Final[Mapping[str, int]] = MappingProxyType(
    {
        EGEMAPS: len(FUNCTIONAL_NAMES),
        AFFECT: len(RATINGS) * len(AFFECT_STATISTICS),
        TIMING_IN: len(IN_CLIPS) * len(STATISTICS),
        TIMING_OUT: len(OUTSIDE_CLIPS) * len(STATISTICS),
        LEVEL: len(LEVEL_STATISTICS),
        GENDER: 1,
    }
)
# The rows of the table and the groups that each one's model reads, in the table's order
# (pilot follow-up checks, section "The voice model", bullet "Rows").
ALL: Final = "all_119"
CLIPS: Final = "in_clips_109"
ROWS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        ALL: (EGEMAPS, AFFECT, TIMING_IN, TIMING_OUT),
        CLIPS: (EGEMAPS, AFFECT, TIMING_IN),
        "egemaps_88": (EGEMAPS,),
        "affect_6": (AFFECT,),
        "timing_25": (TIMING_IN, TIMING_OUT),
        "timing_in_clips_15": (TIMING_IN,),
        "timing_outside_10": (TIMING_OUT,),
        "affect_timing_31": (AFFECT, TIMING_IN, TIMING_OUT),
        GENDER: (GENDER,),
        "all_119_with_level": (EGEMAPS, AFFECT, TIMING_IN, TIMING_OUT, LEVEL),
    }
)
READ: Final = (ALL, CLIPS)  # the two rows that the reading reads
ROW_KINDS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "read": READ,
        "groups": (
            "egemaps_88",
            "affect_6",
            "timing_25",
            "timing_in_clips_15",
            "timing_outside_10",
            "affect_timing_31",
        ),
        "control": (GENDER,),
        "sensitivity": ("all_119_with_level",),
    }
)
# The bands of a read row's mean AUROC (bullet "Reading").
AS_REPORTED: Final = "as reported"
WEAKER: Final = "weaker than reported"
NOT_SEEN: Final = "not seen"
# The four statements of the reading, word for word (bullet "Reading").
IN_THE_CLIPS: Final = "the voice carries the label in the clips that the audio language model hears"
BETWEEN_TURNS: Final = "the label is carried by the timing between turns, which the clips leave out"
LESS: Final = "the voice carries less than reported"
NOT_SEEN_HERE: Final = "the reported result is not seen on these participants and folds"
BOOTSTRAP_KEYS: Final = ("voice_model", "bootstrap")  # the draws' stream: item_seed(seed, *keys)
_FILE: Final = "voice_model.yaml"
_SOURCE: Final = 'pilot follow-up checks, section "The voice model"'
_TOP_KEYS: Final = (
    "view",
    "partition_rounds",
    "egemaps",
    "affect",
    "timing",
    "level",
    "classifier",
    "rows",
    "differences",
    "reading",
    "bootstrap",
)


# Settings ----------------------------------------------------------------------------------


def _block(value: Any, keys: Sequence[str], where: str) -> Mapping[str, Any]:
    """A mapping with exactly these keys, or a refusal that names them."""
    if not isinstance(value, Mapping) or list(value) != list(keys):
        found = list(value) if isinstance(value, Mapping) else type(value).__name__
        raise StepError(f"{where} must hold exactly {list(keys)}, in this order, not {found}")
    return value


def _fixed(value: Any, expected: Any, where: str) -> None:
    """A setting that names what the voice model computes must be the value that it computes."""
    if value != expected or type(value) is not type(expected):
        raise StepError(
            f"{where} must be {expected!r}, as the voice model computes it ({_SOURCE}), not"
            f" {value!r}"
        )


def _whole(value: Any, minimum: int, where: str) -> int:
    """A whole number of at least ``minimum``; True and False are refused."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise StepError(f"{where} must be a whole number of at least {minimum}, not {value!r}")
    return value


def _positive(value: Any, where: str) -> float:
    """A finite float above 0; a whole number is refused (write 1.0, not 1)."""
    if not isinstance(value, float) or not math.isfinite(value) or value <= 0.0:
        raise StepError(f"{where} must be a finite float above 0, not {value!r}")
    return value


def _decimal(value: Any, where: str) -> Fraction:
    """A float of the config as the exact decimal that the file writes: 0.68 is 17/25."""
    if not isinstance(value, float) or not math.isfinite(value):
        raise StepError(f"{where} must be a finite float, such as 0.68, not {value!r}")
    return Fraction(repr(value))


@dataclass(frozen=True, slots=True)
class VoiceModelSettings:
    """The settings of the voice model, from ``configs/pilot/voice_model.yaml``.

    The settings that name what the voice model computes (its view, rounds, measures,
    statistics, classifier and rows) must be the ones that this code implements, in their
    order; the numbers are checked for their type and range. Each bound of the reading is
    the exact decimal that the file writes.

    Attributes:
        affect_pin: The name of the affect model's pin in ``models_followup.yaml``.
        silence_seconds: The length of the silence that the affect model rates first.
        silence_ratings: Its published ratings of that silence, in the order of ``RATINGS``.
        silence_tolerance: How far each rating may lie from its published value.
        words: The words of each segment, the numerator of the speech rate.
        pause_min_ms: The shortest gap between two words of a part that counts as a pause.
        c: The inverse strength of the classifier's L2 penalty.
        max_iter: The most iterations of lbfgs in a fit.
        differences: The paired differences of the table, first row minus second.
        as_reported_at_least: A read row is "as reported" if its mean AUROC is at least this.
        not_seen_below: It is "not seen" if its mean AUROC lies below this.
        resamples: Resamples of the bootstrap.
        seed: The run seed of the draws' own stream (``rng``).
        levels: The coverages of the percentile intervals: 0.8 and 0.95.
    """

    affect_pin: str
    silence_seconds: float
    silence_ratings: tuple[float, ...]
    silence_tolerance: float
    words: int
    pause_min_ms: int
    c: float
    max_iter: int
    differences: tuple[tuple[str, str], ...]
    as_reported_at_least: Fraction
    not_seen_below: Fraction
    resamples: int
    seed: int
    levels: tuple[float, ...]

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "VoiceModelSettings":
        """Read the settings and check every key and value.

        Args:
            config: The content of ``configs/pilot/voice_model.yaml``.

        Returns:
            The settings.

        Raises:
            StepError: If a key is missing, unknown or out of order, a setting that names
                what the voice model computes is not the one that it computes, or a number
                has the wrong type or lies out of range.
        """
        top = _block(config, _TOP_KEYS, _FILE)
        _fixed(top["view"], VIEW, f"{_FILE}: view")
        _fixed(top["partition_rounds"], list(ROUNDS), f"{_FILE}: partition_rounds")
        egemaps = _block(top["egemaps"], ("rules", "statistics"), f"{_FILE}: egemaps")
        _fixed(egemaps["rules"], "probe", f"{_FILE}: egemaps.rules")
        _fixed(egemaps["statistics"], ["mean"], f"{_FILE}: egemaps.statistics")
        affect = _block(
            top["affect"],
            ("model", "ratings", "unit", "statistics", "silence_check"),
            f"{_FILE}: affect",
        )
        pin = affect["model"]
        if not isinstance(pin, str) or not pin:
            raise StepError(f"{_FILE}: affect.model must name a pin, not {pin!r}")
        _fixed(affect["ratings"], list(RATINGS), f"{_FILE}: affect.ratings")
        _fixed(affect["unit"], "clip", f"{_FILE}: affect.unit")
        _fixed(affect["statistics"], list(AFFECT_STATISTICS), f"{_FILE}: affect.statistics")
        silence = _block(
            affect["silence_check"],
            ("seconds", "ratings", "tolerance"),
            f"{_FILE}: affect.silence_check",
        )
        ratings = silence["ratings"]
        if (
            not isinstance(ratings, list)
            or len(ratings) != len(RATINGS)
            or any(not isinstance(value, float) or not math.isfinite(value) for value in ratings)
        ):
            raise StepError(
                f"{_FILE}: affect.silence_check.ratings must be {len(RATINGS)} finite floats, not"
                f" {ratings!r}"
            )
        timing = _block(
            top["timing"],
            ("words", "in_clips", "outside_clips", "pause_min_ms", "statistics"),
            f"{_FILE}: timing",
        )
        _fixed(timing["in_clips"], list(IN_CLIPS), f"{_FILE}: timing.in_clips")
        _fixed(timing["outside_clips"], list(OUTSIDE_CLIPS), f"{_FILE}: timing.outside_clips")
        _fixed(timing["statistics"], list(STATISTICS), f"{_FILE}: timing.statistics")
        level = _block(top["level"], ("statistics",), f"{_FILE}: level")
        _fixed(level["statistics"], list(LEVEL_STATISTICS), f"{_FILE}: level.statistics")
        classifier = _block(
            top["classifier"],
            ("drop", "standardise", "penalty", "c", "class_weight", "max_iter"),
            f"{_FILE}: classifier",
        )
        for key, expected in (
            ("drop", "zero_variance"),
            ("standardise", "training"),
            ("penalty", "l2"),
            ("class_weight", "balanced"),
        ):
            _fixed(classifier[key], expected, f"{_FILE}: classifier.{key}")
        rows = _block(top["rows"], tuple(ROW_KINDS), f"{_FILE}: rows")
        for kind, names in ROW_KINDS.items():
            _fixed(rows[kind], list(names), f"{_FILE}: rows.{kind}")
        differences = top["differences"]
        if (
            not isinstance(differences, list)
            or not differences
            or any(
                not isinstance(pair, list)
                or len(pair) != 2
                or any(not isinstance(name, str) or name not in ROWS for name in pair)
                or pair[0] == pair[1]
                for pair in differences
            )
            or len({tuple(pair) for pair in differences}) != len(differences)
        ):
            raise StepError(
                f"{_FILE}: differences must be different pairs of two different rows of"
                f" {list(ROWS)}, not {differences!r}"
            )
        reading = _block(
            top["reading"], ("as_reported_at_least", "not_seen_below"), f"{_FILE}: reading"
        )
        high = _decimal(reading["as_reported_at_least"], f"{_FILE}: reading.as_reported_at_least")
        low = _decimal(reading["not_seen_below"], f"{_FILE}: reading.not_seen_below")
        if not 0 < low < high < 1:
            raise StepError(
                f"{_FILE}: reading.not_seen_below must lie below reading.as_reported_at_least,"
                " both between 0 and 1, as AUROCs"
            )
        bootstrap = _block(top["bootstrap"], ("resamples", "seed", "levels"), f"{_FILE}: bootstrap")
        levels = bootstrap["levels"]
        if (
            not isinstance(levels, list)
            or not levels
            or any(not isinstance(level, float) or not 0.0 < level < 1.0 for level in levels)
            or len(set(levels)) != len(levels)
        ):
            raise StepError(
                f"{_FILE}: bootstrap.levels must be different floats between 0 and 1, not"
                f" {levels!r}"
            )
        return cls(
            affect_pin=pin,
            silence_seconds=_positive(silence["seconds"], f"{_FILE}: affect.silence_check.seconds"),
            silence_ratings=tuple(ratings),
            silence_tolerance=_positive(
                silence["tolerance"], f"{_FILE}: affect.silence_check.tolerance"
            ),
            words=_whole(timing["words"], 1, f"{_FILE}: timing.words"),
            pause_min_ms=_whole(timing["pause_min_ms"], 0, f"{_FILE}: timing.pause_min_ms"),
            c=_positive(classifier["c"], f"{_FILE}: classifier.c"),
            max_iter=_whole(classifier["max_iter"], 1, f"{_FILE}: classifier.max_iter"),
            differences=tuple((pair[0], pair[1]) for pair in differences),
            as_reported_at_least=high,
            not_seen_below=low,
            resamples=_whole(bootstrap["resamples"], 2, f"{_FILE}: bootstrap.resamples"),
            seed=_whole(bootstrap["seed"], 0, f"{_FILE}: bootstrap.seed"),
            levels=tuple(levels),
        )

    @property
    def stream(self) -> str:
        """The draws' stream as run.json names it."""
        keys = ", ".join(f'"{key}"' for key in BOOTSTRAP_KEYS)
        return f"runinfo.item_seed({self.seed}, {keys})"

    def rng(self) -> np.random.Generator:
        """The draws' own stream: ``item_seed(seed, "voice_model", "bootstrap")``.

        Pilot follow-up checks, section "The voice model", bullet "Intervals": seed 112, a
        seed that no other step uses, through a stream of its own.
        """
        return np.random.default_rng(item_seed(self.seed, *BOOTSTRAP_KEYS))


# Timing ------------------------------------------------------------------------------------


def pause_lengths(parts: Sequence[tuple[np.ndarray, np.ndarray]], min_ms: int) -> np.ndarray:
    """Return the lengths of a segment's pauses, in seconds.

    A pause is a gap of at least ``min_ms`` between two consecutive words of one part
    (pilot follow-up checks, section "The voice model", bullet "25 timing measures"). The
    gaps between the parts, which the clips replace by silence of one length, are not
    pauses. The times are compared in whole milliseconds, as the cut rule compares them.

    Args:
        parts: For each part, in clip order, its words' start and end times in seconds, in
            time order (as ``probe.timing_targets`` takes them).
        min_ms: The shortest gap that counts as a pause, in milliseconds.

    Returns:
        The pauses' lengths, part by part in time order, shape (n,); empty if there is none.

    Raises:
        ValueError: If a part has no word or its times are not paired.
    """
    found: list[np.ndarray] = []
    for starts, ends in parts:
        first, last = to_ms(starts), to_ms(ends)
        if first.ndim != 1 or first.shape != last.shape or not len(first):
            raise ValueError("each part needs its words' start and end times")
        gaps = first[1:] - last[:-1]
        found.append(gaps[gaps >= min_ms])
    if not found:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(found).astype(np.float64) / 1000.0


def turn_measures(turns: Turns) -> tuple[np.ndarray, np.ndarray]:
    """Return a session's reply delays and own gaps, in seconds, from its turn times.

    Pilot follow-up checks, section "The voice model", bullet "25 timing measures". Only the
    participant's turns within the interview count, from the start of the interviewer's
    first turn to the end of her last; turns that touch or overlap are one turn
    (``cut.Turns.participant``). An interviewer turn lies before a participant turn if it
    starts before the turn and ends after the participant's previous turn (for the first
    turn, any that starts before it): the reply delay is then the turn's start minus the
    latest end of those interviewer turns, negative when the participant starts before she
    has finished. Where no interviewer turn lies before a turn, the time since the end of
    the participant's previous turn is an own gap. A pair of turns with a widened
    interruption between them gives no value: for a reply delay the pair is the
    interviewer turn that ends last and the participant turn, for an own gap the
    participant's previous turn and this one, and an interruption lies between them if it
    starts before the later one starts and ends after the earlier one ends. A session
    without interviewer turns gives neither.

    Args:
        turns: The session's turns, in whole milliseconds (``cut.session_turns``).

    Returns:
        The reply delays and the own gaps, each in time order, shape (n,).
    """
    empty = np.empty(0, dtype=np.float64)
    interviewer = np.asarray(turns.interviewer, dtype=np.int64).reshape(-1, 2)
    if not len(interviewer):
        return empty, empty
    if turns.interview is None:
        begin, end = int(interviewer[:, 0].min()), int(interviewer[:, 1].max())
    else:
        begin, end = turns.interview
    own = np.asarray(turns.participant, dtype=np.int64).reshape(-1, 2)
    own = own[(own[:, 0] >= begin) & (own[:, 1] <= end)]
    own = own[np.lexsort((own[:, 1], own[:, 0]))]
    breaks = np.asarray(turns.interruptions, dtype=np.int64).reshape(-1, 2)

    def between(since: int, until: int) -> bool:
        """Whether an interruption lies between a turn ending at since and one starting at until."""
        return bool(len(breaks)) and bool(((breaks[:, 0] < until) & (breaks[:, 1] > since)).any())

    delays: list[int] = []
    gaps: list[int] = []
    for place, (start, _) in enumerate(own.tolist()):
        previous = int(own[place - 1, 1]) if place else None
        before = interviewer[:, 0] < start
        if previous is not None:
            before &= interviewer[:, 1] > previous
        if before.any():
            latest = int(interviewer[before, 1].max())
            if not between(latest, start):
                delays.append(start - latest)
        elif previous is not None and not between(previous, start):
            gaps.append(start - previous)
    return (
        np.asarray(delays, dtype=np.float64) / 1000.0,
        np.asarray(gaps, dtype=np.float64) / 1000.0,
    )


def summary(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Summarise a participant's values of one timing measure by the five statistics.

    The mean, the population standard deviation (ddof 0) and the 10th, 50th and 90th
    percentiles, with NumPy's linear percentiles (``STATISTICS``).

    Args:
        values: The participant's values of the measure, each finite; possibly none.

    Returns:
        The five numbers, shape (5,); all NaN if there is no value.

    Raises:
        ValueError: If a value is not finite.
    """
    array = np.asarray(values, dtype=np.float64).ravel()
    if not len(array):
        return np.full(len(STATISTICS), np.nan)
    if not np.isfinite(array).all():
        raise ValueError("a timing measure's values must be finite")
    low, middle, high = np.percentile(array, [10.0, 50.0, 90.0], method="linear")
    return np.array([array.mean(), array.std(), low, middle, high], dtype=np.float64)


# The affect model --------------------------------------------------------------------------


class Affect(Protocol):
    """What the voice model needs of the affect model; the tests pass a stand-in."""

    def ratings(self, samples: np.ndarray) -> np.ndarray:
        """Return arousal, dominance and valence of one clip of 16 kHz audio, shape (3,)."""
        ...


@functools.cache
def _affect_class() -> Any:
    """The affect model's class, as its model card defines it, built on first use.

    A wav2vec 2.0 model whose last hidden states are averaged over time and passed to a
    regression head: dropout, a dense layer, tanh, dropout and an output layer of three
    numbers (Wagner et al. 2023, https://arxiv.org/abs/2203.07378).
    """
    import torch
    from transformers.models.wav2vec2.modeling_wav2vec2 import (
        Wav2Vec2Model,
        Wav2Vec2PreTrainedModel,
    )

    class RegressionHead(torch.nn.Module):
        """The head of the affect model: one number per rating."""

        def __init__(self, config: Any) -> None:
            super().__init__()
            self.dense = torch.nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = torch.nn.Dropout(config.final_dropout)
            self.out_proj = torch.nn.Linear(config.hidden_size, config.num_labels)

        def forward(self, features: Any) -> Any:
            hidden = self.dropout(features)
            hidden = torch.tanh(self.dense(hidden))
            return self.out_proj(self.dropout(hidden))

    class EmotionModel(Wav2Vec2PreTrainedModel):
        """wav2vec 2.0 with the regression head on its time-averaged last hidden states."""

        def __init__(self, config: Any) -> None:
            super().__init__(config)
            self.config = config
            self.wav2vec2 = Wav2Vec2Model(config)
            self.classifier = RegressionHead(config)
            self.post_init()

        def forward(self, input_values: Any) -> Any:
            hidden = self.wav2vec2(input_values)[0]
            return self.classifier(torch.mean(hidden, dim=1))

    return EmotionModel


class Wav2Vec2Affect:
    """The affect model, loaded once from its pinned snapshot and reused for every clip.

    Build it with ``Wav2Vec2Affect.load``. The constructor takes the model and its feature
    extractor directly, so that the tests can pass small ones.

    Args:
        model: The affect model, in evaluation mode: normalised samples of shape (1, n) in,
            ratings of shape (1, 3) out.
        extractor: Its feature extractor, which normalises a clip's samples.
    """

    def __init__(self, model: Any, extractor: Any) -> None:
        self._model = model
        self._extractor = extractor

    @classmethod
    def load(cls, snapshot: Path) -> "Wav2Vec2Affect":
        """Load the affect model from a snapshot folder, offline, and check what loaded.

        Every weight of the model must come from the file: a weight that the file lacks
        would keep random values, and the ratings would mean nothing. The model must rate
        the three ratings of ``RATINGS`` in that order, and its feature extractor must
        normalise 16 kHz samples.

        Args:
            snapshot: Folder of the pinned snapshot (see ``models.local_snapshot``).

        Returns:
            The model in evaluation mode, on the CPU, in fp32.

        Raises:
            StepError: If the snapshot does not load, a weight is missing, unused or of
                another shape, the ratings are not those of ``RATINGS``, or the feature
                extractor does not normalise 16 kHz samples.
        """
        import torch
        from transformers import Wav2Vec2FeatureExtractor

        error: Exception | None = None
        model: Any = None
        report: Mapping[str, Any] = {}
        extractor: Any = None
        try:
            model, report = _affect_class().from_pretrained(
                snapshot, local_files_only=True, output_loading_info=True
            )
            extractor = Wav2Vec2FeatureExtractor.from_pretrained(snapshot, local_files_only=True)
        except (OSError, ValueError, RuntimeError) as caught:
            error = caught
        if error is not None:  # raised here, so that nothing chains to the loader's error
            raise StepError(
                f"the affect model's snapshot does not load ({type(error).__name__}); fetch it"
                " on a login node with scripts/fetch_models.py"
                " configs/pilot/models_followup.yaml"
            )
        problems = {
            key: len(report.get(key) or ())
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        }
        if any(problems.values()):
            raise StepError(
                "the affect model did not load every weight of its file:"
                f" {problems['missing_keys']} missing, {problems['unexpected_keys']} unused,"
                f" {problems['mismatched_keys']} of another shape, {problems['error_msgs']}"
                " errors"
            )
        labels = [str(model.config.id2label.get(index)) for index in range(len(RATINGS))]
        if model.config.num_labels != len(RATINGS) or labels != list(RATINGS):
            raise StepError(f"the affect model rates {labels}, not {list(RATINGS)} in that order")
        if extractor.sampling_rate != SAMPLING_RATE or not extractor.do_normalize:
            raise StepError(
                f"the affect model's feature extractor must normalise {SAMPLING_RATE} Hz samples"
            )
        model.to(device="cpu", dtype=torch.float32)
        model.eval()
        return cls(model, extractor)

    def ratings(self, samples: np.ndarray) -> np.ndarray:
        """Rate one clip: arousal, dominance and valence.

        The clip goes through the model whole, in one call of its own, so nothing is
        padded; the feature extractor first normalises its samples to mean 0 and
        variance 1, as the model card does.

        Args:
            samples: The clip as floats, each 16-bit sample n as n / 32768, shape (n,).

        Returns:
            The three ratings in the order of ``RATINGS``, float64 of shape (3,).

        Raises:
            ValueError: If the clip is not one-dimensional floats or holds NaN or inf.
            StepError: If the model is in training mode, where dropout would act, or does
                not give three finite ratings.
        """
        import torch

        if samples.ndim != 1 or not np.issubdtype(samples.dtype, np.floating) or not len(samples):
            raise ValueError(
                f"expected a clip as floats of shape (samples,), got {samples.dtype}"
                f" {samples.shape}"
            )
        if not np.isfinite(samples).all():
            raise ValueError("the clip holds NaN or inf")
        if self._model.training:
            raise StepError("the affect model is in training mode: its dropout would act")
        inputs = self._extractor(
            np.asarray(samples, dtype=np.float32), sampling_rate=SAMPLING_RATE, return_tensors="pt"
        )
        with torch.inference_mode():
            output = self._model(inputs["input_values"])
        values = np.asarray(output.detach().cpu().numpy(), dtype=np.float64)
        if values.shape != (1, len(RATINGS)) or not np.isfinite(values).all():
            raise StepError(
                f"the affect model gave values of shape {values.shape}, not three finite"
                " ratings of one clip"
            )
        return np.asarray(values[0])


def check_silence(
    affect: Affect, seconds: float, expected: Sequence[float], tolerance: float
) -> np.ndarray:
    """Stop unless the affect model gives its published ratings of silence.

    Pilot follow-up checks, section "The voice model", bullet "6 affect measures": before
    any clip is read, the model rates ``seconds`` of zeros, and each rating must lie within
    ``tolerance`` of the value that its model card gives. A model with a weight out of
    place, or one that the normalisation feeds wrongly, would rate silence differently.

    Args:
        affect: The affect model.
        seconds: The length of the silence, at 16 kHz.
        expected: The published ratings, in the order of ``RATINGS``.
        tolerance: How far each rating may lie from its published value.

    Returns:
        The ratings found, shape (3,).

    Raises:
        StepError: If a rating lies further from its published value than the tolerance.
    """
    found = affect.ratings(np.zeros(round(seconds * SAMPLING_RATE), dtype=np.float32))
    wanted = np.asarray(expected, dtype=np.float64)
    if found.shape != wanted.shape or not bool((np.abs(found - wanted) <= tolerance).all()):
        raise StepError(
            f"the affect model rates {seconds:g} s of silence as"
            f" {', '.join(f'{value:.6f}' for value in found.tolist())}, not within"
            f" {tolerance:g} of its published ratings"
            f" {', '.join(f'{value:.6f}' for value in wanted.tolist())}: its weights or its"
            f' normalisation are not the model card\'s ({_SOURCE}, bullet "6 affect measures")'
        )
    return found


# The participants' numbers -----------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Measures:
    """Every participant's numbers, group by group.

    Attributes:
        groups: Each group's numbers (``SIZES``), one row per participant in ascending
            session ID, NaN where a participant has no value, shape (P, k).
    """

    groups: Mapping[str, np.ndarray]

    def __post_init__(self) -> None:
        if set(self.groups) != set(SIZES):
            raise ValueError(f"expected the groups {sorted(SIZES)}, not {sorted(self.groups)}")
        rows = {len(matrix) for matrix in self.groups.values()}
        if len(rows) != 1:
            raise ValueError("every group needs one row per participant")
        for name, matrix in self.groups.items():
            if matrix.ndim != 2 or matrix.shape[1] != SIZES[name]:
                raise ValueError(
                    f"the group {name} holds {SIZES[name]} numbers per participant, not an"
                    f" array of shape {matrix.shape}"
                )

    def matrix(self, row: str) -> np.ndarray:
        """Return the numbers that a row's model reads, its groups side by side.

        Args:
            row: A row of ``ROWS``.

        Returns:
            One row per participant, shape (P, k), float64.

        Raises:
            KeyError: If the row is not one of ``ROWS``.
        """
        return np.concatenate(
            [np.asarray(self.groups[group], dtype=np.float64) for group in ROWS[row]], axis=1
        )


def row_size(row: str) -> int:
    """Return how many numbers a row's model reads per participant: 119 for ``all_119``."""
    return sum(SIZES[group] for group in ROWS[row])


# The fixed classifier ----------------------------------------------------------------------


class ConvergenceError(StepError):
    """A fit of the fixed classifier that did not converge within its iterations."""


@dataclass(frozen=True, eq=False)
class FixedFit:
    """The paper's fixed classifier, fitted on the training participants of one fold-run.

    Attributes:
        selector: scikit-learn's ``VarianceThreshold``: the numbers that vary over the
            training participants.
        scaler: The standardisation of the kept numbers, fitted on the training participants.
        model: scikit-learn's ``LogisticRegression`` (L2, class-balanced weights, lbfgs).
    """

    selector: VarianceThreshold
    scaler: StandardScaler
    model: LogisticRegression

    @property
    def dropped(self) -> int:
        """The numbers dropped because they do not vary over the training participants."""
        return int((~self.selector.get_support()).sum())

    def scores(self, features: np.ndarray) -> np.ndarray:
        """Return the log-odds of new participants, shape (m,)."""
        kept = self.selector.transform(np.asarray(features, dtype=np.float64))
        return np.asarray(
            self.model.decision_function(self.scaler.transform(kept)), dtype=np.float64
        )


def fit_fixed(features: np.ndarray, labels: np.ndarray, c: float, max_iter: int) -> FixedFit:
    """Fit the paper's fixed classifier on the training participants given.

    Pilot follow-up checks, section "The voice model", bullet "Model": the numbers that do
    not vary over the training participants are dropped, the others are standardised with
    the training participants' means and standard deviations, and an L2-penalised logistic
    regression with class-balanced weights is fitted. Nothing is tuned.

    Args:
        features: The training participants' numbers, shape (n, p), every value finite.
        labels: Their labels, 0 or 1, both present.
        c: The inverse strength of the penalty.
        max_iter: The most iterations of lbfgs.

    Returns:
        The fit.

    Raises:
        ConvergenceError: If lbfgs does not converge within ``max_iter`` iterations.
        StepError: If no number varies over the training participants.
        ValueError: If a value is not finite or a class is missing.
    """
    matrix = np.asarray(features, dtype=np.float64)
    label = np.asarray(labels, dtype=np.int64)
    if matrix.ndim != 2 or label.shape != (len(matrix),):
        raise ValueError("expected one label per row of numbers")
    if not np.isfinite(matrix).all():
        raise ValueError("the fixed classifier needs finite numbers")
    if set(label.tolist()) != {0, 1}:
        raise ValueError("the fixed classifier needs both classes among its training rows")
    selector = VarianceThreshold()
    try:
        kept = selector.fit_transform(matrix)
    except ValueError:
        raise StepError(
            "no number of a model varies over the training participants of a fold-run"
        ) from None
    scaler = StandardScaler().fit(kept)
    model = LogisticRegression(C=c, class_weight="balanced", solver="lbfgs", max_iter=max_iter)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(scaler.transform(kept), label)
    except ConvergenceWarning:
        raise ConvergenceError(
            f"a fit of the fixed classifier did not converge in {max_iter} iterations"
        ) from None
    return FixedFit(selector, scaler, model)


class FoldRun(NamedTuple):
    """One fold-run of a row's model: its test participants and their scores.

    Attributes:
        round: The round of the partitions.
        fold: The test fold, as the partitions number it.
        rows: The test participants, as places among the participants, ascending.
        truth: Their labels.
        scores: The model's log-odds for each of them.
        dropped: The numbers dropped in this fold-run, which did not vary in training.
    """

    round: int
    fold: int
    rows: np.ndarray
    truth: np.ndarray
    scores: np.ndarray
    dropped: int


def fold_runs(
    features: np.ndarray,
    labels: np.ndarray,
    folds: Mapping[int, np.ndarray],
    c: float,
    max_iter: int,
    what: str,
) -> list[FoldRun]:
    """Fit and score a row's model in every fold-run of every round.

    In each fold-run the participants of the round's other folds train, and those of the
    test fold are scored. A participant's missing number gets the mean of the fold-run's
    training participants (``probe.training_fill``), so the participants it scores never
    shape it.

    Args:
        features: One row per participant, NaN where a number is missing, shape (P, p).
        labels: Each participant's label, 0 or 1, shape (P,).
        folds: For each round, each participant's test fold, shape (P,).
        c: The inverse strength of the penalty.
        max_iter: The most iterations of lbfgs.
        what: The row, for the message of a fit that does not converge.

    Returns:
        The fold-runs, round by round and fold by fold in ascending order.

    Raises:
        StepError: If a fit does not converge, which stops the job, a number has no value
            among a fold-run's training participants, or none varies there.
        ValueError: If the shapes do not fit or a training set lacks a class.
    """
    matrix = np.asarray(features, dtype=np.float64)
    label = np.asarray(labels, dtype=np.int64)
    if matrix.ndim != 2 or label.shape != (len(matrix),):
        raise ValueError("expected one label per row of numbers")
    found: list[FoldRun] = []
    for round_number in sorted(folds):
        fold_of = np.asarray(folds[round_number], dtype=np.int64)
        if fold_of.shape != (len(matrix),):
            raise ValueError(f"round {round_number}: expected one fold per row of numbers")
        for fold in sorted(set(fold_of.tolist())):
            test = fold_of == fold
            fitted, tested = training_fill(matrix, ~test, test)
            try:
                fit = fit_fixed(fitted, label[~test], c, max_iter)
            except ConvergenceError:
                raise StepError(
                    f"round {round_number}, fold {fold}: the fit of {what} did not converge in"
                    f' {max_iter} iterations, so the job stops ({_SOURCE}, bullet "Model")'
                ) from None
            found.append(
                FoldRun(
                    round_number,
                    fold,
                    np.flatnonzero(test),
                    label[test],
                    fit.scores(tested),
                    fit.dropped,
                )
            )
    return found


# The numbers -------------------------------------------------------------------------------


def fold_auroc(scores: np.ndarray, labels: np.ndarray) -> Fraction:
    """Return a test fold's AUROC as an exact fraction, ties counted as one half.

    The share of the fold's pairs of a positive and a negative participant in which the
    positive one scores higher (``evaluation.pair_wins``). The wins are 0, 1/2 or 1, so
    their sum is exact, and a mean on a bound of the reading is never a rounding artefact.

    Args:
        scores: The model's score of each of the fold's participants, shape (P,).
        labels: Their labels, 0 or 1, shape (P,).

    Returns:
        The AUROC.

    Raises:
        ValueError: If the shapes do not fit, or the fold lacks a class.
    """
    values = np.asarray(scores, dtype=np.float64)
    label = np.asarray(labels, dtype=np.int64)
    if values.ndim != 1 or label.shape != values.shape:
        raise ValueError("expected one score and one label per participant of the fold")
    wins = pair_wins(values[label == 1], values[label == 0])
    if not wins.size:
        raise ValueError("a fold needs a positive and a negative participant")
    return Fraction(round(2.0 * float(wins.sum())), 2 * wins.size)


def mean_auroc(runs: Sequence[FoldRun], rounds: Sequence[int] | None = None) -> Fraction:
    """Return the mean of the fold AUROCs of a row, over all fold-runs or those of some rounds.

    Args:
        runs: The row's fold-runs (``fold_runs``).
        rounds: The rounds to average over; every round if None.

    Returns:
        The mean, exact.

    Raises:
        ValueError: If no fold-run is chosen.
    """
    chosen = [run for run in runs if rounds is None or run.round in rounds]
    if not chosen:
        raise ValueError("a mean AUROC needs at least one fold-run")
    total = sum((fold_auroc(run.scores, run.truth) for run in chosen), Fraction(0))
    return total / len(chosen)


def resampled_means(runs: Sequence[FoldRun], counts: np.ndarray) -> np.ndarray:
    """Return a row's mean AUROC over its fold-runs in each resample of the participants.

    A participant drawn k times counts k times in their test fold of each round, the fitted
    models stay fixed (``probe.resampled_auroc``), and the fold AUROCs are averaged as for
    the point estimate (pilot analysis, section "Intervals").

    Args:
        runs: The row's fold-runs (``fold_runs``).
        counts: How often each participant is drawn in each resample, one column per
            participant in ascending session ID, shape (R, P).

    Returns:
        The mean in each resample, shape (R,).

    Raises:
        ValueError: If there is no fold-run, or a resample draws no positive or no negative
            participant of a fold.
    """
    if not runs:
        raise ValueError("a resampled mean needs at least one fold-run")
    weights = np.asarray(counts)
    total = np.zeros(len(weights), dtype=np.float64)
    for run in runs:
        total += resampled_auroc(run.scores, run.truth, weights[:, run.rows])
    return total / len(runs)


def band(mean: Fraction, settings: VoiceModelSettings) -> str:
    """Return the band of a read row's mean AUROC, compared exactly.

    Pilot follow-up checks, section "The voice model", bullet "Reading": at least
    ``as_reported_at_least`` is "as reported", from ``not_seen_below`` up to it "weaker than
    reported", and below ``not_seen_below`` "not seen".

    Args:
        mean: The row's mean AUROC over the fold-runs (``mean_auroc``).
        settings: The voice model's settings.

    Returns:
        ``AS_REPORTED``, ``WEAKER`` or ``NOT_SEEN``.
    """
    if mean >= settings.as_reported_at_least:
        return AS_REPORTED
    return WEAKER if mean >= settings.not_seen_below else NOT_SEEN


def reading(all_band: str, clips_band: str) -> str:
    """Return the reading of the two rows that are read, word for word.

    Pilot follow-up checks, section "The voice model", bullet "Reading": the 109 "as
    reported"; else all 119 "as reported"; else at least one of them "weaker than
    reported"; else both "not seen".

    Args:
        all_band: The band of ``all_119``.
        clips_band: The band of ``in_clips_109``.

    Returns:
        ``IN_THE_CLIPS``, ``BETWEEN_TURNS``, ``LESS`` or ``NOT_SEEN_HERE``.

    Raises:
        ValueError: If a band is not one of the three.
    """
    bands = (AS_REPORTED, WEAKER, NOT_SEEN)
    if all_band not in bands or clips_band not in bands:
        raise ValueError(f"a band is one of {bands}, not {all_band!r} and {clips_band!r}")
    if clips_band == AS_REPORTED:
        return IN_THE_CLIPS
    if all_band == AS_REPORTED:
        return BETWEEN_TURNS
    return LESS if WEAKER in (all_band, clips_band) else NOT_SEEN_HERE
