"""The voice model's library (voicemodel.py): settings, measures, classifier and numbers.

docs/pilot_followup.md, section "The voice model". Synthetic data only. The timing measures
are checked against hand counts, the affect model's class and loader on a small random model
written as a snapshot folder (tests/voicemodel_fakes.py), the fixed classifier against
scikit-learn's own pipeline, and every AUROC against scikit-learn's.
"""

import copy
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from listening_beyond_words.cut import Turns
from listening_beyond_words.runinfo import StepError, item_seed
from listening_beyond_words.voicemodel import (
    AFFECT,
    ALL,
    AS_REPORTED,
    BETWEEN_TURNS,
    CLIPS,
    EGEMAPS,
    GENDER,
    IN_THE_CLIPS,
    LESS,
    LEVEL,
    NOT_SEEN,
    NOT_SEEN_HERE,
    RATINGS,
    READ,
    ROW_KINDS,
    ROWS,
    SIZES,
    TIMING_IN,
    TIMING_OUT,
    WEAKER,
    ConvergenceError,
    FoldRun,
    Measures,
    VoiceModelSettings,
    Wav2Vec2Affect,
    _affect_class,
    band,
    check_silence,
    fit_fixed,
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
from voicemodel_fakes import SILENCE, FakeAffect, tiny_config, tiny_snapshot
from x1_fakes import REPO

CONFIG = REPO / "configs" / "pilot" / "voice_model.yaml"


def committed() -> dict[str, Any]:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert isinstance(config, dict)
    return config


def settings() -> VoiceModelSettings:
    return VoiceModelSettings.from_config(committed())


def turns(
    participant: list[tuple[int, int]],
    interviewer: list[tuple[int, int]],
    *,
    interruptions: list[tuple[int, int]] | None = None,
    interview: tuple[int, int] | str | None = "from the interviewer",
) -> Turns:
    """A session's turns in whole milliseconds, as cut.session_turns gives them."""
    hers = np.asarray(interviewer, dtype=np.int64).reshape(-1, 2)
    if interview == "from the interviewer":
        window = (int(hers[:, 0].min()), int(hers[:, 1].max())) if len(hers) else None
    else:
        assert interview is None or isinstance(interview, tuple)
        window = interview
    return Turns(
        participant=np.asarray(participant, dtype=np.int64).reshape(-1, 2),
        interviewer=hers,
        interruptions=np.asarray(interruptions or [], dtype=np.int64).reshape(-1, 2),
        guard_ms=200,
        interview=window,
        split_turns=not len(hers),
    )


# Settings ------------------------------------------------------------------------------------


def test_the_settings_read_the_committed_file() -> None:
    found = settings()
    assert found.affect_pin == "affect"
    assert (found.silence_seconds, found.silence_tolerance) == (1.0, 1.0e-3)
    assert found.silence_ratings == SILENCE
    assert (found.words, found.pause_min_ms) == (40, 250)
    assert (found.c, found.max_iter) == (0.5, 5000)
    assert found.differences == (
        (ALL, GENDER),
        (CLIPS, GENDER),
        (ALL, CLIPS),
        ("all_119_with_level", ALL),
    )
    # Each bound is the exact decimal that the file writes.
    assert found.as_reported_at_least == Fraction(17, 25)
    assert found.not_seen_below == Fraction(3, 5)
    assert (found.resamples, found.seed, found.levels) == (10000, 112, (0.8, 0.95))
    assert found.stream == 'runinfo.item_seed(112, "voice_model", "bootstrap")'


def test_the_draws_come_from_the_voice_models_own_stream() -> None:
    expected = np.random.default_rng(item_seed(112, "voice_model", "bootstrap"))
    assert (
        settings().rng().integers(0, 10**9, 5).tolist() == expected.integers(0, 10**9, 5).tolist()
    )


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("view",), "x2"),
        (("partition_rounds",), [1]),
        (("egemaps", "rules"), "stored"),
        (("egemaps", "statistics"), ["mean", "sd"]),
        (("affect", "ratings"), ["valence", "arousal", "dominance"]),
        (("affect", "unit"), "part"),
        (("affect", "statistics"), ["mean"]),
        (("timing", "in_clips"), ["speech_rate", "pause_ratio"]),
        (("timing", "outside_clips"), ["reply_delay"]),
        (("timing", "statistics"), ["mean", "sd", "p10", "p50", "p95"]),
        (("level", "statistics"), ["mean"]),
        (("classifier", "drop"), "none"),
        (("classifier", "standardise"), "all"),
        (("classifier", "penalty"), "l1"),
        (("classifier", "class_weight"), "none"),
        (("rows", "read"), ["all_119"]),
        (("rows", "groups"), ["egemaps_88"]),
        (("rows", "control"), ["length"]),
        (("rows", "sensitivity"), []),
    ],
)
def test_a_setting_that_names_what_the_model_computes_must_be_the_one_it_computes(
    path: tuple[str, ...], value: Any
) -> None:
    config = committed()
    block = config
    for key in path[:-1]:
        block = block[key]
    block[path[-1]] = value
    with pytest.raises(StepError, match="as the voice model computes it"):
        VoiceModelSettings.from_config(config)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("affect", "model"), "", "must name a pin"),
        (("affect", "model"), 3, "must name a pin"),
        (("affect", "silence_check", "seconds"), 1, "finite float above 0"),
        (("affect", "silence_check", "seconds"), 0.0, "finite float above 0"),
        (("affect", "silence_check", "tolerance"), -1.0e-3, "finite float above 0"),
        (("affect", "silence_check", "ratings"), [0.5, 0.6], "3 finite floats"),
        (("affect", "silence_check", "ratings"), [0.5, 0.6, 1], "3 finite floats"),
        (("timing", "words"), 0, "whole number of at least 1"),
        (("timing", "words"), 40.0, "whole number of at least 1"),
        (("timing", "pause_min_ms"), -1, "whole number of at least 0"),
        (("timing", "pause_min_ms"), True, "whole number of at least 0"),
        (("classifier", "c"), 1, "finite float above 0"),
        (("classifier", "c"), 0.0, "finite float above 0"),
        (("classifier", "max_iter"), 0, "whole number of at least 1"),
        (("differences",), [], "different pairs"),
        (("differences",), [["all_119", "all_119"]], "different pairs"),
        (("differences",), [["all_119", "unknown"]], "different pairs"),
        (("differences",), [["all_119", "gender"], ["all_119", "gender"]], "different pairs"),
        (("differences",), [["all_119", "gender", "affect_6"]], "different pairs"),
        (("reading", "as_reported_at_least"), 0.5, "must lie below"),
        (("reading", "not_seen_below"), 0.0, "must lie below"),
        (("reading", "as_reported_at_least"), 1.0, "must lie below"),
        (("reading", "not_seen_below"), 1, "finite float"),
        (("bootstrap", "resamples"), 1, "whole number of at least 2"),
        (("bootstrap", "seed"), -1, "whole number of at least 0"),
        (("bootstrap", "levels"), [0.8, 0.8], "different floats between 0 and 1"),
        (("bootstrap", "levels"), [1.0], "different floats between 0 and 1"),
        (("bootstrap", "levels"), [], "different floats between 0 and 1"),
    ],
)
def test_a_number_of_the_wrong_type_or_out_of_range_is_refused(
    path: tuple[str, ...], value: Any, message: str
) -> None:
    config = committed()
    block = config
    for key in path[:-1]:
        block = block[key]
    block[path[-1]] = value
    with pytest.raises(StepError, match=message):
        VoiceModelSettings.from_config(config)


def test_a_missing_unknown_or_misplaced_key_is_refused() -> None:
    missing = committed()
    del missing["level"]
    unknown = committed()
    unknown["classifier"]["tol"] = 1.0e-4
    moved = committed()
    moved = {"bootstrap": moved.pop("bootstrap"), **moved}
    nested = committed()
    del nested["affect"]["silence_check"]["tolerance"]
    for config in (missing, unknown, moved, nested, [], "x0"):
        with pytest.raises(StepError, match="must hold exactly"):
            VoiceModelSettings.from_config(config)  # type: ignore[arg-type]


# The rows --------------------------------------------------------------------------------------


def test_each_row_reads_the_numbers_that_its_name_gives() -> None:
    assert dict(SIZES) == {
        EGEMAPS: 88,
        AFFECT: 6,
        TIMING_IN: 15,
        TIMING_OUT: 10,
        LEVEL: 2,
        GENDER: 1,
    }
    assert {name: row_size(name) for name in ROWS} == {
        "all_119": 119,
        "in_clips_109": 109,
        "egemaps_88": 88,
        "affect_6": 6,
        "timing_25": 25,
        "timing_in_clips_15": 15,
        "timing_outside_10": 10,
        "affect_timing_31": 31,
        "gender": 1,
        "all_119_with_level": 121,
    }
    assert [name for names in ROW_KINDS.values() for name in names] == list(ROWS)
    assert READ == (ALL, CLIPS) == ROW_KINDS["read"]
    # The 109 are all 119 without the timing numbers that the clips do not hold.
    assert set(ROWS[ALL]) - set(ROWS[CLIPS]) == {TIMING_OUT}


def groups(count: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {name: rng.normal(size=(count, size)) for name, size in SIZES.items()}


def test_a_rows_matrix_holds_its_groups_side_by_side_in_their_order() -> None:
    found = groups(7, np.random.default_rng(1))
    measures = Measures(found)
    for name, members in ROWS.items():
        matrix = measures.matrix(name)
        assert matrix.shape == (7, row_size(name))
        assert np.array_equal(matrix, np.concatenate([found[group] for group in members], axis=1))
    with pytest.raises(KeyError):
        measures.matrix("all_120")


def test_measures_refuse_a_missing_group_or_a_group_of_another_size() -> None:
    found = groups(5, np.random.default_rng(2))
    without = {name: matrix for name, matrix in found.items() if name != LEVEL}
    with pytest.raises(ValueError, match="expected the groups"):
        Measures(without)
    with pytest.raises(ValueError, match="one row per participant"):
        Measures({**found, GENDER: np.zeros((4, 1))})
    with pytest.raises(ValueError, match="6 numbers per participant"):
        Measures({**found, AFFECT: np.zeros((5, 5))})


# Timing ----------------------------------------------------------------------------------------


def test_pause_lengths_are_the_gaps_of_at_least_the_minimum_within_each_part() -> None:
    first = (np.array([0.0, 0.5, 1.0, 2.0]), np.array([0.3, 0.75, 1.4, 2.2]))  # gaps .2 .25 .6
    second = (np.array([10.0, 10.9]), np.array([10.5, 11.0]))  # gap .4
    found = pause_lengths([first, second], 250)
    assert found.tolist() == [0.25, 0.6, 0.4]
    # The 7.8 s between the two parts is no pause: the clips replace it by one silence.
    assert pause_lengths([first, second], 500).tolist() == [0.6]
    assert pause_lengths([first, second], 0).tolist() == [0.2, 0.25, 0.6, 0.4]
    assert pause_lengths([(np.array([1.0]), np.array([1.2]))], 250).tolist() == []
    assert pause_lengths([], 250).tolist() == []


def test_pauses_are_compared_in_whole_milliseconds_and_overlaps_are_none() -> None:
    part = (np.array([0.0, 0.5, 1.0, 1.3]), np.array([0.2504, 0.7506, 1.4, 1.5]))
    # 0.5 − 0.2504 is 250 ms in whole milliseconds; 1.0 − 0.7506 is 249 ms; the last two
    # words overlap.
    assert pause_lengths([part], 250).tolist() == [0.25]


def test_a_part_without_words_or_with_unpaired_times_is_refused() -> None:
    with pytest.raises(ValueError, match="start and end times"):
        pause_lengths([(np.array([]), np.array([]))], 250)
    with pytest.raises(ValueError, match="start and end times"):
        pause_lengths([(np.array([0.0, 1.0]), np.array([0.5]))], 250)


def test_a_reply_delay_runs_from_the_interviewers_end_to_the_participants_start() -> None:
    found = turns(
        participant=[(2_500, 5_000), (6_000, 7_000), (8_800, 10_000)],
        interviewer=[(0, 2_000), (7_500, 9_000), (11_000, 12_000)],
    )
    delays, gaps = turn_measures(found)
    # 2,500 − 2,000; then no interviewer turn before the second turn: an own gap of
    # 6,000 − 5,000; then a reply that starts 200 ms before she has finished.
    assert delays.tolist() == [0.5, -0.2]
    assert gaps.tolist() == [1.0]


def test_an_interviewer_turn_inside_the_previous_turn_is_no_turn_to_reply_to() -> None:
    inside = turns(
        participant=[(2_500, 6_000), (7_000, 8_000)],
        interviewer=[(0, 2_000), (3_000, 3_400), (9_000, 9_500)],
    )
    delays, gaps = turn_measures(inside)
    assert (delays.tolist(), gaps.tolist()) == ([0.5], [1.0])
    # One that starts inside the previous turn and ends after it is replied to.
    across = turns(
        participant=[(2_500, 6_000), (7_000, 8_000)],
        interviewer=[(0, 2_000), (5_500, 6_500), (9_000, 9_500)],
    )
    delays, gaps = turn_measures(across)
    assert (delays.tolist(), gaps.tolist()) == ([0.5, 0.5], [])


def test_the_latest_end_of_the_interviewer_turns_before_a_turn_counts() -> None:
    found = turns(
        participant=[(10_000, 11_000)],
        interviewer=[(0, 9_000), (2_000, 3_000), (4_000, 9_400), (12_000, 13_000)],
    )
    delays, gaps = turn_measures(found)
    assert (delays.tolist(), gaps.tolist()) == ([0.6], [])


def test_only_turns_within_the_interview_count() -> None:
    found = turns(
        participant=[(0, 500), (1_500, 2_500), (3_000, 3_600), (8_000, 9_500), (9_900, 10_100)],
        interviewer=[(1_000, 1_200), (5_000, 9_000)],
    )
    delays, gaps = turn_measures(found)
    # The first turn ends before her first turn starts, and the last two reach past her last
    # turn's end: three turns do not count. Of the other two, the first replies to her.
    assert (delays.tolist(), gaps.tolist()) == ([0.3], [0.5])


def test_a_turn_after_an_interruption_gives_no_value() -> None:
    found = turns(
        participant=[(2_500, 5_000), (20_000, 21_000), (21_400, 22_000), (30_000, 31_000)],
        interviewer=[(0, 2_000), (25_000, 29_000), (40_000, 41_000)],
        interruptions=[(8_000, 18_000)],
    )
    delays, gaps = turn_measures(found)
    # The second turn follows the interruption: no own gap of 15 s. The others stand.
    assert (delays.tolist(), gaps.tolist()) == ([0.5, 1.0], [0.4])


def test_a_reply_keeps_its_delay_when_the_interruption_lies_before_the_question() -> None:
    # The interruption (4 to 6 s) lies between her first reply and the next question (7 to
    # 8 s), not between that question and her reply to it (8.5 s): every delay stands.
    found = turns(
        participant=[(1_500, 3_000), (8_500, 9_500), (12_000, 13_000)],
        interviewer=[(0, 1_000), (7_000, 8_000), (10_000, 11_000), (14_000, 15_000)],
        interruptions=[(4_000, 6_000)],
    )
    delays, gaps = turn_measures(found)
    assert (delays.tolist(), gaps.tolist()) == ([0.5, 0.5, 1.0], [])
    # The same with the reviewer's second case: the reply at 4.5 s keeps its 0.5 s.
    found = turns(
        participant=[(500, 1_000), (4_500, 5_000)],
        interviewer=[(0, 400), (3_000, 4_000), (6_000, 7_000)],
        interruptions=[(1_500, 2_500)],
    )
    assert turn_measures(found)[0].tolist() == [0.1, 0.5]


def test_a_reply_after_an_interruption_between_the_question_and_it_gives_no_delay() -> None:
    # The question ends at 4 s, the interruption runs from 5 to 6 s, the reply starts at 7 s.
    found = turns(
        participant=[(1_500, 2_000), (7_000, 8_000), (9_500, 10_000)],
        interviewer=[(0, 1_000), (3_000, 4_000), (8_500, 9_000), (11_000, 12_000)],
        interruptions=[(5_000, 6_000)],
    )
    delays, gaps = turn_measures(found)
    assert (delays.tolist(), gaps.tolist()) == ([0.5, 0.5], [])


def test_an_interviewer_turn_lies_before_a_turn_only_if_it_ends_after_her_previous_one() -> None:
    # (1.5, 2.0 s) ends exactly where her previous turn ends: no question lies before her
    # second turn, so it gives an own gap, not a reply delay.
    found = turns(
        participant=[(1_000, 2_000), (2_500, 3_000)],
        interviewer=[(0, 800), (1_500, 2_000), (4_000, 4_500)],
    )
    delays, gaps = turn_measures(found)
    assert (delays.tolist(), gaps.tolist()) == ([0.2], [0.5])


def test_an_interviewer_turn_lies_before_a_turn_only_if_it_starts_before_it() -> None:
    # (3.0, 3.2 s) starts at the same millisecond as her second turn: an own gap of 1 s, not
    # a reply delay of −0.2 s.
    found = turns(
        participant=[(1_000, 2_000), (3_000, 4_000)],
        interviewer=[(0, 500), (3_000, 3_200), (5_000, 5_500)],
    )
    delays, gaps = turn_measures(found)
    assert (delays.tolist(), gaps.tolist()) == ([0.5], [1.0])


def test_an_interruption_that_only_overlaps_the_stretch_between_two_turns_drops_the_value() -> None:
    # The question ends at 4 s, the interruption runs from 3.5 to 5 s, into the question, and
    # the reply starts at 7 s: it overlaps the stretch without lying wholly inside it.
    found = turns(
        participant=[(1_500, 2_000), (7_000, 8_000)],
        interviewer=[(0, 1_000), (3_000, 4_000), (9_000, 9_500)],
        interruptions=[(3_500, 5_000)],
    )
    delays, gaps = turn_measures(found)
    assert (delays.tolist(), gaps.tolist()) == ([0.5], [])


def test_a_session_without_interviewer_turns_gives_neither_measure() -> None:
    found = turns(participant=[(1_000, 2_000), (3_000, 4_000)], interviewer=[])
    delays, gaps = turn_measures(found)
    assert delays.shape == gaps.shape == (0,)
    assert delays.dtype == gaps.dtype == np.float64


def test_without_the_interview_only_rule_the_window_is_her_turns() -> None:
    found = turns(
        participant=[(2_500, 5_000), (6_000, 7_000), (9_500, 9_900)],
        interviewer=[(0, 2_000), (8_000, 9_000)],
        interview=None,
    )
    delays, gaps = turn_measures(found)
    assert (delays.tolist(), gaps.tolist()) == ([0.5], [1.0])


def test_a_summary_holds_the_mean_the_population_sd_and_three_linear_percentiles() -> None:
    found = summary([1.0, 2.0, 3.0, 4.0])
    assert found.tolist() == pytest.approx([2.5, math.sqrt(1.25), 1.3, 2.5, 3.7], abs=1e-12)
    values = np.random.default_rng(3).normal(size=37)
    expected = [
        values.mean(),
        values.std(ddof=0),
        *np.quantile(values, [0.1, 0.5, 0.9], method="linear"),
    ]
    assert summary(values).tolist() == pytest.approx(expected, abs=1e-12)
    assert summary([5.0]).tolist() == [5.0, 0.0, 5.0, 5.0, 5.0]


def test_a_summary_of_no_value_is_missing_and_a_value_that_is_not_finite_is_refused() -> None:
    assert np.isnan(summary([])).all()
    assert summary([]).shape == (5,)
    with pytest.raises(ValueError, match="must be finite"):
        summary([1.0, math.nan])


# The affect model ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("affect") / "snapshot"
    tiny_snapshot(folder)
    return folder


def clip(seconds: float = 1.5, seed: int = 4) -> np.ndarray:
    values = np.random.default_rng(seed).normal(0.0, 0.1, round(seconds * 16_000))
    return np.asarray(values, dtype=np.float32)


def test_the_affect_models_class_is_the_model_cards() -> None:
    import torch

    torch.manual_seed(5)
    model = _affect_class()(tiny_config()).eval()
    inputs = torch.randn(1, 8_000)
    with torch.inference_mode():
        hidden = model.wav2vec2(inputs)[0]
        pooled = hidden.mean(dim=1)  # the last hidden states, averaged over time
        head = model.classifier
        expected = head.out_proj(torch.tanh(head.dense(pooled)))  # dropout does not act
        found = model(inputs)
    assert found.shape == (1, len(RATINGS))
    assert torch.equal(found, expected)
    assert sorted(name for name, _ in model.named_children()) == ["classifier", "wav2vec2"]
    assert _affect_class() is _affect_class()  # built once


def test_the_loader_rates_a_clip_as_the_model_card_does(snapshot: Path) -> None:
    import torch
    from transformers import Wav2Vec2FeatureExtractor

    affect = Wav2Vec2Affect.load(snapshot)
    samples = clip()
    found = affect.ratings(samples)
    model = _affect_class().from_pretrained(snapshot).eval()
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(snapshot)
    # The model card: the processor normalises the signal, then the model reads one clip.
    normalised = (samples - samples.mean()) / np.sqrt(samples.var() + 1e-7)
    by_processor = extractor(samples, sampling_rate=16_000)["input_values"][0]
    assert np.allclose(by_processor, normalised, atol=1e-6)
    with torch.inference_mode():
        expected = model(torch.from_numpy(by_processor.reshape(1, -1)))[0].numpy()
    assert found.dtype == np.float64
    assert found.shape == (3,)
    assert np.array_equal(found, expected.astype(np.float64))
    # Twice the same clip, the same ratings: nothing random acts in evaluation mode.
    assert np.array_equal(affect.ratings(samples), found)
    assert not np.array_equal(affect.ratings(clip(seed=6)), found)


def test_the_ratings_do_not_depend_on_the_clips_level(snapshot: Path) -> None:
    affect = Wav2Vec2Affect.load(snapshot)
    samples = clip()
    assert affect.ratings(samples * 0.25) == pytest.approx(affect.ratings(samples), abs=1e-4)


def edit_weights(folder: Path, change: Any) -> None:
    from safetensors.torch import load_file, save_file

    path = folder / "model.safetensors"
    state = load_file(str(path))
    change(state)
    save_file(state, str(path), metadata={"format": "pt"})


def copied(snapshot: Path, tmp_path: Path) -> Path:
    import shutil

    folder = tmp_path / "snapshot"
    shutil.copytree(snapshot, folder)
    return folder


def test_the_loader_refuses_a_file_that_lacks_a_weight_or_holds_one_too_many(
    snapshot: Path, tmp_path: Path
) -> None:
    import torch

    lacking = copied(snapshot, tmp_path / "lacking")
    edit_weights(lacking, lambda state: state.pop("classifier.out_proj.bias"))
    with pytest.raises(StepError, match="1 missing, 0 unused"):
        Wav2Vec2Affect.load(lacking)
    extra = copied(snapshot, tmp_path / "extra")
    edit_weights(extra, lambda state: state.update({"classifier.other.weight": torch.zeros(2)}))
    with pytest.raises(StepError, match="0 missing, 1 unused"):
        Wav2Vec2Affect.load(extra)


def test_the_loader_reads_the_older_names_of_the_weight_norm(
    snapshot: Path, tmp_path: Path
) -> None:
    # The pinned file was saved by an older transformers, which named the two tensors of the
    # position embedding's weight norm weight_g and weight_v.
    older = copied(snapshot, tmp_path)

    def rename(state: dict[str, Any]) -> None:
        for name in list(state):
            if "parametrizations.weight.original" in name:
                new = name.replace("parametrizations.weight.original0", "weight_g")
                state[new.replace("parametrizations.weight.original1", "weight_v")] = state.pop(
                    name
                )

    edit_weights(older, rename)
    samples = clip()
    assert np.array_equal(
        Wav2Vec2Affect.load(older).ratings(samples), Wav2Vec2Affect.load(snapshot).ratings(samples)
    )


def test_the_loader_refuses_other_ratings_and_an_extractor_that_does_not_fit(
    snapshot: Path, tmp_path: Path
) -> None:
    reordered = copied(snapshot, tmp_path / "reordered")
    config = json.loads((reordered / "config.json").read_text(encoding="utf-8"))
    config["id2label"] = {"0": "valence", "1": "arousal", "2": "dominance"}
    config["label2id"] = {"valence": 0, "arousal": 1, "dominance": 2}
    (reordered / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(StepError, match=r"not .*arousal.*in that order"):
        Wav2Vec2Affect.load(reordered)
    for key, value in (("do_normalize", False), ("sampling_rate", 8_000)):
        other = copied(snapshot, tmp_path / key)
        extractor = json.loads((other / "preprocessor_config.json").read_text(encoding="utf-8"))
        extractor[key] = value
        (other / "preprocessor_config.json").write_text(json.dumps(extractor), encoding="utf-8")
        with pytest.raises(StepError, match="must normalise 16000 Hz samples"):
            Wav2Vec2Affect.load(other)


def test_the_loader_refuses_a_folder_without_a_snapshot(tmp_path: Path) -> None:
    with pytest.raises(StepError, match=r"does not load .*fetch it on a login node"):
        Wav2Vec2Affect.load(tmp_path / "missing")


def test_ratings_refuse_a_clip_that_is_not_finite_floats_and_a_model_in_training_mode(
    snapshot: Path,
) -> None:
    affect = Wav2Vec2Affect.load(snapshot)
    for bad in (np.zeros((2, 100), dtype=np.float32), np.zeros(100, dtype=np.int16), clip()[:0]):
        with pytest.raises(ValueError, match="floats of shape"):
            affect.ratings(bad)
    broken = clip()
    broken[10] = np.nan
    with pytest.raises(ValueError, match="NaN or inf"):
        affect.ratings(broken)
    affect._model.train()
    with pytest.raises(StepError, match="training mode"):
        affect.ratings(clip())


def test_the_loaded_model_is_in_evaluation_mode_in_fp32_on_the_cpu(snapshot: Path) -> None:
    import torch

    model = Wav2Vec2Affect.load(snapshot)._model
    assert not any(module.training for module in model.modules())
    assert {value.dtype for value in model.parameters()} == {torch.float32}
    assert {value.device.type for value in model.parameters()} == {"cpu"}


def test_the_silence_check_passes_within_the_tolerance_and_stops_outside_it() -> None:
    affect = FakeAffect()
    found = check_silence(affect, 1.0, SILENCE, 1.0e-3)
    assert found.tolist() == list(SILENCE)
    assert affect.clips == [16_000]  # one second of zeros at 16 kHz
    near = FakeAffect((SILENCE[0] + 0.0009, SILENCE[1] - 0.0009, SILENCE[2]))
    check_silence(near, 1.0, SILENCE, 1.0e-3)
    for place in range(3):
        moved = list(SILENCE)
        moved[place] += 0.0011
        with pytest.raises(StepError, match=r"silence .* not within 0\.001 of its published"):
            check_silence(FakeAffect(tuple(moved)), 1.0, SILENCE, 1.0e-3)
    assert check_silence(FakeAffect(), 0.5, SILENCE, 1.0e-3).shape == (3,)


def test_a_small_models_ratings_of_silence_are_not_the_published_ones(snapshot: Path) -> None:
    # The check tells the pinned weights from any other: a random model fails it.
    with pytest.raises(StepError, match="not within"):
        check_silence(Wav2Vec2Affect.load(snapshot), 1.0, SILENCE, 1.0e-3)


# The fixed classifier --------------------------------------------------------------------------


def people(
    count: int = 60, numbers: int = 7, seed: int = 7
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Numbers, labels and one round's folds of synthetic participants, with some signal."""
    rng = np.random.default_rng(seed)
    labels = (np.arange(count) % 3 == 0).astype(np.int64)
    matrix = rng.normal(size=(count, numbers)) + 0.8 * labels[:, None] * rng.random(numbers)
    folds = np.arange(count) % 5 + 1
    return matrix, labels, folds


def pipeline(c: float = 0.5) -> Any:
    return make_pipeline(
        VarianceThreshold(),
        StandardScaler(),
        LogisticRegression(C=c, class_weight="balanced", solver="lbfgs", max_iter=5000),
    )


def test_the_fixed_classifier_is_scikit_learns_pipeline_of_the_papers_three_steps() -> None:
    matrix, labels, _ = people()
    fit = fit_fixed(matrix[:45], labels[:45], 0.5, 5000)
    expected = pipeline().fit(matrix[:45], labels[:45]).decision_function(matrix[45:])
    assert fit.scores(matrix[45:]) == pytest.approx(expected, abs=1e-12)
    assert fit.dropped == 0
    assert fit.model.C == 0.5
    assert fit.model.class_weight == "balanced"
    assert fit.model.get_params()["l1_ratio"] in (None, 0, 0.0)  # an L2 penalty


def test_the_weights_are_class_balanced() -> None:
    matrix, labels, _ = people(count=90)
    found = fit_fixed(matrix, labels, 0.5, 5000).scores(matrix)
    plain = make_pipeline(
        VarianceThreshold(), StandardScaler(), LogisticRegression(C=0.5, max_iter=5000)
    )
    unweighted = plain.fit(matrix, labels).decision_function(matrix)
    assert found == pytest.approx(pipeline().fit(matrix, labels).decision_function(matrix))
    # A third of the participants are positive, so balanced weights raise every log-odds.
    assert (found > unweighted).all()


def test_numbers_that_do_not_vary_in_training_are_dropped_and_counted() -> None:
    matrix, labels, _ = people()
    matrix[:45, 2] = 3.0  # constant over the training rows, though not over the others
    matrix[:45, 5] = -1.0
    fit = fit_fixed(matrix[:45], labels[:45], 0.5, 5000)
    assert fit.dropped == 2
    kept = np.delete(matrix, [2, 5], axis=1)
    expected = pipeline().fit(kept[:45], labels[:45]).decision_function(kept[45:])
    assert fit.scores(matrix[45:]) == pytest.approx(expected, abs=1e-12)


def test_no_number_that_varies_is_refused_and_so_is_a_training_set_of_one_class() -> None:
    matrix, labels, _ = people()
    with pytest.raises(StepError, match="no number of a model varies"):
        fit_fixed(np.ones((45, 3)), labels[:45], 0.5, 5000)
    with pytest.raises(ValueError, match="both classes"):
        fit_fixed(matrix[:45], np.zeros(45, dtype=np.int64), 0.5, 5000)
    broken = matrix.copy()
    broken[3, 1] = np.nan
    with pytest.raises(ValueError, match="finite numbers"):
        fit_fixed(broken[:45], labels[:45], 0.5, 5000)
    with pytest.raises(ValueError, match="one label per row"):
        fit_fixed(matrix[:45], labels[:44], 0.5, 5000)


def test_a_fit_that_does_not_converge_is_an_error_of_its_own() -> None:
    matrix, labels, _ = people(count=200, numbers=40)
    with pytest.raises(ConvergenceError, match="did not converge in 1 iterations"):
        fit_fixed(matrix, labels, 0.5, 1)


def folds_of(folds: np.ndarray) -> dict[int, np.ndarray]:
    """Two rounds: the folds given, and the same folds turned round."""
    return {1: folds, 2: folds[::-1].copy()}


def test_fold_runs_train_on_the_other_folds_and_score_the_test_fold() -> None:
    matrix, labels, folds = people()
    runs = fold_runs(matrix, labels, folds_of(folds), 0.5, 5000, "a row")
    assert [(run.round, run.fold) for run in runs] == [
        (number, fold) for number in (1, 2) for fold in range(1, 6)
    ]
    for run in runs:
        test = folds_of(folds)[run.round] == run.fold
        assert run.rows.tolist() == np.flatnonzero(test).tolist()
        assert run.truth.tolist() == labels[test].tolist()
        expected = pipeline().fit(matrix[~test], labels[~test]).decision_function(matrix[test])
        assert run.scores == pytest.approx(expected, abs=1e-12)
        assert run.dropped == 0


def test_the_participants_that_a_fold_run_scores_never_shape_its_fit() -> None:
    matrix, labels, folds = people()
    both = folds_of(folds)
    first = fold_runs(matrix, labels, both, 0.5, 5000, "a row")
    changed = matrix.copy()
    test = both[1] == 3
    changed[test] = changed[test] * 5.0 + 2.0  # other numbers for round 1's third fold
    again = fold_runs(changed, labels, both, 0.5, 5000, "a row")
    # The fit of that fold-run is the same: the unchanged rows get the scores they had.
    own = fit_fixed(matrix[~test], labels[~test], 0.5, 5000)
    assert again[2].scores == pytest.approx(own.scores(changed[test]), abs=1e-12)
    assert not np.allclose(again[2].scores, first[2].scores)


def test_a_missing_number_gets_the_mean_of_the_fold_runs_training_participants() -> None:
    matrix, labels, folds = people()
    holed = matrix.copy()
    holed[4, 1] = np.nan  # a participant of fold 5
    holed[10, 3] = np.nan  # a participant of fold 1
    runs = fold_runs(holed, labels, {1: folds}, 0.5, 5000, "a row")
    for run in runs:
        test = folds == run.fold
        filled = holed.copy()
        means = np.nanmean(holed[~test], axis=0)  # of the training participants only
        filled[np.isnan(filled)] = np.take(means, np.nonzero(np.isnan(filled))[1])
        expected = pipeline().fit(filled[~test], labels[~test]).decision_function(filled[test])
        assert run.scores == pytest.approx(expected, abs=1e-12)
    empty = matrix.copy()
    empty[folds != 2, 0] = np.nan  # no value among the training participants of fold 2
    with pytest.raises(StepError, match="no value among a fit's training participants"):
        fold_runs(empty, labels, {1: folds}, 0.5, 5000, "a row")


def test_a_fold_run_that_does_not_converge_stops_the_job_with_its_round_and_fold() -> None:
    matrix, labels, folds = people(count=200, numbers=40)
    with pytest.raises(
        StepError, match="round 1, fold 1: the fit of all_119 did not converge in 1 iterations"
    ):
        fold_runs(matrix, labels, {1: folds}, 0.5, 1, "all_119")


def test_fold_runs_refuse_shapes_that_do_not_fit() -> None:
    matrix, labels, folds = people()
    with pytest.raises(ValueError, match="one label per row"):
        fold_runs(matrix, labels[:-1], {1: folds}, 0.5, 5000, "a row")
    with pytest.raises(ValueError, match="round 2: expected one fold per row"):
        fold_runs(matrix, labels, {1: folds, 2: folds[:-1]}, 0.5, 5000, "a row")


# The numbers -----------------------------------------------------------------------------------


def test_a_folds_auroc_is_exact_and_counts_ties_as_one_half() -> None:
    scores = np.array([1.0, 1.0, 0.0, 2.0, 1.0])
    labels = np.array([1, 0, 0, 1, 0])
    # Positive 1.0 against 1.0, 0.0 and 1.0: a half, one and a half; positive 2.0 wins thrice.
    assert fold_auroc(scores, labels) == Fraction(5, 6)
    assert float(fold_auroc(scores, labels)) == pytest.approx(roc_auc_score(labels, scores))
    rng = np.random.default_rng(8)
    for _ in range(20):
        values = np.round(rng.normal(size=30), 1)  # rounded, so that scores tie
        truth = rng.integers(0, 2, 30)
        truth[:2] = (0, 1)
        found = fold_auroc(values, truth)
        assert isinstance(found, Fraction)
        assert float(found) == pytest.approx(roc_auc_score(truth, values), abs=1e-12)


def test_a_fold_without_a_class_has_no_auroc() -> None:
    with pytest.raises(ValueError, match="a positive and a negative participant"):
        fold_auroc(np.array([0.1, 0.2]), np.array([1, 1]))
    with pytest.raises(ValueError, match="one score and one label"):
        fold_auroc(np.array([0.1, 0.2]), np.array([1]))


def runs_of(seed: int = 9) -> tuple[list[FoldRun], np.ndarray]:
    matrix, labels, folds = people(seed=seed)
    return fold_runs(matrix, labels, folds_of(folds), 0.5, 5000, "a row"), labels


def test_the_mean_auroc_averages_the_fold_runs_of_the_rounds_asked() -> None:
    runs, _ = runs_of()
    each = [fold_auroc(run.scores, run.truth) for run in runs]
    assert mean_auroc(runs) == sum(each, Fraction(0)) / 10
    assert mean_auroc(runs, [1]) == sum(each[:5], Fraction(0)) / 5
    assert mean_auroc(runs, [2]) == sum(each[5:], Fraction(0)) / 5
    assert mean_auroc(runs) == (mean_auroc(runs, [1]) + mean_auroc(runs, [2])) / 2
    with pytest.raises(ValueError, match="at least one fold-run"):
        mean_auroc(runs, [3])


def test_with_every_count_one_the_resampled_mean_is_the_point_mean() -> None:
    runs, labels = runs_of()
    found = resampled_means(runs, np.ones((3, len(labels)), dtype=np.int64))
    assert found.tolist() == pytest.approx([float(mean_auroc(runs))] * 3, abs=1e-12)


def test_a_participant_drawn_k_times_counts_k_times_in_each_round() -> None:
    runs, labels = runs_of()
    rng = np.random.default_rng(10)
    counts = rng.integers(1, 4, size=(6, len(labels)))  # every fold keeps both classes
    found = resampled_means(runs, counts)
    for resample in range(len(counts)):
        expected = np.mean(
            [
                roc_auc_score(run.truth, run.scores, sample_weight=counts[resample, run.rows])
                for run in runs
            ]
        )
        assert found[resample] == pytest.approx(expected, abs=1e-12)
    with pytest.raises(ValueError, match="at least one fold-run"):
        resampled_means([], counts)


def test_a_band_is_read_exactly_at_its_bounds() -> None:
    chosen = settings()
    tiny = Fraction(1, 10**12)
    assert band(Fraction(17, 25), chosen) == AS_REPORTED
    assert band(Fraction(17, 25) - tiny, chosen) == WEAKER
    assert band(Fraction(3, 5), chosen) == WEAKER
    assert band(Fraction(3, 5) - tiny, chosen) == NOT_SEEN
    assert band(Fraction(3, 4), chosen) == AS_REPORTED
    assert band(Fraction(1, 2), chosen) == NOT_SEEN
    # The float 0.6 lies just below 3/5; the bound is the decimal that the file writes, so
    # a mean equal to that float is below it.
    assert Fraction(0.6) < Fraction(3, 5)
    assert band(Fraction(0.6), chosen) == NOT_SEEN


@pytest.mark.parametrize(
    ("all_band", "clips_band", "expected"),
    [
        (AS_REPORTED, AS_REPORTED, IN_THE_CLIPS),
        (WEAKER, AS_REPORTED, IN_THE_CLIPS),
        (NOT_SEEN, AS_REPORTED, IN_THE_CLIPS),
        (AS_REPORTED, WEAKER, BETWEEN_TURNS),
        (AS_REPORTED, NOT_SEEN, BETWEEN_TURNS),
        (WEAKER, WEAKER, LESS),
        (WEAKER, NOT_SEEN, LESS),
        (NOT_SEEN, WEAKER, LESS),
        (NOT_SEEN, NOT_SEEN, NOT_SEEN_HERE),
    ],
)
def test_the_reading_follows_the_bands_of_the_two_rows(
    all_band: str, clips_band: str, expected: str
) -> None:
    assert reading(all_band, clips_band) == expected


def test_the_reading_refuses_a_band_that_is_none_of_the_three() -> None:
    with pytest.raises(ValueError, match="a band is one of"):
        reading("strong", NOT_SEEN)


def test_the_readings_are_the_pages_four_statements_word_for_word() -> None:
    page = (REPO / "docs" / "pilot_followup.md").read_text(encoding="utf-8")
    for statement in (IN_THE_CLIPS, BETWEEN_TURNS, LESS, NOT_SEEN_HERE):
        assert f": {statement}." in page
    for name in (AS_REPORTED, WEAKER, NOT_SEEN):
        assert f'"{name}"' in page
    config = copy.deepcopy(committed())
    assert f"at least {config['reading']['as_reported_at_least']:.2f} is" in page
    assert f"below {config['reading']['not_seen_below']:.2f} is" in page
