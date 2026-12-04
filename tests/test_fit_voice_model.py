"""The voice model's job (scripts/fit_voice_model.py), end to end.

It runs on the light synthetic workspace of voicemodel_fakes: the probe's (labels with their
PHQ-8 totals, partitions, word times and x0's clips, with opensmile's stand-in) and, beside
it, a DAIC-WOZ transcript of every session, the cut settings and the affect model's
snapshot folder, in a clean checkout at the newest release tag. Every row's fold values,
means and intervals are checked against an independent computation from the raw files and
the recorded draws: the measures by hand from the words table, the transcript rows and the
clips, the classifier as scikit-learn's own pipeline, and the bootstrap with scikit-learn's
weighted AUROC. The table's layout, the reading, every guard and pin refusal, the order of
the reads, what was filled and what may leave OMNI are checked one by one
(docs/pilot_followup.md, sections "The voice model", "Order" and "Data protection").
"""

import hashlib
import json
import math
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import yaml
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import voicemodel_fakes as fakes
from listening_beyond_words.evaluation import draw_counts, draws_sha256
from listening_beyond_words.probe import LOUDNESS, segment_targets, target_settings
from listening_beyond_words.runinfo import STOPPED, item_seed
from listening_beyond_words.voicemodel import (
    AS_REPORTED,
    BETWEEN_TURNS,
    IN_THE_CLIPS,
    NOT_SEEN,
    NOT_SEEN_HERE,
    ROWS,
    WEAKER,
    VoiceModelSettings,
    Wav2Vec2Affect,
    row_size,
)
from probe_fakes import CHECKOUT, JOB, SESSIONS, sha256_of
from voicemodel_fakes import (
    INTERRUPTED_SESSION,
    INTERRUPTION_PAD_SECONDS,
    INTERRUPTION_SECONDS,
    MODELS,
    NO_INTERVIEWER_SESSION,
    PAUSE_MIN_MS,
    RESAMPLES,
    SILENCE,
    FakeAffect,
    VoiceWorkspace,
    exchanges,
    make_voice_workspace,
    run_job,
    tiny_snapshot,
)
from wordcheck_fakes import assert_only_aggregates_leave
from x1_fakes import REPO

ORDER = '(pilot follow-up checks, section "Order")'
NA = "not applicable"
SE_CELL = "not computed: differences only"
FOLD_RUNS = [(number, fold) for number in (1, 2) for fold in range(1, 6)]
DIFFERENCES = [
    ("all_119", "gender"),
    ("in_clips_109", "gender"),
    ("all_119", "in_clips_109"),
    ("all_119_with_level", "all_119"),
]
COLUMNS = [
    "model",
    "kind",
    "measures",
    *(f"round_{number}_fold_{fold}" for number, fold in FOLD_RUNS),
    "round_1",
    "round_2",
    "mean",
    "low_80",
    "high_80",
    "low_95",
    "high_95",
    "se",
    "dropped_most",
    "values_filled",
    "participants_filled",
    "mean_exact",
    "band",
]
GROUPS = {
    "egemaps": ("egemaps",),
    "affect": ("affect",),
    "timing_in_clips": ("timing_in_clips",),
    "timing_outside_clips": ("timing_outside_clips",),
    "level": ("level",),
    "gender": ("gender",),
}


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> VoiceWorkspace:
    """The light workspace, with every input written and pinned."""
    return make_voice_workspace(tmp_path_factory.mktemp("built"))


@pytest.fixture
def workspace(built: VoiceWorkspace, tmp_path: Path) -> VoiceWorkspace:
    return built.copy_to(tmp_path)


@pytest.fixture(scope="module")
def done(built: VoiceWorkspace, tmp_path_factory: pytest.TempPathFactory) -> fakes.Ended:
    """One run of the job on a copy of the workspace, which ends done."""
    ended = run_job(built.copy_to(tmp_path_factory.mktemp("done")))
    assert ended.ended == "done", ended.out
    return ended


@pytest.fixture(scope="module")
def by_hand(built: VoiceWorkspace) -> dict[str, np.ndarray]:
    """Every participant's numbers by group, computed once from the raw files."""
    return expected_groups(built)


@pytest.fixture(scope="module")
def draws(built: VoiceWorkspace) -> np.ndarray:
    """The job's draws, drawn again once from its seed and stream."""
    return draws_of(built)


@pytest.fixture(scope="module")
def by_scikit_learn(
    built: VoiceWorkspace, by_hand: dict[str, np.ndarray], draws: np.ndarray
) -> Any:
    """Each row's expected numbers (``expected_numbers``), computed once per row."""
    found: dict[str, tuple[list[float], np.ndarray, int]] = {}

    def numbers(name: str) -> tuple[list[float], np.ndarray, int]:
        if name not in found:
            found[name] = expected_numbers(built, matrix_of(by_hand, name), draws)
        return found[name]

    return numbers


def failure(ended: fakes.Ended) -> str:
    """The job's FAILED line."""
    lines = [line for line in ended.out.splitlines() if line.startswith("FAILED: ")]
    assert ended.ended == "failed", ended.out
    assert len(lines) == 1, ended.out
    return lines[0]


def row_of(table: pd.DataFrame, model: str) -> pd.Series:
    rows = table[table["model"] == model]
    assert len(rows) == 1, model
    return rows.iloc[0]


# The measures, by hand -----------------------------------------------------------------------


def milliseconds(seconds: float) -> int:
    return int(np.rint(seconds * 1000.0))


def five(values: list[float]) -> list[float]:
    """The five statistics of one timing measure; missing if there is no value."""
    if not values:
        return [math.nan] * 5
    array = np.asarray(values, dtype=np.float64)
    return [
        float(array.mean()),
        float(np.sqrt(np.mean((array - array.mean()) ** 2))),
        *(float(value) for value in np.quantile(array, [0.1, 0.5, 0.9], method="linear")),
    ]


def turn_values(session: int) -> tuple[list[float], list[float]]:
    """A session's reply delays and own gaps, from the rows that its transcript was made of."""
    turns = [row for row in exchanges(session) if row[3].strip() and "sync" not in row[3]]
    hers = [(milliseconds(a), milliseconds(b)) for a, b, who, _ in turns if who == "Ellie"]
    own = sorted((milliseconds(a), milliseconds(b)) for a, b, who, _ in turns if who != "Ellie")
    if not hers:
        return [], []
    begin, end = min(a for a, _ in hers), max(b for _, b in hers)
    own = [(a, b) for a, b in own if a >= begin and b <= end]
    breaks = []
    if session == INTERRUPTED_SESSION:
        pad = INTERRUPTION_PAD_SECONDS
        breaks = [
            (
                milliseconds(INTERRUPTION_SECONDS[0] - pad),
                milliseconds(INTERRUPTION_SECONDS[1] + pad),
            )
        ]
    delays: list[float] = []
    gaps: list[float] = []
    for place, (start, _) in enumerate(own):
        before = [b for a, b in hers if a < start and (place == 0 or b > own[place - 1][1])]
        # A pair of turns with an interruption between them gives no value: the interviewer
        # turn that ends last and the reply, or her previous turn and this one.
        since = max(before) if before else (own[place - 1][1] if place else None)
        if since is not None and any(a < start and b > since for a, b in breaks):
            continue
        if before:
            delays.append((start - max(before)) / 1000.0)
        elif place:
            gaps.append((start - own[place - 1][1]) / 1000.0)
    return delays, gaps


def expected_groups(workspace: VoiceWorkspace, affect: Any = None) -> dict[str, np.ndarray]:
    """Every participant's numbers by group, computed from the raw files of the workspace."""
    sessions = sorted(int(session) for session in workspace.labels.index)
    rater = affect if affect is not None else FakeAffect()
    manifest = workspace.manifest().sort_values("segment", ignore_index=True)
    run = workspace.root / workspace.config["view_runs"]["x0"]["run"]
    words = pd.read_parquet(workspace.root / "derived" / "segments" / "run-1" / "words.parquet")
    kept = words[words["kept"]].sort_values(["session", "line", "word_index"])
    measured = target_settings(workspace.config, 40)
    smile = workspace.smile()
    per: dict[int, dict[str, list[Any]]] = {
        session: {"ratings": [], "level": [], "rate": [], "ratio": [], "pauses": [], "88": []}
        for session in sessions
    }
    for session in sessions:
        own = kept[kept["session"] == session]
        clips = manifest[manifest["session"] == session]
        for place, clip in enumerate(clips.itertuples(index=False)):
            chunk = own.iloc[40 * place : 40 * place + 40]
            assert len(chunk) == 40
            span = gaps = 0.0
            times = []
            for _, part in chunk.groupby("line", sort=True):
                starts, ends = part["start"].to_numpy(), part["end"].to_numpy()
                span += float(ends[-1] - starts[0])
                between = starts[1:] - ends[:-1]
                gaps += float(np.clip(between, 0.0, None).sum())
                apart = np.rint(starts[1:] * 1000).astype(int) - np.rint(ends[:-1] * 1000).astype(
                    int
                )
                per[session]["pauses"] += [value / 1000.0 for value in apart if value >= 20]
                times.append((starts, ends))
            per[session]["rate"].append(40 / span)
            per[session]["ratio"].append(gaps / span)
            samples, rate = sf.read(run / str(clip.file), dtype="int16")
            assert rate == 16_000
            per[session]["ratings"].append(rater.ratings((samples / 32768).astype(np.float32)))
            pieces = [
                samples[start:end].astype(np.float64) / 32768
                for start, end in zip(clip.part_starts, clip.part_ends, strict=True)
            ]
            joined = np.concatenate(pieces)
            per[session]["level"].append(20.0 * math.log10(math.sqrt(np.mean(joined**2))))
            found = segment_targets(
                samples, list(clip.part_starts), list(clip.part_ends), times, smile, measured
            )
            per[session]["88"].append(found.measures.to_numpy(dtype=np.float64))
    labels = workspace.labels.loc[sessions]
    groups: dict[str, list[list[float]]] = {name: [] for name in GROUPS}
    for session in sessions:
        own_values = per[session]
        ratings = np.array(own_values["ratings"])
        affect_numbers: list[float] = []
        for column in range(3):
            values = ratings[:, column]
            affect_numbers += [
                float(values.mean()),
                float(np.sqrt(np.mean((values - values.mean()) ** 2))),
            ]
        groups["affect"].append(affect_numbers)
        level = np.array(own_values["level"])
        groups["level"].append(
            [float(level.mean()), float(np.sqrt(np.mean((level - level.mean()) ** 2)))]
        )
        groups["timing_in_clips"].append(
            five(own_values["rate"]) + five(own_values["ratio"]) + five(own_values["pauses"])
        )
        delays, own_gaps = turn_values(session)
        groups["timing_outside_clips"].append(five(delays) + five(own_gaps))
        measures = np.array(own_values["88"])
        with np.errstate(invalid="ignore"):
            counts = (~np.isnan(measures)).sum(axis=0)
            sums = np.where(np.isnan(measures), 0.0, measures).sum(axis=0)
            groups["egemaps"].append(
                list(np.where(counts > 0, sums / np.maximum(counts, 1), np.nan))
            )
        groups["gender"].append([float(labels.loc[session, "gender"] == "female")])
    return {name: np.array(values, dtype=np.float64) for name, values in groups.items()}


def matrix_of(groups: dict[str, np.ndarray], row: str) -> np.ndarray:
    return np.concatenate([groups[group] for group in ROWS[row]], axis=1)


def draws_of(workspace: VoiceWorkspace) -> np.ndarray:
    """The draws that the job made, drawn again from its seed and stream."""
    labels = workspace.labels["label"].sort_index()
    counts, _ = draw_counts(
        labels,
        workspace.partitions,
        np.random.default_rng(item_seed(112, "voice_model", "bootstrap")),
        RESAMPLES,
    )
    return counts.to_numpy()


def expected_numbers(
    workspace: VoiceWorkspace, matrix: np.ndarray, counts: np.ndarray
) -> tuple[list[float], np.ndarray, int]:
    """A row's fold AUROCs, its resampled means and the most numbers dropped, by scikit-learn."""
    sessions = sorted(int(session) for session in workspace.labels.index)
    labels = workspace.labels.loc[sessions, "label"].to_numpy(dtype=np.int64)
    partitions = workspace.partitions
    folds: list[float] = []
    resampled = np.zeros(len(counts))
    dropped = 0
    for number, fold in FOLD_RUNS:
        own = partitions[partitions["round"] == number].set_index("session")["fold"]
        test = own.loc[sessions].to_numpy() == fold
        train = matrix[~test].copy()
        held = matrix[test].copy()
        means = np.nanmean(train, axis=0)
        for block in (train, held):
            holes = np.isnan(block)
            block[holes] = np.take(means, np.nonzero(holes)[1])
        model = make_pipeline(
            VarianceThreshold(),
            StandardScaler(),
            LogisticRegression(C=0.5, class_weight="balanced", solver="lbfgs", max_iter=5000),
        ).fit(train, labels[~test])
        dropped = max(dropped, int((~model[0].get_support()).sum()))
        scores = model.decision_function(held)
        folds.append(float(roc_auc_score(labels[test], scores)))
        resampled += np.array(
            [
                roc_auc_score(labels[test], scores, sample_weight=weights)
                for weights in counts[:, test]
            ]
        )
    return folds, resampled / len(FOLD_RUNS), dropped


def assert_row(row: pd.Series, folds: list[float], resampled: np.ndarray) -> None:
    """A table row holds these fold values, their means and the intervals of these draws."""
    found = [float(row[f"round_{number}_fold_{fold}"]) for number, fold in FOLD_RUNS]
    assert found == pytest.approx(folds, abs=1e-12)
    assert float(row["round_1"]) == pytest.approx(np.mean(folds[:5]), abs=1e-12)
    assert float(row["round_2"]) == pytest.approx(np.mean(folds[5:]), abs=1e-12)
    assert float(row["mean"]) == pytest.approx(np.mean(folds), abs=1e-12)
    for level, name in ((0.8, "80"), (0.95, "95")):
        low, high = np.quantile(resampled, [(1 - level) / 2, (1 + level) / 2], method="linear")
        assert float(row[f"low_{name}"]) == pytest.approx(low, abs=1e-12)
        assert float(row[f"high_{name}"]) == pytest.approx(high, abs=1e-12)


# The job ---------------------------------------------------------------------------------------


def test_the_job_reads_its_inputs_and_writes_its_table_and_record(
    done: fakes.Ended, built: VoiceWorkspace
) -> None:
    assert sorted(path.name for path in done.folder.iterdir()) == ["run.json", "voice_model.csv"]
    info = done.info
    assert (info["status"], info["step"], info["run_id"]) == (
        "done",
        "fit_voice_model",
        f"run-{JOB}",
    )
    assert (info["release"], info["installed_version"], info["git"]) == (
        "v0.1.1",
        "0.1.1",
        CHECKOUT,
    )
    assert info["config"]["sha256"] == hashlib.sha256(built.settings_path.read_bytes()).hexdigest()
    assert info["config"]["content"] == built.settings
    assert info["models_config"]["sha256"] == hashlib.sha256(MODELS.read_bytes()).hexdigest()
    assert (
        info["data_config"]["sha256"] == hashlib.sha256(built.config_path.read_bytes()).hexdigest()
    )
    assert info["settings"]["targets"] == {
        "words": 40,
        "level_rms": 0.05,
        "peak_limit": 0.99,
        "min_samples": 960,
    }
    assert info["inputs"]["labels"] == built.config["labels"]
    assert info["inputs"]["partitions"] == built.config["partitions"]
    assert info["inputs"]["segments"] == built.config["segments"]
    assert info["inputs"]["clips"] == {"x0": built.config["view_runs"]["x0"]}
    assert info["inputs"]["daicwoz_transcripts"] == {
        key: built.config["daicwoz_transcripts"][key] for key in ("run", "sha256")
    }
    assert info["inputs"]["affect"]["repo_id"] == (
        "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
    )
    assert info["inputs"]["affect"]["revision"] == "6eba34a2485ea31cb03600241787c3a5edab8626"
    assert info["environment"]["hf_hub_offline"] == "1"
    counts = info["results"]["counts"]
    assert (counts["participants"], counts["positives"], counts["negatives"]) == (40, 16, 24)
    assert (counts["women"], counts["fold_runs"]) == (20, 10)
    assert (counts["segments"], counts["sessions_without_interviewer_turns"]) == (94, 1)
    assert sorted(counts["folds"]) == ["r1", "r2"]
    table = pd.read_csv(done.folder / "voice_model.csv")
    assert info["outputs"] == {"voice_model.csv": sha256_of(done.folder / "voice_model.csv")}
    assert info["results"]["rows"] == len(table) == 14
    assert f"table: voice_model.csv (14 rows) in derived/voice_model/run-{JOB}" in done.out


def test_the_draws_are_the_pilot_analysiss_from_the_voice_models_own_stream(
    done: fakes.Ended, built: VoiceWorkspace
) -> None:
    labels = built.labels["label"].sort_index()
    counts, redraws = draw_counts(
        labels,
        built.partitions,
        np.random.default_rng(item_seed(112, "voice_model", "bootstrap")),
        RESAMPLES,
    )
    assert done.info["seeds"]["bootstrap"] == {
        "seed": 112,
        "stream": 'runinfo.item_seed(112, "voice_model", "bootstrap")',
        "item_seed": item_seed(112, "voice_model", "bootstrap"),
        "resamples": RESAMPLES,
        "redraws": redraws,
        "draws_sha256": draws_sha256(counts),
    }


def test_the_table_has_one_row_per_model_and_difference(done: fakes.Ended) -> None:
    table = done.table()
    assert list(table.columns) == COLUMNS
    names = [*ROWS, *(f"{first}_minus_{second}" for first, second in DIFFERENCES)]
    assert table["model"].tolist() == names
    assert table["kind"].tolist() == ["model"] * 10 + ["difference"] * 4
    assert table["measures"].tolist() == [str(row_size(name)) for name in ROWS] + [NA] * 4
    assert table["se"].tolist()[:10] == [SE_CELL] * 10
    assert all(float(value) > 0 for value in table["se"].tolist()[10:])
    for column in ("dropped_most", "values_filled", "participants_filled"):
        assert table[column].tolist()[10:] == [NA] * 4
        assert all(value.isdigit() for value in table[column].tolist()[:10])
    # Only the two rows that are read carry their exact mean and their band.
    assert table["band"].tolist() == [NOT_SEEN, NOT_SEEN, *([NA] * 12)]
    assert table["mean_exact"].tolist()[2:] == [NA] * 12
    for place in (0, 1):
        exact = Fraction(table["mean_exact"][place])
        assert float(exact) == pytest.approx(float(table["mean"][place]), abs=1e-15)
    assert not (table == "").to_numpy().any()


@pytest.mark.parametrize("name", list(ROWS))
def test_a_row_equals_an_independent_fit_and_bootstrap_of_the_recorded_draws(
    done: fakes.Ended, by_hand: dict[str, np.ndarray], by_scikit_learn: Any, name: str
) -> None:
    matrix = matrix_of(by_hand, name)
    assert matrix.shape == (40, row_size(name))
    folds, resampled, dropped = by_scikit_learn(name)
    row = row_of(done.table(), name)
    assert_row(row, folds, resampled)
    assert int(row["dropped_most"]) == dropped
    assert int(row["values_filled"]) == int(np.isnan(matrix).sum())
    assert int(row["participants_filled"]) == int(np.isnan(matrix).any(axis=1).sum())


def test_every_difference_is_paired_on_the_same_recorded_draws(
    done: fakes.Ended, by_scikit_learn: Any
) -> None:
    table = done.table()
    for first, second in DIFFERENCES:
        one, other = by_scikit_learn(first), by_scikit_learn(second)
        folds = [a - b for a, b in zip(one[0], other[0], strict=True)]
        resampled = one[1] - other[1]  # resample by resample, so the difference is paired
        row = row_of(table, f"{first}_minus_{second}")
        assert_row(row, folds, resampled)
        assert float(row["se"]) == pytest.approx(np.std(resampled, ddof=1), abs=1e-12)


def test_what_was_left_out_and_filled_is_counted(
    done: fakes.Ended, by_hand: dict[str, np.ndarray]
) -> None:
    results = done.info["results"]
    groups = by_hand
    assert results["missing"] == {
        name: {
            "values": int(np.isnan(groups[name]).sum()),
            "participants": int(np.isnan(groups[name]).any(axis=1).sum()),
        }
        for name in (
            "egemaps",
            "affect",
            "timing_in_clips",
            "timing_outside_clips",
            "level",
            "gender",
        )
    }
    # The session without interviewer turns has no reply delay and no own gap: 10 numbers.
    assert results["missing"]["timing_outside_clips"] == {"values": 10, "participants": 1}
    assert results["missing"]["egemaps"]["participants"] == 1  # the unvoiced participant
    timing = results["timing"]
    delays = [turn_values(session)[0] for session in SESSIONS]
    gaps = [turn_values(session)[1] for session in SESSIONS]
    assert timing["reply_delay"] == {
        "values": sum(map(len, delays)),
        "participants_without_a_value": 1,
    }
    assert timing["own_gap"] == {"values": sum(map(len, gaps)), "participants_without_a_value": 1}
    assert turn_values(NO_INTERVIEWER_SESSION) == ([], [])
    assert len(turn_values(INTERRUPTED_SESSION)[0]) < 6  # a reply after the interruption is out
    assert min(min(values) for values in delays if values) == -0.25  # a reply before her end
    assert timing["speech_rate"] == {"values": 94, "participants_without_a_value": 0}
    assert timing["pause_length"]["values"] == results["clips"]["pauses"] > 0
    clips = results["clips"]
    assert (clips["parts_short"], clips["parts_unmeasured"]) == (1, 3)
    assert clips["segments_without_any_measure"] == 1
    assert f"pauses of at least {PAUSE_MIN_MS} ms" in done.out


def test_the_reading_follows_the_bands_of_the_two_rows_that_are_read(
    done: fakes.Ended, workspace: VoiceWorkspace
) -> None:
    read = done.info["results"]["reading"]
    table = done.table()
    for name in ("all_119", "in_clips_109"):
        assert read[name]["band"] == NOT_SEEN == row_of(table, name)["band"]
        assert read[name]["exact"] == row_of(table, name)["mean_exact"]
        assert float(Fraction(read[name]["exact"])) == read[name]["mean"] < 0.6
        assert f"reading: {name} has a mean AUROC of {read[name]['printed']}: not seen" in done.out
    assert read["statement"] == NOT_SEEN_HERE
    assert read["bounds"] == {"as_reported_at_least": 0.68, "not_seen_below": 0.6}
    assert f"reading: {NOT_SEEN_HERE}" in done.out
    assert done.info["results"]["limits"][0].startswith("limits: the model is adapted")
    # The second limit gives the number of participants, as the page does (189 on OMNI).
    count = len(workspace.labels)
    second = f"limits: the paper has 140 participants and its own folds; here there are {count} in"
    assert done.info["results"]["limits"][1].startswith(second)
    assert second in done.out
    assert sum(line.startswith(("limits: ", "post hoc: ")) for line in done.out.splitlines()) == 5
    # With lower bounds the same numbers are read as "as reported", in the clips.
    workspace.settings["reading"] = {"as_reported_at_least": 0.3, "not_seen_below": 0.2}
    workspace.write_settings()
    lower = run_job(workspace)
    assert lower.ended == "done", lower.out
    assert lower.info["results"]["reading"]["statement"] == IN_THE_CLIPS
    assert lower.table()["band"].tolist()[:2] == [AS_REPORTED, AS_REPORTED]
    assert lower.table()["mean"].tolist() == table["mean"].tolist()


def test_each_read_row_gets_its_own_band_and_the_reading_follows_the_pair(
    workspace: VoiceWorkspace, done: fakes.Ended
) -> None:
    # Bounds between the two rows' exact means, so that one row is "as reported" and the
    # other "not seen": the reading then depends on which row is which.
    means = {name: Fraction(done.info["results"]["reading"][name]["exact"]) for name in READ_ROWS}
    low, high = sorted(means.values())
    assert low < high
    as_reported = Fraction(math.floor(high * 10_000), 10_000)  # at most the higher mean
    not_seen = Fraction(math.floor(low * 10_000) + 1, 10_000)  # above the lower mean
    assert low < not_seen <= as_reported <= high
    workspace.settings["reading"] = {
        "as_reported_at_least": float(as_reported),
        "not_seen_below": float(not_seen),
    }
    workspace.write_settings()
    ended = run_job(workspace)
    assert ended.ended == "done", ended.out
    bands = {name: AS_REPORTED if means[name] == high else NOT_SEEN for name in READ_ROWS}
    read = ended.info["results"]["reading"]
    assert {name: read[name]["band"] for name in READ_ROWS} == bands
    assert ended.table()["band"].tolist()[:2] == [bands[name] for name in READ_ROWS]
    expected = IN_THE_CLIPS if bands["in_clips_109"] == AS_REPORTED else BETWEEN_TURNS
    assert read["statement"] == expected


READ_ROWS = ("all_119", "in_clips_109")


def row_of_value(module: Any, name: str, value: Fraction) -> Any:
    """A model's row whose 10 fold values are all ``value``, exact."""
    return module.Row(
        name, module.MODEL, row_size(name), [value] * 10, [1] * 5 + [2] * 5, np.zeros(1), 0, (0, 0)
    )


@pytest.mark.parametrize(
    ("all_mean", "clips_mean", "bands", "statement"),
    [
        (Fraction(3, 5), Fraction(17, 25), (WEAKER, AS_REPORTED), IN_THE_CLIPS),
        (Fraction(17, 25), Fraction(3, 5), (AS_REPORTED, WEAKER), BETWEEN_TURNS),
    ],
)
def test_the_job_reads_a_mean_exactly_on_a_bound_as_that_bounds_band(
    all_mean: Fraction, clips_mean: Fraction, bands: tuple[str, str], statement: str
) -> None:
    # 0.6 in binary lies below 3/5, so a band read on a float would say "not seen" there.
    from x1_fakes import load_script

    module = load_script("fit_voice_model")
    path = REPO / "configs" / "pilot" / "voice_model.yaml"
    settings = VoiceModelSettings.from_config(yaml.safe_load(path.read_text(encoding="utf-8")))
    job = type("Job", (), {"settings": settings})()
    rows = [
        row_of_value(module, "all_119", all_mean),
        row_of_value(module, "in_clips_109", clips_mean),
    ]
    read = module.read_rows(job, rows)
    assert (read["all_119"]["band"], read["in_clips_109"]["band"]) == bands
    assert read["statement"] == statement


def test_a_rows_dropped_cell_is_the_most_numbers_dropped_in_any_fold_run(
    workspace: VoiceWorkspace,
) -> None:
    dropped = [1, 0, 0, 0, 0, 0, 0, 0, 0, 2]

    def prepare(module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        real = module.fold_runs

        def planted(*args: Any) -> Any:
            found = real(*args)
            if args[-1] == "all_119":
                return [
                    run._replace(dropped=count) for run, count in zip(found, dropped, strict=True)
                ]
            return found

        monkeypatch.setattr(module, "fold_runs", planted)

    ended = run_job(workspace, prepare=prepare)
    assert ended.ended == "done", ended.out
    assert str(row_of(ended.table(), "all_119")["dropped_most"]) == "2"


SENTINEL_RATING = 4.2718281
SENTINEL_LEVEL = -12.345678


class PlantedAffect(FakeAffect):
    """The affect stand-in, with a planted rating on the first clip after the silence check."""

    def ratings(self, samples: np.ndarray) -> np.ndarray:
        found = super().ratings(samples)
        if len(self.clips) == 2:
            found = found.copy()
            found[0] = SENTINEL_RATING
        return found


def test_no_clips_rating_or_level_reaches_a_stream_the_record_or_the_table(
    workspace: VoiceWorkspace,
) -> None:
    def prepare(module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(module, "PROGRESS_EVERY", 1)  # a progress line after every clip
        real = module.segment_targets
        calls: list[int] = []

        def planted(*args: Any, **kwargs: Any) -> Any:
            found = real(*args, **kwargs)
            calls.append(1)
            if len(calls) == 1:
                found.values[LOUDNESS] = SENTINEL_LEVEL
            return found

        monkeypatch.setattr(module, "segment_targets", planted)

    ended = run_job(workspace, prepare=prepare, affect=PlantedAffect())
    assert ended.ended == "done", ended.out
    texts = [
        ended.streams,
        (ended.folder / "run.json").read_text(encoding="utf-8"),
        (ended.folder / "voice_model.csv").read_text(encoding="utf-8"),
    ]
    for text in texts:
        for planted in ("4.2718", "4.271828", "12.3456", "12.3457", "12.345678"):
            assert planted not in text


# The record holds aggregates only: exactly these blocks and keys, so that no number per
# participant or segment can join it unnoticed.
RESULT_KEYS = {
    "counts": {
        "fold_runs",
        "folds",
        "negatives",
        "participants",
        "parts",
        "positives",
        "segments",
        "sessions_without_interviewer_turns",
        "women",
    },
    "affect": {"silence_ratings", "torch_threads"},
    "minutes": {"affect_model", "clips", "models", "participants"},
    "clips": {
        "affect_minutes",
        "affect_seconds_per_clip",
        "opensmile_minutes",
        "parts_short",
        "parts_unmeasured",
        "pauses",
        "segments_without_a_level",
        "segments_without_a_speech_rate",
        "segments_without_any_measure",
        "word_overlaps",
    },
    "timing": {"own_gap", "pause_length", "pause_ratio", "reply_delay", "speech_rate"},
    "missing": {"affect", "egemaps", "gender", "level", "timing_in_clips", "timing_outside_clips"},
    "rows": None,
    "reading": {"all_119", "bounds", "in_clips_109", "statement"},
    "limits": None,
}


def test_the_record_holds_exactly_its_blocks_of_aggregates(done: fakes.Ended) -> None:
    results = done.info["results"]
    assert set(results) == set(RESULT_KEYS)
    for block, keys in RESULT_KEYS.items():
        if keys is not None:
            assert set(results[block]) == keys, block
    assert isinstance(results["rows"], int)
    assert all(isinstance(line, str) for line in results["limits"])
    for measure in RESULT_KEYS["timing"]:
        assert set(results["timing"][measure]) == {"participants_without_a_value", "values"}
    for group in RESULT_KEYS["missing"]:
        assert set(results["missing"][group]) == {"participants", "values"}
    for name in READ_ROWS:
        assert set(results["reading"][name]) == {"band", "exact", "mean", "printed"}
    assert set(results["reading"]["bounds"]) == {"as_reported_at_least", "not_seen_below"}
    assert set(results["affect"]["silence_ratings"]) == {"arousal", "dominance", "valence"}
    # Counts are whole numbers, apart from the folds' class counts per round and fold.
    counts = results["counts"]
    assert all(isinstance(counts[key], int) for key in RESULT_KEYS["counts"] - {"folds"})
    assert set(counts["folds"]) == {"r1", "r2"}
    for folds in counts["folds"].values():
        assert set(folds) == {f"f{fold}" for fold in range(1, 6)}
        assert all(set(found) == {"positives", "negatives"} for found in folds.values())


def test_the_job_refuses_word_times_that_do_not_give_x0s_segments_before_any_clip(
    workspace: VoiceWorkspace,
) -> None:
    session = SESSIONS[0]
    run = workspace.root / workspace.config["segments"]["run"]
    words = pd.read_parquet(run / "words.parquet")
    words = words[~((words["session"] == session) & words["kept"])].reset_index(drop=True)
    words.to_parquet(run / "words.parquet", index=False)
    record = json.loads((run / "run.json").read_text(encoding="utf-8"))
    record["outputs"]["words.parquet"] = sha256_of(run / "words.parquet")
    (run / "run.json").write_text(json.dumps(record), encoding="utf-8")
    rater = FakeAffect()
    ended = run_job(workspace, affect=rater)
    manifest = workspace.manifest()
    missing = int((manifest["session"] == session).sum())
    assert missing > 0
    assert f"the pinned word times do not give the clips of x0: {missing} segments in only one" in (
        failure(ended)
    )
    assert rater.clips == []  # refused before the affect model rated anything
    assert not (ended.folder / "voice_model.csv").exists()


def test_two_runs_write_byte_identical_tables(workspace: VoiceWorkspace, done: fakes.Ended) -> None:
    again = run_job(workspace, job="992")
    assert again.ended == "done", again.out
    assert (again.folder / "voice_model.csv").read_bytes() == (
        done.folder / "voice_model.csv"
    ).read_bytes()


def test_the_affect_model_rates_every_clip_whole_after_its_silence_check(
    workspace: VoiceWorkspace,
) -> None:
    affect = FakeAffect()
    ended = run_job(workspace, affect=affect)
    assert ended.ended == "done", ended.out
    lengths = workspace.manifest().sort_values("segment")["samples"].tolist()
    assert affect.clips == [16_000, *lengths]  # silence first, then each clip once, whole
    assert ended.info["results"]["affect"]["silence_ratings"] == dict(
        zip(("arousal", "dominance", "valence"), SILENCE, strict=True)
    )
    assert "1 s of silence rated arousal 0.5461, dominance 0.6062, valence 0.4043" in ended.out


def test_ratings_of_silence_off_the_published_ones_stop_the_job_before_any_clip(
    workspace: VoiceWorkspace,
) -> None:
    affect = FakeAffect((SILENCE[0], SILENCE[1] + 0.002, SILENCE[2]))
    read: list[str] = []

    def prepare(module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        real = module.read_view_clip

        def watched(*args: Any) -> Any:
            read.append("a clip")
            return real(*args)

        monkeypatch.setattr(module, "read_view_clip", watched)

    ended = run_job(workspace, affect=affect, prepare=prepare)
    assert "not within 0.001 of its published ratings" in failure(ended)
    assert affect.clips == [16_000]
    assert read == []
    assert not (ended.folder / "voice_model.csv").exists()


def test_the_jobs_own_loader_reads_the_snapshot_of_the_workspace(
    workspace: VoiceWorkspace,
) -> None:
    tiny_snapshot(workspace.snapshot)
    model = Wav2Vec2Affect.load(workspace.snapshot)
    silence = model.ratings(np.zeros(16_000, dtype=np.float32))
    workspace.settings["affect"]["silence_check"]["ratings"] = [float(v) for v in silence]
    workspace.write_settings()
    ended = run_job(workspace, real_loader=True)
    assert ended.ended == "done", ended.out
    assert "affect model: every weight loaded from its file" in ended.out
    matrix = matrix_of(expected_groups(workspace, affect=model), "affect_6")
    folds, resampled, _ = expected_numbers(workspace, matrix, draws_of(workspace))
    assert_row(row_of(ended.table(), "affect_6"), folds, resampled)
    # With the published ratings of silence, the small random model is refused.
    workspace.settings["affect"]["silence_check"]["ratings"] = list(SILENCE)
    workspace.write_settings()
    assert "not within 0.001 of its published ratings" in failure(
        run_job(workspace, job="993", real_loader=True)
    )


# Guards and pins --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {"env": {"SLURM_JOB_ID": None}},
            "submit this as a job: scripts/slurm/submit.sh fit_voice_model",
        ),
        (
            {"env": {"HF_HUB_OFFLINE": None}},
            "HF_HUB_OFFLINE is not 1: the job must run offline",
        ),
        (
            {"git": {**CHECKOUT, "dirty": True}},
            f"the checkout has uncommitted changes: the voice model runs only from a release {ORDER}",
        ),
        (
            {"git": {**CHECKOUT, "tags": [], "release_tags": []}},
            "no v0.1.* tag exists in the clone: the voice model runs only from the release that"
            f" holds its code {ORDER}",
        ),
        (
            {"git": {**CHECKOUT, "tags": ["v0.1.0"], "describe": "v0.1.0"}},
            "the checkout (v0.1.0) is not at the newest release tag v0.1.1: the voice model runs"
            " only from it",
        ),
        ({"installed": "0.1.0"}, "the environment holds version 0.1.0 of the code, not 0.1.1"),
        ({"args": ("--trial",)}, "usage: fit_voice_model.py (no arguments)"),
    ],
)
def test_the_job_refuses_outside_a_clean_offline_job_at_the_newest_release(
    workspace: VoiceWorkspace, change: dict[str, Any], message: str
) -> None:
    ended = run_job(
        workspace,
        *change.get("args", ()),
        git=change.get("git"),
        installed=change.get("installed", fakes.INSTALLED),
        env=change.get("env"),
    )
    assert message in failure(ended)
    assert not (workspace.root / "derived" / "voice_model").exists()


def test_the_job_refuses_settings_that_it_does_not_compute(workspace: VoiceWorkspace) -> None:
    workspace.settings["classifier"]["penalty"] = "l1"
    workspace.write_settings()
    assert "voice_model.yaml: classifier.penalty must be 'l2'" in failure(run_job(workspace))
    workspace.settings["classifier"]["penalty"] = "l2"
    workspace.write_settings()
    text = workspace.settings_path.read_text(encoding="utf-8")
    workspace.settings_path.write_text(text + "view: x0\n", encoding="utf-8")
    assert "is given twice" in failure(run_job(workspace))
    workspace.write_settings()
    workspace.settings["affect"]["model"] = "emotion"
    workspace.write_settings()
    assert "models_followup.yaml pins no model 'emotion'" in failure(run_job(workspace))


def rewrite(path: Path, change: Any) -> None:
    """Change a parquet file in place."""
    table = pd.read_parquet(path)
    change(table).to_parquet(path, index=path.name == "labels.parquet")


PIN_CHANGES = {
    "labels": (
        lambda w: w.root / "derived" / "labels" / "run-1" / "labels.parquet",
        lambda table: table.iloc[:-1],
        "the pinned labels do not hold: labels.parquet: SHA-256",
    ),
    "partitions": (
        lambda w: w.root / "derived" / "partitions" / "run-1" / "partitions.parquet",
        lambda table: table.iloc[:-1],
        "the pinned partitions do not hold: partitions.parquet: SHA-256",
    ),
    "word times": (
        lambda w: w.root / "derived" / "segments" / "run-1" / "words.parquet",
        lambda table: table.assign(end=table["end"] + 0.001),
        "the pinned word times do not hold: words.parquet: SHA-256",
    ),
    "x0's manifest": (
        lambda w: w.root / "views" / "x0" / "run-1" / "manifest.parquet",
        lambda table: table.iloc[:-1],
        "the manifest of the pinned clips of x0 does not match its pin",
    ),
}


@pytest.mark.parametrize("name", list(PIN_CHANGES))
def test_the_job_refuses_a_pinned_file_that_does_not_match_before_it_reads_a_clip(
    workspace: VoiceWorkspace, name: str
) -> None:
    where, change, message = PIN_CHANGES[name]
    rewrite(where(workspace), change)
    ended = run_job(workspace)
    assert message in failure(ended)
    assert "clips:" not in ended.out  # no clip was read
    assert "affect model:" not in ended.out  # nor was the affect model loaded
    assert not (ended.folder / "voice_model.csv").exists()


def test_the_job_refuses_transcripts_that_do_not_match_their_pin_or_the_cut_settings(
    workspace: VoiceWorkspace,
) -> None:
    run = workspace.root / "daicwoz" / "run-1"
    path = run / "transcripts" / "301_TRANSCRIPT.csv"
    original = path.read_bytes()
    path.write_bytes(original + b"99.000\t99.500\tEllie\tmore\n")
    ended = run_job(workspace)
    assert (
        "the pinned DAIC-WOZ transcripts and the cut settings do not hold: session 301:"
        " transcript does not match its SHA-256" in failure(ended)
    )
    assert "clips:" not in ended.out
    path.write_bytes(original)
    # A session that the cut settings call one without interviewer turns, but that has some.
    workspace.config["daicwoz_cut"]["no_interviewer_turns"] = [NO_INTERVIEWER_SESSION, 302]
    workspace.write_config()
    assert "session 302 has interviewer turns, against the cut settings" in failure(
        run_job(workspace, job="993")
    )
    workspace.config["daicwoz_cut"]["no_interviewer_turns"] = [NO_INTERVIEWER_SESSION]
    del workspace.config["daicwoz_transcripts"]
    workspace.write_config()
    assert "no DAIC-WOZ transcripts are pinned" in failure(run_job(workspace, job="994"))


def test_the_job_refuses_a_workspace_without_the_affect_models_snapshot(
    workspace: VoiceWorkspace,
) -> None:
    workspace.snapshot.rmdir()
    ended = run_job(workspace)
    assert (
        "the affect model (audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim at 6eba34a2) is"
        " not in the workspace: fetch it on a login node with scripts/fetch_models.py"
        f" {MODELS.as_posix()};" in failure(ended)  # the pins file as the job reads it
    )
    assert "clips:" not in ended.out


def test_a_clip_that_does_not_match_its_row_stops_the_job_naming_its_segment(
    workspace: VoiceWorkspace,
) -> None:
    segment = "317_001"
    path = workspace.root / "views" / "x0" / "run-1" / "317" / f"{segment}.flac"
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))
    ended = run_job(workspace)
    line = failure(ended)
    assert line.startswith(
        f"FAILED: StepError in segment {segment}: segment {segment}: its file does not match the"
        " SHA-256 of its manifest row"
    )
    assert ended.info["error"]["segment"] == segment
    assert not (ended.folder / "voice_model.csv").exists()
    assert_only_aggregates_leave(ended.folder / "run.json", ended.streams)


def closed_but(workspace: VoiceWorkspace, keep: Path) -> list[Path]:
    """Close every file of the workspace but one: a read of any other fails at once."""
    closed = [path for path in workspace.root.rglob("*") if path.is_file() and path != keep]
    for path in closed:
        path.chmod(0)
    return closed


@pytest.mark.parametrize(
    ("case", "message"),
    [
        (
            600,
            "the pinned labels hold 1 participants outside the pilot's sessions, or a"
            " participant twice",
        ),
        (
            "a total below 10",
            "1 labels disagree with their PHQ-8 totals: a participant is positive exactly when"
            ' the total is 10 or more (pilot analysis, section "Data protection")',
        ),
    ],
)
def test_the_job_refuses_labels_before_anything_else_is_read(
    workspace: VoiceWorkspace, case: Any, message: str
) -> None:
    labels = workspace.labels.copy()
    if isinstance(case, int):  # 600 to 718 are the external test
        row = pd.DataFrame(
            {"phq8_total": [3], "label": [0], "gender": ["female"]},
            index=pd.Index([case], name="session"),
        )
        labels = pd.concat([labels, row.astype(labels.dtypes)])
    else:
        assert labels.loc[300, "label"] == 1  # with a total of 10
        labels.loc[300, "phq8_total"] = 9
    path = workspace.root / "derived" / "labels" / "run-1" / "labels.parquet"
    labels.to_parquet(path)
    workspace.config["labels"]["sha256"] = sha256_of(path)
    workspace.write_config()
    closed = closed_but(workspace, path)
    try:
        ended = run_job(workspace)
    finally:
        for file in closed:
            file.chmod(0o600)
    shown, log = failure(ended).split("; traceback frames in ")
    # The whole message, so that nothing is added to it: counts only, no ID, label or total.
    assert shown == f"FAILED: StepError: {message}"
    assert log == str(ended.folder / "errors.log")
    assert not re.search(r"\b(3[0-9][0-9]|600)\b", shown)
    assert "bootstrap:" not in ended.out  # before the draws, and before anything else


def test_a_job_that_slurm_stops_is_left_failed_with_no_table(workspace: VoiceWorkspace) -> None:
    def prepare(module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        def stopped(*args: Any) -> Any:  # what the handler raises
            raise SystemExit(STOPPED)

        monkeypatch.setattr(module, "participant_numbers", stopped)

    ended = run_job(workspace, prepare=prepare)
    assert f"FAILED: SystemExit: {STOPPED}" in failure(ended)
    assert (ended.info["status"], ended.info["error"]["message"]) == ("failed", STOPPED)
    assert (ended.folder / "errors.log").is_file()
    assert not (ended.folder / "voice_model.csv").exists()


@pytest.mark.parametrize(
    ("text", "minutes"),
    [
        ("6:00:00", 360.0),
        ("20:00:00", 1200.0),
        ("1-00:00:00", 1440.0),
        ("1-12:30:00", 2190.0),
        ("30:00", 30.0),
        ("0:30", 0.5),
        ("45", 45.0),
        ("UNLIMITED", None),
        ("", None),
        (None, None),
        ("6:00:xx", None),
    ],
)
def test_the_jobs_limit_is_read_from_squeues_format(
    text: str | None, minutes: float | None
) -> None:
    from x1_fakes import load_script

    assert load_script("fit_voice_model").limit_minutes(text) == minutes


def every_clip(module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "PROGRESS_EVERY", 1)  # a line after every clip


def test_a_job_whose_clips_would_end_too_close_to_its_limit_stops_early_with_no_table(
    workspace: VoiceWorkspace,
) -> None:
    ended = run_job(workspace, prepare=every_clip, env={"LBW_TIME_LIMIT": "0:30"})
    assert "clips: 1 of " in ended.out
    assert "(a limit of 0 min)" in ended.out
    line = failure(ended)
    assert "which leaves less than 20 min for the fits before the job's limit of 0 min" in line
    assert "--partition=medium --time=20:00:00 fit_voice_model" in line
    assert ended.info["status"] == "failed"
    assert not (ended.folder / "voice_model.csv").exists()


def test_a_job_within_its_limit_or_with_none_known_prints_its_pace_and_ends_done(
    workspace: VoiceWorkspace,
) -> None:
    cases = (("6:00:00", "(a limit of 360 min)", "992"), (None, "(no known limit)", "993"))
    for limit, said, job in cases:
        ended = run_job(workspace, job=job, prepare=every_clip, env={"LBW_TIME_LIMIT": limit})
        assert ended.ended == "done", ended.out
        lines = [line for line in ended.out.splitlines() if "measured after" in line]
        assert lines
        assert all(said in line for line in lines)
        assert all("UTC" not in line for line in lines)


def test_a_fit_that_does_not_converge_stops_the_job_with_no_table(
    workspace: VoiceWorkspace,
) -> None:
    workspace.settings["classifier"]["max_iter"] = 1
    workspace.write_settings()
    ended = run_job(workspace)
    assert "the fit of all_119 did not converge in 1 iterations, so the job stops" in failure(ended)
    assert not (ended.folder / "voice_model.csv").exists()


# What may leave OMNI ----------------------------------------------------------------------------


PLANTED_SCORE = 98.7654321


def outputs_of(ended: fakes.Ended) -> list[str]:
    """Everything that the job wrote or printed."""
    texts = [ended.streams]
    if ended.folder.exists():
        texts += [path.read_text(encoding="utf-8") for path in sorted(ended.folder.iterdir())]
    return texts


def leaks(texts: list[str]) -> list[str]:
    """What of the planted score, as written or rounded, or a segment ID shows."""
    found = []
    for text in texts:
        found += [
            shown
            for shown in (f"{PLANTED_SCORE:.3f}"[:-1], f"{PLANTED_SCORE:.3f}")
            if shown in text
        ]
        found += re.findall(r"\b3\d\d_\d{3}\b", text)
    return found


@pytest.mark.parametrize("case", ["done", "a refusal"])
def test_only_aggregates_leave_the_job(
    workspace: VoiceWorkspace, done: fakes.Ended, case: str
) -> None:
    if case == "a refusal":
        rewrite(
            workspace.root / "views" / "x0" / "run-1" / "manifest.parquet",
            lambda table: table.iloc[:-1],
        )
    planted: list[str] = []

    def prepare(module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        # A progress line after every clip, so that a value shown on such a line would be
        # found; and one participant's score in the first fold-run of all 119 is planted.
        monkeypatch.setattr(module, "PROGRESS_EVERY", 1)
        real = module.fold_runs

        def watched(*args: Any) -> Any:
            found = real(*args)
            if args[-1] == "all_119":
                first = found[0]
                scores = first.scores.copy()
                scores[0] = PLANTED_SCORE
                found[0] = first._replace(scores=scores)
                planted.append("all_119")
            return found

        monkeypatch.setattr(module, "fold_runs", watched)

    ended = run_job(workspace, prepare=prepare)
    assert ended.ended == ("failed" if case == "a refusal" else "done"), ended.out
    assert_only_aggregates_leave(ended.folder / "run.json", ended.streams)
    assert leaks(outputs_of(ended)) == []
    if case == "done":
        # The plant reached the job: it moved the first fold-run of all 119.
        assert planted == ["all_119"]
        assert "clips: 10 of 94 measured" in ended.out
        first = row_of(ended.table(), "all_119")["round_1_fold_1"]
        assert first != row_of(done.table(), "all_119")["round_1_fold_1"]
        table = ended.table()
        assert not {"session", "segment", "pid", "segment_id"} & set(table.columns)
        for value in table.to_numpy().ravel():
            try:
                number = float(value)
            except ValueError:
                continue
            assert not (number.is_integer() and int(number) in SESSIONS)
        # The control: the same search finds a planted value or a segment ID that is shown.
        for shown in (f"AUROC {PLANTED_SCORE:.4f}", "303_000"):
            assert leaks([*outputs_of(ended), shown]) != []
    else:
        assert planted == []  # refused before any fit


def test_the_leak_check_fails_on_a_planted_id(done: fakes.Ended, tmp_path: Path) -> None:
    assert_only_aggregates_leave(done.folder / "run.json", done.streams)
    with pytest.raises(AssertionError):
        assert_only_aggregates_leave(done.folder / "run.json", done.streams + "participant 312\n")
    info = done.info
    info["results"]["counts"]["session"] = 312
    planted = tmp_path / "run.json"
    planted.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(AssertionError):
        assert_only_aggregates_leave(planted, done.streams)


# The job file and the committed settings -----------------------------------------------------------


def test_the_job_file_asks_for_16_cpus_and_16_gb_of_the_short_partition_for_six_hours() -> None:
    text = (REPO / "scripts" / "slurm" / "fit_voice_model.sbatch").read_text(encoding="utf-8")
    sbatch = [line for line in text.splitlines() if line.startswith("#SBATCH")]
    assert sbatch == [
        "#SBATCH --job-name=lbw-fit-voice-model",
        "#SBATCH --partition=short",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=16",
        "#SBATCH --mem=16G",
        "#SBATCH --time=06:00:00",
    ]
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail\nsource scripts/slurm/common.sh\n" in text
    assert text.endswith('python scripts/fit_voice_model.py "$@"\n')
    # The job reads its own limit from squeue, and an unknown one stops nothing early.
    limit = 'LBW_TIME_LIMIT="$(squeue -h -j "${SLURM_JOB_ID:-}" -o %l 2> /dev/null || true)"'
    assert f"{limit}\nexport LBW_TIME_LIMIT\n" in text
    first_command = text.splitlines().index("set -euo pipefail")
    assert all(text.splitlines().index(line) < first_command for line in sbatch)
    assert "--gres" not in text  # a CPU job: no GPU is asked for


def test_the_job_reads_the_committed_settings_and_pins() -> None:
    from x1_fakes import load_script

    module = load_script("fit_voice_model")
    assert (REPO / module.SETTINGS).is_file()
    assert (REPO / module.MODELS).is_file()
    assert (REPO / module.CONFIG).is_file()
    settings = yaml.safe_load((REPO / module.SETTINGS).read_text(encoding="utf-8"))
    assert settings["affect"]["model"] in yaml.safe_load(
        (REPO / module.MODELS).read_text(encoding="utf-8")
    )
    assert settings["timing"]["pause_min_ms"] == 250  # the tests' workspace uses a shorter one
    assert settings["bootstrap"]["resamples"] == 10000
