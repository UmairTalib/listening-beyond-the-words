"""The library of the follow-up analyses (followup.py): settings, pins, numbers and the reading.

Synthetic folds only. The numbers are checked against independent computations: each fold's
AUROC against scikit-learn's on the same scores, each resampled AUROC against scikit-learn's
on the rows repeated as often as drawn, the intervals against NumPy's linear percentiles,
and the reading at the exact edges of its bounds (docs/pilot_followup.md, section "CPG
without its reference").
"""

import copy
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import roc_auc_score

from listening_beyond_words.evaluation import (
    AMBER,
    GREEN_BEATS,
    GREEN_ROBUST,
    RED,
    RunPin,
    interval,
    standard_error,
)
from listening_beyond_words.followup import (
    AUROC,
    DIFFERENCE,
    NOREF_ADDS,
    NOREF_COSTS,
    NOREF_MARGIN,
    NOREF_UNREAD,
    SE_CELL,
    Fold,
    Kept,
    NorefSettings,
    Pilot2Settings,
    auroc_number,
    followup_pins,
    noref_reading,
    pilot2_reading,
    pinned_run,
    read_scores,
    rival_order,
    run_release,
    stopping_point,
    summary_row,
)
from listening_beyond_words.runinfo import StepError, item_seed

ROOT = Path(__file__).resolve().parents[1]
NOREF = ROOT / "configs" / "pilot" / "noref.yaml"
SHA = "a" * 64


def committed() -> dict[str, Any]:
    return yaml.safe_load(NOREF.read_text(encoding="utf-8"))


def pin(run: str) -> dict[str, str]:
    return {"run": run, "scores_sha256": SHA, "record_sha256": "b" * 64}


# Settings and pins ------------------------------------------------------------------------------


def test_the_committed_settings_read_as_the_rules_page_fixes_them() -> None:
    settings = NorefSettings.from_config(committed())
    assert settings.arm == "cpg_noref"
    assert settings.pilot_arms == ("zeroshot", "b0", "b1", "cpg")
    assert settings.views == ("x0", "rev")
    assert settings.differences == (("cpg", "cpg_noref"), ("cpg_noref", "b1"), ("cpg_noref", "b0"))
    assert (settings.resamples, settings.seed, settings.levels) == (10_000, 113, (0.8, 0.95))
    assert (settings.reading_view, settings.visible) == ("x0", Fraction(3, 100))
    assert sorted(settings.runs) == [
        ("cpg_noref", number, fold) for number in (1, 2) for fold in range(1, 6)
    ]  # pinned on 2026-12-05, once the runs had ended
    first = settings.rng().integers(0, 2**32, 4)
    expected = np.random.default_rng(item_seed(113, "noref", "bootstrap")).integers(0, 2**32, 4)
    assert first.tolist() == expected.tolist()


# (a change of the committed settings, the message's start)
REFUSALS = [
    (lambda c: c.update(arm="cpg"), "noref.yaml: arm must be 'cpg_noref'"),
    (lambda c: c.update(views=["rev", "x0"]), "noref.yaml: views must be ['x0', 'rev']"),
    (
        lambda c: c.update(differences=[["cpg", "b0"]]),
        "noref.yaml: differences must be [['cpg', 'cpg_noref'], ['cpg_noref', 'b1'],"
        " ['cpg_noref', 'b0']]",
    ),
    (
        lambda c: c.update(
            differences=[["cpg_noref", "cpg"], ["cpg_noref", "b1"], ["cpg_noref", "b0"]]
        ),
        "noref.yaml: differences must be [['cpg', 'cpg_noref']",
    ),
    (
        lambda c: c["reading"].update(visible_at_least=-0.03),
        "noref.yaml: reading.visible_at_least must be 0.03, the pilot's",
    ),
    (
        lambda c: c["reading"].update(visible_at_least=0.05),
        "noref.yaml: reading.visible_at_least must be 0.03, the pilot's",
    ),
    (
        lambda c: c["reading"].update(visible_at_least=3),
        "noref.yaml: reading.visible_at_least must be a finite float",
    ),
    (
        lambda c: c["bootstrap"].update(seed=True),
        "noref.yaml: bootstrap.seed must be 113, the page's",
    ),
    (
        lambda c: c["bootstrap"].update(seed=114),
        "noref.yaml: bootstrap.seed must be 113, the page's",
    ),
    (
        lambda c: c["bootstrap"].update(seed=113.0),
        "noref.yaml: bootstrap.seed must be 113, the page's",
    ),
    (
        lambda c: c["reading"].update(view="rev"),
        "noref.yaml: reading.view must be 'x0', the page's",
    ),
    (
        lambda c: c["bootstrap"].update(levels=[0.9, 0.95]),
        "noref.yaml: bootstrap.levels must be [0.8, 0.95]",
    ),
    (
        lambda c: c["bootstrap"].update(resamples=1),
        "noref.yaml: bootstrap.resamples must be a whole number of at least 2",
    ),
    (lambda c: c.update(notes="x"), "noref.yaml: missing keys [], unknown keys ['notes']"),
    (
        lambda c: c.update(
            runs={"cpg_noref": {"r1": {"f1": pin("runs/pilot/pilot-cpg-r1-f1-20261205-010101")}}}
        ),
        "noref.yaml: runs.cpg_noref.r1.f1: run must be the folder runs/pilot/pilot-cpg_noref-r1-f1-",
    ),
    (
        lambda c: c.update(
            runs={
                "cpg_noref": {"r1": {"f1": pin("runs/pilot/pilot-cpg_noref-r1-f2-20261205-010101")}}
            }
        ),
        "noref.yaml: runs.cpg_noref.r1.f1: run must be the folder runs/pilot/pilot-cpg_noref-r1-f1-",
    ),
    (
        lambda c: c.update(
            runs={
                "cpg_noref": {"r1": {"f1": pin("runs/pilot/pilot-cpg_noref-r2-f1-20261205-010101")}}
            }
        ),
        "noref.yaml: runs.cpg_noref.r1.f1: run must be the folder runs/pilot/pilot-cpg_noref-r1-f1-",
    ),
    (
        lambda c: c.update(
            runs={"cpg": {"r1": {"f1": pin("runs/pilot/pilot-cpg-r1-f1-20261205-010101")}}}
        ),
        "noref.yaml: runs: 'cpg' is not an arm of this check",
    ),
    (
        lambda c: c.update(runs={"cpg_noref": {"r3": {"f1": pin("x")}}}),
        "noref.yaml: runs.cpg_noref: the rounds are r1 and r2",
    ),
    (
        lambda c: c.update(runs={"cpg_noref": {"r1": {"f6": pin("x")}}}),
        "noref.yaml: runs.cpg_noref.r1: the folds are f1 to f5",
    ),
    (
        lambda c: c.update(
            runs={
                "cpg_noref": {
                    "r1": {
                        "f1": {
                            **pin("runs/pilot/pilot-cpg_noref-r1-f1-20261205-010101"),
                            "scores_sha256": "A" * 64,
                        }
                    }
                }
            }
        ),
        "noref.yaml: runs.cpg_noref.r1.f1: scores_sha256 must be a SHA-256 in lowercase hex",
    ),
]


@pytest.mark.parametrize(("change", "message"), REFUSALS, ids=[m[:48] for _, m in REFUSALS])
def test_the_settings_refuse_what_the_rules_page_does_not_fix(change: Any, message: str) -> None:
    content = copy.deepcopy(committed())
    change(content)
    with pytest.raises(
        StepError,
        match="^"
        + message.replace("[", r"\[")
        .replace("]", r"\]")
        .replace("(", r"\(")
        .replace(")", r"\)")
        .replace(".", r"\."),
    ):
        NorefSettings.from_config(content)


PILOT2_FILE = ROOT / "configs" / "pilot2" / "evaluate.yaml"


def committed_pilot2() -> dict[str, Any]:
    return yaml.safe_load(PILOT2_FILE.read_text(encoding="utf-8"))


def test_the_second_pilots_committed_settings_read_as_the_rules_page_fixes_them() -> None:
    settings = Pilot2Settings.from_config(committed_pilot2())
    assert settings.arms == ("zeroshot", "b0", "cpg")
    assert settings.views == ("x0", "rev")
    assert settings.differences == (("cpg", "b0"), ("b0", "zeroshot"), ("cpg", "zeroshot"))
    assert (settings.resamples, settings.seed, settings.levels) == (10_000, 114, (0.8, 0.95))
    assert settings.f3_min_auroc == Fraction(3, 5)
    assert (settings.green_at_least, settings.red_at_most) == (Fraction(3, 100), Fraction(-4, 100))
    assert (settings.saved, settings.untrained) == ((1, 2, 3), 0)
    assert sorted(settings.runs) == [
        (arm, number, fold) for arm in ("b0", "cpg") for number in (1, 2) for fold in range(1, 6)
    ]  # pinned on 2026-12-05, once the runs had ended
    first = settings.rng().integers(0, 2**32, 4)
    expected = np.random.default_rng(item_seed(114, "pilot2", "bootstrap")).integers(0, 2**32, 4)
    assert first.tolist() == expected.tolist()


P2 = "pilot2/evaluate.yaml"
PILOT2_REFUSALS = [
    (lambda c: c.update(arms=["b0", "cpg"]), f"{P2}: arms must be ['zeroshot', 'b0', 'cpg']"),
    (
        lambda c: c.update(differences=[["b0", "cpg"], ["b0", "zeroshot"], ["cpg", "zeroshot"]]),
        f"{P2}: differences must be [['cpg', 'b0']",
    ),
    (lambda c: c["bootstrap"].update(seed=113), f"{P2}: bootstrap.seed must be 114, the page's"),
    (lambda c: c["bootstrap"].update(levels=[0.95]), f"{P2}: bootstrap.levels must be [0.8, 0.95]"),
    (
        lambda c: c["checks"].update(f3_min_auroc=0.55),
        f"{P2}: checks.f3_min_auroc must be 0.6, the pilot's",
    ),
    (
        lambda c: c["checks"].update(f3_min_auroc=1),
        f"{P2}: checks.f3_min_auroc must be a finite float",
    ),
    (
        lambda c: c["rule"].update(green_at_least=0.02),
        f"{P2}: the rule's bounds must be the pilot's, +0.03 and -0.04",
    ),
    (
        lambda c: c["rule"].update(red_at_most=0.04),
        f"{P2}: the rule's bounds must be the pilot's, +0.03 and -0.04",
    ),
    (
        lambda c: c["epochs"].update(saved=[1, 3]),
        f"{P2}: epochs.saved must be [1, 2, 3], the 3 epochs of every run",
    ),
    (
        lambda c: c["epochs"].update(saved=[True, 2, 3]),
        f"{P2}: epochs.saved must be [1, 2, 3], the 3 epochs of every run",
    ),
    (
        lambda c: c["epochs"].update(saved=[1.0, 2.0, 3.0]),
        f"{P2}: epochs.saved must be [1, 2, 3], the 3 epochs of every run",
    ),
    (
        lambda c: c["epochs"].update(untrained=False),
        f"{P2}: epochs.untrained must be 0, the untrained model",
    ),
    (
        lambda c: c["epochs"].update(untrained=0.0),
        f"{P2}: epochs.untrained must be 0, the untrained model",
    ),
    (lambda c: c["bootstrap"].update(seed=114.0), f"{P2}: bootstrap.seed must be 114, the page's"),
    (
        lambda c: c.update(runs={"b1": {"r1": {"f1": pin("x")}}}),
        f"{P2}: runs: 'b1' is not an arm of this check",
    ),
]


@pytest.mark.parametrize(
    ("change", "message"), PILOT2_REFUSALS, ids=[m[:60] for _, m in PILOT2_REFUSALS]
)
def test_the_second_pilots_settings_refuse_what_the_rules_page_does_not_fix(
    change: Any, message: str
) -> None:
    content = copy.deepcopy(committed_pilot2())
    change(content)
    with pytest.raises(StepError, match="^" + re.escape(message)):
        Pilot2Settings.from_config(content)


def test_a_pin_names_its_own_fold_runs_folder_in_its_study() -> None:
    run = "runs/pilot/pilot-cpg_noref-r2-f5-20261205-013000"
    found = followup_pins(
        {"cpg_noref": {"r2": {"f5": pin(run)}}},
        file="noref.yaml",
        study="pilot",
        arms=("cpg_noref",),
    )
    assert list(found) == [("cpg_noref", 2, 5)]
    assert found[("cpg_noref", 2, 5)].run == run
    second = "runs/pilot2/pilot2-cpg-r1-f3-20261205-020000"
    found = followup_pins(
        {"cpg": {"r1": {"f3": pin(second)}}},
        file="evaluate.yaml",
        study="pilot2",
        arms=("b0", "cpg"),
    )
    assert found[("cpg", 1, 3)].run == second
    with pytest.raises(StepError, match="run must be the folder runs/pilot2/pilot2-cpg-r1-f3"):
        followup_pins(
            {"cpg": {"r1": {"f3": pin(run)}}},
            file="evaluate.yaml",
            study="pilot2",
            arms=("b0", "cpg"),
        )


# The numbers ------------------------------------------------------------------------------------


def synthetic_folds(
    seed: int = 3,
) -> tuple[list[Fold], dict[tuple[int, int], pd.Series], pd.DataFrame]:
    """Two rounds of two folds of 9 participants (IDs from 9001), with exact scores and ties."""
    rng = np.random.default_rng(seed)
    sessions = list(range(9001, 9019))
    labels = pd.Series(
        [int(i % 3 == 0) for i in range(len(sessions))], index=pd.Index(sessions, dtype=np.int64)
    )
    folds, scores = [], {}
    for number in (1, 2):
        order = rng.permutation(sessions)
        for fold, members in enumerate((sorted(order[:9]), sorted(order[9:])), start=1):
            chosen = labels.reindex(members).astype("int64")
            folds.append(Fold(number, fold, chosen))
            values = [
                Fraction(int(rng.integers(0, 6)), 4) + Fraction(int(chosen[s]), 2) for s in members
            ]
            scores[(number, fold)] = pd.Series(
                values, index=pd.Index(members, dtype=np.int64), dtype=object
            )
    # 1 to 3 draws each, so that every fold holds both classes in every resample.
    counts = pd.DataFrame(
        rng.integers(1, 4, size=(25, len(sessions))), columns=pd.Index(sessions, dtype=np.int64)
    )
    counts.iloc[0] = 1  # every participant once: the point estimates
    return folds, scores, counts


def test_each_folds_auroc_is_exact_and_each_resample_counts_a_participant_as_often_as_drawn() -> (
    None
):
    folds, scores, counts = synthetic_folds()
    number = auroc_number("cpg", "x0", folds, scores, counts)
    assert (number.name, number.kind, number.view) == ("auroc_cpg", AUROC, "x0")
    for column, fold in enumerate(folds):
        values = scores[fold.key].reindex(fold.labels.index)
        floats = [float(value) for value in values]
        expected = roc_auc_score(fold.labels.to_numpy(), floats)
        assert number.folds[fold.key] == Fraction(expected).limit_denominator(10_000)
        assert number.resampled[0, column] == pytest.approx(expected, abs=1e-12)
        for resample in range(1, len(counts)):
            weights = counts.iloc[resample].reindex(fold.labels.index).to_numpy()
            if not (
                weights[fold.labels.to_numpy() == 1].sum()
                and weights[fold.labels.to_numpy() == 0].sum()
            ):
                continue
            repeated_scores = np.repeat(floats, weights)
            repeated_labels = np.repeat(fold.labels.to_numpy(), weights)
            assert number.resampled[resample, column] == pytest.approx(
                roc_auc_score(repeated_labels, repeated_scores), abs=1e-12
            )
    assert number.mean() == sum(number.folds.values(), Fraction(0)) / 4
    assert number.mean((1,)) == (number.folds[(1, 1)] + number.folds[(1, 2)]) / 2


def test_a_difference_is_paired_fold_by_fold_and_resample_by_resample() -> None:
    folds, scores, counts = synthetic_folds()
    shifted = {key: values.map(lambda v: -v) for key, values in scores.items()}
    first = auroc_number("cpg", "x0", folds, scores, counts)
    second = auroc_number("cpg_noref", "x0", folds, shifted, counts)
    difference = first.minus(second)
    assert (difference.name, difference.kind) == ("cpg_minus_cpg_noref", DIFFERENCE)
    assert difference.folds == {key: first.folds[key] - second.folds[key] for key in first.folds}
    assert np.array_equal(difference.resampled, first.resampled - second.resampled)
    assert difference.mean() == first.mean() - second.mean()


def test_a_summary_row_has_the_means_the_linear_percentile_intervals_and_the_se_of_differences() -> (
    None
):
    folds, scores, counts = synthetic_folds()
    first = auroc_number("cpg", "x0", folds, scores, counts)
    second = auroc_number(
        "b0", "x0", folds, {k: v.map(lambda x: -x) for k, v in scores.items()}, counts
    )
    row = summary_row(first, (0.8, 0.95))
    means = first.resampled.mean(axis=1)
    assert row["mean"] == float(first.mean())
    assert row["mean_exact"] == f"{first.mean().numerator}/{first.mean().denominator}"
    for number in (1, 2):
        own = [value for key, value in first.folds.items() if key[0] == number]
        assert row[f"round_{number}"] == float(sum(own, Fraction(0)) / len(own))
    assert row["round_1"] != row["round_2"]  # the synthetic rounds differ
    assert (row["low_80"], row["high_80"]) == interval(means, 0.8)
    assert row["low_95"] == float(np.percentile(means, 2.5, method="linear"))
    assert row["se"] == SE_CELL
    differences = (first.resampled - second.resampled).mean(axis=1)
    assert differences.std() > 0  # the ranks differ, so ddof matters
    difference = summary_row(first.minus(second), (0.8, 0.95))
    assert difference["se"] == standard_error(differences)
    assert difference["se"] == pytest.approx(
        float(np.std((first.resampled - second.resampled).mean(axis=1), ddof=1))
    )


# The reading ------------------------------------------------------------------------------------

V = Fraction(3, 100)
JUST = Fraction(299, 10_000)


@pytest.mark.parametrize(
    ("d", "e", "statement"),
    [
        (V, Fraction(0), NOREF_ADDS),
        (Fraction(1, 2), Fraction(1, 2), NOREF_ADDS),
        (-V, V, NOREF_COSTS),
        (JUST, V, NOREF_MARGIN),
        (-JUST, Fraction(1, 5), NOREF_MARGIN),
        (JUST, JUST, NOREF_UNREAD),
        (Fraction(0), -V, NOREF_UNREAD),
    ],
)
def test_the_reading_compares_d_and_e_exactly_with_the_visible_size(
    d: Fraction, e: Fraction, statement: str
) -> None:
    assert noref_reading(d, e, V) == statement


# Two runs of one fold-run ----------------------------------------------------------------------


def at(released: list[str], tag: str, finished: str | None) -> dict[str, Any]:
    """A record of a run from the release tag at its checkout, that finished then."""
    record: dict[str, Any] = {"git": {"release_tags": released, "tags": [tag]}}
    if finished is not None:
        record["finished_utc"] = finished
    return record


def test_a_rerun_from_a_newer_release_counts_and_of_one_release_the_earlier_run() -> None:
    first = at(["v0.1.3"], "v0.1.3", "2026-12-05T02:00:00+00:00")
    rerun = at(["v0.1.3", "v0.1.4"], "v0.1.4", "2026-12-06T02:00:00+00:00")
    assert (run_release(first), run_release(rerun)) == (3, 4)
    assert rival_order(first, "a", rerun, "b") == "newer"
    assert rival_order(rerun, "b", first, "a") == "replaced"
    later = at(["v0.1.3"], "v0.1.3", "2026-12-05T03:00:00+00:00")
    assert rival_order(first, "a", later, "c") == "later"
    assert rival_order(later, "c", first, "a") == "earlier"
    same_second = at(["v0.1.3"], "v0.1.3", "2026-12-05T02:00:00+00:00")
    assert rival_order(first, "a", same_second, "b") == "later"  # the folder's name decides
    ten = at([f"v0.1.{n}" for n in range(11)], "v0.1.10", "2026-12-05T01:00:00+00:00")
    nine = at([f"v0.1.{n}" for n in range(10)], "v0.1.9", "2026-12-07T01:00:00+00:00")
    assert rival_order(nine, "n", ten, "t") == "newer"  # v0.1.10 is newer than v0.1.9
    assert run_release({"git": {"release_tags": ["v0.1.3"], "tags": []}}) == 0
    with pytest.raises(StepError, match="does not say when it finished"):
        rival_order(first, "a", at(["v0.1.3"], "v0.1.3", None), "d")


# The second pilot's stopping point and reading -------------------------------------------------


@pytest.mark.parametrize(
    ("aurocs", "chosen"),
    [
        (
            {1: Fraction(1, 3), 2: Fraction(1, 4), 3: Fraction(1, 5)},
            1,
        ),  # the highest, not the lowest
        ({1: Fraction(1, 2), 2: Fraction(3, 4), 3: Fraction(3, 4)}, 2),  # of a tie, the earliest
        ({3: Fraction(7, 9), 1: Fraction(7, 9), 2: Fraction(2, 3)}, 1),  # whatever the order given
        (
            {0: Fraction(5, 6), 1: Fraction(5, 6), 2: Fraction(1, 2)},
            0,
        ),  # the untrained model wins a tie
        ({0: Fraction(5, 6), 1: Fraction(8, 9), 2: Fraction(1, 2)}, 1),  # and loses to a higher one
        ({2: Fraction(0)}, 2),
    ],
)
def test_the_stopping_point_is_the_highest_held_out_auroc_and_the_earliest_of_a_tie(
    aurocs: dict[int, Fraction], chosen: int
) -> None:
    assert stopping_point(aurocs) == chosen


def test_a_stopping_point_needs_an_epoch() -> None:
    with pytest.raises(ValueError, match="at least one epoch"):
        stopping_point({})


@pytest.mark.parametrize(
    ("name", "reading"),
    [
        (GREEN_BEATS, "CPG's lead survives a validated stopping point"),
        (
            GREEN_ROBUST,
            "it does not survive at the pilot's threshold (the outcome: Green: robust without"
            " words)",
        ),
        (
            AMBER,
            "it does not survive at the pilot's threshold (the outcome: Amber: no visible effect)",
        ),
        (RED, "CPG is worse than a B0 that stops in time"),
    ],
)
def test_each_outcome_of_the_second_pilot_gets_the_pages_reading(name: str, reading: str) -> None:
    assert pilot2_reading(name, GREEN_BEATS, RED) == reading


# A kept run's pin and scores ---------------------------------------------------------------------

RUN = "runs/pilot/pilot-cpg_noref-r1-f1-20261205-031100"


def kept_with(root: Path, table: pd.DataFrame, file: str = "scores.parquet") -> tuple[Kept, str]:
    """A kept run whose folder holds this table as the file; its pin names the file's SHA-256."""
    folder = root / RUN
    folder.mkdir(parents=True, exist_ok=True)
    table.to_parquet(folder / file, index=False)
    sha = hashlib.sha256((folder / file).read_bytes()).hexdigest()
    pin = RunPin(RUN, sha, "b" * 64)
    return Kept(("cpg_noref", 1, 1), pin, {}, "a stand-in"), sha


FOLD = {"x0": {"9001_000": 9001, "9001_001": 9001, "9002_000": 9002}}


def score_rows(rows: list[tuple[str, int, str, float]]) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=["segment", "session", "view", "z"])
    return table.astype({"session": "int64", "z": "float64"})


def test_scores_with_exactly_the_folds_segments_are_read_as_each_participants_mean(
    tmp_path: Path,
) -> None:
    run, _ = kept_with(
        tmp_path,
        score_rows(
            [
                ("9001_000", 9001, "x0", 0.5),
                ("9001_001", 9001, "x0", 1.0),
                ("9002_000", 9002, "x0", -1.0),
            ]
        ),
    )
    found = read_scores(tmp_path, run, FOLD, {9001, 9002, 9003})
    assert found["x0"].to_dict() == {9001: Fraction(3, 4), 9002: Fraction(-1)}


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (
            [("9001_000", 9001, "x0", 0.5), ("9002_000", 9002, "x0", -1.0)],
            "its scores of x0 lack 1 segments of its fold",
        ),
        (
            [
                ("9001_000", 9001, "x0", 0.5),
                ("9001_001", 9002, "x0", 1.0),
                ("9002_000", 9002, "x0", -1.0),
            ],
            "its scores of x0 hold 1 segments that the pinned caches do not hold for their participant",
        ),
        (
            [
                ("9001_000", 9001, "x0", 0.5),
                ("9001_000", 9001, "x0", 0.5),
                ("9002_000", 9002, "x0", 1.0),
            ],
            "its scores of x0 hold 1 segments twice",
        ),
        (
            [
                ("9001_000", 9001, "x0", 0.5),
                ("9001_001", 9001, "x0", 1.0),
                ("9003_000", 9003, "x0", 1.0),
            ],
            "its scores of x0 hold 1 segments of participants outside its test fold",
        ),
        (
            [
                ("9001_000", 9001, "x0", 0.5),
                ("9001_001", 9001, "x0", 1.0),
                ("9009_000", 9009, "x0", 1.0),
            ],
            "its scores of x0 hold 1 rows of sessions outside the pilot's labelled participants",
        ),
        (
            [("9001_000", 9001, "rev", 0.5)],
            "its scores.parquet holds 1 rows of views other than ['x0']",
        ),
    ],
)
def test_scores_that_are_not_exactly_the_folds_segments_are_refused(
    tmp_path: Path, rows: list[tuple[str, int, str, float]], message: str
) -> None:
    run, _ = kept_with(tmp_path, score_rows(rows))
    with pytest.raises(StepError, match=re.escape(f"{RUN}: {message}")):
        read_scores(tmp_path, run, FOLD, {9001, 9002, 9003})


def test_an_epoch_file_is_read_only_with_the_sha256_that_its_record_lists(tmp_path: Path) -> None:
    rows = [
        ("9001_000", 9001, "x0", 0.5),
        ("9001_001", 9001, "x0", 1.0),
        ("9002_000", 9002, "x0", -1.0),
    ]
    run, _ = kept_with(tmp_path, score_rows(rows))
    epoch_rows = [(segment, session, view, z + 1) for segment, session, view, z in rows]
    folder = tmp_path / RUN
    score_rows(epoch_rows).to_parquet(folder / "scores-epoch2.parquet", index=False)
    listed = hashlib.sha256((folder / "scores-epoch2.parquet").read_bytes()).hexdigest()
    found = read_scores(
        tmp_path, run, FOLD, {9001, 9002}, file="scores-epoch2.parquet", sha256=listed
    )
    assert found["x0"].to_dict() == {9001: Fraction(7, 4), 9002: Fraction(0)}
    for wrong in (run.pin.scores_sha256, "0" * 64):
        with pytest.raises(
            StepError, match=re.escape("its scores-epoch2.parquet does not match its SHA-256")
        ):
            read_scores(
                tmp_path, run, FOLD, {9001, 9002}, file="scores-epoch2.parquet", sha256=wrong
            )


def test_a_pin_whose_record_lists_another_scores_file_is_refused(tmp_path: Path) -> None:
    rows = [("9001_000", 9001, "x0", 0.5)]
    _, sha = kept_with(tmp_path, score_rows(rows))
    record = {"outputs": {"scores.parquet": "c" * 64}, "study": "pilot"}
    (tmp_path / RUN / "run.json").write_text(json.dumps(record), "utf-8")
    data = (tmp_path / RUN / "run.json").read_bytes()
    pin = RunPin(RUN, sha, hashlib.sha256(data).hexdigest())
    with pytest.raises(
        StepError, match=re.escape(f"{RUN}: its run.json lists another scores.parquet than its pin")
    ):
        pinned_run(tmp_path, ("cpg_noref", 1, 1), pin, {}, "")
    record["outputs"]["scores.parquet"] = sha
    record["study"] = "pilot2"
    (tmp_path / RUN / "run.json").write_text(json.dumps(record), "utf-8")
    data = (tmp_path / RUN / "run.json").read_bytes()
    pin = RunPin(RUN, sha, hashlib.sha256(data).hexdigest())
    with pytest.raises(StepError, match=re.escape(f"{RUN} is not a run of the study pilot")):
        pinned_run(tmp_path, ("cpg_noref", 1, 1), pin, {}, "")
