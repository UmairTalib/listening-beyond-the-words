"""The library of the follow-up analyses (followup.py): settings, pins, numbers and the reading.

Synthetic folds only. The numbers are checked against independent computations: each fold's
AUROC against scikit-learn's on the same scores, each resampled AUROC against scikit-learn's
on the rows repeated as often as drawn, the intervals against NumPy's linear percentiles,
and the reading at the exact edges of its bounds (docs/pilot_followup.md, section "CPG
without its reference").
"""

import copy
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import roc_auc_score

from listening_beyond_words.evaluation import interval, standard_error
from listening_beyond_words.followup import (
    AUROC,
    DIFFERENCE,
    NOREF_ADDS,
    NOREF_COSTS,
    NOREF_MARGIN,
    NOREF_UNREAD,
    SE_CELL,
    Fold,
    NorefSettings,
    auroc_number,
    followup_pins,
    noref_reading,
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
    assert dict(settings.runs) == {}  # pinned once the runs have ended
    first = settings.rng().integers(0, 2**32, 4)
    expected = np.random.default_rng(item_seed(113, "noref", "bootstrap")).integers(0, 2**32, 4)
    assert first.tolist() == expected.tolist()


# (a change of the committed settings, the message's start)
REFUSALS = [
    (lambda c: c.update(arm="cpg"), "noref.yaml: arm must be 'cpg_noref'"),
    (lambda c: c.update(views=["rev", "x0"]), "noref.yaml: views must be ['x0', 'rev']"),
    (lambda c: c.update(differences=[["cpg", "b0"]]), "noref.yaml: differences must be pairs"),
    (
        lambda c: c["reading"].update(visible_at_least=-0.03),
        "noref.yaml: reading.visible_at_least must lie above 0",
    ),
    (
        lambda c: c["reading"].update(visible_at_least=3),
        "noref.yaml: reading.visible_at_least must be a finite float",
    ),
    (
        lambda c: c["bootstrap"].update(seed=True),
        "noref.yaml: bootstrap.seed must be a whole number",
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
        "b0", "x0", folds, {k: v.map(lambda x: x * 2) for k, v in scores.items()}, counts
    )
    row = summary_row(first, (0.8, 0.95))
    means = first.resampled.mean(axis=1)
    assert row["mean"] == float(first.mean())
    assert row["mean_exact"] == f"{first.mean().numerator}/{first.mean().denominator}"
    assert (row["low_80"], row["high_80"]) == interval(means, 0.8)
    assert row["low_95"] == float(np.percentile(means, 2.5, method="linear"))
    assert row["se"] == SE_CELL
    difference = summary_row(first.minus(second), (0.8, 0.95))
    assert difference["se"] == standard_error((first.resampled - second.resampled).mean(axis=1))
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
