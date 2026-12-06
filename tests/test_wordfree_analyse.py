"""Step 3's analysis of the word-free test (scripts/wordfree_analyse.py), on synthetic data.

The pilot analysis's light workspace (tests/evaluate_fakes.py: labels with their totals,
partitions, the zero-shot scores and the 30 kept runs) gets what steps 1 to 3 of the
word-free test write: the verdict, the manifest of the chosen version's clips, the scores
of the untrained model and of the kept runs on it, and the 20 runs of B1 and CPG trained
again with it in x2's place. The readings and the outcome are checked on their exact
bounds, the choice of runs on fake records, and the job's numbers against an independent
computation with scikit-learn.
"""

import contextlib
import importlib
import io
import json
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import evaluate_fakes as fakes
from listening_beyond_words import training
from listening_beyond_words.config import load_arm
from listening_beyond_words.evaluation import (
    draw_counts,
    draws_sha256,
    interval,
    standard_error,
)
from listening_beyond_words.followup import Fold, Number, auroc_number
from listening_beyond_words.runinfo import StepError, item_seed
from listening_beyond_words.zeroshot import SCORE_COLUMNS
from wordcheck_fakes import assert_only_aggregates_leave
from x1_fakes import REPO

SCRIPTS = REPO / "scripts"


def load(name: str) -> ModuleType:
    """A script of the word-free test, imported with scripts/ on sys.path, as it runs."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    return importlib.import_module(name)


common = load("wordfree_common")
analyse = load("wordfree_analyse")

SETTINGS = common.load_settings()
BARS = SETTINGS.step3
BUILD = "4001"
JOB = "4100"
CHOSEN = SETTINGS.names[0]
RESAMPLES = 200  # the real settings draw 10,000
EPS = Fraction(1, 10**12)
GIT = {
    "commit": "f" * 40,
    "dirty": False,
    "describe": "f" * 7,
    "tags": [],
    "release_tags": ["v0.1.5", "v0.1.6"],
    "branch": SETTINGS.branch,
}
# How far each arm's z lean to the label on the chosen version: the pilot's arms and the
# untrained model barely, B1-w not at all and CPG-w strongly, so the outcome is Green.
W_SHIFTS = {"zeroshot": 0.0, "b0": 0.2, "b1": 0.3, "cpg": 0.5, "b1w": 0.0, "cpgw": 3.0}
X0_SHIFTS = {"b1w": 1.1, "cpgw": 3.0}
FOLD_RUNS = [(number, fold) for number in (1, 2) for fold in range(1, 6)]


# The readings and the outcome --------------------------------------------------------------------


def test_r1_reads_each_arm_and_delta_on_their_bounds() -> None:
    assert BARS.uses_voice == Fraction(3, 5)
    assert BARS.visible == Fraction(3, 100)
    assert analyse.r1_arm(Fraction(3, 5), BARS) == analyse.USES_VOICE
    assert analyse.r1_arm(Fraction(3, 5) - EPS, BARS) == analyse.NO_VISIBLE_USE
    assert analyse.r1_delta(Fraction(3, 100), BARS) == analyse.ROBUST
    assert analyse.r1_delta(Fraction(3, 100) - EPS, BARS) == analyse.NOT_ROBUST


def test_r2_r3_r4_read_on_their_bounds() -> None:
    assert analyse.r2(Fraction(3, 100), BARS) == analyse.TEACHES
    assert analyse.r2(Fraction(3, 100) - EPS, BARS) == analyse.NO_EFFECT
    assert analyse.r3(Fraction(3, 100), BARS) == analyse.MORE
    assert analyse.r3(Fraction(-3, 100), BARS) == analyse.LESS
    assert analyse.r3(Fraction(3, 100) - EPS, BARS) == analyse.NO_EFFECT
    assert analyse.r3(Fraction(-3, 100) + EPS, BARS) == analyse.NO_EFFECT
    assert analyse.r4(Fraction(3, 100), BARS) == analyse.BEATS
    assert analyse.r4(Fraction(-4, 100), BARS) == analyse.WORSE
    assert analyse.r4(Fraction(-4, 100) + EPS, BARS) == analyse.NO_DIFFERENCE
    assert analyse.r4(Fraction(-3, 100), BARS) == analyse.NO_DIFFERENCE
    assert analyse.r4(Fraction(3, 100) - EPS, BARS) == analyse.NO_DIFFERENCE


def test_readings_refuse_values_that_may_have_rounded() -> None:
    # The float 0.6 lies just below 3/5, so it would read as below the bar.
    assert Fraction(0.6) < Fraction(3, 5)
    with pytest.raises(TypeError, match="exact"):
        analyse.r1_arm(0.6, BARS)
    with pytest.raises(TypeError, match="exact"):
        analyse.r4(-0.04, BARS)
    with pytest.raises(TypeError, match="exact"):
        analyse.outcome(Fraction(0), Fraction(0), 0.6, Fraction(0), BARS, (1, 2))


@pytest.mark.parametrize(
    ("cpgw_b0_x0", "cpgw_b1w_w", "b1w_w", "cpgw_w", "expected"),
    [
        (Fraction(-4, 100), Fraction(1, 2), Fraction(9, 10), Fraction(9, 10), analyse.RED),
        (Fraction(-4, 100) + EPS, Fraction(3, 100), Fraction(1, 2), Fraction(1, 2), analyse.GREEN),
        (Fraction(0), Fraction(3, 100) - EPS, Fraction(3, 5), Fraction(1, 2), analyse.AMBER),
        (Fraction(0), Fraction(-1, 10), Fraction(1, 2), Fraction(3, 5), analyse.AMBER),
        (Fraction(1, 10), Fraction(0), Fraction(3, 5) - EPS, Fraction(3, 5) - EPS, analyse.GREY),
    ],
)
def test_outcome_is_the_first_rule_that_holds(
    cpgw_b0_x0: Fraction, cpgw_b1w_w: Fraction, b1w_w: Fraction, cpgw_w: Fraction, expected: str
) -> None:
    assert analyse.outcome(cpgw_b0_x0, cpgw_b1w_w, b1w_w, cpgw_w, BARS, (1, 2)) == expected
    found = analyse.outcome(cpgw_b0_x0, cpgw_b1w_w, b1w_w, cpgw_w, BARS, (1,))
    assert found == expected + " (round 1 only)"


def test_rounds_are_both_or_the_first() -> None:
    assert analyse.parse_rounds("1,2", SETTINGS) == (1, 2)
    assert analyse.parse_rounds("1", SETTINGS) == (1,)
    for text in ("2", "1, 2", "2,1", "", "1,2,3"):
        with pytest.raises(StepError, match="rounds"):
            analyse.parse_rounds(text, SETTINGS)


# Each number that read_numbers may read, and the ones that it must not read in their place
# (W stands for the chosen version): the exact mean of every fold-run, before a test's changes.
MEANS = {
    ("auroc_b0", "W"): Fraction(1, 2),
    ("auroc_b1", "W"): Fraction(1, 2),
    ("auroc_cpg", "W"): Fraction(1, 2),
    ("auroc_b1w", "W"): Fraction(1, 2),
    ("auroc_cpgw", "W"): Fraction(1, 2),
    ("cpg_minus_b0", "W"): Fraction(0),
    ("cpgw_minus_b0", "W"): Fraction(0),
    ("b1w_minus_b0", "W"): Fraction(0),
    ("b1w_minus_b0", "x0"): Fraction(0),
    ("cpgw_minus_b1w", "W"): Fraction(0),
    ("cpgw_minus_b0", "x0"): Fraction(0),
}
READ = {
    ("auroc_b0", CHOSEN),
    ("auroc_b1", CHOSEN),
    ("auroc_cpg", CHOSEN),
    ("auroc_b1w", CHOSEN),
    ("auroc_cpgw", CHOSEN),
    ("cpg_minus_b0", CHOSEN),
    ("b1w_minus_b0", CHOSEN),
    ("cpgw_minus_b1w", CHOSEN),
    ("cpgw_minus_b0", "x0"),
}


def read_on(changes: dict[tuple[str, str], Fraction]) -> tuple[dict[tuple[str, str], str], str]:
    """read_numbers on numbers whose exact means are given, the same in every fold-run."""
    numbers = {}
    for (name, view), mean in {**MEANS, **changes}.items():
        view = CHOSEN if view == "W" else view
        kind = "auroc" if name.startswith("auroc_") else "difference"
        numbers[(name, view)] = Number(
            name, kind, view, dict.fromkeys(FOLD_RUNS, mean), np.zeros((3, len(FOLD_RUNS)))
        )
    job = SimpleNamespace(settings=SETTINGS, chosen=CHOSEN, rounds=(1, 2))
    readings, name = analyse.read_numbers(job, numbers)
    assert set(readings) == READ
    return {key: value[0] for key, value in readings.items()}, name


def test_red_and_r4_read_cpgw_minus_b0_on_x0_only() -> None:
    readings, name = read_on(
        {
            ("cpgw_minus_b0", "x0"): Fraction(-4, 100),
            ("cpgw_minus_b0", "W"): Fraction(1, 5),
            ("cpgw_minus_b1w", "W"): Fraction(1, 10),
        }
    )
    assert readings[("cpgw_minus_b0", "x0")] == analyse.WORSE
    assert name == analyse.RED


def test_green_reads_cpgw_minus_b1w_on_w() -> None:
    readings, name = read_on(
        {("cpgw_minus_b1w", "W"): Fraction(3, 100), ("cpgw_minus_b0", "x0"): Fraction(-1, 25) + EPS}
    )
    assert name == analyse.GREEN
    assert readings[("cpgw_minus_b1w", CHOSEN)] == analyse.MORE


def test_amber_reads_b1w_not_b1() -> None:
    _, name = read_on({("auroc_b1w", "W"): Fraction(3, 5), ("auroc_b1", "W"): Fraction(1, 2)})
    assert name == analyse.AMBER
    _, name = read_on({("auroc_b1", "W"): Fraction(3, 5)})
    assert name == analyse.GREY


def test_r1_and_r2_read_their_own_numbers() -> None:
    readings, _ = read_on(
        {
            ("b1w_minus_b0", "W"): Fraction(3, 100),
            ("cpg_minus_b0", "W"): Fraction(3, 100),
            ("auroc_cpg", "W"): Fraction(3, 5),
        }
    )
    assert readings[("b1w_minus_b0", CHOSEN)] == analyse.TEACHES
    assert readings[("cpg_minus_b0", CHOSEN)] == analyse.ROBUST
    assert readings[("auroc_cpg", CHOSEN)] == analyse.USES_VOICE
    readings, _ = read_on({("b1w_minus_b0", "x0"): Fraction(3, 100)})
    assert readings[("b1w_minus_b0", CHOSEN)] == analyse.NO_EFFECT
    readings, _ = read_on({("cpgw_minus_b0", "W"): Fraction(3, 100)})
    assert readings[("cpg_minus_b0", CHOSEN)] == analyse.NOT_ROBUST


# The choice of the retrained runs -----------------------------------------------------------------


def run_folder(arm: str, number: int, fold: int, stamp: str = "1") -> str:
    """A retrained run's folder name, as train.py names it for the study wordfree."""
    return f"wordfree-{arm}-r{number}-f{fold}-20261206-{stamp}{number}{fold}000"


def fake_record(
    arm: str,
    number: int,
    fold: int,
    *,
    stamp: str = "1",
    status: str = "done",
    launch: str = BUILD,
    started: str | None = None,
) -> dict[str, Any]:
    return {
        "run_id": run_folder(arm, number, fold, stamp),
        "step": "train",
        "study": "wordfree",
        "arm": arm,
        "round": number,
        "fold": fold,
        "timing": False,
        "status": status,
        "started_utc": started or f"2026-12-06T{stamp}{number}:{fold}0:00+00:00",
        "exploratory": {"launch": launch, "chosen": CHOSEN},
    }


def write_record(root: Path, name: str, record: dict[str, Any] | None) -> Path:
    folder = root / "runs" / "wordfree" / name
    folder.mkdir(parents=True)
    if record is not None:
        (folder / "run.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


def every_run(root: Path, rounds: tuple[int, ...] = (1, 2)) -> None:
    for arm in ("b1", "cpg"):
        for number in rounds:
            for fold in range(1, 6):
                write_record(root, run_folder(arm, number, fold), fake_record(arm, number, fold))


def test_select_runs_takes_one_run_per_fold_run(tmp_path: Path) -> None:
    every_run(tmp_path)
    found = analyse.select_runs(tmp_path, BUILD, ("b1", "cpg"), (1, 2))
    assert found.reasons == {}
    assert found.others == {}
    assert found.other_launches == 0
    assert len(found.counted) == 20
    run = found.counted[("cpg", 2, 4)]
    assert run.run == f"runs/wordfree/{run_folder('cpg', 2, 4)}"
    assert run.label == "cpgw_r2_f4"


def test_select_runs_counts_the_done_run_that_started_first(tmp_path: Path) -> None:
    every_run(tmp_path)
    # A second done run of B1's round 1, fold 2 that started earlier, and one that started later.
    early = run_folder("b1", 1, 2, stamp="0")
    late = run_folder("b1", 1, 3, stamp="2")
    write_record(tmp_path, early, fake_record("b1", 1, 2, stamp="0"))
    write_record(tmp_path, late, fake_record("b1", 1, 3, stamp="2"))
    found = analyse.select_runs(tmp_path, BUILD, ("b1", "cpg"), (1, 2))
    assert found.reasons == {}
    assert found.counted[("b1", 1, 2)].run.endswith(early)
    assert found.counted[("b1", 1, 3)].run.endswith(run_folder("b1", 1, 3))
    assert set(found.others) == {run_folder("b1", 1, 2), late}
    assert "started first and counts" in found.others[late]


def test_select_runs_lists_failed_runs_and_leaves_other_launches_aside(tmp_path: Path) -> None:
    every_run(tmp_path)
    failed = run_folder("cpg", 1, 1, stamp="0")
    write_record(tmp_path, failed, fake_record("cpg", 1, 1, stamp="0", status="failed"))
    other = run_folder("cpg", 1, 1, stamp="2")
    write_record(tmp_path, other, fake_record("cpg", 1, 1, stamp="2", launch="3999"))
    silent = run_folder("cpg", 1, 2, stamp="0")
    write_record(tmp_path, silent, None)  # stopped before its record was written
    (tmp_path / "runs" / "wordfree" / "notes").mkdir()  # not a run folder: left alone
    found = analyse.select_runs(tmp_path, BUILD, ("b1", "cpg"), (1, 2))
    assert found.reasons == {}
    assert found.counted[("cpg", 1, 1)].run.endswith(run_folder("cpg", 1, 1))
    assert found.other_launches == 1
    assert "'failed'" in found.others[failed]
    assert "never trained" in found.others[silent]


def test_select_runs_names_what_keeps_the_numbers_unread(tmp_path: Path) -> None:
    every_run(tmp_path, rounds=(1,))
    for fold in (1, 2):  # round 1, folds 1 and 2 of B1: only a failed run, or none at all
        shutil.rmtree(tmp_path / "runs" / "wordfree" / run_folder("b1", 1, fold))
    write_record(
        tmp_path,
        run_folder("b1", 1, 1, stamp="2"),
        fake_record("b1", 1, 1, stamp="2", status="failed"),
    )
    broken = write_record(tmp_path, run_folder("cpg", 1, 3, stamp="2"), None)
    (broken / "run.json").write_text("{not json", encoding="utf-8")
    wrong = fake_record("cpg", 1, 5, stamp="2")
    wrong["fold"] = 4  # names another fold-run than its folder
    write_record(tmp_path, run_folder("cpg", 1, 5, stamp="2"), wrong)
    unordered = fake_record("cpg", 1, 4, stamp="2")
    del unordered["started_utc"]
    write_record(tmp_path, run_folder("cpg", 1, 4, stamp="2"), unordered)
    later_round = fake_record("cpg", 2, 1)
    write_record(tmp_path, run_folder("cpg", 2, 1), later_round)
    found = analyse.select_runs(tmp_path, BUILD, ("b1", "cpg"), (1,))
    assert set(found.reasons) == {
        "b1w_r1_f1",
        "b1w_r1_f2",
        run_folder("cpg", 1, 3, stamp="2"),
        run_folder("cpg", 1, 5, stamp="2"),
        run_folder("cpg", 1, 4, stamp="2"),
    }
    assert "no done run" in found.reasons["b1w_r1_f1"]
    assert "cannot be read" in found.reasons[run_folder("cpg", 1, 3, stamp="2")]
    assert "round 2 is not read" in found.others[run_folder("cpg", 2, 1)]
    assert len(found.counted) == 8


def test_the_run_that_started_first_counts_whenever_it_finished(tmp_path: Path) -> None:
    every_run(tmp_path)
    shutil.rmtree(tmp_path / "runs" / "wordfree" / run_folder("b1", 1, 1))
    # The run that started first finished last, and its folder's name sorts last.
    early = fake_record("b1", 1, 1, stamp="2", started="2026-12-06T10:00:00+00:00")
    early["finished_utc"] = "2026-12-06T13:00:00+00:00"
    late = fake_record("b1", 1, 1, stamp="1", started="2026-12-06T11:00:00+00:00")
    late["finished_utc"] = "2026-12-06T12:00:00+00:00"
    write_record(tmp_path, run_folder("b1", 1, 1, stamp="2"), early)
    write_record(tmp_path, run_folder("b1", 1, 1, stamp="1"), late)
    found = analyse.select_runs(tmp_path, BUILD, ("b1", "cpg"), (1, 2))
    assert found.reasons == {}
    assert found.counted[("b1", 1, 1)].run.endswith(run_folder("b1", 1, 1, stamp="2"))
    assert "started first and counts" in found.others[run_folder("b1", 1, 1, stamp="1")]


def test_a_timing_record_or_one_without_its_version_never_counts(tmp_path: Path) -> None:
    every_run(tmp_path)
    timing = fake_record("cpg", 1, 3, stamp="0")  # started before the real run
    timing["timing"] = True
    write_record(tmp_path, run_folder("cpg", 1, 3, stamp="0"), timing)
    found = analyse.select_runs(tmp_path, BUILD, ("b1", "cpg"), (1, 2))
    assert set(found.reasons) == {run_folder("cpg", 1, 3, stamp="0")}
    assert found.counted[("cpg", 1, 3)].run.endswith(run_folder("cpg", 1, 3))
    record = {
        **fake_record("cpg", 1, 1),
        "git": {"commit": "f" * 40, "dirty": False},
        "allow_dirty": False,
        "config": {"file": "configs/pilot/cpg.yaml"},
        "inputs": {"labels": {"run": "a"}, "partitions": {"run": "b"}},
        "results": {"rules": {"f1": {"passes": True}}},
        "outputs": {"scores.parquet": "3" * 64},
    }
    del record["exploratory"]["chosen"]
    config = {"labels": {"run": "a"}, "partitions": {"run": "b"}}
    run = analyse.Retrained(("cpg", 1, 1), "runs/wordfree/x", record)
    assert analyse.run_problems(run, config, CHOSEN) == [
        f"it did not train with {CHOSEN} in x2's place"
    ]


def test_run_problems_name_every_rule_a_run_breaks() -> None:
    config = {
        "labels": {"run": "a", "sha256": "1" * 64},
        "partitions": {"run": "b", "sha256": "2" * 64},
    }
    record: dict[str, Any] = {
        **fake_record("cpg", 1, 1),
        "git": {"commit": "f" * 40, "dirty": False},
        "allow_dirty": False,
        "config": {"file": "configs/pilot/cpg.yaml"},
        "inputs": {"labels": dict(config["labels"]), "partitions": dict(config["partitions"])},
        "results": {"rules": {"f1": {"passes": True}}},
        "outputs": {"scores.parquet": "3" * 64},
    }
    clean = analyse.Retrained(("cpg", 1, 1), "runs/wordfree/x", record)
    assert analyse.run_problems(clean, config, CHOSEN) == []
    broken = json.loads(json.dumps(record))
    broken["results"]["rules"]["f1"]["passes"] = False
    broken["git"]["dirty"] = True
    broken["exploratory"]["chosen"] = "other"
    broken["config"]["file"] = "configs/pilot/cpg_noref.yaml"
    broken["inputs"]["partitions"]["sha256"] = "4" * 64
    del broken["outputs"]["scores.parquet"]
    problems = analyse.run_problems(analyse.Retrained(("cpg", 1, 1), "x", broken), config, CHOSEN)
    assert len(problems) == 6
    assert "it fails check F1" in problems
    del broken["results"]["rules"]
    problems = analyse.run_problems(analyse.Retrained(("cpg", 1, 1), "x", broken), config, CHOSEN)
    assert "its run.json does not say that F1 passed" in problems


KEPT_RUN = "runs/pilot/mine"


def scores_record(sha256: str, **values: Any) -> dict[str, Any]:
    """The record of a scores file of this test, with every field that wordfree_score writes."""
    return {
        "step": "wordfree_score",
        **values,
        "view": CHOSEN,
        "x0_check": {"segments": 8, "largest_gap": 0.0, "exact": True, "tolerance": 1e-3},
        "watch_flagged": 0,
        "non_finite": 0,
        "launch": BUILD,
        "exploratory": {"step": "wordfree_score", "launch": BUILD, "chosen": CHOSEN},
        "status": "done",
        "scores_sha256": sha256,
    }


def test_record_problems_read_what_a_record_says() -> None:
    good = scores_record("1" * 64, arm="zeroshot")
    assert analyse.record_problems(good, BUILD, CHOSEN, 1e-3, None) == []
    kept = scores_record("1" * 64, run=KEPT_RUN, arm="b0")
    assert analyse.record_problems(kept, BUILD, CHOSEN, 1e-3, KEPT_RUN) == []
    at_the_bound = {**kept, "x0_check": {"largest_gap": 1e-3}}
    assert analyse.record_problems(at_the_bound, BUILD, CHOSEN, 1e-3, KEPT_RUN) == []
    bad = {
        "status": "failed",
        "watch_flagged": 2,
        "non_finite": 1,
        "x0_check": {"largest_gap": 0.002},
        "run": "runs/pilot/other",
        "view": "x0",
        "exploratory": {"launch": "1"},
    }
    assert len(analyse.record_problems(bad, BUILD, CHOSEN, 1e-3, KEPT_RUN)) == 7


@pytest.mark.parametrize(
    ("key", "words"),
    [
        ("status", "it says None, not 'done'"),
        ("watch_flagged", "it does not record watch_flagged"),
        ("non_finite", "it does not record non_finite"),
        ("x0_check", "its x0 check found a gap above 0.001, or none"),
        ("view", f"it holds another view than {CHOSEN}, or names none"),
        ("exploratory", "it belongs to another launch, or names none"),
        ("run", f"it names another run than {KEPT_RUN}, or none"),
    ],
)
def test_record_problems_refuse_a_record_that_does_not_say(key: str, words: str) -> None:
    record = scores_record("1" * 64, run=KEPT_RUN)
    del record[key]
    assert analyse.record_problems(record, BUILD, CHOSEN, 1e-3, KEPT_RUN) == [words]


@pytest.mark.parametrize(
    "check",
    [{}, {"max_gap": 0.0}, {"largest_gap": None}, {"largest_gap": True}, {"largest_gap": "0"}]
    + [{"largest_gap": value} for value in (float("nan"), float("inf"), 0.0011)],
)
def test_record_problems_refuse_an_x0_check_without_a_gap_within_the_tolerance(
    check: dict[str, Any],
) -> None:
    record = {**scores_record("1" * 64), "x0_check": check}
    assert analyse.record_problems(record, BUILD, CHOSEN, 1e-3, None) == [
        "its x0 check found a gap above 0.001, or none"
    ]


def test_record_problems_of_a_record_that_says_nothing() -> None:
    assert len(analyse.record_problems({}, BUILD, CHOSEN, 1e-3, None)) == 6
    assert len(analyse.record_problems({}, BUILD, CHOSEN, 1e-3, KEPT_RUN)) == 7
    other = {**scores_record("1" * 64), "exploratory": {"launch": "3999"}}
    assert analyse.record_problems(other, BUILD, CHOSEN, 1e-3, None) == [
        "it belongs to another launch, or names none"
    ]


# The numbers --------------------------------------------------------------------------------------


def test_auroc_number_matches_scikit_learn_per_fold() -> None:
    rng = np.random.default_rng(5)
    sessions = list(range(300, 324))
    labels = pd.Series(
        [int(i % 3 == 0) for i in range(24)], index=pd.Index(sessions, name="session")
    )
    partitions = pd.DataFrame(
        [(s, number, 1 + (i + number) % 5) for number in (1, 2) for i, s in enumerate(sessions)],
        columns=["session", "round", "fold"],
    )
    # Scores on a grid of 1/4, so that ties occur, kept exact as fractions.
    exact = {s: Fraction(int(rng.integers(-4, 5)) + 3 * int(labels[s]), 4) for s in sessions}
    folds = []
    scores = {}
    for number in (1, 2):
        for fold in range(1, 6):
            chosen = sorted(
                partitions.loc[
                    (partitions["round"] == number) & (partitions["fold"] == fold), "session"
                ]
            )
            folds.append(Fold(number, fold, labels.reindex(chosen).astype("int64")))
            scores[(number, fold)] = pd.Series(
                [exact[s] for s in chosen], index=chosen, dtype=object
            )
    counts, _ = draw_counts(labels, partitions, np.random.default_rng(1), 50)
    for chosen in (folds, folds[:5]):  # both rounds, and round 1's 5 fold-runs alone
        number = auroc_number("arm", "x0", chosen, scores, counts)
        assert len(number.folds) == len(chosen)
        assert number.resampled.shape == (50, len(chosen))
        for fold in chosen:
            floats = [float(value) for value in scores[fold.key]]
            library = roc_auc_score(fold.labels.to_numpy(), floats)
            assert abs(float(number.folds[fold.key]) - library) <= 1e-12
        row = analyse.table_row(number, sorted({fold.round_number for fold in chosen}), BARS.levels)
        assert row["fold_runs"] == len(chosen)
        assert row["low_80"] <= row["high_80"]


def test_paired_differences_keep_the_fold_runs_both_have() -> None:
    def number(name: str, keys: list[tuple[int, int]], value: int) -> Number:
        resampled = np.arange(3 * len(keys), dtype=np.float64).reshape(3, len(keys)) + value
        return Number(name, "auroc", "x0", {key: Fraction(value, 10) for key in keys}, resampled)

    first = number("auroc_cpgw", FOLD_RUNS, 7)
    second = number("auroc_b0", FOLD_RUNS[1:], 5)
    found = analyse.paired(first, second)
    assert found is not None
    assert found.name == "cpgw_minus_b0"
    assert list(found.folds) == FOLD_RUNS[1:]
    assert set(found.folds.values()) == {Fraction(1, 5)}
    assert np.array_equal(found.resampled, first.resampled[:, 1:] - second.resampled)
    assert analyse.paired(first, number("auroc_b1", [], 5)) is None


def test_table_row_has_each_level_and_the_standard_error() -> None:
    assert BARS.levels == (0.8, 0.95)
    resampled = np.arange(400, dtype=np.float64).reshape(200, 2) / 400
    folds = {(1, 1): Fraction(1, 2), (1, 2): Fraction(1, 2)}
    number = Number("auroc_b0", "auroc", "x0", folds, resampled)
    row = analyse.table_row(number, (1,), BARS.levels)
    means = number.means()
    assert (row["low_80"], row["high_80"]) == interval(means, 0.8)
    assert (row["low_95"], row["high_95"]) == interval(means, 0.95)
    assert row["low_95"] < row["low_80"] < row["high_80"] < row["high_95"]
    assert row["se"] == standard_error(means)


# The job on a synthetic workspace -----------------------------------------------------------------


def write_parquet(path: Path, table: pd.DataFrame) -> str:
    return fakes.write_parquet(path, table)


def leaning_scores(
    workspace: fakes.EvaluateWorkspace,
    sessions: list[int],
    shifts: dict[str, float],
    seed: list[int],
) -> pd.DataFrame:
    """Scores of every segment of these participants on each view, leaning to the label."""
    rng = np.random.default_rng(seed)
    rows = []
    for view, shift in shifts.items():
        for session in sessions:
            label = int(workspace.labels.loc[session, "label"])
            for segment in fakes.segments_of(session):
                rows.append(
                    (segment, int(session), view, fakes.on_grid(rng.normal() + shift * label))
                )
    return pd.DataFrame(rows, columns=list(SCORE_COLUMNS))


def rule_results(arm: str) -> dict[str, Any]:
    """results.rules and results.rule_readings of a run of this test, as train.py writes them."""
    settings = load_arm(fakes.CONFIGS / f"{arm}.yaml").shared
    measures = training.rule_measures(
        fakes.metric_lines(True), settings, 1.1, reads_f2=arm == "cpg"
    )
    readings = {
        "reads_f2": arm == "cpg",
        "reads_rules": False,
        "reads_f5": False,
        "made_on": None,
        "f5_read_on": None,
        "cannot_tell": None,
    }
    return {"rules": measures, "rule_readings": readings}


@dataclass
class Wordfree:
    """The analysis job's workspace with the word-free test's outputs."""

    base: fakes.EvaluateWorkspace

    @property
    def root(self) -> Path:
        return self.base.root

    @property
    def scores(self) -> Path:
        return self.root / "derived" / "wordfree" / f"scores-{BUILD}"

    def copy_to(self, folder: Path) -> "Wordfree":
        return Wordfree(self.base.copy_to(folder))

    def retrained(self, arm: str, number: int, fold: int, stamp: str = "1") -> Path:
        return self.root / "runs" / "wordfree" / run_folder(arm, number, fold, stamp)

    def write_retrained(
        self, arm: str, number: int, fold: int, table: pd.DataFrame, stamp: str = "1"
    ) -> None:
        folder = self.retrained(arm, number, fold, stamp)
        sha = write_parquet(folder / "scores.parquet", table)
        record = {
            **fake_record(arm, number, fold, stamp=stamp),
            "finished_utc": f"2026-12-06T{stamp}{number}:{fold}9:00+00:00",
            "git": dict(GIT),
            "allow_dirty": False,
            "config": {"file": f"configs/pilot/{arm}.yaml"},
            "inputs": {
                "labels": dict(self.base.config["labels"]),
                "partitions": dict(self.base.config["partitions"]),
            },
            "results": {
                "hours": {"training": 1.0 + fold / 10, "scoring": 0.05},
                **rule_results(arm),
            },
            "outputs": {"scores.parquet": sha},
        }
        record["exploratory"] |= {"x2_slot": CHOSEN, "scoring_views": ["x0", CHOSEN]}
        fakes.write_json(folder / "run.json", record)


def make_wordfree(folder: Path) -> Wordfree:
    """The pilot analysis's workspace with every output of the word-free test of launch BUILD."""
    base = fakes.make_evaluate_workspace(folder)
    wordfree = Wordfree(base)
    root = base.root
    every = [(s, seg) for s in fakes.SESSIONS for seg in fakes.segments_of(s)]
    manifest = pd.DataFrame([(seg, s) for s, seg in every], columns=["segment", "session"])
    view = root / "views" / CHOSEN / f"run-{BUILD}"
    manifest_sha = write_parquet(view / "manifest.parquet", manifest)
    fakes.write_json(
        view / "run.json",
        {
            "step": "wordfree_build",
            "status": "done",
            "view": CHOSEN,
            "outputs": {"manifest.parquet": manifest_sha},
        },
    )
    fakes.write_json(
        root / "derived" / "wordfree" / f"verdict-{BUILD}" / "verdict.json",
        {
            "status": "done",
            "step": "wordfree_verdict",
            "launch": BUILD,
            "settings_sha256": SETTINGS.sha256,
            "chosen": CHOSEN,
            "outcome": f"{CHOSEN} passes",
        },
    )
    zeroshot = leaning_scores(base, list(fakes.SESSIONS), {CHOSEN: W_SHIFTS["zeroshot"]}, [9])
    sha = write_parquet(wordfree.scores / "zeroshot.parquet", zeroshot)
    fakes.write_json(
        wordfree.scores / "zeroshot.json",
        scores_record(sha, arm="zeroshot", clips=len(zeroshot)),
    )
    for arm in ("b0", "b1", "cpg"):
        for number, fold in FOLD_RUNS:
            sessions = base.fold_sessions(number, fold)
            seed = [analyse.ARMS.index(arm), number, fold]
            table = leaning_scores(base, sessions, {CHOSEN: W_SHIFTS[arm]}, seed)
            name = Path(fakes.run_name(arm, number, fold)).name
            sha = write_parquet(wordfree.scores / f"{name}.parquet", table)
            fakes.write_json(
                wordfree.scores / f"{name}.json",
                scores_record(
                    sha, run=fakes.run_name(arm, number, fold), arm=arm, round=number, fold=fold
                ),
            )
    for arm in ("b1", "cpg"):
        name = analyse.retrained(arm)
        for number, fold in FOLD_RUNS:
            sessions = base.fold_sessions(number, fold)
            shifts = {"x0": X0_SHIFTS[name], CHOSEN: W_SHIFTS[name]}
            seed = [analyse.ARMS.index(name), 7, number, fold]
            table = leaning_scores(base, sessions, shifts, seed)
            wordfree.write_retrained(arm, number, fold, table)
    return wordfree


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> Wordfree:
    return make_wordfree(tmp_path_factory.mktemp("wordfree"))


@pytest.fixture
def wordfree(made: Wordfree, tmp_path: Path) -> Wordfree:
    return made.copy_to(tmp_path)


@dataclass
class Ended:
    """A run of the analysis job that ended, and what it wrote to its two streams."""

    out: str
    err: str
    ended: str  # "done" or "failed"
    folder: Path

    @property
    def info(self) -> dict[str, Any]:
        return json.loads((self.folder / "run.json").read_text(encoding="utf-8"))

    @property
    def table(self) -> pd.DataFrame:
        return pd.read_csv(self.folder / analyse.TABLE, keep_default_na=False)

    def row(self, number: str, view: str) -> pd.Series:
        table = self.table
        (index,) = table.index[(table["number"] == number) & (table["view"] == view)]
        return table.loc[index]


def run_job(
    wordfree: Wordfree,
    *args: str,
    job: str = JOB,
    prepare: Callable[[pytest.MonkeyPatch], None] | None = None,
) -> Ended:
    """Run the analysis job on the workspace in a patch context of its own; it may fail."""
    out, err = io.StringIO(), io.StringIO()
    ended = "done"
    fewer = replace(SETTINGS, step3=replace(SETTINGS.step3, resamples=RESAMPLES))
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)  # main() replaces it
        monkeypatch.setattr(analyse, "CONFIG", wordfree.base.config_path)
        monkeypatch.setattr(analyse, "EVALUATE", wordfree.base.evaluate_path)
        monkeypatch.setattr(analyse, "load_settings", lambda: fewer)
        monkeypatch.setattr(analyse, "check_checkout", lambda settings: dict(GIT))
        monkeypatch.setattr(analyse, "stop_on_sigterm", lambda: None)
        monkeypatch.setenv("LBW_WORKSPACE", str(wordfree.root))
        monkeypatch.setenv("SLURM_JOB_ID", job)
        monkeypatch.setattr(sys, "argv", ["wordfree_analyse.py", *args])
        if prepare is not None:
            prepare(monkeypatch)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                analyse.main()
            except SystemExit:
                ended = "failed"
    folder = wordfree.root / "derived" / "wordfree" / f"analysis-{job}"
    return Ended(out.getvalue(), err.getvalue(), ended, folder)


def expected_auroc(
    wordfree: Wordfree,
    tables: dict[tuple[int, int], pd.DataFrame],
    view: str,
    keys: list[tuple[int, int]],
) -> float:
    """An arm's mean AUROC over these fold-runs, from its participants' mean z, by scikit-learn."""
    values = []
    for key in keys:
        sessions = wordfree.base.fold_sessions(*key)
        rows = tables[key].loc[tables[key]["view"] == view]
        means = rows.groupby("session")["z"].mean().reindex(sessions)
        labels = wordfree.base.labels["label"].reindex(sessions)
        values.append(roc_auc_score(labels.to_numpy(), means.to_numpy()))
    return float(np.mean(values))


def score_tables(wordfree: Wordfree, arm: str, view: str) -> dict[tuple[int, int], pd.DataFrame]:
    """Each fold-run's scores of an arm on a view, from the files the job reads."""
    root = wordfree.root
    if arm == "zeroshot":
        if view == "x0":
            pin = wordfree.base.config["zeroshot_scores"]["run"]
            table = pd.read_parquet(root / pin / "scores.parquet")
        else:
            table = pd.read_parquet(wordfree.scores / "zeroshot.parquet")
        return dict.fromkeys(FOLD_RUNS, table)
    if arm in ("b0", "b1", "cpg"):
        return {
            key: pd.read_parquet(
                root / fakes.run_name(arm, *key) / "scores.parquet"
                if view == "x0"
                else wordfree.scores / f"{Path(fakes.run_name(arm, *key)).name}.parquet"
            )
            for key in FOLD_RUNS
        }
    trained = arm.removesuffix("w")
    return {
        key: pd.read_parquet(wordfree.retrained(trained, *key) / "scores.parquet")
        for key in FOLD_RUNS
    }


def test_job_reads_a_complete_launch(wordfree: Wordfree) -> None:
    ended = run_job(wordfree, BUILD, "1,2")
    assert ended.ended == "done", ended.out + ended.err
    info = ended.info
    assert info["status"] == "done"
    assert info["step"] == "wordfree_analyse"
    assert info["outcome"] == analyse.GREEN == info["results"]["outcome"]
    assert info["exploratory"]["launch"] == BUILD
    assert info["exploratory"]["chosen"] == CHOSEN
    assert info["results"]["reasons"] == {}
    assert info["results"]["runs"]["counted"] == 20
    assert len(info["inputs"]["retrained_runs"]) == 20
    assert len(info["inputs"]["scores"]["files"]) == 31
    assert info["seeds"]["bootstrap"]["resamples"] == RESAMPLES
    # The draws come from the fixed stream, on both rounds' folds, from the labels alone.
    assert BARS.bootstrap_seed == 123
    rng = np.random.default_rng(item_seed(123, "wordfree", "bootstrap"))
    labels = wordfree.base.labels["label"].astype("int64")
    counts, _ = draw_counts(labels, wordfree.base.partitions, rng, RESAMPLES)
    assert info["seeds"]["bootstrap"]["draws_sha256"] == draws_sha256(counts)
    table = ended.table
    assert len(table) == 12 + 10
    assert set(table["fold_runs"]) == {10}
    assert "round_2" in table.columns
    assert (table["reading"] != "").all()
    # Every AUROC and difference equals scikit-learn's on the files, fold-run by fold-run.
    for arm in analyse.ARMS:
        for view in ("x0", CHOSEN):
            found = ended.row(f"auroc_{arm}", view)
            wanted = expected_auroc(wordfree, score_tables(wordfree, arm, view), view, FOLD_RUNS)
            assert abs(float(found["mean"]) - wanted) <= 1e-12, (arm, view)
            assert float(Fraction(str(found["mean_exact"]))) == float(found["mean"])
    for first, second, view, rule in analyse.differences(CHOSEN):
        found = ended.row(f"{first}_minus_{second}", view)
        wanted = float(ended.row(f"auroc_{first}", view)["mean"]) - float(
            ended.row(f"auroc_{second}", view)["mean"]
        )
        assert abs(float(found["mean"]) - wanted) <= 1e-12
        assert found["read_by"] == rule
    # The readings follow from the exact means.
    exact = {
        (str(row["number"]), str(row["view"])): Fraction(str(row["mean_exact"]))
        for _, row in table.iterrows()
    }
    assert ended.row("auroc_b0", CHOSEN)["reading"] == analyse.r1_arm(
        exact[("auroc_b0", CHOSEN)], BARS
    )
    assert ended.row("cpgw_minus_b1w", CHOSEN)["reading"] == analyse.MORE
    assert ended.row("cpgw_minus_b0", "x0")["reading"] == analyse.BEATS
    assert ended.row("auroc_zeroshot", CHOSEN)["reading"] == analyse.REPORTED
    assert ended.row("cpgw_minus_cpg", "x0")["reading"] == analyse.REPORTED
    assert (
        analyse.outcome(
            exact[("cpgw_minus_b0", "x0")],
            exact[("cpgw_minus_b1w", CHOSEN)],
            exact[("auroc_b1w", CHOSEN)],
            exact[("auroc_cpgw", CHOSEN)],
            BARS,
            (1, 2),
        )
        == info["outcome"]
    )
    # The new runs' facts are reported: hours of all 20, the gain-alive share of the 10 CPG-w runs.
    facts = info["results"]["retrained"]
    assert facts["training_hours"]["runs"] == 20
    hours = 4 * sum(1.0 + fold / 10 for fold in range(1, 6))  # the training part of each run
    assert facts["training_hours"]["total"] == pytest.approx(hours)
    assert facts["gain_alive_pooled"]["runs"] == 10
    assert facts["gain_alive_pooled"]["share"] == 0.5
    assert facts["runs"]["cpgw_r1_f1"]["gain_alive"]["f2_passes"] is True
    assert "gain_alive" not in facts["runs"]["b1w_r1_f1"]
    assert f"outcome: {analyse.GREEN}" in ended.out
    # Only aggregates leave: no ID, and none of the planted values of one participant.
    assert_only_aggregates_leave(ended.folder / "run.json", ended.out + ended.err)
    for text in (
        ended.out,
        ended.err,
        (ended.folder / "run.json").read_text("utf-8"),
        (ended.folder / analyse.TABLE).read_text("utf-8"),
    ):
        assert str(fakes.PLANTED_Z) not in text


def test_job_on_round_one_only_says_so_and_draws_the_same(wordfree: Wordfree) -> None:
    both = run_job(wordfree, BUILD, "1,2", job="4101")
    for fold in range(1, 6):  # round 2 never ran: its runs are not needed
        shutil.rmtree(wordfree.retrained("b1", 2, fold))
    ended = run_job(wordfree, BUILD, "1")
    assert ended.ended == "done", ended.out + ended.err
    info = ended.info
    assert info["outcome"].endswith(" (round 1 only)")
    assert info["rounds"] == [1]
    assert set(ended.table["fold_runs"]) == {5}
    assert "round_2" not in ended.table.columns
    draws = info["seeds"]["bootstrap"]["draws_sha256"]
    assert draws == both.info["seeds"]["bootstrap"]["draws_sha256"]
    # The round-1 numbers do not depend on whether round 2 is read too.
    for number, view in (("auroc_cpgw", CHOSEN), ("b1w_minus_b0", CHOSEN)):
        assert ended.row(number, view)["mean"] == both.row(number, view)["round_1"]
    assert len(info["results"]["runs"]["others"]) == 5  # CPG-w's round 2 is listed, not read


def test_job_without_a_run_reads_nothing(wordfree: Wordfree) -> None:
    shutil.rmtree(wordfree.retrained("b1", 2, 3))
    ended = run_job(wordfree, BUILD, "1,2")
    assert ended.ended == "done", ended.out + ended.err
    info = ended.info
    assert info["status"] == "done"
    assert info["outcome"].startswith("not read: 1 problem with")
    assert set(info["results"]["reasons"]) == {"b1w_r2_f3"}
    assert info["results"]["readings"] == {}
    table = ended.table
    assert (table["reading"] == analyse.NOT_READ).all()
    assert ended.row("auroc_b1w", CHOSEN)["fold_runs"] == 9
    assert ended.row("cpgw_minus_b1w", CHOSEN)["fold_runs"] == 9
    assert ended.row("auroc_cpgw", CHOSEN)["fold_runs"] == 10
    assert "outcome: not read" in ended.out
    assert_only_aggregates_leave(ended.folder / "run.json", ended.out + ended.err)


def test_job_reads_nothing_when_a_scores_file_does_not_match(wordfree: Wordfree) -> None:
    name = Path(fakes.run_name("b0", 1, 2)).name
    path = wordfree.scores / f"{name}.parquet"
    table = pd.read_parquet(path)
    table.loc[0, "z"] = table.loc[0, "z"] + 1.0
    table.to_parquet(path, index=False)
    record = json.loads((wordfree.scores / "zeroshot.json").read_text("utf-8"))
    record["watch_flagged"] = 1
    fakes.write_json(wordfree.scores / "zeroshot.json", record)
    record = wordfree.retrained("cpg", 1, 4) / "run.json"
    found = json.loads(record.read_text("utf-8"))
    found["results"]["rules"]["f1"]["passes"] = False
    fakes.write_json(record, found)
    ended = run_job(wordfree, BUILD, "1,2")
    assert ended.ended == "done", ended.out + ended.err
    reasons = ended.info["results"]["reasons"]
    assert set(reasons) == {name, "zeroshot", "cpgw_r1_f4"}
    assert "does not match its SHA-256" in reasons[name]
    assert "watch_flagged is 1" in reasons["zeroshot"]
    assert "fails check F1" in reasons["cpgw_r1_f4"]
    assert ended.info["outcome"].startswith("not read: 3 problems with")
    assert ended.row("auroc_b0", CHOSEN)["fold_runs"] == 9
    assert "auroc_zeroshot" not in set(ended.table.loc[ended.table["view"] == CHOSEN, "number"])


def test_job_reads_nothing_when_a_retrained_scores_file_changed(wordfree: Wordfree) -> None:
    path = wordfree.retrained("cpg", 1, 2) / "scores.parquet"
    table = pd.read_parquet(path)
    table.loc[0, "z"] = table.loc[0, "z"] + 1.0
    table.to_parquet(path, index=False)
    ended = run_job(wordfree, BUILD, "1,2")
    assert ended.ended == "done", ended.out + ended.err
    reasons = ended.info["results"]["reasons"]
    assert set(reasons) == {"cpgw_r1_f2"}
    assert "does not match its SHA-256" in reasons["cpgw_r1_f2"]


def edit_record(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    record = json.loads(path.read_text("utf-8"))
    change(record)
    fakes.write_json(path, record)


def test_job_reads_nothing_from_a_record_on_w_that_does_not_hold(wordfree: Wordfree) -> None:
    other_run = Path(fakes.run_name("b1", 2, 3)).name
    edit_record(
        wordfree.scores / f"{other_run}.json",
        lambda record: record.update(run=fakes.run_name("b1", 2, 4)),
    )
    wide = Path(fakes.run_name("cpg", 1, 5)).name
    edit_record(  # above the settings' 0.001, which the job reads itself
        wordfree.scores / f"{wide}.json",
        lambda record: record["x0_check"].update(largest_gap=0.002),
    )
    silent = Path(fakes.run_name("b0", 2, 1)).name
    edit_record(wordfree.scores / f"{silent}.json", lambda record: record.pop("status"))
    edit_record(wordfree.scores / "zeroshot.json", lambda record: record.pop("exploratory"))
    ended = run_job(wordfree, BUILD, "1,2")
    assert ended.ended == "done", ended.out + ended.err
    reasons = ended.info["results"]["reasons"]
    assert set(reasons) == {other_run, wide, silent, "zeroshot"}
    assert f"names another run than {fakes.run_name('b1', 2, 3)}" in reasons[other_run]
    assert "gap above 0.001" in reasons[wide]
    assert "it says None, not 'done'" in reasons[silent]
    assert "it belongs to another launch, or names none" in reasons["zeroshot"]
    assert ended.info["outcome"].startswith("not read: 4 problems with")


def test_job_counts_the_run_that_started_first(wordfree: Wordfree) -> None:
    first = run_job(wordfree, BUILD, "1,2", job="4102")
    sessions = wordfree.base.fold_sessions(1, 1)
    flat = leaning_scores(wordfree.base, sessions, {"x0": 0.0, CHOSEN: 0.0}, [1])
    flat["z"] = 0.0
    wordfree.write_retrained("cpg", 1, 1, flat, stamp="2")  # a later run of the same fold-run
    ended = run_job(wordfree, BUILD, "1,2")
    assert ended.ended == "done", ended.out + ended.err
    assert ended.info["outcome"] == first.info["outcome"]
    assert ended.row("auroc_cpgw", CHOSEN)["mean"] == first.row("auroc_cpgw", CHOSEN)["mean"]
    others = ended.info["results"]["runs"]["others"]
    assert list(others) == [run_folder("cpg", 1, 1, stamp="2")]


def test_job_refuses_without_a_chosen_version(wordfree: Wordfree) -> None:
    path = wordfree.root / "derived" / "wordfree" / f"verdict-{BUILD}" / "verdict.json"
    verdict = json.loads(path.read_text("utf-8"))
    verdict |= {"chosen": None, "outcome": "no version passes"}
    fakes.write_json(path, verdict)
    ended = run_job(wordfree, BUILD, "1,2")
    assert ended.ended == "failed"
    assert "FAILED: StepError" in ended.out
    assert "step 3 does not run" in ended.out
    assert not ended.folder.exists()


def test_job_refuses_an_incomplete_verdict(wordfree: Wordfree) -> None:
    """Only verdict.json is a verdict: one that found an input missing wrote another file."""
    folder = wordfree.root / "derived" / "wordfree" / f"verdict-{BUILD}"
    verdict = json.loads((folder / "verdict.json").read_text("utf-8"))
    (folder / "verdict.json").unlink()
    incomplete = {**verdict, "chosen": None, "outcome": "incomplete: the word check failed"}
    fakes.write_json(folder / "incomplete-4050.json", incomplete)
    ended = run_job(wordfree, BUILD, "1,2")
    assert ended.ended == "failed"
    assert f"no verdict of launch {BUILD}: step 2 has not finished" in ended.out
    assert not ended.folder.exists()


def test_job_refuses_a_wrong_command_line(wordfree: Wordfree) -> None:
    for args in ((BUILD,), (BUILD, "2"), ("12x", "1,2")):
        ended = run_job(wordfree, *args)
        assert ended.ended == "failed"
        assert "FAILED: StepError" in ended.out
        assert not ended.folder.exists()


def test_job_refuses_clips_of_the_chosen_version_without_every_segment(wordfree: Wordfree) -> None:
    view = wordfree.root / "views" / CHOSEN / f"run-{BUILD}"
    manifest = pd.read_parquet(view / "manifest.parquet").iloc[1:]
    sha = write_parquet(view / "manifest.parquet", manifest)
    record = json.loads((view / "run.json").read_text("utf-8"))
    record["outputs"]["manifest.parquet"] = sha
    fakes.write_json(view / "run.json", record)
    ended = run_job(wordfree, BUILD, "1,2")
    assert ended.ended == "failed"
    assert "do not hold the segments of x0" in ended.out
    assert ended.info["status"] == "failed"
