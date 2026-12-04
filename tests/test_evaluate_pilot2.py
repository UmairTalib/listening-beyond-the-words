"""The second pilot's analysis (scripts/evaluate_pilot2.py) on a light workspace written in code.

The pilot analysis's workspace (tests/evaluate_fakes.py: labels with their totals,
partitions, the zero-shot scores) gets the second pilot's 20 runs: each with its test
fold's scores at each of 3 saved epochs, its held-out participants' scores, the held-out
AUROCs and the chosen epoch as the train job records them, and rule records from
training.rule_measures. The job's numbers are checked against independent computations
with scikit-learn, its checks, rule and refusals too (docs/pilot_followup.md, section "The
second pilot").
"""

import contextlib
import copy
import io
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import roc_auc_score

import evaluate_fakes as fakes
from listening_beyond_words import training
from listening_beyond_words.config import load_arm
from listening_beyond_words.evaluation import (
    DECISIONS,
    GREEN_BEATS,
    RED,
    draw_counts,
    draws_sha256,
    fold_auroc,
    outcome,
    person_scores,
)
from listening_beyond_words.followup import Pilot2Settings, pilot2_reading, stopping_point
from listening_beyond_words.runinfo import item_seed
from listening_beyond_words.zeroshot import SCORE_COLUMNS
from wordcheck_fakes import assert_only_aggregates_leave
from x1_fakes import REPO, load_script

PILOT2 = REPO / "configs" / "pilot2"
JOB = "998"
FOLDS = [(number, fold) for number in (1, 2) for fold in range(1, 6)]
KEYS = [(arm, number, fold) for arm in ("b0", "cpg") for number, fold in FOLDS]
EPOCHS = (1, 2, 3)
# How strongly each arm's scores lean towards the label at each epoch.
SHIFTS = {"b0": {1: 1.2, 2: 1.0, 3: 0.6}, "cpg": {1: 1.3, 2: 1.5, 3: 1.4}}


def folder_of(key: tuple[str, int, int]) -> str:
    arm, number, fold = key
    return f"runs/pilot2/pilot2-{arm}-r{number}-f{fold}-20261205-0{number}{fold}000"


def scores_table(
    labels: pd.DataFrame, sessions: list[int], views: tuple[str, ...], shift: float, seed: list[int]
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for view in views:
        for session in sessions:
            label = int(labels.loc[session, "label"])
            for segment in fakes.segments_of(session):
                rows.append(
                    (segment, int(session), view, fakes.on_grid(rng.normal() + shift * label))
                )
    return pd.DataFrame(rows, columns=list(SCORE_COLUMNS))


def held_out_of(base: fakes.EvaluateWorkspace, number: int, fold: int) -> list[int]:
    """Two positive and two negative training participants of the fold-run, held out."""
    test = set(base.fold_sessions(number, fold))
    training_people = [s for s in fakes.SESSIONS if s not in test]
    positive = [s for s in training_people if fakes.label_of(s)[0] == 1][:2]
    negative = [s for s in training_people if fakes.label_of(s)[0] == 0][:2]
    return sorted(positive + negative)


def rules_of(arm: str, alive: bool) -> dict[str, Any]:
    readings = {
        "reads_f2": arm == "cpg",
        "reads_rules": False,
        "reads_f5": False,
        "made_on": None,
        "f5_read_on": None,
        "cannot_tell": None,
    }
    settings = load_arm(PILOT2 / f"{arm}.yaml").shared
    measures = training.rule_measures(
        fakes.metric_lines(arm != "b0", alive),
        settings,
        None if arm == "b0" else 1.3,
        reads_f2=readings["reads_f2"],
    )
    return {"rules": measures, "rule_readings": readings}


def write_run(base: fakes.EvaluateWorkspace, key: tuple[str, int, int], alive: bool = True) -> None:
    arm, number, fold = key
    folder = base.root / folder_of(key)
    test = base.fold_sessions(number, fold)
    held = held_out_of(base, number, fold)
    outputs: dict[str, str] = {}
    epochs: dict[str, Any] = {}
    aurocs: dict[int, Fraction] = {}
    for epoch in EPOCHS:
        seed = [ord(arm[0]), number, fold, epoch]
        table = scores_table(base.labels, test, ("x0", "rev"), SHIFTS[arm][epoch], seed)
        held_table = scores_table(base.labels, held, ("x0",), SHIFTS[arm][epoch] - 0.3, [*seed, 9])
        scores_sha = fakes.write_parquet(folder / f"scores-epoch{epoch}.parquet", table)
        held_sha = fakes.write_parquet(folder / f"validation-epoch{epoch}.parquet", held_table)
        auroc = fold_auroc(
            person_scores(held_table, "x0"), base.labels["label"].reindex(held).astype("int64")
        )
        aurocs[epoch] = auroc
        outputs[f"scores-epoch{epoch}.parquet"] = scores_sha
        outputs[f"validation-epoch{epoch}.parquet"] = held_sha
        epochs[str(epoch)] = {
            "auroc": float(auroc),
            "auroc_exact": [auroc.numerator, auroc.denominator],
            "scores_sha256": scores_sha,
            "validation_sha256": held_sha,
        }
    chosen = stopping_point(aurocs)
    (folder / "scores.parquet").write_bytes((folder / f"scores-epoch{chosen}.parquet").read_bytes())
    outputs["scores.parquet"] = outputs[f"scores-epoch{chosen}.parquet"]
    record = {
        "run_id": Path(folder_of(key)).name,
        "step": "train",
        "study": "pilot2",
        "arm": arm,
        "round": number,
        "fold": fold,
        "timing": False,
        "status": "done",
        "started_utc": "2026-12-05T01:00:00+00:00",
        "finished_utc": f"2026-12-05T0{number}:{fold}0:00+00:00",
        "git": {
            "commit": fakes.RELEASED,
            "dirty": False,
            "describe": "v0.1.0",
            "tags": ["v0.1.0"],
            "release_tags": ["v0.1.0"],
        },
        "allow_dirty": False,
        "release": "a stand-in",
        "inputs": {
            "labels": dict(base.config["labels"]),
            "partitions": dict(base.config["partitions"]),
        },
        "results": {
            "sampler": {"max_segments_per_epoch": 16},
            **rules_of(arm, alive),
            "validation": {"held_out": len(held), "epochs": epochs, "chosen_epoch": chosen},
        },
        "outputs": outputs,
    }
    fakes.write_json(folder / "run.json", record)


@dataclass
class Pilot2Workspace:
    base: fakes.EvaluateWorkspace
    settings: dict[str, Any]
    settings_path: Path

    def write_settings(self) -> None:
        self.settings_path.write_text(yaml.safe_dump(self.settings, sort_keys=False), "utf-8")

    def pin(self, keys: list[tuple[str, int, int]] | None = None) -> None:
        pins: dict[str, Any] = {}
        for key in keys if keys is not None else KEYS:
            arm, number, fold = key
            folder = self.base.root / folder_of(key)
            pins.setdefault(arm, {}).setdefault(f"r{number}", {})[f"f{fold}"] = {
                "run": folder_of(key),
                "scores_sha256": fakes.sha256_of(folder / "scores.parquet"),
                "record_sha256": fakes.sha256_of(folder / "run.json"),
            }
        self.settings["runs"] = pins
        self.write_settings()

    def record(self, key: tuple[str, int, int]) -> dict[str, Any]:
        return json.loads((self.base.root / folder_of(key) / "run.json").read_text("utf-8"))

    def write_record(self, key: tuple[str, int, int], record: dict[str, Any]) -> None:
        (self.base.root / folder_of(key) / "run.json").write_text(json.dumps(record), "utf-8")
        self.pin()

    def copy_to(self, folder: Path) -> "Pilot2Workspace":
        base = self.base.copy_to(folder)
        copied = Pilot2Workspace(base, copy.deepcopy(self.settings), folder / "pilot2.yaml")
        copied.write_settings()
        return copied


def make_pilot2_workspace(folder: Path) -> Pilot2Workspace:
    base = fakes.make_evaluate_workspace(folder)
    for key in KEYS:
        write_run(base, key)
    settings = yaml.safe_load((PILOT2 / "evaluate.yaml").read_text(encoding="utf-8"))
    settings["bootstrap"]["resamples"] = fakes.RESAMPLES
    workspace = Pilot2Workspace(base, settings, folder / "pilot2.yaml")
    workspace.pin()
    return workspace


@dataclass
class Ended:
    workspace: Pilot2Workspace
    out: str
    err: str
    ended: str
    folder: Path

    @property
    def info(self) -> dict[str, Any]:
        return json.loads((self.folder / "run.json").read_text(encoding="utf-8"))

    @property
    def streams(self) -> str:
        return self.out + self.err

    def table(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.folder / name, keep_default_na=False)


def run_job(
    workspace: Pilot2Workspace,
    job: str = JOB,
    git: dict[str, Any] | None = None,
    prepare: Callable[[ModuleType, pytest.MonkeyPatch], None] | None = None,
) -> Ended:
    out, err = io.StringIO(), io.StringIO()
    ended = "done"
    with pytest.MonkeyPatch.context() as monkeypatch:
        module = load_script("evaluate_pilot2")
        monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)
        monkeypatch.setattr(module, "CONFIG", workspace.base.config_path)
        monkeypatch.setattr(module, "EVALUATE", workspace.settings_path)
        monkeypatch.setattr(module, "git_state", lambda: copy.deepcopy(git or fakes.CHECKOUT))
        monkeypatch.setattr(module, "installed_version", lambda: fakes.INSTALLED)
        monkeypatch.setattr(module, "stop_on_sigterm", lambda: None)
        monkeypatch.setenv("LBW_WORKSPACE", str(workspace.base.root))
        monkeypatch.setenv("SLURM_JOB_ID", job)
        monkeypatch.setattr(sys, "argv", ["evaluate_pilot2.py"])
        if prepare is not None:
            prepare(module, monkeypatch)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                module.main()
            except SystemExit:
                ended = "failed"
    folder = workspace.base.root / "derived" / "pilot2" / f"run-{job}"
    return Ended(workspace, out.getvalue(), err.getvalue(), ended, folder)


def failure(ended: Ended) -> str:
    assert ended.ended == "failed", ended.out
    (line,) = [line for line in ended.out.splitlines() if line.startswith("FAILED: ")]
    return line


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Pilot2Workspace:
    return make_pilot2_workspace(tmp_path_factory.mktemp("built"))


@pytest.fixture
def workspace(built: Pilot2Workspace, tmp_path: Path) -> Pilot2Workspace:
    return built.copy_to(tmp_path)


@pytest.fixture(scope="module")
def done(built: Pilot2Workspace, tmp_path_factory: pytest.TempPathFactory) -> Ended:
    ended = run_job(built.copy_to(tmp_path_factory.mktemp("done")))
    assert ended.ended == "done", ended.out
    return ended


# Independent numbers ---------------------------------------------------------------------------


def means(table: pd.DataFrame, view: str) -> pd.Series:
    rows = table.loc[table["view"] == view]
    return rows.groupby("session")["z"].mean()


def selected(workspace: Pilot2Workspace, key: tuple[str, int, int], selection: str) -> pd.DataFrame:
    """A run's test scores under a selection: its chosen epoch, an epoch, or the fourth candidate."""
    base = workspace.base
    folder = base.root / folder_of(key)
    if selection == "chosen":
        return pd.read_parquet(folder / "scores.parquet")
    if selection == "untrained":
        record = workspace.record(key)
        aurocs = {
            int(e): Fraction(*entry["auroc_exact"])
            for e, entry in record["results"]["validation"]["epochs"].items()
        }
        held = held_out_of(base, key[1], key[2])
        zeroshot = pd.read_parquet(base.root / fakes.ZEROSHOT_RUN / "scores.parquet")
        untrained = fold_auroc(
            person_scores(zeroshot[zeroshot["session"].isin(held)], "x0"),
            base.labels["label"].reindex(held).astype("int64"),
        )
        choice = stopping_point({0: untrained, **aurocs})
        if choice == 0:
            test = base.fold_sessions(key[1], key[2])
            return zeroshot[zeroshot["session"].isin(test) & zeroshot["view"].isin(["x0", "rev"])]
        return pd.read_parquet(folder / f"scores-epoch{choice}.parquet")
    return pd.read_parquet(folder / f"scores-epoch{selection}.parquet")


def fold_aurocs(workspace: Pilot2Workspace, arm: str, view: str, selection: str) -> list[float]:
    base = workspace.base
    found = []
    for number, fold in FOLDS:
        sessions = base.fold_sessions(number, fold)
        scores = means(selected(workspace, (arm, number, fold), selection), view).reindex(sessions)
        found.append(roc_auc_score(base.labels["label"].reindex(sessions), scores))
    return found


# The run ----------------------------------------------------------------------------------------


def test_the_job_reads_the_20_runs_and_writes_its_five_tables(done: Ended) -> None:
    info = done.info
    assert (info["status"], info["step"]) == ("done", "pilot2")
    names = [
        "pilot2_checks.csv",
        "pilot2_epochs.csv",
        "pilot2_folds.csv",
        "pilot2_outcome.csv",
        "pilot2_summary.csv",
    ]
    assert sorted(path.name for path in done.folder.iterdir()) == [*names, "run.json"]
    assert info["outputs"] == {
        name: fakes.sha256_of(done.folder / name) for name in sorted(info["outputs"])
    }
    assert len(info["inputs"]["runs"]) == 20
    assert info["seeds"]["bootstrap"]["stream"] == 'runinfo.item_seed(114, "pilot2", "bootstrap")'
    checks = done.table("pilot2_checks.csv")
    assert list(checks["check"]) == ["f1", *["f2"] * 11, "f3", "f4", "f5"]
    assert "F2: passes on the 10 CPG runs" in done.out


def test_the_aurocs_and_delta_at_the_stopping_point_equal_scikit_learns(done: Ended) -> None:
    folds = done.table("pilot2_folds.csv")
    workspace = done.workspace
    for view in ("x0", "rev"):
        rows = folds[folds["view"] == view]
        for arm in ("b0", "cpg"):
            assert rows[f"auroc_{arm}"].tolist() == pytest.approx(
                fold_aurocs(workspace, arm, view, "chosen"), abs=1e-12
            )
        assert rows["cpg_minus_b0"].tolist() == pytest.approx(
            (rows["auroc_cpg"] - rows["auroc_b0"]).tolist(), abs=1e-12
        )
    for arm, number, fold in KEYS:
        row = folds[(folds["view"] == "x0") & (folds["round"] == number) & (folds["fold"] == fold)]
        assert (
            int(row[f"chosen_epoch_{arm}"].iloc[0])
            == done.workspace.record((arm, number, fold))["results"]["validation"]["chosen_epoch"]
        )


def test_the_interval_of_delta_equals_an_independent_bootstrap_of_the_recorded_draws(
    done: Ended,
) -> None:
    base = done.workspace.base
    labels = base.labels["label"].astype("int64")
    counts, _ = draw_counts(
        labels,
        base.partitions,
        np.random.default_rng(item_seed(114, "pilot2", "bootstrap")),
        fakes.RESAMPLES,
    )
    assert draws_sha256(counts) == done.info["seeds"]["bootstrap"]["draws_sha256"]
    resampled = {}
    for arm in ("b0", "cpg"):
        values = np.zeros((fakes.RESAMPLES, 10))
        for column, (number, fold) in enumerate(FOLDS):
            sessions = base.fold_sessions(number, fold)
            scores = means(selected(done.workspace, (arm, number, fold), "chosen"), "x0").reindex(
                sessions
            )
            for resample in range(fakes.RESAMPLES):
                weights = counts.iloc[resample].reindex(sessions).to_numpy()
                values[resample, column] = roc_auc_score(
                    np.repeat(labels.reindex(sessions).to_numpy(), weights),
                    np.repeat(scores.to_numpy(), weights),
                )
        resampled[arm] = values.mean(axis=1)
    delta = resampled["cpg"] - resampled["b0"]
    row = done.table("pilot2_summary.csv").set_index(["number", "view"]).loc[("cpg_minus_b0", "x0")]
    assert float(row["low_95"]) == pytest.approx(np.percentile(delta, 2.5), abs=1e-12)
    assert float(row["high_95"]) == pytest.approx(np.percentile(delta, 97.5), abs=1e-12)
    assert float(row["se"]) == pytest.approx(np.std(delta, ddof=1), abs=1e-12)


def test_the_rule_is_the_pilots_and_the_reading_the_pages(done: Ended) -> None:
    summary = done.table("pilot2_summary.csv").set_index(["number", "view"])
    delta_x0 = Fraction(summary.loc[("cpg_minus_b0", "x0"), "mean_exact"])
    delta_rev = Fraction(summary.loc[("cpg_minus_b0", "rev"), "mean_exact"])
    settings = Pilot2Settings.from_config(
        yaml.safe_load((PILOT2 / "evaluate.yaml").read_text("utf-8"))
    )
    expected = outcome(delta_x0, delta_rev, settings)
    rows = done.table("pilot2_outcome.csv")
    assert list(rows["selection"]) == [
        "the validated stopping point",
        "the untrained model as a fourth candidate (also reported)",
    ]
    assert rows.loc[0, "outcome"] == expected.name
    assert rows.loc[0, "decision"] == DECISIONS[expected.name]
    assert rows.loc[0, "reading"] == pilot2_reading(expected.name, GREEN_BEATS, RED)
    assert rows.loc[1, "reading"] == "descriptive: no reading"
    assert f"reading: {rows.loc[0, 'reading']}" in done.out


def test_the_fourth_candidate_reads_the_rule_on_the_untrained_models_choice(done: Ended) -> None:
    rows = done.table("pilot2_outcome.csv")
    found = {
        arm: np.mean(fold_aurocs(done.workspace, arm, "x0", "untrained")) for arm in ("b0", "cpg")
    }
    assert float(rows.loc[1, "delta_x0"]) == pytest.approx(found["cpg"] - found["b0"], abs=1e-12)


def test_every_epochs_numbers_are_reported_with_no_selection(done: Ended) -> None:
    epochs = done.table("pilot2_epochs.csv")
    assert list(zip(epochs["epoch"], epochs["view"], strict=True)) == [
        (epoch, view) for epoch in EPOCHS for view in ("x0", "rev")
    ]
    for epoch in EPOCHS:
        row = epochs[(epochs["epoch"] == epoch) & (epochs["view"] == "x0")].iloc[0]
        for arm in ("b0", "cpg"):
            assert float(row[f"auroc_{arm}"]) == pytest.approx(
                np.mean(fold_aurocs(done.workspace, arm, "x0", str(epoch))), abs=1e-12
            )
            chosen = sum(
                done.workspace.record((arm, n, f))["results"]["validation"]["chosen_epoch"] == epoch
                for n, f in FOLDS
            )
            assert int(row[f"chosen_{arm}"]) == chosen
    assert epochs["chosen_b0"].sum() == 2 * 10  # every run in one epoch, on both views' rows


# Checks first -----------------------------------------------------------------------------------


def test_a_failed_f2_is_reported_and_the_rule_is_not_read(workspace: Pilot2Workspace) -> None:
    write_run(workspace.base, ("cpg", 2, 4), alive=False)
    workspace.pin()
    ended = run_job(workspace)
    assert ended.ended == "done", ended.out
    assert "F2 FAIL: reported as a finding; the rule is not read" in ended.out
    assert sorted(path.name for path in ended.folder.iterdir()) == ["pilot2_checks.csv", "run.json"]
    assert ended.info["results"]["rule"] == "not read: F2 failed"


def test_a_failed_f3_is_reported_and_the_rule_is_not_read(workspace: Pilot2Workspace) -> None:
    original = dict(SHIFTS["b0"])
    try:
        SHIFTS["b0"].update({1: -0.4, 2: -0.4, 3: -0.4})
        for number, fold in FOLDS:
            write_run(workspace.base, ("b0", number, fold))
    finally:
        SHIFTS["b0"].update(original)
    workspace.pin()
    ended = run_job(workspace)
    assert "F3 FAIL: reported as a finding; the rule is not read" in ended.out
    assert not (ended.folder / "pilot2_outcome.csv").exists()


# Refusals ---------------------------------------------------------------------------------------


def test_the_job_refuses_to_read_before_all_20_runs_are_pinned(workspace: Pilot2Workspace) -> None:
    workspace.pin(KEYS[:19])
    assert "pins 19 runs, not the second pilot's 20 (runs)" in failure(run_job(workspace))


def test_the_job_refuses_a_held_out_auroc_that_its_scores_do_not_give(
    workspace: Pilot2Workspace,
) -> None:
    record = workspace.record(("b0", 1, 2))
    entry = record["results"]["validation"]["epochs"]["2"]
    entry["auroc_exact"] = [1, 7]
    workspace.write_record(("b0", 1, 2), record)
    assert "epoch 2's held-out AUROC is not the one its run.json records" in failure(
        run_job(workspace)
    )


def test_the_job_refuses_a_chosen_epoch_that_the_held_out_aurocs_do_not_give(
    workspace: Pilot2Workspace,
) -> None:
    key = ("cpg", 2, 5)
    record = workspace.record(key)
    validation = record["results"]["validation"]
    aurocs = {int(e): Fraction(*v["auroc_exact"]) for e, v in validation["epochs"].items()}
    other = next(e for e in EPOCHS if e != stopping_point(aurocs))
    validation["chosen_epoch"] = other
    folder = workspace.base.root / folder_of(key)
    (folder / "scores.parquet").write_bytes((folder / f"scores-epoch{other}.parquet").read_bytes())
    record["outputs"]["scores.parquet"] = record["outputs"][f"scores-epoch{other}.parquet"]
    workspace.write_record(key, record)
    assert "its chosen epoch is not the one its held-out AUROCs give" in failure(run_job(workspace))


def test_the_job_refuses_held_out_scores_of_a_test_participant(workspace: Pilot2Workspace) -> None:
    key = ("b0", 1, 1)
    folder = workspace.base.root / folder_of(key)
    held = pd.read_parquet(folder / "validation-epoch1.parquet")
    test = workspace.base.fold_sessions(1, 1)
    extra = scores_table(workspace.base.labels, [test[0]], ("x0",), 1.0, [5])
    table = pd.concat([held, extra], ignore_index=True)
    table.to_parquet(folder / "validation-epoch1.parquet", index=False)
    record = workspace.record(key)
    sha = fakes.sha256_of(folder / "validation-epoch1.parquet")
    record["outputs"]["validation-epoch1.parquet"] = sha
    record["results"]["validation"]["epochs"]["1"]["validation_sha256"] = sha
    workspace.write_record(key, record)
    assert "its held-out scores hold participants of its test fold" in failure(run_job(workspace))


def test_a_run_of_the_first_pilot_is_never_one_of_the_second(workspace: Pilot2Workspace) -> None:
    record = workspace.record(("cpg", 1, 3))
    record["study"] = "pilot"
    workspace.write_record(("cpg", 1, 3), record)
    assert "is not a run of the study pilot2" in failure(run_job(workspace))


# What may leave OMNI ----------------------------------------------------------------------------


def test_only_aggregates_leave_the_job(done: Ended) -> None:
    assert_only_aggregates_leave(done.folder / "run.json", done.streams)
    texts = [done.streams, (done.folder / "run.json").read_text("utf-8")]
    texts += [(done.folder / name).read_text("utf-8") for name in done.info["outputs"]]
    assert all(f"{fakes.PLANTED_Z}" not in text for text in texts)


def test_the_job_file_asks_for_two_cpus_of_the_short_partition_for_30_minutes() -> None:
    text = (REPO / "scripts" / "slurm" / "evaluate_pilot2.sbatch").read_text(encoding="utf-8")
    sbatch = [line for line in text.splitlines() if line.startswith("#SBATCH")]
    assert sbatch == [
        "#SBATCH --job-name=lbw-evaluate-pilot2",
        "#SBATCH --partition=short",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=2",
        "#SBATCH --mem=8G",
        "#SBATCH --time=00:30:00",
    ]
    assert text.endswith('python scripts/evaluate_pilot2.py "$@"\n')
    assert "gres" not in text
