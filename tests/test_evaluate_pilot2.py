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
from types import ModuleType, SimpleNamespace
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
    AMBER,
    GREEN_BEATS,
    GREEN_ROBUST,
    RED,
    draw_counts,
    draws_sha256,
    fold_auroc,
    outcome,
    person_scores,
)
from listening_beyond_words.followup import (
    NOREF_ADDS,
    NOREF_COSTS,
    NOREF_MARGIN,
    NOREF_UNREAD,
    PILOT2_GONE,
    PILOT2_SURVIVES,
    PILOT2_WORSE,
    Pilot2Settings,
)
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


def best_epoch(aurocs: dict[int, Fraction]) -> int:
    """The test's own stopping point: the highest held-out AUROC, of a tie the earliest."""
    return sorted(aurocs, key=lambda epoch: (-aurocs[epoch], epoch))[0]


# The page's readings, word for word (section "The second pilot", bullet "Reading").
READINGS = {
    GREEN_BEATS: "CPG's lead survives a validated stopping point",
    GREEN_ROBUST: "it does not survive at the pilot's threshold (the outcome: Green: robust"
    " without words)",
    AMBER: "it does not survive at the pilot's threshold (the outcome: Amber: no visible effect)",
    RED: "CPG is worse than a B0 that stops in time",
}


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
    """Three positive and three negative training participants of the fold-run, held out.

    Which ones depends on the fold-run, so that the untrained model's held-out AUROC is
    perfect in some fold-runs and not in others.
    """
    test = set(base.fold_sessions(number, fold))
    training_people = [s for s in fakes.SESSIONS if s not in test]
    start = 0 if (number + fold) % 2 else 6  # the zero-shot scores of 318 to 329 overlap
    positive = [s for s in training_people if fakes.label_of(s)[0] == 1][start : start + 3]
    negative = [s for s in training_people if fakes.label_of(s)[0] == 0][start : start + 3]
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


def write_run(
    base: fakes.EvaluateWorkspace,
    key: tuple[str, int, int],
    alive: bool = True,
    held: list[int] | None = None,
) -> None:
    arm, number, fold = key
    folder = base.root / folder_of(key)
    test = base.fold_sessions(number, fold)
    held = held_out_of(base, number, fold) if held is None else held
    positive = int(base.labels["label"].reindex(held).sum())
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
    chosen = best_epoch(aurocs)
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
            "validation": {
                "held_out": len(held),
                "positive": positive,
                "negative": len(held) - positive,
                "epochs": epochs,
                "chosen_epoch": chosen,
            },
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
    if key[0] == "zeroshot":
        return pd.read_parquet(base.root / fakes.ZEROSHOT_RUN / "scores.parquet")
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
        choice = best_epoch({0: untrained, **aurocs})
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


def recorded_draws(done: Ended) -> pd.DataFrame:
    """The draws, from the labels and partitions alone, as the job's record pins them."""
    base = done.workspace.base
    counts, _ = draw_counts(
        base.labels["label"].astype("int64"),
        base.partitions,
        np.random.default_rng(item_seed(114, "pilot2", "bootstrap")),
        fakes.RESAMPLES,
    )
    assert draws_sha256(counts) == done.info["seeds"]["bootstrap"]["draws_sha256"]
    return counts


def resampled_means(
    done: Ended, arm: str, view: str, selection: str, counts: pd.DataFrame
) -> np.ndarray:
    """An arm's mean AUROC over the 10 fold-runs on each resample, from scikit-learn."""
    base = done.workspace.base
    labels = base.labels["label"].astype("int64")
    values = np.zeros((fakes.RESAMPLES, 10))
    for column, (number, fold) in enumerate(FOLDS):
        sessions = base.fold_sessions(number, fold)
        scores = means(selected(done.workspace, (arm, number, fold), selection), view)
        for resample in range(fakes.RESAMPLES):
            weights = counts.iloc[resample].reindex(sessions).to_numpy()
            values[resample, column] = roc_auc_score(
                np.repeat(labels.reindex(sessions).to_numpy(), weights),
                np.repeat(scores.reindex(sessions).to_numpy(), weights),
            )
    return values.mean(axis=1)


def test_the_interval_of_delta_equals_an_independent_bootstrap_of_the_recorded_draws(
    done: Ended,
) -> None:
    counts = recorded_draws(done)
    delta = resampled_means(done, "cpg", "x0", "chosen", counts) - resampled_means(
        done, "b0", "x0", "chosen", counts
    )
    row = done.table("pilot2_summary.csv").set_index(["number", "view"]).loc[("cpg_minus_b0", "x0")]
    assert float(row["low_95"]) == pytest.approx(np.percentile(delta, 2.5), abs=1e-12)
    assert float(row["high_95"]) == pytest.approx(np.percentile(delta, 97.5), abs=1e-12)
    assert float(row["se"]) == pytest.approx(np.std(delta, ddof=1), abs=1e-12)


def test_each_epochs_delta_and_its_intervals_equal_an_independent_bootstrap(done: Ended) -> None:
    epochs = done.table("pilot2_epochs.csv")
    for _, row in epochs.iterrows():
        assert float(row["delta"]) == pytest.approx(
            float(row["auroc_cpg"]) - float(row["auroc_b0"]), abs=1e-12
        )
    counts = recorded_draws(done)
    for epoch, view in ((2, "x0"), (3, "rev")):
        delta = resampled_means(done, "cpg", view, str(epoch), counts) - resampled_means(
            done, "b0", view, str(epoch), counts
        )
        row = epochs[(epochs["epoch"] == epoch) & (epochs["view"] == view)].iloc[0]
        for column, percentile in (
            ("low_80", 10),
            ("high_80", 90),
            ("low_95", 2.5),
            ("high_95", 97.5),
        ):
            assert float(row[column]) == pytest.approx(np.percentile(delta, percentile), abs=1e-12)


def test_each_rounds_mean_is_the_mean_of_its_fold_runs(done: Ended) -> None:
    folds = done.table("pilot2_folds.csv")
    summary = done.table("pilot2_summary.csv")
    for _, row in summary.iterrows():
        rows = folds[folds["view"] == row["view"]]
        for number in (1, 2):
            expected = rows.loc[rows["round"] == number, row["number"]].mean()
            assert float(row[f"round_{number}"]) == pytest.approx(expected, abs=1e-12)
        assert float(row["mean"]) == pytest.approx(rows[row["number"]].mean(), abs=1e-12)


def test_the_zero_shot_arm_is_read_on_each_view_from_its_pinned_scores(done: Ended) -> None:
    folds = done.table("pilot2_folds.csv")
    for view in ("x0", "rev"):
        rows = folds[folds["view"] == view]
        assert rows["auroc_zeroshot"].tolist() == pytest.approx(
            fold_aurocs(done.workspace, "zeroshot", view, "chosen"), abs=1e-12
        )
        assert rows["cpg_minus_zeroshot"].tolist() == pytest.approx(
            (rows["auroc_cpg"] - rows["auroc_zeroshot"]).tolist(), abs=1e-12
        )


def test_how_often_each_candidate_was_chosen_is_counted_independently(done: Ended) -> None:
    workspace = done.workspace
    zeroshot = pd.read_parquet(workspace.base.root / fakes.ZEROSHOT_RUN / "scores.parquet")
    for arm in ("b0", "cpg"):
        chosen = dict.fromkeys(EPOCHS, 0)
        untrained = 0
        for number, fold in FOLDS:
            record = workspace.record((arm, number, fold))
            aurocs = {
                int(e): Fraction(*entry["auroc_exact"])
                for e, entry in record["results"]["validation"]["epochs"].items()
            }
            chosen[best_epoch(aurocs)] += 1
            held = held_out_of(workspace.base, number, fold)
            first = fold_auroc(
                person_scores(zeroshot[zeroshot["session"].isin(held)], "x0"),
                workspace.base.labels["label"].reindex(held).astype("int64"),
            )
            untrained += best_epoch({0: first, **aurocs}) == 0
        found = done.info["results"]["choices"][arm]
        assert found["chosen"] == {str(epoch): count for epoch, count in chosen.items()}
        assert found["untrained_chosen"] == untrained
        assert 0 < untrained < 10  # the fixture lets the untrained model win some and lose some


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
    assert "decision" not in rows.columns  # the pilot's decision stays Go
    assert rows.loc[0, "reading"] == READINGS[expected.name]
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


FIRST_TABLES = ["pilot2_checks.csv", "pilot2_folds.csv", "pilot2_summary.csv", "run.json"]


def fail_f2(workspace: Pilot2Workspace) -> None:
    write_run(workspace.base, ("cpg", 2, 4), alive=False)


def fail_f3(workspace: Pilot2Workspace) -> None:
    original = dict(SHIFTS["b0"])
    try:
        SHIFTS["b0"].update({1: -0.4, 2: -0.4, 3: -0.4})
        for number, fold in FOLDS:
            write_run(workspace.base, ("b0", number, fold))
    finally:
        SHIFTS["b0"].update(original)


def logged_reads(log: list[tuple[str, str]]) -> Callable[[ModuleType, pytest.MonkeyPatch], None]:
    """Log, in order, each score file that the job reads (by arm) and when the checks are read."""

    def prepare(module: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
        read, held, checks = module.read_scores, module.held_out, module.checks

        def read_scores(root: Path, run: Any, *args: Any, **kwargs: Any) -> Any:
            log.append(("read", run.key[0]))
            return read(root, run, *args, **kwargs)

        def held_out(job: Any, run: Any, *args: Any, **kwargs: Any) -> Any:
            log.append(("held out", run.key[0]))
            return held(job, run, *args, **kwargs)

        def checked(*args: Any, **kwargs: Any) -> Any:
            log.append(("checks", ""))
            return checks(*args, **kwargs)

        monkeypatch.setattr(module, "read_scores", read_scores)
        monkeypatch.setattr(module, "held_out", held_out)
        monkeypatch.setattr(module, "checks", checked)

    return prepare


def assert_first_tables(ended: Ended, failed: str) -> None:
    """The checks, and the zero-shot and B0 numbers; nothing of CPG, no Δ and no rule."""
    assert ended.ended == "done", ended.out
    assert sorted(path.name for path in ended.folder.iterdir()) == FIRST_TABLES
    assert ended.info["results"]["rule"] == f"not read: check {failed} failed"
    folds = ended.table("pilot2_folds.csv")
    assert [c for c in folds.columns if "cpg" in c] == []
    assert list(folds.columns[-3:]) == ["auroc_b0", "b0_minus_zeroshot", "chosen_epoch_b0"]
    summary = ended.table("pilot2_summary.csv")
    assert list(summary["number"]) == ["auroc_zeroshot", "auroc_b0", "b0_minus_zeroshot"] * 2
    assert "Δ" not in ended.out
    assert "reading:" not in ended.out
    assert [
        line for line in ended.out.splitlines() if line.startswith(("post hoc:", "limits:"))
    ] == (LIMITS)


def test_a_failed_f2_is_reported_and_no_cpg_score_is_read(workspace: Pilot2Workspace) -> None:
    fail_f2(workspace)
    workspace.pin()
    log: list[tuple[str, str]] = []
    ended = run_job(workspace, prepare=logged_reads(log))
    assert "F2 FAIL: reported as a finding; the rule is not read" in ended.out
    assert "F3 FAIL" not in ended.out
    assert_first_tables(ended, "F2")
    assert {arm for _, arm in log} == {"b0", ""}


def test_a_failed_f3_is_reported_and_no_cpg_score_is_read(workspace: Pilot2Workspace) -> None:
    fail_f3(workspace)
    workspace.pin()
    log: list[tuple[str, str]] = []
    ended = run_job(workspace, prepare=logged_reads(log))
    assert "F3 FAIL: reported as a finding; the rule is not read" in ended.out
    assert "F2 FAIL" not in ended.out
    assert_first_tables(ended, "F3")
    assert {arm for _, arm in log} == {"b0", ""}
    assert ended.info["results"]["checks"]["f3"]["passes"] is False


def test_both_failed_checks_are_reported(workspace: Pilot2Workspace) -> None:
    fail_f2(workspace)
    fail_f3(workspace)
    workspace.pin()
    ended = run_job(workspace)
    lines = ended.out.splitlines()
    assert lines.index("F2 FAIL: reported as a finding; the rule is not read") < lines.index(
        "F3 FAIL: reported as a finding; the rule is not read"
    )
    assert_first_tables(ended, "F2 and F3")


def test_no_cpg_score_is_read_before_the_checks_pass(workspace: Pilot2Workspace) -> None:
    log: list[tuple[str, str]] = []
    ended = run_job(workspace, prepare=logged_reads(log))
    assert ended.ended == "done", ended.out
    checked = log.index(("checks", ""))
    assert {arm for _, arm in log[:checked]} == {"b0"}
    assert {arm for _, arm in log[checked + 1 :]} == {"cpg"}


def test_f3_is_printed_with_each_rounds_mean(done: Ended) -> None:
    f3 = done.info["results"]["checks"]["f3"]
    folds = done.table("pilot2_folds.csv")
    rows = folds[folds["view"] == "x0"]
    assert f3["value"] == pytest.approx(rows["auroc_b0"].mean(), abs=1e-12)
    assert rows["auroc_b0"].tolist() == pytest.approx(
        fold_aurocs(done.workspace, "b0", "x0", "chosen"), abs=1e-12
    )
    for number in (1, 2):
        assert f3["rounds"][f"round_{number}"] == pytest.approx(
            rows.loc[rows["round"] == number, "auroc_b0"].mean(), abs=1e-12
        )
    (line,) = [line for line in done.out.splitlines() if line.startswith("F3: ")]
    assert f"(round 1 {f3['rounds']['round_1']:.4f}, round 2 {f3['rounds']['round_2']:.4f})" in line
    assert line.endswith("at least 0.6: passes")


def test_delta_is_printed_with_both_intervals_and_its_se(done: Ended) -> None:
    summary = done.table("pilot2_summary.csv").set_index(["number", "view"])
    (line,) = [line for line in done.out.splitlines() if line.startswith("the validated stopping")]
    for view in ("x0", "rev"):
        row = summary.loc[("cpg_minus_b0", view)]
        assert (
            f"80% interval {float(row['low_80']):.4f} to {float(row['high_80']):.4f}, 95%"
            f" {float(row['low_95']):.4f} to {float(row['high_95']):.4f}; SE {float(row['se']):.4f})"
        ) in line


def test_the_limits_are_printed_and_recorded_with_the_tables(done: Ended) -> None:
    printed = [line for line in done.out.splitlines() if line.startswith(("post hoc:", "limits:"))]
    assert printed == LIMITS
    assert done.info["results"]["limits"] == LIMITS


# The checks and the rule at their exact bounds -------------------------------------------------


@dataclass
class Constant:
    """A stand-in number: one exact value in every fold-run, so in each round too."""

    value: Fraction

    def mean(self, rounds: Any = None) -> Fraction:
        return self.value


def stub_job() -> SimpleNamespace:
    settings = Pilot2Settings.from_config(
        yaml.safe_load((PILOT2 / "evaluate.yaml").read_text("utf-8"))
    )
    return SimpleNamespace(settings=settings, results={}, save=lambda: None)


@pytest.mark.parametrize(
    ("value", "passes"),
    [(Fraction(3, 5), True), (Fraction(3, 5) - Fraction(1, 10**12), False), (Fraction(1), True)],
)
def test_f3_passes_from_exactly_0_60_compared_exactly(value: Fraction, passes: bool) -> None:
    module = load_script("evaluate_pilot2")
    run = "runs/pilot2/pilot2-cpg-r1-f1-20261205-011000"
    kept = {("cpg", 1, 1): SimpleNamespace(run=run, record={"results": rules_of("cpg", True)})}
    with contextlib.redirect_stdout(io.StringIO()) as out:
        record = module.checks(stub_job(), kept, Constant(value))
    assert record["f3"]["passes"] is passes
    assert record["f3"]["exact"] == f"{value.numerator}/{value.denominator}"
    assert out.getvalue().splitlines()[2].endswith("passes" if passes else "FAILS")


@pytest.mark.parametrize(
    ("x0", "rev", "name"),
    [
        (Fraction(3, 100), Fraction(0), GREEN_BEATS),
        (Fraction(-1, 25), Fraction(1, 2), RED),
        (Fraction(299, 10_000), Fraction(3, 100), GREEN_ROBUST),
        (Fraction(-399, 10_000), Fraction(299, 10_000), AMBER),
    ],
)
def test_the_rule_and_its_reading_are_read_on_the_exact_delta_at_its_bounds(
    x0: Fraction, rev: Fraction, name: str
) -> None:
    module = load_script("evaluate_pilot2")
    numbers = {("cpg_minus_b0", "x0"): Constant(x0), ("cpg_minus_b0", "rev"): Constant(rev)}
    row = module.rule_row(stub_job(), numbers, module.VALIDATED)
    assert (row["outcome"], row["reading"]) == (name, READINGS[name])
    assert row["delta_x0_exact"] == f"{x0.numerator}/{x0.denominator}"
    assert row["delta_rev_exact"] == f"{rev.numerator}/{rev.denominator}"
    also = module.rule_row(stub_job(), numbers, module.UNTRAINED)
    assert (also["outcome"], also["reading"]) == (name, "descriptive: no reading")


# The page's words -------------------------------------------------------------------------------

LIMITS = [
    "post hoc: the check was chosen after the pilot's results, on the same participants; the"
    " pilot's outcome and decision stand",
    "limits: about 23 held-out participants choose each stopping point, which is noisy, as the"
    " study design says; the numbers at every epoch show what the choice hides",
    "limits: a run trains on 15% fewer participants than the pilot's, so its numbers are not the"
    " pilot's with one change",
    "limits: an earlier epoch's weights come from a run whose learning rate had not yet fallen"
    " to 0",
]


def test_the_readings_and_limits_are_the_rules_pages_words() -> None:
    page = " ".join((REPO / "docs" / "pilot_followup.md").read_text("utf-8").split())
    for statement in (PILOT2_SURVIVES, PILOT2_GONE, PILOT2_WORSE):
        assert f": {statement}" in page
    for statement in (NOREF_ADDS, NOREF_MARGIN, NOREF_UNREAD, NOREF_COSTS):
        assert f": {statement}." in page
    for line in LIMITS[1:]:
        text = line.removeprefix("limits: ")
        assert f"{text[0].upper()}{text[1:]}." in page
    assert "The check was chosen after the pilot's results, on the same participants." in page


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
    other = next(e for e in EPOCHS if e != best_epoch(aurocs))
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


def other_training_people(workspace: Pilot2Workspace, number: int, fold: int) -> list[int]:
    """Two positive and two negative training participants of the fold-run, none held out."""
    base = workspace.base
    test = set(base.fold_sessions(number, fold)) | set(held_out_of(base, number, fold))
    rest = [s for s in fakes.SESSIONS if s not in test]
    positive = [s for s in rest if fakes.label_of(s)[0] == 1][:2]
    negative = [s for s in rest if fakes.label_of(s)[0] == 0][:2]
    return sorted(positive + negative)


def test_the_job_refuses_epochs_that_hold_out_different_participants(
    workspace: Pilot2Workspace,
) -> None:
    key = ("b0", 1, 1)
    folder = workspace.base.root / folder_of(key)
    other = scores_table(
        workspace.base.labels, other_training_people(workspace, 1, 1), ("x0",), 1.0, [6]
    )
    sha = fakes.write_parquet(folder / "validation-epoch2.parquet", other)
    record = workspace.record(key)
    record["outputs"]["validation-epoch2.parquet"] = sha
    record["results"]["validation"]["epochs"]["2"]["validation_sha256"] = sha
    workspace.write_record(key, record)
    assert "its epochs hold out different participants" in failure(run_job(workspace))


def test_the_job_refuses_b0_and_cpg_that_hold_out_different_participants(
    workspace: Pilot2Workspace,
) -> None:
    held = other_training_people(workspace, 1, 1)
    write_run(workspace.base, ("cpg", 1, 1), held=held)
    workspace.pin()
    message = "B0 and CPG of round 1, fold 1 hold out different participants"
    assert message in failure(run_job(workspace))


@pytest.mark.parametrize(
    "counts",
    [
        {"held_out": 5},
        {"positive": 3, "negative": 1},
        {"positive": 1},
        {"negative": None},
    ],
)
def test_the_job_refuses_held_out_counts_that_its_scores_do_not_give(
    workspace: Pilot2Workspace, counts: dict[str, Any]
) -> None:
    key = ("b0", 2, 3)
    record = workspace.record(key)
    record["results"]["validation"] |= counts
    workspace.write_record(key, record)
    message = "its held-out scores do not hold the participants it counts"
    assert message in failure(run_job(workspace))


@pytest.mark.parametrize("file", ["scores-epoch3.parquet", "validation-epoch1.parquet"])
@pytest.mark.parametrize("change", ["changed", "missing"])
def test_the_pins_refuse_an_epoch_file_that_is_not_the_one_its_record_lists(
    workspace: Pilot2Workspace, file: str, change: str
) -> None:
    path = workspace.base.root / folder_of(("cpg", 2, 2)) / file
    if change == "missing":
        path.unlink()
    else:
        table = pd.read_parquet(path)
        table.loc[0, "z"] = table.loc[0, "z"] + 0.125
        table.to_parquet(path, index=False)
    log: list[tuple[str, str]] = []
    ended = run_job(workspace, prepare=logged_reads(log))
    assert f"its {file} is missing or does not match its run.json" in failure(ended)
    assert log == []  # refused at the pins, before any score is read
    assert sorted(path.name for path in ended.folder.iterdir()) == ["errors.log", "run.json"]


def rival_of(
    workspace: Pilot2Workspace, key: tuple[str, int, int], finished: str, release: str
) -> str:
    """Another done run of the fold-run, with the same files, that ended then, from a release."""
    source = workspace.base.root / folder_of(key)
    name = folder_of(key)[: -len("0" + "".join(map(str, key[1:])) + "000")] + "999999"
    other = workspace.base.root / name
    other.mkdir(parents=True)
    for path in source.iterdir():
        (other / path.name).write_bytes(path.read_bytes())
    record = workspace.record(key)
    record["run_id"] = other.name
    record["finished_utc"] = finished
    released = sorted({"v0.1.0", release}, key=lambda tag: int(tag.rsplit(".", 1)[1]))
    record["git"] |= {"tags": [release], "release_tags": released, "describe": release}
    (other / "run.json").write_text(json.dumps(record), "utf-8")
    return name


def test_a_later_run_is_reported_and_a_rerun_from_a_newer_release_counts_instead(
    workspace: Pilot2Workspace,
) -> None:
    key = ("b0", 1, 4)
    later = rival_of(workspace, key, "2026-12-05T09:00:00+00:00", "v0.1.0")
    ended = run_job(workspace)
    assert ended.ended == "done", ended.out
    assert ended.info["results"]["other_runs"] == {"b0_r1f4": [{"run": later, "status": "later"}]}
    path = workspace.base.root / later / "run.json"
    record = json.loads(path.read_text("utf-8"))
    record["status"] = "failed"  # it no longer counts, and its release is the pinned run's
    path.write_text(json.dumps(record), "utf-8")
    ended = run_job(workspace, job="997")
    assert ended.ended == "done", ended.out
    why = "did not finish: its run.json does not say done"
    assert ended.info["results"]["other_runs"] == {
        "b0_r1f4": [{"run": later, "status": "does not count", "why": why}]
    }
    newer = rival_of(workspace, ("cpg", 2, 1), "2026-12-06T09:00:00+00:00", "v0.1.1")
    message = f"but {newer} of the same fold-run counts and comes from a newer release"
    assert message in failure(run_job(workspace, job="999"))


def test_the_job_refuses_a_scores_file_that_is_not_its_chosen_epochs(
    workspace: Pilot2Workspace,
) -> None:
    key = next(k for k in KEYS if workspace.record(k)["results"]["validation"]["chosen_epoch"] != 1)
    folder = workspace.base.root / folder_of(key)
    (folder / "scores.parquet").write_bytes((folder / "scores-epoch1.parquet").read_bytes())
    record = workspace.record(key)
    record["outputs"]["scores.parquet"] = record["outputs"]["scores-epoch1.parquet"]
    workspace.write_record(key, record)
    assert "its scores.parquet is not its chosen epoch's scores" in failure(run_job(workspace))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r.update(allow_dirty=True), "was started with --allow-dirty"),
        (lambda r: r.update(status="failed"), "did not finish: its run.json does not say done"),
        (
            lambda r: r["results"]["rules"]["f1"].update(passes=False),
            "fails check F1: a failing run cannot be pinned",
        ),
        (
            lambda r: r["git"].update(tags=[], describe="v0.1.0-1-gabc"),
            "does not come from the newest release tag of its clone, v0.1.0",
        ),
        (
            lambda r: r["inputs"]["labels"].update(sha256="e" * 64),
            "was made from other labels than data.yaml pins now",
        ),
    ],
)
def test_a_run_of_the_second_pilot_that_does_not_count_is_refused(
    workspace: Pilot2Workspace, change: Callable[[dict[str, Any]], None], message: str
) -> None:
    record = workspace.record(("b0", 2, 2))
    change(record)
    workspace.write_record(("b0", 2, 2), record)
    assert message in failure(run_job(workspace))


def test_no_run_of_the_second_pilot_takes_the_first_runs_path(workspace: Pilot2Workspace) -> None:
    # The first pilot's first runs (B0's round 1, CPG's round 1, fold 1) may come from a
    # commit without a release; no run of the second pilot may, whatever its commit says.
    key = ("b0", 1, 3)
    record = workspace.record(key)
    record["git"] |= {"commit": "", "tags": [], "release_tags": []}
    workspace.write_record(key, record)
    assert "comes from no v0.1.* tag" in failure(run_job(workspace))


def flip_a_label(module: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """The pinned labels as read, with one positive label set to 0 beside its total of 10."""
    load = module.load_pinned_labels

    def flipped(*args: Any, **kwargs: Any) -> pd.DataFrame:
        table = load(*args, **kwargs).copy()
        table.loc[table.index[table["label"] == 1][0], "label"] = 0
        return table

    monkeypatch.setattr(module, "load_pinned_labels", flipped)


def test_the_job_refuses_a_label_that_disagrees_with_its_phq8_total(
    workspace: Pilot2Workspace,
) -> None:
    line = failure(run_job(workspace, prepare=flip_a_label))
    assert "1 labels disagree with their PHQ-8 totals" in line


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
    # A participant's score, whole or rounded, never leaves: the planted one is the highest.
    planted = [f"{fakes.PLANTED_Z}", *(f"{fakes.PLANTED_Z:.{d}f}" for d in (2, 3, 4, 5))]
    assert [value for value in planted if any(value in text for text in texts)] == []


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
