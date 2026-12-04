"""The analysis of cpg_noref (scripts/evaluate_noref.py) on the analysis job's light workspace.

The pilot analysis's workspace (tests/evaluate_fakes.py: labels with their totals,
partitions, the zero-shot scores and the 30 kept runs) gets the 10 runs of cpg_noref
beside, with records whose rule measures come from training.rule_measures. The job's
numbers are checked against the pilot analysis job's on the same runs and against an
independent bootstrap of the recorded draws; its refusals, its reading and what leaves it
are checked too (docs/pilot_followup.md, section "CPG without its reference").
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
from listening_beyond_words.evaluation import draw_counts, draws_sha256
from listening_beyond_words.followup import (
    DIFFERENCE,
    NOREF_ADDS,
    NOREF_COSTS,
    NOREF_MARGIN,
    NOREF_UNREAD,
    NorefSettings,
    noref_reading,
)
from listening_beyond_words.runinfo import item_seed
from listening_beyond_words.zeroshot import SCORE_COLUMNS
from wordcheck_fakes import assert_only_aggregates_leave
from x1_fakes import REPO, load_script

NOREF = REPO / "configs" / "pilot" / "noref.yaml"
ARM = "cpg_noref"
SHIFT = 1.3  # cpg_noref's scores lean towards the label by this much, CPG's by 1.6
JOB = "995"
FOLDS = [(number, fold) for number in (1, 2) for fold in range(1, 6)]


def noref_folder(number: int, fold: int, stamp: str = "20261205-03") -> str:
    return f"runs/pilot/pilot-{ARM}-r{number}-f{fold}-{stamp}{number}{fold}00"


def noref_record(
    workspace: fakes.EvaluateWorkspace, folder: str, key: tuple[str, int, int], scores_sha: str
) -> dict[str, Any]:
    """A done run of cpg_noref, as the train job at a release tag writes its record."""
    _, number, fold = key
    record = {
        "run_id": Path(folder).name,
        "step": "train",
        "study": "pilot",
        "arm": ARM,
        "round": number,
        "fold": fold,
        "timing": False,
        "status": "done",
        "started_utc": "2026-12-05T01:00:00+00:00",
        "finished_utc": f"2026-12-05T02:{number}{fold}:00+00:00",
        "git": {
            "commit": fakes.RELEASED,
            "dirty": False,
            "describe": "v0.1.0",
            "tags": ["v0.1.0"],
            "release_tags": ["v0.1.0"],
        },
        "allow_dirty": False,
        "release": "a stand-in",
        "config": {
            "resolved": {
                "reference": "none",
                "rules": {"alive": {"min_share": 0.2, "max_share": 0.8}},
            }
        },
        "inputs": {
            "labels": dict(workspace.config["labels"]),
            "partitions": dict(workspace.config["partitions"]),
        },
        "results": {
            "sampler": {"max_segments_per_epoch": 16},
            **fakes.rule_record(ARM, number, fold),
        },
        "outputs": {"scores.parquet": scores_sha},
    }
    return record


def noref_scores(workspace: fakes.EvaluateWorkspace, number: int, fold: int) -> pd.DataFrame:
    rng = np.random.default_rng([7, number, fold])
    rows = []
    for view in fakes.TEST_VIEWS:
        for session in workspace.fold_sessions(number, fold):
            label = int(workspace.labels.loc[session, "label"])
            for segment in fakes.segments_of(session):
                rows.append(
                    (segment, int(session), view, fakes.on_grid(rng.normal() + SHIFT * label))
                )
    return pd.DataFrame(rows, columns=list(SCORE_COLUMNS))


@dataclass
class NorefWorkspace:
    """The analysis job's workspace with the runs of cpg_noref and their noref.yaml."""

    base: fakes.EvaluateWorkspace
    settings: dict[str, Any]
    settings_path: Path

    def write_settings(self) -> None:
        self.settings_path.write_text(yaml.safe_dump(self.settings, sort_keys=False), "utf-8")

    def pin(self, keys: list[tuple[int, int]] | None = None) -> None:
        """Pin these fold-runs of cpg_noref (all 10 by default) by their files."""
        pins: dict[str, Any] = {}
        for number, fold in keys if keys is not None else FOLDS:
            folder = self.base.root / noref_folder(number, fold)
            pins.setdefault(f"r{number}", {})[f"f{fold}"] = {
                "run": noref_folder(number, fold),
                "scores_sha256": fakes.sha256_of(folder / "scores.parquet"),
                "record_sha256": fakes.sha256_of(folder / "run.json"),
            }
        self.settings["runs"] = {ARM: pins} if pins else {}
        self.write_settings()

    def record(self, number: int, fold: int) -> dict[str, Any]:
        return json.loads(
            (self.base.root / noref_folder(number, fold) / "run.json").read_text("utf-8")
        )

    def write_record(self, number: int, fold: int, record: dict[str, Any]) -> None:
        path = self.base.root / noref_folder(number, fold) / "run.json"
        path.write_text(json.dumps(record, indent=2), "utf-8")
        self.pin()

    def copy_to(self, folder: Path) -> "NorefWorkspace":
        base = self.base.copy_to(folder)
        copied = NorefWorkspace(base, copy.deepcopy(self.settings), folder / "noref.yaml")
        copied.write_settings()
        return copied


def make_noref_workspace(folder: Path) -> NorefWorkspace:
    base = fakes.make_evaluate_workspace(folder)
    for number, fold in FOLDS:
        run = base.root / noref_folder(number, fold)
        sha = fakes.write_parquet(run / "scores.parquet", noref_scores(base, number, fold))
        fakes.write_json(
            run / "run.json",
            noref_record(base, noref_folder(number, fold), (ARM, number, fold), sha),
        )
    settings = yaml.safe_load(NOREF.read_text(encoding="utf-8"))
    settings["bootstrap"]["resamples"] = fakes.RESAMPLES
    workspace = NorefWorkspace(base, settings, folder / "noref.yaml")
    workspace.pin()
    return workspace


@dataclass
class Ended:
    workspace: NorefWorkspace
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
    workspace: NorefWorkspace,
    job: str = JOB,
    git: dict[str, Any] | None = None,
    env: dict[str, str | None] | None = None,
    prepare: Callable[[ModuleType, pytest.MonkeyPatch], None] | None = None,
) -> Ended:
    out, err = io.StringIO(), io.StringIO()
    ended = "done"
    with pytest.MonkeyPatch.context() as monkeypatch:
        module = load_script("evaluate_noref")
        monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)
        monkeypatch.setattr(module, "CONFIG", workspace.base.config_path)
        monkeypatch.setattr(module, "EVALUATE", workspace.base.evaluate_path)
        monkeypatch.setattr(module, "NOREF", workspace.settings_path)
        monkeypatch.setattr(module, "git_state", lambda: copy.deepcopy(git or fakes.CHECKOUT))
        monkeypatch.setattr(module, "installed_version", lambda: fakes.INSTALLED)
        monkeypatch.setattr(module, "stop_on_sigterm", lambda: None)
        monkeypatch.setenv("LBW_WORKSPACE", str(workspace.base.root))
        monkeypatch.setenv("SLURM_JOB_ID", job)
        for name, value in (env or {}).items():
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        monkeypatch.setattr(sys, "argv", ["evaluate_noref.py"])
        if prepare is not None:
            prepare(module, monkeypatch)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                module.main()
            except SystemExit:
                ended = "failed"
    folder = workspace.base.root / "derived" / "noref" / f"run-{job}"
    return Ended(workspace, out.getvalue(), err.getvalue(), ended, folder)


def failure(ended: Ended) -> str:
    assert ended.ended == "failed", ended.out
    (line,) = [line for line in ended.out.splitlines() if line.startswith("FAILED: ")]
    return line


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> NorefWorkspace:
    return make_noref_workspace(tmp_path_factory.mktemp("built"))


@pytest.fixture
def workspace(built: NorefWorkspace, tmp_path: Path) -> NorefWorkspace:
    return built.copy_to(tmp_path)


@pytest.fixture(scope="module")
def done(built: NorefWorkspace, tmp_path_factory: pytest.TempPathFactory) -> Ended:
    ended = run_job(built.copy_to(tmp_path_factory.mktemp("done")))
    assert ended.ended == "done", ended.out
    return ended


# The run ----------------------------------------------------------------------------------------

ARMS = ("zeroshot", "b0", "b1", "cpg", ARM)
DIFFERENCES = ("cpg_minus_cpg_noref", "cpg_noref_minus_b1", "cpg_noref_minus_b0")


def test_the_job_reads_the_pilots_30_runs_and_the_10_of_cpg_noref_and_writes_three_tables(
    done: Ended,
) -> None:
    info = done.info
    assert (info["status"], info["step"]) == ("done", "noref")
    assert sorted(path.name for path in done.folder.iterdir()) == [
        "noref_folds.csv",
        "noref_reading.csv",
        "noref_summary.csv",
        "run.json",
    ]
    assert info["outputs"] == {
        name: fakes.sha256_of(done.folder / name)
        for name in ("noref_folds.csv", "noref_summary.csv", "noref_reading.csv")
    }
    runs = info["inputs"]["runs"]
    assert len(runs) == 40
    assert runs["cpg_noref_r1_f1"]["counts_by"] == "the newest release tag of its clone, v0.1.0"
    assert info["seeds"]["bootstrap"]["stream"] == 'runinfo.item_seed(113, "noref", "bootstrap")'
    folds = done.table("noref_folds.csv")
    assert len(folds) == 20  # 10 fold-runs, 2 views
    assert list(folds.columns) == [
        "round",
        "fold",
        "view",
        "positives",
        "negatives",
        *(f"auroc_{arm}" for arm in ARMS),
        *DIFFERENCES,
    ]
    summary = done.table("noref_summary.csv")
    assert list(summary["number"]) == [*(f"auroc_{arm}" for arm in ARMS), *DIFFERENCES] * 2
    assert list(summary["view"]) == ["x0"] * 8 + ["rev"] * 8


def test_the_pilots_arms_get_the_fold_aurocs_of_the_pilot_analysis_on_the_same_runs(
    done: Ended, tmp_path: Path
) -> None:
    pilot = fakes.run_job(done.workspace.base.copy_to(tmp_path))
    assert pilot.ended == "done", pilot.out
    theirs = pilot.table("fold_values.csv").set_index(["round", "fold", "view"])
    ours = done.table("noref_folds.csv").set_index(["round", "fold", "view"])
    for arm in ("zeroshot", "b0", "b1", "cpg"):
        assert (
            ours[f"auroc_{arm}"].sort_index().tolist()
            == theirs[f"auroc_{arm}"].sort_index().tolist()
        )


def person_means(table: pd.DataFrame, view: str) -> pd.Series:
    rows = table.loc[table["view"] == view]
    return rows.groupby("session")["z"].mean()


def test_every_interval_and_se_equals_an_independent_bootstrap_of_the_recorded_draws(
    done: Ended,
) -> None:
    base = done.workspace.base
    labels = base.labels["label"].astype("int64")
    counts, _ = draw_counts(
        labels,
        base.partitions,
        np.random.default_rng(item_seed(113, "noref", "bootstrap")),
        fakes.RESAMPLES,
    )
    assert draws_sha256(counts) == done.info["seeds"]["bootstrap"]["draws_sha256"]
    view = "x0"
    resampled = {}
    for arm, folder_of in (
        ("cpg", lambda n, f: base.root / fakes.run_name("cpg", n, f)),
        (ARM, lambda n, f: base.root / noref_folder(n, f)),
    ):
        values = np.zeros((fakes.RESAMPLES, 10))
        for column, (number, fold) in enumerate(FOLDS):
            scores = person_means(pd.read_parquet(folder_of(number, fold) / "scores.parquet"), view)
            sessions = base.fold_sessions(number, fold)
            for resample in range(fakes.RESAMPLES):
                weights = counts.iloc[resample].reindex(sessions).to_numpy()
                values[resample, column] = roc_auc_score(
                    np.repeat(labels.reindex(sessions).to_numpy(), weights),
                    np.repeat(scores.reindex(sessions).to_numpy(), weights),
                )
        resampled[arm] = values.mean(axis=1)
    difference = resampled["cpg"] - resampled[ARM]
    row = (
        done.table("noref_summary.csv")
        .set_index(["number", "view"])
        .loc[("cpg_minus_cpg_noref", view)]
    )
    assert float(row["low_95"]) == pytest.approx(np.percentile(difference, 2.5), abs=1e-12)
    assert float(row["high_80"]) == pytest.approx(np.percentile(difference, 90), abs=1e-12)
    assert float(row["se"]) == pytest.approx(np.std(difference, ddof=1), abs=1e-12)
    row = (
        done.table("noref_summary.csv").set_index(["number", "view"]).loc[("auroc_cpg_noref", view)]
    )
    assert row["se"] == "not computed: differences only"
    assert float(row["low_80"]) == pytest.approx(np.percentile(resampled[ARM], 10), abs=1e-12)


def test_every_number_is_printed_with_both_intervals_and_a_difference_with_its_se(
    done: Ended,
) -> None:
    summary = done.table("noref_summary.csv")
    for _, row in summary.iterrows():
        (line,) = [
            line
            for line in done.out.splitlines()
            if line.startswith(f"{row['number']} on {row['view']}: mean ")
        ]
        assert f"mean {float(row['mean']):.4f} (round 1 {float(row['round_1']):.4f}" in line
        assert f"80% interval {float(row['low_80']):.4f} to {float(row['high_80']):.4f}" in line
        assert f"95% {float(row['low_95']):.4f} to {float(row['high_95']):.4f}" in line
        if "_minus_" in row["number"]:
            assert line.endswith(f"; SE {float(row['se']):.4f}")
        else:
            assert "SE" not in line


def test_the_reading_is_the_rules_pages_on_d_and_e_on_x0(done: Ended) -> None:
    summary = done.table("noref_summary.csv").set_index(["number", "view"])
    d = Fraction(summary.loc[("cpg_minus_cpg_noref", "x0"), "mean_exact"])
    e = Fraction(summary.loc[("cpg_noref_minus_b1", "x0"), "mean_exact"])
    statement = noref_reading(d, e, Fraction(3, 100))
    reading = done.table("noref_reading.csv")
    assert reading.loc[0, "reading"] == statement
    assert done.info["results"]["reading"]["statement"] == statement
    assert f"reading: {statement}" in done.out
    post_hoc = (
        "post hoc: the check was chosen after the pilot's results, on the same participants;"
        " the pilot's outcome and decision stand"
    )
    assert post_hoc in done.out.splitlines()
    assert done.info["results"]["limits"] == [post_hoc]
    assert reading.loc[0, "cpg_minus_cpg_noref_exact"] == f"{d.numerator}/{d.denominator}"
    assert reading.loc[0, "gain_alive_judged"] == "no: reported only"
    assert (float(reading.loc[0, "f2_window_low"]), float(reading.loc[0, "f2_window_high"])) == (
        0.2,
        0.8,
    )
    # Every run's metrics give 4 of 8 bags active over epochs 2 and 3: a share of 0.5.
    assert float(reading.loc[0, "gain_alive_pooled"]) == 0.5


def test_each_rounds_mean_is_the_mean_of_its_fold_runs(done: Ended) -> None:
    folds = done.table("noref_folds.csv")
    for _, row in done.table("noref_summary.csv").iterrows():
        rows = folds[folds["view"] == row["view"]]
        for number in (1, 2):
            expected = rows.loc[rows["round"] == number, row["number"]].mean()
            assert float(row[f"round_{number}"]) == pytest.approx(expected, abs=1e-12)


@dataclass
class Constant:
    """A stand-in difference: one exact value in every fold-run."""

    name: str
    value: Fraction
    kind: str = DIFFERENCE

    def mean(self, rounds: Any = None) -> Fraction:
        return self.value


@pytest.mark.parametrize(
    ("d", "e", "statement"),
    [
        (Fraction(3, 100), Fraction(0), NOREF_ADDS),
        (Fraction(0), Fraction(3, 100), NOREF_MARGIN),
        (Fraction(0), Fraction(299, 10_000), NOREF_UNREAD),
        (Fraction(-3, 100), Fraction(1), NOREF_COSTS),
        (Fraction(-299, 10_000), Fraction(3, 100), NOREF_MARGIN),
    ],
)
def test_the_job_reads_the_exact_d_and_e_at_the_visible_size(
    d: Fraction, e: Fraction, statement: str
) -> None:
    module = load_script("evaluate_noref")
    settings = NorefSettings.from_config(yaml.safe_load(NOREF.read_text(encoding="utf-8")))
    numbers = {
        (name, view): Constant(name, value)
        for view in ("x0", "rev")
        for name, value in (
            ("cpg_minus_cpg_noref", d),
            ("cpg_noref_minus_b1", e),
            ("cpg_noref_minus_b0", Fraction(1, 7)),
        )
    }
    numbers[("cpg_minus_cpg_noref", "rev")] = Constant("cpg_minus_cpg_noref", Fraction(1))
    alive = {"pooled": 0.5, "lowest": 0.5, "highest": 0.5, "runs": 10, "f2_window": [0.2, 0.8]}
    table, record = module.reading_table(SimpleNamespace(settings=settings), numbers, alive)
    assert record["statement"] == statement
    assert table.loc[0, "reading"] == statement
    assert table.loc[0, "cpg_minus_cpg_noref_exact"] == f"{d.numerator}/{d.denominator}"


def test_the_pooled_gain_alive_share_sums_the_bags_of_the_10_runs(
    workspace: NorefWorkspace,
) -> None:
    for (number, fold), (bags, active) in {(1, 1): (8, 2), (1, 2): (2, 2)}.items():
        record = workspace.record(number, fold)
        record["results"]["rules"]["alive"].update(bags=bags, active=active, share=active / bags)
        workspace.write_record(number, fold, record)
    others = workspace.record(2, 1)["results"]["rules"]["alive"]
    ended = run_job(workspace)
    assert ended.ended == "done", ended.out
    reading = ended.table("noref_reading.csv")
    bags, active = 8 + 2 + 8 * others["bags"], 2 + 2 + 8 * others["active"]
    assert float(reading.loc[0, "gain_alive_pooled"]) == pytest.approx(active / bags, abs=1e-12)
    assert active / bags != pytest.approx((0.25 + 1.0 + 8 * others["share"]) / 10)
    assert float(reading.loc[0, "gain_alive_lowest"]) == 0.25
    assert float(reading.loc[0, "gain_alive_highest"]) == 1.0


# Refusals ---------------------------------------------------------------------------------------


def test_the_job_refuses_to_read_before_all_10_runs_of_cpg_noref_are_pinned(
    workspace: NorefWorkspace,
) -> None:
    workspace.pin(FOLDS[:9])
    assert "noref.yaml pins 9 runs of cpg_noref, not its 10 (runs)" in failure(run_job(workspace))


def test_the_job_refuses_unless_the_pilots_30_runs_are_pinned(workspace: NorefWorkspace) -> None:
    workspace.base.pin(fakes.version_runs("no B1 round 2"))
    assert "evaluate.yaml must pin the pilot's 30 runs" in failure(run_job(workspace))


def test_the_job_refuses_scores_that_changed_after_their_pin(workspace: NorefWorkspace) -> None:
    path = workspace.base.root / noref_folder(1, 2) / "scores.parquet"
    table = pd.read_parquet(path)
    table.loc[0, "z"] = table.loc[0, "z"] + 0.125
    table.to_parquet(path, index=False)
    assert "pilot-cpg_noref-r1-f2-" in failure(run_job(workspace))
    assert "does not match its pin (scores_sha256)" in failure(run_job(workspace, job="996"))


def test_a_dirty_or_unreleased_run_of_cpg_noref_never_counts(workspace: NorefWorkspace) -> None:
    record = workspace.record(2, 3)
    record["allow_dirty"] = True
    workspace.write_record(2, 3, record)
    assert "was started with --allow-dirty" in failure(run_job(workspace))


def rival_of(
    workspace: NorefWorkspace, stamp: str, finished: str | None, release: str = "v0.1.0"
) -> str:
    """Another done run of round 1, fold 1, with the same scores, that ended then.

    Its record says the release it came from: the newest tag of its clone, at its checkout.
    """
    root = workspace.base.root
    source = root / noref_folder(1, 1)
    other = root / noref_folder(1, 1, stamp)
    other.mkdir(parents=True)
    (other / "scores.parquet").write_bytes((source / "scores.parquet").read_bytes())
    record = workspace.record(1, 1)
    record["run_id"] = other.name
    if finished is None:
        del record["finished_utc"]
    else:
        record["finished_utc"] = finished
    released = sorted({"v0.1.0", release}, key=lambda tag: int(tag.rsplit(".", 1)[1]))
    record["git"] |= {"tags": [release], "release_tags": released, "describe": release}
    (other / "run.json").write_text(json.dumps(record), "utf-8")
    return noref_folder(1, 1, stamp)


def test_an_earlier_run_of_a_fold_run_counts_and_a_later_one_is_reported(
    workspace: NorefWorkspace,
) -> None:
    later = rival_of(workspace, "20261205-05", "2026-12-05T05:00:00+00:00")
    ended = run_job(workspace)
    assert ended.ended == "done", ended.out
    assert ended.info["results"]["other_runs"] == {"r1f1": [{"run": later, "status": "later"}]}
    assert "1 other runs of cpg_noref reported, not read" in ended.out
    earlier = rival_of(workspace, "20261205-00", "2026-12-05T01:59:00+00:00")
    message = f"but {earlier} of the same fold-run counts and ended earlier"
    assert message in failure(run_job(workspace, job="997"))


def test_a_rerun_from_a_newer_release_replaces_the_first_run(workspace: NorefWorkspace) -> None:
    # Section "Order", point 4: a rerun after a code fault, from a newer release, counts
    # instead of the first run, even though it ended later.
    newer = rival_of(workspace, "20261206-05", "2026-12-06T05:00:00+00:00", release="v0.1.1")
    message = f"but {newer} of the same fold-run counts and comes from a newer release"
    assert message in failure(run_job(workspace))
    # Pinned instead, it counts, and the first run is reported as replaced.
    root = workspace.base.root
    workspace.settings["runs"][ARM]["r1"]["f1"] = {
        "run": newer,
        "scores_sha256": fakes.sha256_of(root / newer / "scores.parquet"),
        "record_sha256": fakes.sha256_of(root / newer / "run.json"),
    }
    workspace.write_settings()
    ended = run_job(workspace, job="996")
    assert ended.ended == "done", ended.out
    first = noref_folder(1, 1)
    assert ended.info["results"]["other_runs"] == {"r1f1": [{"run": first, "status": "replaced"}]}
    assert (
        f"{first}: replaced by the pinned rerun of its fold-run from a newer release, after a"
        ' code fault (pilot follow-up checks, section "Order", point 4); the result line names'
        " the fix"
    ) in ended.out.splitlines()
    assert ended.info["inputs"]["runs"]["cpg_noref_r1_f1"]["run"] == newer
    assert (
        ended.info["inputs"]["runs"]["cpg_noref_r1_f1"]["counts_by"]
        == "the newest release tag of its clone, v0.1.1"
    )


def test_a_counting_run_that_cannot_be_ordered_refuses_the_pin(workspace: NorefWorkspace) -> None:
    other = rival_of(workspace, "20261205-07", None)
    message = f"but {other} of the same fold-run counts and the two cannot be ordered"
    assert message in failure(run_job(workspace))


def change_rival(workspace: NorefWorkspace, name: str, change: Callable[[dict], None]) -> None:
    path = workspace.base.root / name / "run.json"
    record = json.loads(path.read_text("utf-8"))
    change(record)
    path.write_text(json.dumps(record), "utf-8")


def test_a_run_of_the_same_release_that_does_not_count_is_reported_and_not_read(
    workspace: NorefWorkspace,
) -> None:
    other = rival_of(workspace, "20261205-00", "2026-12-05T01:59:00+00:00")
    change_rival(workspace, other, lambda record: record.update(status="failed"))
    stray = workspace.base.root / noref_folder(1, 1, "notarun")
    stray.mkdir()  # no folder of the training job: never read
    ended = run_job(workspace)
    assert ended.ended == "done", ended.out
    assert ended.info["results"]["other_runs"] == {
        "r1f1": [
            {
                "run": other,
                "status": "does not count",
                "why": "did not finish: its run.json does not say done",
            }
        ]
    }


@pytest.mark.parametrize(
    "change",
    [
        lambda record: record.update(status="failed"),  # a time limit, say: it runs again
        lambda record: record.update(status="running"),
        lambda record: record["results"]["rules"]["f1"].update(passes=False),
        lambda record: record["git"].update(tags=["v0.1.x"], release_tags=["v0.1.x"]),
    ],
    ids=["failed", "running", "fails F1", "release cannot be told"],
)
def test_a_rerun_from_a_newer_release_that_does_not_count_yet_makes_the_fold_run_wait(
    workspace: NorefWorkspace, change: Callable[[dict], None]
) -> None:
    newer = rival_of(workspace, "20261206-05", "2026-12-06T05:00:00+00:00", release="v0.1.1")
    change_rival(workspace, newer, change)
    message = (
        f"but {newer} of the same fold-run comes from a newer release, or one that cannot be"
        " told, and does not count (yet)"
    )
    assert message in failure(run_job(workspace))


def test_a_record_of_the_fold_run_that_cannot_be_read_refuses_the_pin(
    workspace: NorefWorkspace,
) -> None:
    other = rival_of(workspace, "20261205-00", "2026-12-05T01:59:00+00:00")
    (workspace.base.root / other / "run.json").write_text("{not json", "utf-8")
    message = f"the run.json of {other}, of the same fold-run, is missing or cannot be read"
    assert message in failure(run_job(workspace))


def test_a_run_whose_record_lists_other_scores_than_its_pin_is_refused(
    workspace: NorefWorkspace,
) -> None:
    record = workspace.record(2, 4)
    record["outputs"]["scores.parquet"] = "0" * 64
    workspace.write_record(2, 4, record)
    assert "its run.json lists another scores.parquet than its pin" in failure(run_job(workspace))


def test_the_job_refuses_a_label_that_disagrees_with_its_phq8_total(
    workspace: NorefWorkspace,
) -> None:
    def flip_a_label(module: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
        load = module.load_pinned_labels

        def flipped(*args: Any, **kwargs: Any) -> pd.DataFrame:
            table = load(*args, **kwargs).copy()
            table.loc[table.index[table["label"] == 1][0], "label"] = 0
            return table

        monkeypatch.setattr(module, "load_pinned_labels", flipped)

    line = failure(run_job(workspace, prepare=flip_a_label))
    assert "1 labels disagree with their PHQ-8 totals" in line


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("job", "submit this as a job: scripts/slurm/submit.sh evaluate_noref"),
        ("dirty", "the checkout has uncommitted changes"),
        ("untagged", "no v0.1.* tag exists in the clone"),
    ],
)
def test_the_job_refuses_to_run_outside_a_clean_job_at_a_release(
    workspace: NorefWorkspace, change: str, message: str
) -> None:
    git = copy.deepcopy(fakes.CHECKOUT)
    env: dict[str, str | None] = {}
    if change == "job":
        env["SLURM_JOB_ID"] = None
    elif change == "dirty":
        git["dirty"] = True
    else:
        git["release_tags"], git["tags"] = [], []
    ended = run_job(workspace, git=git, env=env)
    assert message in failure(ended)
    assert not (workspace.base.root / "derived" / "noref").exists() or change != "job"


# What may leave OMNI ----------------------------------------------------------------------------


def test_only_aggregates_leave_the_job(done: Ended) -> None:
    assert_only_aggregates_leave(done.folder / "run.json", done.streams)
    texts = [done.streams, (done.folder / "run.json").read_text("utf-8")]
    texts += [(done.folder / name).read_text("utf-8") for name in done.info["outputs"]]
    # A participant's score, whole or rounded, never leaves: the planted one is the highest.
    planted = [f"{fakes.PLANTED_Z}", *(f"{fakes.PLANTED_Z:.{d}f}" for d in (2, 3, 4, 5))]
    assert [value for value in planted if any(value in text for text in texts)] == []


def test_the_job_file_asks_for_two_cpus_of_the_short_partition_for_30_minutes() -> None:
    text = (REPO / "scripts" / "slurm" / "evaluate_noref.sbatch").read_text(encoding="utf-8")
    sbatch = [line for line in text.splitlines() if line.startswith("#SBATCH")]
    assert sbatch == [
        "#SBATCH --job-name=lbw-evaluate-noref",
        "#SBATCH --partition=short",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=2",
        "#SBATCH --mem=8G",
        "#SBATCH --time=00:30:00",
    ]
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail\nsource scripts/slurm/common.sh\n" in text
    assert text.endswith('python scripts/evaluate_noref.py "$@"\n')
    assert "gres" not in text
