"""The listing of the follow-up checks' runs (scripts/list_followup_runs.py).

On the analysis jobs' light workspaces with the runs of cpg_noref and of the second pilot
(tests/test_evaluate_noref.py, tests/test_evaluate_pilot2.py): the printed block pins
exactly what those jobs read: of two runs of a fold-run, the rerun from a newer release,
and of two from one release the earlier. It leaves out what does not count, with the
reason, and pins no fold-run whose run that counts cannot be told.
"""

import contextlib
import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

import test_evaluate_noref as noref
import test_evaluate_pilot2 as pilot2
from x1_fakes import load_script


def listed(root: Path, config_path: Path, check: str) -> tuple[str, str]:
    out = io.StringIO()
    ended = "done"
    with pytest.MonkeyPatch.context() as monkeypatch:
        module = load_script("list_followup_runs")
        monkeypatch.setattr(module, "CONFIG", config_path)
        monkeypatch.setenv("LBW_WORKSPACE", str(root))
        monkeypatch.setattr(sys, "argv", ["list_followup_runs.py", check])
        with contextlib.redirect_stdout(out):
            try:
                module.main()
            except SystemExit:
                ended = "failed"
    return out.getvalue(), ended


def test_the_noref_block_pins_what_the_analysis_reads(tmp_path: Path) -> None:
    workspace = noref.make_noref_workspace(tmp_path)
    text, ended = listed(workspace.base.root, workspace.base.config_path, "noref")
    assert ended == "done", text
    assert text.splitlines()[0] == "# for configs/pilot/noref.yaml: 10 of the 10 fold-runs pinned"
    assert yaml.safe_load(text)["runs"] == workspace.settings["runs"]


def test_the_second_pilots_block_pins_what_its_analysis_reads(tmp_path: Path) -> None:
    workspace = pilot2.make_pilot2_workspace(tmp_path)
    text, ended = listed(workspace.base.root, workspace.base.config_path, "pilot2")
    assert ended == "done", text
    assert "20 of the 20 fold-runs pinned" in text.splitlines()[0]
    assert yaml.safe_load(text)["runs"] == workspace.settings["runs"]


def test_a_later_run_is_reported_and_a_dirty_one_left_out(tmp_path: Path) -> None:
    workspace = noref.make_noref_workspace(tmp_path)
    root = workspace.base.root
    source = root / noref.noref_folder(1, 1)
    for stamp, finished, dirty in (
        ("20261205-05", "2026-12-05T05:00:00+00:00", False),
        ("20261205-06", "2026-12-05T00:30:00+00:00", True),
    ):
        other = root / noref.noref_folder(1, 1, stamp)
        other.mkdir(parents=True)
        (other / "scores.parquet").write_bytes((source / "scores.parquet").read_bytes())
        record = workspace.record(1, 1)
        record.update(run_id=other.name, finished_utc=finished, allow_dirty=dirty)
        (other / "run.json").write_text(json.dumps(record), "utf-8")
    text, ended = listed(root, workspace.base.config_path, "noref")
    assert ended == "done", text
    assert yaml.safe_load(text)["runs"] == workspace.settings["runs"]  # the earliest clean run
    later = noref.noref_folder(1, 1, "20261205-05")
    dirty = noref.noref_folder(1, 1, "20261205-06")
    assert f"# not pinned: {later}: a later run of its fold-run" in text
    assert f"# not pinned: {dirty}: was started with --allow-dirty" in text


def without_scores(workspace: noref.NorefWorkspace, stamp: str, finished: str) -> str:
    """Another done run of cpg_noref's round 1, fold 1 whose run.json lists no scores."""
    name = noref.rival_of(workspace, stamp, finished)
    path = workspace.base.root / name / "run.json"
    record = json.loads(path.read_text("utf-8"))
    record["outputs"] = {}
    path.write_text(json.dumps(record), "utf-8")
    return name


def test_a_rerun_from_a_newer_release_is_pinned_and_the_first_run_reported(tmp_path: Path) -> None:
    workspace = noref.make_noref_workspace(tmp_path)
    root = workspace.base.root
    newer = noref.rival_of(workspace, "20261206-05", "2026-12-06T05:00:00+00:00", "v0.1.1")
    text, ended = listed(root, workspace.base.config_path, "noref")
    assert ended == "done", text
    pin = yaml.safe_load(text)["runs"]["cpg_noref"]["r1"]["f1"]
    assert pin["run"] == newer
    assert pin["record_sha256"] == noref.fakes.sha256_of(root / newer / "run.json")
    first = noref.noref_folder(1, 1)
    assert (
        f"# not pinned: {first}: replaced by a rerun of its fold-run from a newer release" in text
    )
    assert "10 of the 10 fold-runs pinned" in text.splitlines()[0]


@pytest.mark.parametrize("problem", ["cannot be ordered", "no scores"])
def test_a_fold_run_whose_counting_run_cannot_be_told_is_not_pinned(
    tmp_path: Path, problem: str
) -> None:
    workspace = noref.make_noref_workspace(tmp_path)
    if problem == "cannot be ordered":
        other = noref.rival_of(workspace, "20261205-07", None)
        why = "its run.json does not say when it finished (finished_utc)"
    else:
        other = without_scores(workspace, "20261205-00", "2026-12-05T01:00:00+00:00")
        why = "its run.json lists no scores.parquet with its SHA-256"
    text, ended = listed(workspace.base.root, workspace.base.config_path, "noref")
    assert ended == "done", text
    assert "9 of the 10 fold-runs pinned" in text.splitlines()[0]
    assert "f1" not in yaml.safe_load(text)["runs"]["cpg_noref"].get("r1", {})
    lines = text.splitlines()
    (line,) = [line for line in lines if line.startswith(f"# not pinned: {other}: ")]
    assert why in line
    assert line.endswith("; so its fold-run is not pinned")
    first = noref.noref_folder(1, 1)
    assert f"# not pinned: {first}: {BLOCKED}" in lines


BLOCKED = "which run of its fold-run counts cannot be told yet, so its fold-run is not pinned"


def change(root: Path, name: str, how: Any) -> None:
    path = root / name / "run.json"
    record = json.loads(path.read_text("utf-8"))
    how(record)
    path.write_text(json.dumps(record), "utf-8")


def r1f1_pin(text: str) -> dict[str, str] | None:
    return yaml.safe_load(text)["runs"].get("cpg_noref", {}).get("r1", {}).get("f1")


@pytest.mark.parametrize(
    ("how", "note"),
    [
        (
            lambda r: r.pop("finished_utc"),
            "replaced by a rerun of its fold-run from a newer release",
        ),
        (
            lambda r: r.update(outputs={}),
            "replaced by a rerun of its fold-run from a newer release",
        ),
    ],
    ids=["older run without finished_utc", "older run without scores"],
)
def test_only_the_run_that_counts_needs_its_scores_and_only_a_tie_of_one_release_its_time(
    tmp_path: Path, how: Any, note: str
) -> None:
    workspace = noref.make_noref_workspace(tmp_path)
    root = workspace.base.root
    newer = noref.rival_of(workspace, "20261206-05", "2026-12-06T05:00:00+00:00", "v0.1.1")
    first = noref.noref_folder(1, 1)
    change(root, first, how)
    text, ended = listed(root, workspace.base.config_path, "noref")
    assert ended == "done", text
    assert "10 of the 10 fold-runs pinned" in text.splitlines()[0]
    assert r1f1_pin(text)["run"] == newer
    assert f"# not pinned: {first}: {note}" in text.splitlines()


def test_a_sole_run_needs_no_finished_utc_and_a_later_one_no_scores(tmp_path: Path) -> None:
    workspace = noref.make_noref_workspace(tmp_path)
    root = workspace.base.root
    first = noref.noref_folder(1, 1)
    change(root, first, lambda r: r.pop("finished_utc"))
    text, ended = listed(root, workspace.base.config_path, "noref")
    assert ended == "done", text
    assert r1f1_pin(text)["run"] == first
    second = noref.noref_folder(1, 2)
    later = noref.noref_folder(1, 2, "20261205-09")
    (root / later).mkdir()
    (root / later / "scores.parquet").write_bytes((root / second / "scores.parquet").read_bytes())
    record = workspace.record(1, 2)
    record.update(run_id=Path(later).name, finished_utc="2026-12-05T09:00:00+00:00", outputs={})
    (root / later / "run.json").write_text(json.dumps(record), "utf-8")
    text, ended = listed(root, workspace.base.config_path, "noref")
    assert yaml.safe_load(text)["runs"]["cpg_noref"]["r1"]["f2"]["run"] == second
    assert f"# not pinned: {later}: a later run of its fold-run" in text.splitlines()


@pytest.mark.parametrize("what", ["a newer rerun that failed", "a record that cannot be read"])
def test_a_fold_run_waits_for_a_newer_rerun_and_for_a_record_that_cannot_be_read(
    tmp_path: Path, what: str
) -> None:
    workspace = noref.make_noref_workspace(tmp_path)
    root = workspace.base.root
    if what == "a newer rerun that failed":
        other = noref.rival_of(workspace, "20261206-05", "2026-12-06T05:00:00+00:00", "v0.1.1")
        change(root, other, lambda r: r.update(status="failed"))
        why = (
            "did not finish: its run.json does not say done; it comes from a newer release than"
            " the run that counts, or one that cannot be told: a rerun that does not count yet;"
            " so its fold-run is not pinned"
        )
    else:
        other = noref.rival_of(workspace, "20261205-07", "2026-12-05T07:00:00+00:00")
        (root / other / "run.json").write_text("[1, 2", "utf-8")
        why = "its run.json is missing or cannot be read; so its fold-run is not pinned"
    text, ended = listed(root, workspace.base.config_path, "noref")
    assert ended == "done", text
    assert "9 of the 10 fold-runs pinned" in text.splitlines()[0]
    assert r1f1_pin(text) is None
    lines = text.splitlines()
    assert f"# not pinned: {other}: {why}" in lines
    assert f"# not pinned: {noref.noref_folder(1, 1)}: {BLOCKED}" in lines


def test_a_round_or_fold_outside_the_check_is_left_out(tmp_path: Path) -> None:
    workspace = noref.make_noref_workspace(tmp_path)
    root = workspace.base.root
    for number, fold in ((3, 1), (1, 6), (0, 2)):
        stray = root / f"runs/pilot/pilot-cpg_noref-r{number}-f{fold}-20261205-010101"
        stray.mkdir(parents=True)
    text, ended = listed(root, workspace.base.config_path, "noref")
    assert ended == "done", text
    assert yaml.safe_load(text)["runs"] == workspace.settings["runs"]
    for number, fold in ((3, 1), (1, 6), (0, 2)):
        assert (
            f"# not pinned: runs/pilot/pilot-cpg_noref-r{number}-f{fold}-20261205-010101: round"
            f" {number}, fold {fold} is none of the check's fold-runs"
        ) in text


def test_a_run_of_another_study_is_left_out_with_its_reason(tmp_path: Path) -> None:
    workspace = pilot2.make_pilot2_workspace(tmp_path)
    key = ("cpg", 1, 2)
    other = pilot2.rival_of(workspace, key, "2026-12-05T00:30:00+00:00", "v0.1.0")
    path = workspace.base.root / other / "run.json"
    record = json.loads(path.read_text("utf-8"))
    record["study"] = "pilot"
    path.write_text(json.dumps(record), "utf-8")
    text, ended = listed(workspace.base.root, workspace.base.config_path, "pilot2")
    assert ended == "done", text
    assert yaml.safe_load(text)["runs"] == workspace.settings["runs"]
    assert f"# not pinned: {other}: its run.json is not a run of the study pilot2" in text


def test_the_listing_needs_its_check() -> None:
    text, ended = listed(Path(), Path("configs/pilot/data.yaml"), "pilot")
    assert ended == "failed"
    assert "usage: list_followup_runs.py noref|pilot2" in text
