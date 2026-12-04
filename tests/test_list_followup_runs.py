"""The listing of the follow-up checks' runs (scripts/list_followup_runs.py).

On the analysis jobs' light workspaces with the runs of cpg_noref and of the second pilot
(tests/test_evaluate_noref.py, tests/test_evaluate_pilot2.py): the printed block pins
exactly what those jobs read, the earlier of two runs of a fold-run, and leaves out what
does not count, with the reason.
"""

import contextlib
import io
import json
import sys
from pathlib import Path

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


def test_the_listing_needs_its_check() -> None:
    text, ended = listed(Path(), Path("configs/pilot/data.yaml"), "pilot")
    assert ended == "failed"
    assert "usage: list_followup_runs.py noref|pilot2" in text
