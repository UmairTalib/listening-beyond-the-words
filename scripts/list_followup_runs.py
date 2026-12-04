"""Print the runs: block of a follow-up check's settings for its done training runs (login node).

Run on an OMNI login node, in the clone, once the check's training jobs have ended (squeue
shows no lbw-train job waiting or running):
    "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/list_followup_runs.py noref
    "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/list_followup_runs.py pilot2
noref lists the runs of cpg_noref in $LBW_WORKSPACE/runs/pilot/ for configs/pilot/noref.yaml;
pilot2 lists the second pilot's runs of B0 and CPG in $LBW_WORKSPACE/runs/pilot2/ for
configs/pilot2/evaluate.yaml (docs/pilot_followup.md, sections "CPG without its reference"
and "The second pilot"). It reads only the run.json files of the run folders, with
configs/pilot/data.yaml (the label and partition pins that a kept run must have used), and
opens no score.

As scripts/list_runs.py does for the pilot: a run counts if its record says done, it was
not started with --allow-dirty, it passed check F1, it used the pinned labels and
partitions, it came from the newest v0.1.x tag of its clone (evaluation.kept_run), it is
a run of the check's study and its round and fold are one of the check's 10 fold-runs. If
two runs that count share a fold-run, the one from the newer release counts, as a rerun
after a code fault replaces the first run (pilot follow-up checks, section "Order", point
4); of two from one release the earlier one counts (evaluation.run_order); the others are
reported (followup.rival_order orders them as the analysis jobs do). A fold-run is not
pinned at all if one of its runs that count cannot be ordered or lists no scores.parquet
with its SHA-256: which run counts, or its pin, cannot be told, and the analysis job would
refuse the pin. Each kept run is pinned by its folder, the SHA-256 of its scores.parquet as
its run.json lists it, and the SHA-256 of its run.json; the analysis job checks both
against the files.

It prints the block, ready to replace "runs: {}" in the settings file in the pin commit,
then, as comments, how many fold-runs it pins of how many and every run folder that is not
pinned, with the reason. It prints run folders, hashes, rules and counts only.
"""

import contextlib
import hashlib
import json
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from listening_beyond_words.evaluation import kept_run, run_order
from listening_beyond_words.followup import ROUNDS, SHA256, run_release
from listening_beyond_words.partitions import N_FOLDS
from listening_beyond_words.runinfo import Progress, StepError, record_failure
from listening_beyond_words.settings import get_workspace
from listening_beyond_words.zeroshot import SCORES

CONFIG = Path("configs/pilot/data.yaml")
# The check, its runs' study, its arms and the file whose runs: block the listing prints.
CHECKS: Mapping[str, tuple[str, tuple[str, ...], str]] = {
    "noref": ("pilot", ("cpg_noref",), "configs/pilot/noref.yaml"),
    "pilot2": ("pilot2", ("b0", "cpg"), "configs/pilot2/evaluate.yaml"),
}
USAGE = "usage: list_followup_runs.py noref|pilot2"


def listing(
    root: Path, study: str, arms: tuple[str, ...], config: Mapping[str, Any]
) -> tuple[dict[tuple[str, int, int], dict[str, str]], list[tuple[str, str]]]:
    """The pins of the run that counts of each fold-run, and the folders left out."""
    named = re.compile(
        rf"{study}-({'|'.join(map(re.escape, arms))})-r([0-9]+)-f([0-9]+)-[0-9]{{8}}-[0-9]{{6}}"
    )
    counting: dict[tuple[str, int, int], list[tuple[str, dict[str, Any], bytes]]] = {}
    left: list[tuple[str, str]] = []
    folder_root = root / "runs" / study
    for folder in sorted(folder_root.iterdir()) if folder_root.is_dir() else []:
        match = named.fullmatch(folder.name)
        if not folder.is_dir() or match is None:
            continue
        name = folder.relative_to(root).as_posix()
        key = (match.group(1), int(match.group(2)), int(match.group(3)))
        if key[1] not in ROUNDS or not 1 <= key[2] <= N_FOLDS:
            left.append((name, f"round {key[1]}, fold {key[2]} is none of the check's fold-runs"))
            continue
        try:
            data = (folder / "run.json").read_bytes()
            record = json.loads(data.decode("utf-8"))
        except (OSError, ValueError):
            left.append((name, "its run.json is missing or cannot be read"))
            continue
        if not isinstance(record, dict) or record.get("study", "pilot") != study:
            left.append((name, f"its run.json is not a run of the study {study}"))
            continue
        try:
            kept_run(record, name, *key, config, "")
        except StepError as error:
            left.append((name, reason(error, name)))
            continue
        counting.setdefault(key, []).append((name, record, data))
    pins: dict[tuple[str, int, int], dict[str, str]] = {}
    for key, runs in sorted(counting.items()):
        ordered: list[tuple[tuple[int, str, str], dict[str, str]]] = []
        blocked: list[tuple[str, str]] = []
        for name, record, data in runs:
            try:
                finished, _ = run_order(record, name)
                order = (-run_release(record), finished, name)
            except StepError as error:
                blocked.append((name, reason(error, name)))
                continue
            scores = (record.get("outputs") or {}).get(SCORES)
            if not isinstance(scores, str) or not SHA256.fullmatch(scores):
                blocked.append((name, f"its run.json lists no {SCORES} with its SHA-256"))
                continue
            pin = {
                "run": name,
                "scores_sha256": scores,
                "record_sha256": hashlib.sha256(data).hexdigest(),
            }
            ordered.append((order, pin))
        if blocked:
            left += [(name, f"{why}; so its fold-run is not pinned") for name, why in blocked]
            left += [
                (
                    pin["run"],
                    "a run of its fold-run that counts cannot be ordered or pinned, so"
                    " its fold-run is not pinned",
                )
                for _, pin in ordered
            ]
            continue
        ordered.sort(key=lambda item: item[0])
        newest = ordered[0][0][0]  # minus the newest release number
        pins[key] = ordered[0][1]
        for order, pin in ordered[1:]:
            why = (
                "a later run of its fold-run"
                if order[0] == newest
                else "replaced by a rerun of its fold-run from a newer release"
            )
            left.append((pin["run"], why))
    return pins, left


def reason(error: StepError, name: str) -> str:
    """A refusal's message without the run's folder, which the listing prints beside it."""
    return str(error).removeprefix(f"{name}: ").removeprefix(f"{name} ")


def block(pins: Mapping[tuple[str, int, int], Mapping[str, str]]) -> str:
    """The runs: block, arm, then r<round>, then f<fold>."""
    content: dict[str, Any] = {}
    for (arm, number, fold), pin in sorted(pins.items()):
        content.setdefault(arm, {}).setdefault(f"r{number}", {})[f"f{fold}"] = dict(pin)
    return yaml.safe_dump({"runs": content}, sort_keys=False, default_flow_style=None)


def list_followup_runs() -> None:
    """Print the block and, as comments, the count and the folders left out."""
    args = sys.argv[1:]
    if len(args) != 1 or args[0] not in CHECKS:
        raise StepError(USAGE)
    study, arms, file = CHECKS[args[0]]
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    pins, left = listing(get_workspace().root, study, arms, config)
    wanted = len(arms) * len(ROUNDS) * N_FOLDS
    print(f"# for {file}: {len(pins)} of the {wanted} fold-runs pinned")
    print(block(pins), end="")
    for name, reason in sorted(left):
        print(f"# not pinned: {name}: {reason}")


def main() -> None:
    os.umask(0o077)
    progress = Progress()
    try:
        list_followup_runs()
        return
    except BaseException as caught:
        error = caught
    with contextlib.suppress(BaseException):
        failure = record_failure(error, progress)
        print(failure.line)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
