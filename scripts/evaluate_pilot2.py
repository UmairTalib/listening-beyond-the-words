"""Analyse the second pilot: checks, Δ at the validated stopping point, the rule (CPU job).

Submit from an OMNI login node, from a checkout at the newest v0.1.x tag with its environment
built at that tag, once the second pilot's 20 runs have ended and are pinned in
configs/pilot2/evaluate.yaml (scripts/list_followup_runs.py pilot2 prints the block), once:
    scripts/slurm/submit.sh evaluate_pilot2
It takes no option and has no trial: the rules page fixes one job, run once.

docs/pilot_followup.md, section "The second pilot", bullets "Checks first", "Rule",
"Reading" and "Also reported", fixes the analysis; the settings are in
configs/pilot2/evaluate.yaml (followup.Pilot2Settings), with the pins of the 20 runs. The
labels, partitions and zero-shot scores are the first pilot's, pinned in
configs/pilot/data.yaml.

Stages, in one process:
  1. Guards: a Slurm job; a clean checkout at the newest v0.1.x tag of the clone; the
     installed code of that tag's version (runinfo.release_guard); the settings read with
     every key checked; all 20 runs pinned. Then the run folder and run.json (running).
  2. The pins, before any score is read: each run's run.json and scores.parquet by their
     SHA-256, the rules of evaluation.kept_run, the record a run of the second pilot
     (followup.pinned_run); each pinned run the run of its fold-run that counts: of the
     runs of one release the earliest, and a rerun from a newer release, after a code
     fault, replaces the first (followup.other_runs); the others are reported. Each
     record must list every saved epoch's scores and held-out scores with their SHA-256,
     each file there and matching it, and its scores.parquet must be its chosen epoch's.
  3. The pinned labels, checked (evaluation.checked_labels), and the partitions; then the
     draws (evaluation.draw_counts, from runinfo.item_seed(114, "pilot2", "bootstrap")).
  4. The scores of the zero-shot arm and of B0: each run's chosen test scores, each saved
     epoch's test scores and held-out scores (followup.read_scores, on the bytes whose
     SHA-256 was checked). Each epoch's held-out participants must be the same, as many
     of each label as the record counts; each held-out AUROC is recomputed and must equal
     the record's, and so must the chosen epoch.
  5. Checks first: F1 on every run, F2 on every CPG run (evaluation.f2_reading, from the
     records alone), F3 on B0's mean AUROC on x0; F4 and F5 stand as the pilot read them.
     A failed F2 or F3 is reported as a finding: the checks, folds and summary tables of
     the zero-shot arm and B0 are written, no score of CPG is read and the rule is not read.
  6. CPG's scores, read and checked as B0's, its held-out participants the same as B0's
     in each fold-run. The numbers at the stopping point: each arm's AUROC on x0 and rev in
     every fold-run, exact, and on every resample; Δ = CPG − B0 and each trained arm minus
     the zero-shot arm, paired; the pilot's rule (evaluation.outcome) and its reading
     (followup.pilot2_reading). Also reported, descriptive: each arm's AUROC and Δ at every
     saved epoch, with Δ's intervals, and how often each epoch was chosen; the same rule
     with the untrained model as a fourth candidate (epoch 0, the pinned zero-shot scores,
     which wins a tie).
  7. The tables (reports.write_table), the limits that the rules page prints with them,
     then run.json (done).

Writes $LBW_WORKSPACE/derived/pilot2/run-<job id>/ with
  pilot2_checks.csv   F1 to F5, F2 per CPG run and pooled
  pilot2_folds.csv    per round, fold and view: the participants, every arm's AUROC at the
                      stopping point, the differences and each arm's chosen epoch
  pilot2_summary.csv  per number and view: the mean over the 10 fold-runs and its exact
                      fraction, each round's mean, the 80% and 95% intervals and, for a
                      difference, its standard error
  pilot2_outcome.csv  Δ on x0 and rev, exact, the outcome and the reading (no decision: the
                      pilot's stays Go); and the same with the untrained model as a fourth
                      candidate
  pilot2_epochs.csv   per saved epoch and view: B0's and CPG's mean AUROC, Δ with its 80%
                      and 95% intervals, and how often each arm chose the epoch
  run.json            commit and tags, the configs' SHA-256, the pins, the bootstrap's seed,
                      stream, redraws and draws' SHA-256, the environment and aggregates
A job that fails also leaves errors.log there: traceback frames and error types, never a
message. The job prints and records aggregate numbers only. A refusal names a rule, a run
and counts.
"""

import contextlib
import hashlib
import io
import os
import socket
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from listening_beyond_words.clips import load_pinned_labels, load_pinned_partitions
from listening_beyond_words.config import read_settings
from listening_beyond_words.evaluation import (
    GREEN_BEATS,
    RED,
    checked_labels,
    draw_counts,
    draws_sha256,
    f2_reading,
    fold_auroc,
    outcome,
    person_scores,
    printed,
)
from listening_beyond_words.followup import (
    PILOT2,
    PILOT2_KEYS,
    PILOT2_TRAINED,
    ROUNDS,
    Fold,
    Kept,
    Number,
    Pilot2Settings,
    auroc_number,
    other_runs,
    pilot2_reading,
    pinned_run,
    read_scores,
    replaced_runs,
    stopping_point,
    summary_row,
)
from listening_beyond_words.partitions import N_FOLDS
from listening_beyond_words.reports import write_table
from listening_beyond_words.runinfo import (
    PACKAGE,
    Progress,
    StepError,
    environment,
    git_state,
    installed_version,
    quiet_unraisable,
    record_failure,
    release_guard,
    stop_on_sigterm,
    utc_now,
    write_json,
)
from listening_beyond_words.settings import Workspace, get_workspace
from listening_beyond_words.zeroshot import SCORES, load_zeroshot_scores

CONFIG = Path("configs/pilot/data.yaml")
EVALUATE = Path("configs/pilot2/evaluate.yaml")
STEP = "pilot2"
PACKAGES = ("numpy", "pandas", "scipy", "pyarrow", "pyyaml", PACKAGE)
ORDER = 'pilot follow-up checks, section "Order"'
EPOCH_SCORES = "scores-epoch{}.parquet"
HELD_OUT_SCORES = "validation-epoch{}.parquet"
CHECKS_TABLE = "pilot2_checks.csv"
FOLDS_TABLE = "pilot2_folds.csv"
SUMMARY_TABLE = "pilot2_summary.csv"
OUTCOME_TABLE = "pilot2_outcome.csv"
EPOCHS_TABLE = "pilot2_epochs.csv"
FAIL_LINE = "F{} FAIL: reported as a finding; the rule is not read"
STANDS = "stands as the first pilot read it"
NOT_APPLICABLE = "not applicable"
VALIDATED = "the validated stopping point"
UNTRAINED = "the untrained model as a fourth candidate (also reported)"
# Printed with the tables (pilot follow-up checks, section "The second pilot", bullet "Limits").
LIMITS = (
    "post hoc: the check was chosen after the pilot's results, on the same participants; the"
    " pilot's outcome and decision stand",
    "limits: about 23 held-out participants choose each stopping point, which is noisy, as the"
    " study design says; the numbers at every epoch show what the choice hides",
    "limits: a run trains on 15% fewer participants than the pilot's, so its numbers are not"
    " the pilot's with one change",
    "limits: an earlier epoch's weights come from a run whose learning rate had not yet"
    " fallen to 0",
)


@dataclass
class Job:
    """The analysis being made: its settings, inputs, folder and record."""

    job: str
    workspace: Workspace
    config: dict[str, Any]
    settings: Pilot2Settings
    run_dir: Path
    info: dict[str, Any]
    started: float

    def save(self) -> None:
        """Write run.json as it stands."""
        write_json(self.run_dir / "run.json", self.info)

    @property
    def results(self) -> dict[str, Any]:
        """The results recorded so far."""
        return self.info["results"]

    @property
    def relative(self) -> str:
        """The run folder, relative to the workspace."""
        return self.run_dir.relative_to(self.workspace.root).as_posix()


def start(state: Progress) -> Job:
    """Stage 1: refuse to run outside a clean Slurm job at the newest release; the folder."""
    stop_on_sigterm()
    if sys.argv[1:]:
        raise StepError("usage: evaluate_pilot2.py (it takes no option)")
    started = time.monotonic()
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        raise StepError("submit this as a job: scripts/slurm/submit.sh evaluate_pilot2")
    git = git_state()
    if git["dirty"]:
        raise StepError(
            "the checkout has uncommitted changes: the analysis runs only from a release, and"
            f" it has no --allow-dirty ({ORDER})"
        )
    installed = installed_version()
    release = release_guard(git, installed, "the second pilot's analysis", ORDER)
    content, sha256 = read_settings(EVALUATE)
    settings = Pilot2Settings.from_config(content)
    wanted = {
        (arm, number, fold)
        for arm in PILOT2_TRAINED
        for number in ROUNDS
        for fold in range(1, N_FOLDS + 1)
    }
    if set(settings.runs) != wanted:
        raise StepError(
            f"pilot2/{EVALUATE.name} pins {len(settings.runs)} runs, not the second pilot's 20"
            " (runs): pin them once they have ended; scripts/list_followup_runs.py pilot2"
            " prints the block"
        )
    data = CONFIG.read_bytes()
    config = yaml.safe_load(data.decode("utf-8"))
    workspace = get_workspace()
    run_dir = workspace.derived / STEP / f"run-{job}"
    run_dir.mkdir(parents=True, exist_ok=False)
    state.run_dir = run_dir
    machine = environment(PACKAGES)
    info: dict[str, Any] = {
        "run_id": run_dir.name,
        "step": STEP,
        "status": "running",
        "started_utc": utc_now(),
        "git": git,
        "release": release,
        "installed_version": installed,
        "config": {"file": str(EVALUATE), "sha256": sha256, "content": content},
        "data_config": {"file": str(CONFIG), "sha256": hashlib.sha256(data).hexdigest()},
        "slurm": {
            "job_id": job,
            "node": socket.gethostname(),
            "cpu": machine["cpu"],
            "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        },
        "seeds": {},
        "inputs": {},
        "environment": machine,
        "results": {},
        "outputs": {},
    }
    state.info = info
    run = Job(job, workspace, config, settings, run_dir, info, started)
    run.save()
    print(
        f"the second pilot's analysis at the release tag {release} (installed version"
        f" {installed}), commit {str(git['commit'])[:12]}; job {job} on {socket.gethostname()}"
    )
    return run


# Stage 2: the pins -------------------------------------------------------------------------------


def epoch_files(root: Path, run: Kept, saved: tuple[int, ...]) -> dict[int, dict[str, Any]]:
    """Each saved epoch's recorded files and held-out AUROC, from the run's own record.

    The record is pinned by its SHA-256, so the SHA-256 that it lists pin the epoch files;
    each file must be there and match it, which the pin stage checks before any score is
    read, and every reading checks again on the bytes that it reads.
    """
    record = run.record
    outputs = record.get("outputs") or {}
    validation = (record.get("results") or {}).get("validation") or {}
    epochs = validation.get("epochs") or {}
    found: dict[int, dict[str, Any]] = {}
    for epoch in saved:
        entry = epochs.get(str(epoch)) or {}
        scores_sha = outputs.get(EPOCH_SCORES.format(epoch))
        held_sha = outputs.get(HELD_OUT_SCORES.format(epoch))
        exact = entry.get("auroc_exact")
        if (
            not isinstance(scores_sha, str)
            or not isinstance(held_sha, str)
            or entry.get("scores_sha256") != scores_sha
            or entry.get("validation_sha256") != held_sha
            or not isinstance(exact, list)
            or len(exact) != 2
        ):
            raise StepError(
                f"{run.run}: its run.json does not list epoch {epoch}'s scores, held-out scores"
                " and held-out AUROC"
            )
        for file, sha in (
            (EPOCH_SCORES.format(epoch), scores_sha),
            (HELD_OUT_SCORES.format(epoch), held_sha),
        ):
            path = root / run.run / file
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise StepError(f"{run.run}: its {file} is missing or does not match its run.json")
        found[epoch] = {
            "scores_sha256": scores_sha,
            "validation_sha256": held_sha,
            "auroc": Fraction(int(exact[0]), int(exact[1])),
        }
    chosen = validation.get("chosen_epoch")
    if chosen not in found or found[chosen]["scores_sha256"] != run.pin.scores_sha256:
        raise StepError(f"{run.run}: its {SCORES} is not its chosen epoch's scores")
    return found


def pin_runs(job: Job) -> dict[tuple[str, int, int], Kept]:
    """Stage 2: every pin, its files and its record; each the run of its fold-run that counts."""
    kept: dict[tuple[str, int, int], Kept] = {}
    root = job.workspace.root
    others: dict[str, list[dict[str, str]]] = {}
    for key in sorted(job.settings.runs):
        run = pinned_run(root, key, job.settings.runs[key], job.config, "", study=PILOT2)
        epoch_files(root, run, job.settings.saved)
        found = other_runs(root, run, job.config, "", study=PILOT2)
        if found:
            others[f"{key[0]}_r{key[1]}f{key[2]}"] = found
        kept[key] = run
    job.info["inputs"]["runs"] = {
        f"{arm}_r{number}_f{fold}": {
            "run": run.run,
            "scores_sha256": run.pin.scores_sha256,
            "record_sha256": run.pin.record_sha256,
            "counts_by": run.counts_by,
            "commit": (run.record.get("git") or {}).get("commit"),
        }
        for (arm, number, fold), run in kept.items()
    }
    job.results["other_runs"] = others
    job.save()
    print(
        f"pins: the second pilot's {len(kept)} runs match their files and count;"
        f" {sum(map(len, others.values()))} other runs reported, not read"
    )
    for line in replaced_runs(others):
        print(line)
    return kept


# Stage 3: the participants and the draws -------------------------------------------------------


@dataclass(frozen=True)
class People:
    """The labelled participants and the test folds of both rounds."""

    labels: pd.Series
    partitions: pd.DataFrame
    folds: list[Fold]


def read_people(job: Job) -> People:
    """Stage 3a: the labels with their PHQ-8 totals, checked, and the partitions."""
    table = load_pinned_labels(job.workspace, job.config, phq8_total=True)
    labels, _ = checked_labels(table)
    partitions = load_pinned_partitions(job.workspace, job.config)
    folds = []
    for number in ROUNDS:
        for fold in range(1, N_FOLDS + 1):
            chosen = partitions[(partitions["round"] == number) & (partitions["fold"] == fold)]
            sessions = sorted(int(session) for session in chosen["session"])
            folds.append(Fold(number, fold, labels.reindex(sessions).astype("int64")))
    job.info["inputs"].update(
        labels=dict(job.config["labels"]), partitions=dict(job.config["partitions"])
    )
    job.results["counts"] = {
        "participants": len(labels),
        "positives": int(labels.sum()),
        "negatives": int(len(labels) - labels.sum()),
        "fold_runs": len(folds),
    }
    job.save()
    return People(labels, partitions, folds)


def draw(job: Job, people: People) -> pd.DataFrame:
    """Stage 3b: the bootstrap's draws, from the labels and partitions alone."""
    settings = job.settings
    counts, redraws = draw_counts(
        people.labels, people.partitions, settings.rng(), settings.resamples
    )
    job.info["seeds"]["bootstrap"] = {
        "seed": settings.seed,
        "stream": f'runinfo.item_seed({settings.seed}, "{PILOT2_KEYS[0]}", "{PILOT2_KEYS[1]}")',
        "resamples": settings.resamples,
        "redraws": redraws,
        "draws_sha256": draws_sha256(counts),
    }
    job.save()
    print(f"draws: {settings.resamples:,} resamples ({redraws} drawn again), seed {settings.seed}")
    return counts


# Stage 4: the scores ---------------------------------------------------------------------------

# Scores by (arm, view, selection), then (round, fold); a selection is "chosen", an epoch
# number, or "untrained" for the fourth candidate.
Scores = dict[tuple[str, str, str], dict[tuple[int, int], pd.Series]]


@dataclass
class Reading:
    """What the score stage has read so far: the zero-shot scores and the arms read."""

    rows: dict[str, pd.DataFrame]
    exact: dict[str, pd.Series]
    labelled: set[int]
    scores: Scores
    choices: dict[tuple[str, int, int], dict[str, Any]]
    held_sets: dict[tuple[int, int], frozenset[int]]

    def segments_of(self, sessions: set[int], views: tuple[str, ...]) -> dict[str, dict[str, int]]:
        """Each view's segments of these participants, as the zero-shot scores name them."""
        return {
            view: {
                str(segment): int(session)
                for segment, session in zip(
                    self.rows[view]["segment"], self.rows[view]["session"], strict=True
                )
                if int(session) in sessions
            }
            for view in views
        }


def read_zeroshot(job: Job, people: People) -> Reading:
    """Stage 4a: the zero-shot scores, which every arm's reading starts from."""
    views = job.settings.views
    table = load_zeroshot_scores(job.workspace, job.config)
    job.info["inputs"]["zeroshot_scores"] = dict(job.config["zeroshot_scores"])
    labelled = {int(session) for session in people.labels.index}
    rows = {view: table.loc[table["view"] == view] for view in views}
    exact = {}
    for view in views:
        found = {int(session) for session in rows[view]["session"]}
        if found != labelled:
            raise StepError(
                f"the zero-shot scores of {view} name {len(found - labelled)} participants"
                f" without a label and lack {len(labelled - found)} labelled ones"
            )
        exact[view] = person_scores(table, view)
    scores: Scores = {}
    for fold in people.folds:
        sessions = sorted(int(session) for session in fold.labels.index)
        for view in views:
            values = exact[view].reindex(sessions)
            scores.setdefault(("zeroshot", view, "chosen"), {})[fold.key] = values
            scores.setdefault(("zeroshot", view, "untrained"), {})[fold.key] = values
    return Reading(rows, exact, labelled, scores, {}, {})


def read_arm(
    job: Job,
    people: People,
    kept: Mapping[tuple[str, int, int], Kept],
    arm: str,
    reading: Reading,
) -> None:
    """Stage 4b: one arm's runs at their chosen epoch and at every saved epoch, checked.

    Each epoch's held-out scores must hold the same training participants of the
    fold-run, as many as the run's record counts, and the same as the other arm's run of
    the fold-run holds out (pilot follow-up checks, section "The second pilot", bullet
    "Who trains"). Each held-out AUROC is recomputed and must equal the record's, and so
    must the chosen epoch. The untrained model's held-out AUROC is that of the zero-shot
    scores of the same participants: the fourth candidate.
    """
    views = job.settings.views
    root = job.workspace.root
    for key in sorted(key for key in kept if key[0] == arm):
        run = kept[key]
        _, number, fold = key
        test = {int(s) for s in people.folds[(number - 1) * N_FOLDS + fold - 1].labels.index}
        wanted = reading.segments_of(test, views)
        files = epoch_files(root, run, job.settings.saved)
        for view, values in read_scores(root, run, wanted, reading.labelled).items():
            reading.scores.setdefault((arm, view, "chosen"), {})[(number, fold)] = values
        aurocs: dict[int, Fraction] = {}
        held_set: frozenset[int] | None = None
        for epoch, entry in files.items():
            found = read_scores(
                root,
                run,
                wanted,
                reading.labelled,
                file=EPOCH_SCORES.format(epoch),
                sha256=entry["scores_sha256"],
            )
            for view, values in found.items():
                reading.scores.setdefault((arm, view, str(epoch)), {})[(number, fold)] = values
            held = held_out(job, run, epoch, entry, test, reading)
            sessions = frozenset(int(session) for session in held.index)
            if held_set is not None and sessions != held_set:
                raise StepError(f"{run.run}: its epochs hold out different participants")
            held_set = sessions
            labels = people.labels.reindex(held.index).astype("int64")
            aurocs[epoch] = fold_auroc(held, labels)
            if aurocs[epoch] != entry["auroc"]:
                raise StepError(
                    f"{run.run}: epoch {epoch}'s held-out AUROC is not the one its run.json records"
                )
        validation = (run.record.get("results") or {}).get("validation") or {}
        if held_set is None:
            raise StepError(f"{run.run}: it has no saved epoch to choose from")
        positive = int(people.labels.reindex(sorted(held_set)).sum())
        counted = (
            validation.get("held_out"),
            validation.get("positive"),
            validation.get("negative"),
        )
        if counted != (len(held_set), positive, len(held_set) - positive):
            raise StepError(
                f"{run.run}: its held-out scores do not hold the participants it counts"
                " (held_out, positive, negative)"
            )
        other = reading.held_sets.setdefault((number, fold), held_set)
        if other != held_set:
            raise StepError(
                f"{run.run}: B0 and CPG of round {number}, fold {fold} hold out different"
                " participants"
            )
        labels = people.labels.reindex(sorted(held_set)).astype("int64")
        untrained = fold_auroc(reading.exact["x0"].reindex(sorted(held_set)), labels)
        recorded = validation.get("chosen_epoch")
        if stopping_point(aurocs) != recorded:
            raise StepError(f"{run.run}: its chosen epoch is not the one its held-out AUROCs give")
        fourth = stopping_point({job.settings.untrained: untrained, **aurocs})
        reading.choices[key] = {"chosen": recorded, "untrained_candidate": fourth}
        for view in views:
            source = (
                reading.scores[("zeroshot", view, "chosen")][(number, fold)]
                if fourth == job.settings.untrained
                else reading.scores[(arm, view, str(fourth))][(number, fold)]
            )
            reading.scores.setdefault((arm, view, "untrained"), {})[(number, fold)] = source
    runs = sum(1 for key in kept if key[0] == arm)
    print(
        f"{arm.upper()}: {runs} runs read at every saved epoch, each with exactly its test"
        " fold's segments; every held-out AUROC and chosen epoch as its run.json records them"
    )


def held_out(
    job: Job,
    run: Kept,
    epoch: int,
    entry: Mapping[str, Any],
    test: set[int],
    reading: Reading,
) -> pd.Series:
    """An epoch's held-out scores: training participants of the fold-run only, on x0."""
    file = HELD_OUT_SCORES.format(epoch)
    data = (job.workspace.root / run.run / file).read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["validation_sha256"]:
        raise StepError(f"{run.run}: its {file} does not match its run.json")
    table = pd.read_parquet(io.BytesIO(data))
    sessions = {int(session) for session in table["session"]}
    if sessions & test:
        raise StepError(f"{run.run}: its held-out scores hold participants of its test fold")
    if not sessions <= reading.labelled:
        raise StepError(f"{run.run}: its held-out scores hold sessions outside the pilot's")
    found = read_scores(
        job.workspace.root,
        run,
        reading.segments_of(sessions, ("x0",)),
        reading.labelled,
        file=HELD_OUT_SCORES.format(epoch),
        sha256=entry["validation_sha256"],
    )
    return found["x0"]


# Stages 5 and 6: the checks and the numbers ----------------------------------------------------


def checks(job: Job, kept: Mapping[tuple[str, int, int], Kept], b0_x0: Number) -> dict[str, Any]:
    """Stage 5: F1 on every run, F2 on every CPG run, F3 on B0's mean AUROC on x0."""
    f2 = f2_reading({run.run: run.record for key, run in kept.items() if key[0] == "cpg"})
    value = b0_x0.mean()
    f3 = {
        "value": float(value),
        "exact": f"{value.numerator}/{value.denominator}",
        "rounds": {f"round_{n}": float(b0_x0.mean((n,))) for n in ROUNDS},
        "bound": float(job.settings.f3_min_auroc),
        "passes": value >= job.settings.f3_min_auroc,
    }
    record = {
        "f1": {"runs": len(kept), "passes": True},
        "f2": f2,
        "f3": f3,
        "f4": STANDS,
        "f5": STANDS,
    }
    job.results["checks"] = record
    job.save()
    print(f"F1: passes on all {len(kept)} runs (a failing run is never pinned)")
    print(
        f"F2: {'passes' if f2['passes'] else 'FAILS'} on the {len(f2['runs'])} CPG runs; pooled"
        f" gain-alive share {f2['pooled']['share']:.4f}"
    )
    print(
        f"F3: B0's mean AUROC on x0 {printed(value, (job.settings.f3_min_auroc,))} (round 1"
        f" {float(b0_x0.mean((1,))):.4f}, round 2 {float(b0_x0.mean((2,))):.4f}), at least"
        f" {float(job.settings.f3_min_auroc):g}: {'passes' if f3['passes'] else 'FAILS'}"
    )
    print(f"F4 and F5 {STANDS}")
    return record


def checks_table(record: Mapping[str, Any]) -> pd.DataFrame:
    """pilot2_checks.csv: F1 to F5, with F2 per CPG run and pooled."""
    rows: list[dict[str, Any]] = [
        {
            "check": "f1",
            "what": f"all {record['f1']['runs']} runs",
            "value": NOT_APPLICABLE,
            "passes": True,
        }
    ]
    for run, reading in record["f2"]["runs"].items():
        rows.append(
            {
                "check": "f2",
                "what": run.rsplit("/", 1)[-1],
                "value": reading["share"],
                "passes": reading["passes"],
            }
        )
    rows.append(
        {
            "check": "f2",
            "what": "pooled",
            "value": record["f2"]["pooled"]["share"],
            "passes": record["f2"]["passes"],
        }
    )
    rows.append(
        {
            "check": "f3",
            "what": "B0's mean AUROC on x0",
            "value": record["f3"]["value"],
            "passes": record["f3"]["passes"],
        }
    )
    for check in ("f4", "f5"):
        rows.append({"check": check, "what": STANDS, "value": NOT_APPLICABLE, "passes": STANDS})
    return pd.DataFrame(rows)


def numbers_at(
    job: Job,
    people: People,
    scores: Scores,
    counts: pd.DataFrame,
    selection: str,
    arms: tuple[str, ...] | None = None,
) -> dict[tuple[str, str], Number]:
    """The arms' AUROCs on each view under one selection, and their paired differences."""
    chosen = job.settings.arms if arms is None else arms
    found: dict[tuple[str, str], Number] = {}
    for view in job.settings.views:
        for arm in chosen:
            found[(f"auroc_{arm}", view)] = auroc_number(
                arm, view, people.folds, scores[(arm, view, selection)], counts
            )
        for first, second in job.settings.differences:
            if first in chosen and second in chosen:
                number = found[(f"auroc_{first}", view)].minus(found[(f"auroc_{second}", view)])
                found[(number.name, view)] = number
    return found


def rule_row(job: Job, numbers: Mapping[tuple[str, str], Number], selection: str) -> dict[str, Any]:
    """One row of pilot2_outcome.csv: Δ on x0 and rev, the outcome and the reading.

    The second pilot fixes a reading, not a decision: the pilot's decision stays Go
    (pilot follow-up checks, opening paragraph), so no decision is written.
    """
    delta_x0 = numbers[("cpg_minus_b0", "x0")].mean()
    delta_rev = numbers[("cpg_minus_b0", "rev")].mean()
    found = outcome(delta_x0, delta_rev, job.settings)
    bounds = (job.settings.green_at_least, job.settings.red_at_most)
    return {
        "selection": selection,
        "delta_x0": float(delta_x0),
        "delta_x0_exact": f"{delta_x0.numerator}/{delta_x0.denominator}",
        "delta_x0_printed": printed(delta_x0, bounds),
        "delta_rev": float(delta_rev),
        "delta_rev_exact": f"{delta_rev.numerator}/{delta_rev.denominator}",
        "delta_rev_printed": printed(delta_rev, bounds),
        "outcome": found.name,
        "reading": pilot2_reading(found.name, GREEN_BEATS, RED)
        if selection == VALIDATED
        else "descriptive: no reading",
    }


def epochs_table(
    job: Job,
    people: People,
    scores: Scores,
    counts: pd.DataFrame,
    choices: Mapping[tuple[str, int, int], Mapping[str, Any]],
) -> pd.DataFrame:
    """pilot2_epochs.csv: each saved epoch's AUROCs and Δ, with no selection."""
    rows = []
    for epoch in job.settings.saved:
        for view in job.settings.views:
            b0 = auroc_number("b0", view, people.folds, scores[("b0", view, str(epoch))], counts)
            cpg = auroc_number("cpg", view, people.folds, scores[("cpg", view, str(epoch))], counts)
            delta = summary_row(cpg.minus(b0), job.settings.levels)
            rows.append(
                {
                    "epoch": epoch,
                    "view": view,
                    "auroc_b0": float(b0.mean()),
                    "auroc_cpg": float(cpg.mean()),
                    "delta": delta["mean"],
                    "delta_exact": delta["mean_exact"],
                    "low_80": delta["low_80"],
                    "high_80": delta["high_80"],
                    "low_95": delta["low_95"],
                    "high_95": delta["high_95"],
                    "chosen_b0": sum(
                        1 for key, c in choices.items() if key[0] == "b0" and c["chosen"] == epoch
                    ),
                    "chosen_cpg": sum(
                        1 for key, c in choices.items() if key[0] == "cpg" and c["chosen"] == epoch
                    ),
                }
            )
    return pd.DataFrame(rows)


def fold_table(
    job: Job,
    people: People,
    numbers: Mapping[tuple[str, str], Number],
    choices: Mapping[tuple[str, int, int], Mapping[str, Any]],
    arms: tuple[str, ...] = PILOT2_TRAINED,
) -> pd.DataFrame:
    """pilot2_folds.csv: per round, fold and view, the participants and every number."""
    rows = []
    for view in job.settings.views:
        for fold in people.folds:
            row: dict[str, Any] = {
                "round": fold.round_number,
                "fold": fold.fold,
                "view": view,
                "positives": int(fold.labels.sum()),
                "negatives": int(len(fold.labels) - fold.labels.sum()),
            }
            for (name, own), number in numbers.items():
                if own == view:
                    row[name] = float(number.folds[fold.key])
            for arm in arms:
                row[f"chosen_epoch_{arm}"] = choices[(arm, *fold.key)]["chosen"]
            rows.append(row)
    return pd.DataFrame(rows)


def write_tables(job: Job, tables: Mapping[str, pd.DataFrame]) -> None:
    """Stage 7a: the tables, each through the writer that refuses identifiers."""
    for name, table in tables.items():
        job.info["outputs"][name] = write_table(table, job.run_dir / name)
    job.save()


def print_limits(job: Job) -> None:
    """The limits that the rules page has printed with the tables, and run.json's copy."""
    for line in LIMITS:
        print(line)
    job.results["limits"] = list(LIMITS)


def finish(job: Job) -> None:
    """Stage 7b: run.json (done)."""
    minutes = (time.monotonic() - job.started) / 60
    job.info.update(status="done", finished_utc=utc_now(), minutes=round(minutes, 2))
    job.save()
    print(f"tables in {job.relative}; done in {minutes:.1f} min")


def print_delta(
    job: Job, numbers: Mapping[tuple[str, str], Number], row: Mapping[str, Any]
) -> None:
    """Δ with each round's value, both intervals and its standard error beside it."""
    parts = []
    for view in job.settings.views:
        number = numbers[("cpg_minus_b0", view)]
        found = summary_row(number, job.settings.levels)
        parts.append(
            f"on {view} {row[f'delta_{view}_printed']} (round 1 {found['round_1']:.4f}, round 2"
            f" {found['round_2']:.4f}; 80% interval {found['low_80']:.4f} to"
            f" {found['high_80']:.4f}, 95% {found['low_95']:.4f} to {found['high_95']:.4f};"
            f" SE {found['se']:.4f})"
        )
    print(f"{row['selection']}: Δ {', '.join(parts)}: {row['outcome']}")


def pilot2_job(state: Progress) -> None:
    """The job: stages 1 to 7, the checks first."""
    job = start(state)  # 1
    kept = pin_runs(job)  # 2
    people = read_people(job)  # 3
    counts = draw(job, people)
    reading = read_zeroshot(job, people)  # 4: the zero-shot scores and B0's first
    read_arm(job, people, kept, "b0", reading)
    first = numbers_at(job, people, reading.scores, counts, "chosen", ("zeroshot", "b0"))
    record = checks(job, kept, first[("auroc_b0", "x0")])  # 5
    failed = [number for number, key in ((2, "f2"), (3, "f3")) if not record[key]["passes"]]
    if failed:
        # As the pilot analysis: the checks and the zero-shot and B0 numbers, no Δ, no rule.
        summary = pd.DataFrame([summary_row(n, job.settings.levels) for n in first.values()])
        write_tables(
            job,
            {
                CHECKS_TABLE: checks_table(record),
                FOLDS_TABLE: fold_table(job, people, first, reading.choices, ("b0",)),
                SUMMARY_TABLE: summary,
            },
        )
        for number in failed:
            print(FAIL_LINE.format(number))
        job.results["rule"] = f"not read: check {' and '.join(f'F{n}' for n in failed)} failed"
        print_limits(job)
        finish(job)
        return
    read_arm(job, people, kept, "cpg", reading)  # only once every check passes
    numbers = numbers_at(job, people, reading.scores, counts, "chosen")  # 6
    untrained = numbers_at(job, people, reading.scores, counts, "untrained")
    rows = [rule_row(job, numbers, VALIDATED), rule_row(job, untrained, UNTRAINED)]
    print_delta(job, numbers, rows[0])
    print_delta(job, untrained, rows[1])
    print(f"reading: {rows[0]['reading']}")
    print_limits(job)
    summary = pd.DataFrame([summary_row(n, job.settings.levels) for n in numbers.values()])
    epochs = epochs_table(job, people, reading.scores, counts, reading.choices)
    job.results["outcome"] = rows
    job.results["choices"] = {
        arm: {
            "chosen": {
                str(epoch): sum(
                    1
                    for key, c in reading.choices.items()
                    if key[0] == arm and c["chosen"] == epoch
                )
                for epoch in job.settings.saved
            },
            "untrained_chosen": sum(
                1
                for key, c in reading.choices.items()
                if key[0] == arm and c["untrained_candidate"] == job.settings.untrained
            ),
        }
        for arm in PILOT2_TRAINED
    }
    write_tables(
        job,
        {
            CHECKS_TABLE: checks_table(record),
            FOLDS_TABLE: fold_table(job, people, numbers, reading.choices),
            SUMMARY_TABLE: summary,
            OUTCOME_TABLE: pd.DataFrame(rows),
            EPOCHS_TABLE: epochs,
        },
    )
    finish(job)


def main() -> None:
    os.umask(0o077)
    sys.unraisablehook = quiet_unraisable  # a finaliser's message could hold anything
    progress = Progress()
    try:
        pilot2_job(progress)
        return
    except BaseException as caught:
        error = caught  # reported below, outside this clause, so that nothing chains to it
    with contextlib.suppress(BaseException):  # nothing here may print the error's message
        failure = record_failure(error, progress)
        print(failure.line)
        if failure.frames is not None:  # no errors.log holds them: frames and types only
            print(failure.frames, end="", file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
