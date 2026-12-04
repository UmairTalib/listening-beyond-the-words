"""Analyse cpg_noref beside the pilot's arms: fold AUROCs, D and E, intervals, the reading (CPU job).

Submit from an OMNI login node, from a checkout at the newest v0.1.x tag with its environment
built at that tag, once the 10 runs of cpg_noref have ended and are pinned in
configs/pilot/noref.yaml (scripts/list_followup_runs.py noref prints the block), once:
    scripts/slurm/submit.sh evaluate_noref
It takes no option and has no trial: the rules page fixes one job, run once.

docs/pilot_followup.md, section "CPG without its reference", bullets "Analysis" and
"Reading", fixes the analysis; the settings are in configs/pilot/noref.yaml
(followup.NorefSettings), with the pins of the 10 runs. The pilot's 30 kept runs are read by
their pins in configs/pilot/evaluate.yaml, and the labels, partitions and zero-shot scores
by those of configs/pilot/data.yaml.

Stages, in one process:
  1. Guards: a Slurm job; a clean checkout at the newest v0.1.x tag of the clone; the
     installed code of that tag's version (runinfo.release_guard); noref.yaml and
     evaluate.yaml read with every key checked (config.read_settings refuses a key given
     twice), all 10 runs of cpg_noref and all 30 of the pilot pinned. Then the run folder
     and run.json (running).
  2. The pins, before any score is read: each run's run.json and scores.parquet by their
     SHA-256, the record a JSON object that lists that scores.parquet, and the rules of
     evaluation.kept_run (followup.pinned_run). Each pinned run of cpg_noref must be the
     earliest done run of its fold-run that counts (evaluation.run_order); a later one is
     reported.
  3. The pinned labels, every label checked to be a PHQ-8 total of 10 or more
     (evaluation.checked_labels), and the partitions; then the draws
     (evaluation.draw_counts, from runinfo.item_seed(113, "noref", "bootstrap")), which need
     nothing else, so they exist before any score is read; run.json records their SHA-256
     and the redraws.
  4. The zero-shot scores (zeroshot.load_zeroshot_scores) and every run's scores: exactly
     its test fold's segments of x0 and rev, each z finite (followup.read_scores).
  5. The numbers: each arm's AUROC on x0 and rev in each fold-run, exact, and on every
     resample (followup.auroc_number); the three differences, fold by fold on the same
     resamples, so they are paired; for each, the mean over the 10 fold-runs, each round's
     mean, the 80% and 95% percentile intervals and, for a difference, its standard error
     (followup.summary_row); the reading on x0, compared exactly (followup.noref_reading);
     and the gain-alive share of the 10 runs with check F2's window beside, not judged.
  6. The tables (reports.write_table), then run.json (done).

Writes $LBW_WORKSPACE/derived/noref/run-<job id>/ with
  noref_folds.csv    per round, fold and view: the positive and negative participants,
                     every arm's AUROC and the three differences
  noref_summary.csv  per number and view: the mean over the 10 fold-runs and its exact
                     fraction, each round's mean, the 80% and 95% intervals and, for a
                     difference, its standard error
  noref_reading.csv  D, E and cpg_noref − B0 on x0, exact and printed, the reading word for
                     word, and the gain-alive share of the 10 runs (pooled, lowest and
                     highest) with check F2's window, not judged
  run.json           commit and tags, the configs' SHA-256, the pins with what lets each run
                     count, the bootstrap's seed, stream, redraws and the SHA-256 of its draws,
                     the environment, and aggregate results only
A job that fails also leaves errors.log there: traceback frames and error types, never a
message. The job prints and records aggregate numbers only: no participant ID and no
number per participant or segment. A refusal names a rule, a run and counts.
"""

import contextlib
import hashlib
import json
import os
import socket
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from listening_beyond_words.clips import load_pinned_labels, load_pinned_partitions
from listening_beyond_words.config import read_settings
from listening_beyond_words.evaluation import (
    EvaluateSettings,
    checked_labels,
    draw_counts,
    draws_sha256,
    kept_run,
    person_scores,
    printed,
    run_order,
)
from listening_beyond_words.followup import (
    NOREF_ARM,
    NOREF_KEYS,
    ROUNDS,
    Fold,
    Kept,
    NorefSettings,
    Number,
    auroc_number,
    noref_reading,
    pinned_run,
    read_scores,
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
from listening_beyond_words.zeroshot import load_zeroshot_scores

CONFIG = Path("configs/pilot/data.yaml")
EVALUATE = Path("configs/pilot/evaluate.yaml")
NOREF = Path("configs/pilot/noref.yaml")
STEP = "noref"
PACKAGES = ("numpy", "pandas", "scipy", "pyarrow", "pyyaml", PACKAGE)
ORDER = 'pilot follow-up checks, section "Order"'
ALL_PILOT_RUNS = "all 30 runs"
FOLDS_TABLE = "noref_folds.csv"
SUMMARY_TABLE = "noref_summary.csv"
READING_TABLE = "noref_reading.csv"
RUNS_FOLDER = "runs/pilot"
NAMES = {"zeroshot": "zero-shot", "b0": "B0", "b1": "B1", "cpg": "CPG", NOREF_ARM: NOREF_ARM}


@dataclass
class Job:
    """The analysis being made: its settings, inputs, folder and record."""

    job: str
    workspace: Workspace
    config: dict[str, Any]
    settings: NorefSettings
    pilot: EvaluateSettings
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
        raise StepError("usage: evaluate_noref.py (it takes no option)")
    started = time.monotonic()
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        raise StepError("submit this as a job: scripts/slurm/submit.sh evaluate_noref")
    git = git_state()
    if git["dirty"]:
        raise StepError(
            "the checkout has uncommitted changes: the analysis runs only from a release, and"
            f" it has no --allow-dirty ({ORDER})"
        )
    installed = installed_version()
    release = release_guard(git, installed, "the analysis of cpg_noref", ORDER)
    content, noref_sha256 = read_settings(NOREF)
    settings = NorefSettings.from_config(content)
    wanted = {(NOREF_ARM, number, fold) for number in ROUNDS for fold in range(1, N_FOLDS + 1)}
    if set(settings.runs) != wanted:
        raise StepError(
            f"{NOREF.name} pins {len(settings.runs)} runs of {NOREF_ARM}, not its 10 (runs):"
            " pin them once they have ended; scripts/list_followup_runs.py noref prints the block"
        )
    pilot_content, evaluate_sha256 = read_settings(EVALUATE)
    pilot = EvaluateSettings.from_config(pilot_content)
    if pilot.version is None or pilot.version.name != ALL_PILOT_RUNS:
        raise StepError(f"{EVALUATE.name} must pin the pilot's 30 runs, which this analysis reads")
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
        "config": {"file": str(NOREF), "sha256": noref_sha256, "content": content},
        "evaluate_config": {"file": str(EVALUATE), "sha256": evaluate_sha256},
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
    run = Job(job, workspace, config, settings, pilot, run_dir, info, started)
    run.save()
    print(
        f"the analysis of {NOREF_ARM} at the release tag {release} (installed version"
        f" {installed}), commit {str(git['commit'])[:12]}; job {job} on {socket.gethostname()}"
    )
    return run


# Stage 2: the pins -------------------------------------------------------------------------------


def earlier_rivals(job: Job, run: Kept) -> list[str]:
    """The other done runs of a cpg_noref fold-run that count; refuse one that ended earlier.

    As the pilot analysis: if two done runs share a fold-run, the earlier one counts and
    the other is reported. Only the other folders' run.json files are read, never a score.
    """
    arm, number, fold = run.key
    own = run_order(run.record, run.run)
    later: list[str] = []
    pattern = f"pilot-{arm}-r{number}-f{fold}-*"
    for folder in sorted((job.workspace.root / RUNS_FOLDER).glob(pattern)):
        name = folder.relative_to(job.workspace.root).as_posix()
        if name == run.run:
            continue
        try:
            record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # no record, or one that cannot be read: the run does not count
        if not isinstance(record, dict) or record.get("study", "pilot") != "pilot":
            continue
        try:
            kept_run(record, name, arm, number, fold, job.config, job.pilot.first_runs_commit)
        except StepError:
            continue
        if run_order(record, name) < own:
            raise StepError(
                f"{run.run} is pinned, but {name} of the same fold-run counts and ended"
                ' earlier: the earlier run counts (pilot analysis, section "Runs and pins")'
            )
        later.append(name)
    return later


def pin_runs(job: Job) -> dict[tuple[str, int, int], Kept]:
    """Stage 2: every pin of evaluate.yaml and noref.yaml, its files and its record."""
    kept: dict[tuple[str, int, int], Kept] = {}
    root = job.workspace.root
    for key in sorted(
        job.pilot.runs, key=lambda item: (job.settings.pilot_arms.index(item[0]), *item[1:])
    ):
        kept[key] = pinned_run(
            root, key, job.pilot.runs[key], job.config, job.pilot.first_runs_commit
        )
    later: dict[str, list[str]] = {}
    for key in sorted(job.settings.runs):
        kept[key] = pinned_run(
            root, key, job.settings.runs[key], job.config, job.pilot.first_runs_commit
        )
        found = earlier_rivals(job, kept[key])
        if found:
            later[f"r{key[1]}f{key[2]}"] = found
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
    job.results["later_runs"] = later
    job.save()
    print(
        f"pins: the pilot's 30 runs and the 10 of {NOREF_ARM} match their files and count;"
        f" {sum(map(len, later.values()))} later runs of {NOREF_ARM} reported, not read"
    )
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
        "stream": f'runinfo.item_seed({settings.seed}, "{NOREF_KEYS[0]}", "{NOREF_KEYS[1]}")',
        "resamples": settings.resamples,
        "redraws": redraws,
        "draws_sha256": draws_sha256(counts),
    }
    job.save()
    print(f"draws: {settings.resamples:,} resamples ({redraws} drawn again), seed {settings.seed}")
    return counts


# Stage 4: the scores ---------------------------------------------------------------------------


def read_all_scores(
    job: Job, people: People, kept: Mapping[tuple[str, int, int], Kept]
) -> dict[tuple[str, str], dict[tuple[int, int], pd.Series]]:
    """Stage 4: the zero-shot scores and every run's, by (arm, view), then (round, fold)."""
    views = job.settings.views
    table = load_zeroshot_scores(job.workspace, job.config)
    job.info["inputs"]["zeroshot_scores"] = dict(job.config["zeroshot_scores"])
    labelled = {int(session) for session in people.labels.index}
    scores: dict[tuple[str, str], dict[tuple[int, int], pd.Series]] = {}
    segments: dict[tuple[int, int], dict[str, dict[str, int]]] = {}
    for view in views:
        rows = table.loc[table["view"] == view]
        found = {int(session) for session in rows["session"]}
        if found != labelled:
            raise StepError(
                f"the zero-shot scores of {view} name {len(found - labelled)} participants"
                f" without a label and lack {len(labelled - found)} labelled ones"
            )
        exact = person_scores(table, view)
        for fold in people.folds:
            chosen = {int(session) for session in fold.labels.index}
            segments.setdefault(fold.key, {})[view] = {
                str(segment): int(session)
                for segment, session in zip(rows["segment"], rows["session"], strict=True)
                if int(session) in chosen
            }
            scores.setdefault(("zeroshot", view), {})[fold.key] = exact.reindex(sorted(chosen))
    for (arm, number, fold), run in kept.items():
        found_scores = read_scores(job.workspace.root, run, segments[(number, fold)], labelled)
        for view, values in found_scores.items():
            scores.setdefault((arm, view), {})[(number, fold)] = values
    read = sorted({arm for arm, _ in scores})
    print(
        f"scores: the zero-shot scores and {len(kept)} runs ({', '.join(NAMES[a] for a in read)}),"
        f" each with exactly its test fold's segments of {' and '.join(views)}, every z finite"
    )
    return scores


# Stage 5: the numbers ---------------------------------------------------------------------------


def numbers_of(
    job: Job,
    people: People,
    scores: Mapping[tuple[str, str], Mapping[tuple[int, int], pd.Series]],
    counts: pd.DataFrame,
) -> dict[tuple[str, str], Number]:
    """Every arm's AUROC on each view and the configured differences, paired."""
    arms = (*job.settings.pilot_arms, NOREF_ARM)
    found: dict[tuple[str, str], Number] = {}
    for view in job.settings.views:
        for arm in arms:
            found[(f"auroc_{arm}", view)] = auroc_number(
                arm, view, people.folds, scores[(arm, view)], counts
            )
        for first, second in job.settings.differences:
            number = found[(f"auroc_{first}", view)].minus(found[(f"auroc_{second}", view)])
            found[(number.name, view)] = number
    return found


def gain_alive(kept: Mapping[tuple[str, int, int], Kept]) -> dict[str, Any]:
    """The gain-alive share of the 10 runs of cpg_noref, with check F2's window: not judged."""
    shares, bags, active = [], 0, 0
    window = None
    for key, run in kept.items():
        if key[0] != NOREF_ARM:
            continue
        results = run.record.get("results") or {}
        alive = ((results.get("rules") or {}).get("alive")) or {}
        if not isinstance(alive.get("bags"), int) or not isinstance(alive.get("active"), int):
            raise StepError(f"{run.run}: its run.json does not give its gain-alive counts")
        bags += alive["bags"]
        active += alive["active"]
        if alive.get("share") is not None:
            shares.append(float(alive["share"]))
        resolved = ((run.record.get("config") or {}).get("resolved") or {}).get("rules") or {}
        rule = resolved.get("alive") or {}
        found = (rule.get("min_share"), rule.get("max_share"))
        if window is None:
            window = found
        elif found != window:
            raise StepError("the runs of cpg_noref record different windows of check F2")
    return {
        "pooled": active / bags if bags else None,
        "lowest": min(shares) if shares else None,
        "highest": max(shares) if shares else None,
        "runs": len(shares),
        "f2_window": list(window) if window else None,
    }


def fold_table(job: Job, people: People, numbers: Mapping[tuple[str, str], Number]) -> pd.DataFrame:
    """noref_folds.csv: per round, fold and view, the participants and every number."""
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
            for (name, own_view), number in numbers.items():
                if own_view == view:
                    row[name] = float(number.folds[fold.key])
            rows.append(row)
    return pd.DataFrame(rows)


def reading_table(
    job: Job, numbers: Mapping[tuple[str, str], Number], alive: Mapping[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """noref_reading.csv and its record: D, E and cpg_noref − B0 on x0, and the reading."""
    view, visible = job.settings.reading_view, job.settings.visible
    names = [
        number.name
        for (_, own), number in numbers.items()
        if own == view and number.kind == "difference"
    ]
    means = {name: numbers[(name, view)].mean() for name in names}
    d = means[f"cpg_minus_{NOREF_ARM}"]
    e = means[f"{NOREF_ARM}_minus_b1"]
    statement = noref_reading(d, e, visible)
    bounds = (visible, -visible)
    record: dict[str, Any] = {
        "view": view,
        "visible_at_least": float(visible),
        "differences": {
            name: {
                "mean": float(value),
                "exact": f"{value.numerator}/{value.denominator}",
                "printed": printed(value, bounds),
            }
            for name, value in means.items()
        },
        "statement": statement,
        "gain_alive": dict(alive),
    }
    row: dict[str, Any] = {"view": view, "visible_at_least": float(visible)}
    for name, value in means.items():
        row[name] = float(value)
        row[f"{name}_exact"] = f"{value.numerator}/{value.denominator}"
    row["reading"] = statement
    window = alive.get("f2_window") or [None, None]
    row |= {
        "gain_alive_pooled": alive["pooled"],
        "gain_alive_lowest": alive["lowest"],
        "gain_alive_highest": alive["highest"],
        "f2_window_low": window[0],
        "f2_window_high": window[1],
        "gain_alive_judged": "no: reported only",
    }
    return pd.DataFrame([row]), record


def print_numbers(job: Job, numbers: Mapping[tuple[str, str], Number]) -> None:
    """One line per number and view: the mean, each round's and the 95% interval."""
    for (name, view), number in numbers.items():
        row = summary_row(number, job.settings.levels)
        print(
            f"{name} on {view}: mean {row['mean']:.4f} (rounds {row['round_1']:.4f},"
            f" {row['round_2']:.4f}); 95% interval {row['low_95']:.4f} to {row['high_95']:.4f}"
        )


def write_tables(job: Job, tables: Mapping[str, pd.DataFrame]) -> None:
    """Stage 6a: the tables, each through the writer that refuses identifiers."""
    for name, table in tables.items():
        job.info["outputs"][name] = write_table(table, job.run_dir / name)
    job.save()


def noref_job(state: Progress) -> None:
    """The job: stages 1 to 6."""
    job = start(state)  # 1
    kept = pin_runs(job)  # 2
    people = read_people(job)  # 3
    counts = draw(job, people)
    scores = read_all_scores(job, people, kept)  # 4
    numbers = numbers_of(job, people, scores, counts)  # 5
    alive = gain_alive(kept)
    reading, record = reading_table(job, numbers, alive)
    summary = pd.DataFrame(
        [summary_row(number, job.settings.levels) for number in numbers.values()]
    )
    print_numbers(job, numbers)
    for name, value in record["differences"].items():
        print(f"{name} on {record['view']}: {value['printed']}")
    print(f"reading: {record['statement']}")
    print(
        f"gain-alive share of the {alive['runs']} runs of {NOREF_ARM}: pooled"
        f" {alive['pooled']:.4f}, lowest {alive['lowest']:.4f}, highest {alive['highest']:.4f};"
        f" check F2's window {alive['f2_window']}, not judged"
    )
    job.results["numbers"] = {
        f"{name}@{view}": {
            key: value
            for key, value in summary_row(number, job.settings.levels).items()
            if key not in ("number", "view")
        }
        for (name, view), number in numbers.items()
    }
    job.results["reading"] = record
    write_tables(
        job,
        {
            FOLDS_TABLE: fold_table(job, people, numbers),
            SUMMARY_TABLE: summary,
            READING_TABLE: reading,
        },
    )
    minutes = (time.monotonic() - job.started) / 60
    job.info.update(status="done", finished_utc=utc_now(), minutes=round(minutes, 2))
    job.save()
    print(f"tables: {FOLDS_TABLE}, {SUMMARY_TABLE}, {READING_TABLE} in {job.relative}")
    print(f"done in {minutes:.1f} min")


def main() -> None:
    os.umask(0o077)
    sys.unraisablehook = quiet_unraisable  # a finaliser's message could hold anything
    progress = Progress()
    try:
        noref_job(progress)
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
