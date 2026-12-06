"""Step 3 of the word-free test, the analysis (CPU job): exploratory, outside the pilot.

docs/wordfree_test.md, section "Step 3", fixes it, and configs/wordfree/wordfree.yaml
(step3) its bars. W is the version that step 2's verdict chose. The job reads:
  - the pinned labels, every label checked against its PHQ-8 total
    (evaluation.checked_labels), and the partitions (configs/pilot/data.yaml), and the
    test folds of the rounds read: 1,2, or 1 after --round1-only;
  - the untrained model: on x0 the pinned zero-shot scores, on W
    derived/wordfree/scores-<build>/zeroshot.parquet, checked by the SHA-256 that its
    zeroshot.json lists;
  - the pilot's kept runs of B0, B1 and CPG (configs/pilot/evaluate.yaml): on x0 their
    pinned scores.parquet (followup.pinned_run, then followup.read_scores), on W
    scores-<build>/<run>.parquet, checked by its <run>.json, with no flag;
  - B1 and CPG trained again with W in x2's place (B1-w and CPG-w):
    runs/wordfree/*/run.json of this launch (exploratory.launch); of the done runs of a
    fold-run the one that started first counts and the others are listed; it must have
    passed check F1 (results.rules.f1.passes), and its scores.parquet holds exactly x0 and
    W of its test fold. Each CPG-w run's gain-alive share (check F2) and every run's
    training hours are reported, not read.

Every scores file must hold exactly its test fold's segments of each view, each z finite,
as the pilot analysis reads them. The draws come before any score: 10,000 resamples of
participants within each class, from item_seed(123, "wordfree", "bootstrap"), on both
rounds' folds as the pilot analysis draws for every version, so the draws are the same
whether one or two rounds are read. Each arm's AUROC on x0 and W is the mean of its exact
per-fold AUROCs (followup.auroc_number); a difference is taken fold by fold on the same
participants and the same resamples (Number.minus); each number has each round's mean,
80% and 95% percentile intervals and its standard error. Readings R1 to R4 and the
outcome compare exact means with the bars, both bounds included. If an expected run or
scores file is missing, not done, fails F1 or does not match, no number is read: the table
holds what exists and the outcome says "not read" with the reasons; the job still ends
done (exit 0); it exits 1 only on its own faults and on a broken input of steps 1 and 2 or
of the pilot.

Usage (submitted by scripts/wordfree_submit.sh train, once the scoring and training arrays
have ended):
    python scripts/wordfree_analyse.py <build job> <rounds>        (rounds: 1,2 or 1)

Writes $LBW_WORKSPACE/derived/wordfree/analysis-<job id>/ with
  wordfree.csv  one row per number and view: the fold-runs, the mean and its exact
                fraction, each round's mean, the 80% and 95% intervals, the standard error,
                which rule reads it and the reading
  run.json      the inputs and their SHA-256, the draws, the runs that count and the others,
                the gain-alive shares and training hours of the new runs, the numbers, the
                readings and the outcome (also at the top level, as "outcome")
A job that fails also leaves errors.log there: traceback frames and error types, never a
message. The job prints and records aggregate numbers only: no participant ID and no
number per participant or segment.
"""

import contextlib
import json
import math
import os
import re
import socket
import sys
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from numbers import Rational
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd
from wordfree_common import (
    DATA,
    FOLDER,
    NOTE,
    REPO,
    STUDY,
    Settings,
    Step3Settings,
    built_view_pins,
    check_checkout,
    exploratory_record,
    job_id,
    load_settings,
    read_data_config,
    read_verdict,
    release_note,
    scores_dir,
    verdict_dir,
    whole_id,
)

from listening_beyond_words.clips import (
    load_pinned_labels,
    load_pinned_partitions,
    load_view_manifest,
)
from listening_beyond_words.config import read_settings
from listening_beyond_words.evaluation import (
    EvaluateSettings,
    RunPin,
    checked_labels,
    draw_counts,
    draws_sha256,
    interval,
    person_scores,
    printed,
    standard_error,
)
from listening_beyond_words.followup import (
    Fold,
    Kept,
    Number,
    auroc_number,
    pinned_run,
    read_scores,
)
from listening_beyond_words.partitions import N_FOLDS
from listening_beyond_words.reports import write_table
from listening_beyond_words.runinfo import (
    PACKAGE,
    Progress,
    StepError,
    environment,
    item_seed,
    quiet_unraisable,
    record_failure,
    sha256_file,
    stop_on_sigterm,
    utc_now,
    write_json,
)
from listening_beyond_words.settings import Workspace, get_workspace
from listening_beyond_words.zeroshot import SCORES, load_zeroshot_scores

STEP = "wordfree_analyse"
CONFIG = DATA  # configs/pilot/data.yaml as committed: labels, partitions, zero-shot scores
EVALUATE = REPO / "configs" / "pilot" / "evaluate.yaml"  # the pilot's kept runs
TABLE = "wordfree.csv"
PACKAGES = ("numpy", "pandas", "scipy", "pyarrow", "pyyaml", PACKAGE)
USAGE = "usage: wordfree_analyse.py <build job> <rounds: 1,2 or 1>"
FOLDS = tuple(range(1, N_FOLDS + 1))
ZEROSHOT = "zeroshot"  # the untrained model; also the name of its scores of W
ZEROSHOT_SCORES = "zeroshot"  # scores-<build>/zeroshot.parquet and zeroshot.json
BOOTSTRAP_KEYS = ("wordfree", "bootstrap")  # the draws' stream: item_seed(seed, *keys)
# The training job's folders of this test: runs/wordfree/wordfree-<arm>-r<round>-f<fold>-<time>.
RUN_NAME = re.compile(rf"{STUDY}-(b1|cpg)-r([0-9]+)-f([0-9]+)-[0-9]{{8}}-[0-9]{{6}}")
SHA256 = re.compile(r"[0-9a-f]{64}")
NO_FOLD_RUN = "no fold-run"

# The readings, word for word (docs/wordfree_test.md, step 3, "Readings" and "Outcome").
USES_VOICE = "uses the voice"
NO_VISIBLE_USE = "no visible use of the voice"
ROBUST = "robust without words"
NOT_ROBUST = "not robust without words"
TEACHES = "training with word-free clips teaches the voice"
NO_EFFECT = "no visible effect"
MORE = "the gain makes the model use the voice more"
LESS = "the gain makes the model use the voice less"
BEATS = "beats B0"
WORSE = "worse on normal audio"
NO_DIFFERENCE = "no visible difference"
RED = "Red: CPG-w is worse than B0 on normal audio"
GREEN = "Green: the gain makes the model use the voice"
AMBER = (
    "Amber: training on word-free clips makes the model use the voice; the gain adds nothing"
    " visible"
)
GREY = "Grey: no visible use of the voice, even with word-free clips in training"
ROUND1_ONLY = " (round 1 only)"
REPORTED = "reported, not read"
NOT_READ = "not read"
REPORTED_ONLY = "reported only"


def say(line: str) -> None:
    print(line, flush=True)


def retrained(arm: str) -> str:
    """The analysis's name of an arm trained again with W in x2's place: b1w, cpgw."""
    return f"{arm}w"


ARMS = (ZEROSHOT, "b0", "b1", "cpg", retrained("b1"), retrained("cpg"))


# The readings -------------------------------------------------------------------------------


def _exact(value: Any, what: str) -> Fraction:
    """An exact value for a bar; a float, which may have rounded, is refused."""
    if isinstance(value, bool) or not isinstance(value, Rational):
        raise TypeError(f"{what} must be exact, a Fraction, not {type(value).__name__}")
    return Fraction(value)


def _bars(bars: Step3Settings) -> Step3Settings:
    """The bars of step 3, refused unless the sizes lie above 0 and the AUROC bound in (0, 1)."""
    if not (bars.visible > 0 and bars.worse > 0 and 0 < bars.uses_voice < 1):
        raise ValueError("step 3's bars need sizes above 0 and an AUROC bound between 0 and 1")
    return bars


def r1_arm(auroc: Fraction, bars: Step3Settings) -> str:
    """R1 (and the outcome's Amber): an arm's AUROC on W at least the bar uses the voice."""
    value = _exact(auroc, "an AUROC on W")
    return USES_VOICE if value >= _bars(bars).uses_voice else NO_VISIBLE_USE


def r1_delta(delta: Fraction, bars: Step3Settings) -> str:
    """R1: the pilot's Δ = CPG − B0 on W at least +visible is robust without words."""
    value = _exact(delta, "CPG − B0 on W")
    return ROBUST if value >= _bars(bars).visible else NOT_ROBUST


def r2(difference: Fraction, bars: Step3Settings) -> str:
    """R2: B1-w − B0 on W at least +visible: training with word-free clips teaches the voice."""
    value = _exact(difference, "B1-w − B0 on W")
    return TEACHES if value >= _bars(bars).visible else NO_EFFECT


def r3(difference: Fraction, bars: Step3Settings) -> str:
    """R3: CPG-w − B1-w on W, at least +visible more, at most −visible less, else no effect."""
    value = _exact(difference, "CPG-w − B1-w on W")
    visible = _bars(bars).visible
    if value >= visible:
        return MORE
    if value <= -visible:
        return LESS
    return NO_EFFECT


def r4(difference: Fraction, bars: Step3Settings) -> str:
    """R4: CPG-w − B0 on x0, at least +visible beats B0, at most −worse worse, else neither."""
    value = _exact(difference, "CPG-w − B0 on x0")
    if value >= _bars(bars).visible:
        return BEATS
    if value <= -bars.worse:
        return WORSE
    return NO_DIFFERENCE


def outcome(
    cpgw_b0_x0: Fraction,
    cpgw_b1w_w: Fraction,
    b1w_w: Fraction,
    cpgw_w: Fraction,
    bars: Step3Settings,
    rounds: Sequence[int],
) -> str:
    """The outcome: the first rule that holds of Red, Green, Amber and Grey, compared exactly.

    Args:
        cpgw_b0_x0: CPG-w − B0 on x0.
        cpgw_b1w_w: CPG-w − B1-w on W.
        b1w_w: B1-w's AUROC on W.
        cpgw_w: CPG-w's AUROC on W.
        bars: The bars of step 3.
        rounds: The rounds read; with round 1 only the outcome says so.

    Returns:
        The outcome's name.
    """
    red_value = _exact(cpgw_b0_x0, "CPG-w − B0 on x0")
    green_value = _exact(cpgw_b1w_w, "CPG-w − B1-w on W")
    aurocs = (_exact(b1w_w, "B1-w on W"), _exact(cpgw_w, "CPG-w on W"))
    bars = _bars(bars)
    if red_value <= -bars.worse:
        name = RED
    elif green_value >= bars.visible:
        name = GREEN
    elif any(value >= bars.uses_voice for value in aurocs):
        name = AMBER
    else:
        name = GREY
    return name + (ROUND1_ONLY if tuple(rounds) == (1,) else "")


def parse_rounds(text: str, settings: Settings) -> tuple[int, ...]:
    """The rounds read: both of the settings' rounds ("1,2"), or the first alone ("1")."""
    both = settings.step3.rounds
    allowed = {",".join(map(str, both)): both, str(both[0]): both[:1]}
    if text not in allowed:
        raise StepError(f"{USAGE}: the rounds are {' or '.join(allowed)}, not {text!r}")
    return allowed[text]


# The retrained runs ----------------------------------------------------------------------------


def nested(record: Any, *keys: str) -> Any:
    """The value under ``keys`` in nested JSON objects, or None where a level is missing."""
    for key in keys:
        if not isinstance(record, Mapping):
            return None
        record = record.get(key)
    return record


def canonical(value: Any) -> str:
    """A value as canonical JSON text, so that a pin read from YAML compares with a record."""
    return json.dumps(value, sort_keys=True, default=str)


@dataclass(frozen=True)
class Retrained:
    """A done training run of this launch: its fold-run, folder and record.

    Attributes:
        key: Its fold-run as trained, (arm, round, fold), arm b1 or cpg.
        run: Its folder, relative to the workspace.
        record: Its run.json.
    """

    key: tuple[str, int, int]
    run: str
    record: Mapping[str, Any]

    @property
    def label(self) -> str:
        """Its fold-run as the analysis names it, such as cpgw_r1_f3."""
        arm, round_number, fold = self.key
        return fold_run_label(arm, round_number, fold)


def fold_run_label(arm: str, round_number: int, fold: int) -> str:
    """A retrained fold-run's name in the records, such as b1w_r2_f5."""
    return f"{retrained(arm)}_r{round_number}_f{fold}"


@dataclass
class Selection:
    """The runs of this launch that count, the others, and what keeps the numbers unread.

    Attributes:
        counted: Of each expected fold-run, the done run that started first.
        others: Each other run folder of this launch, or one that never wrote a record,
            with why it does not count.
        other_launches: How many runs of other launches of this test were left aside.
        reasons: What keeps the numbers from being read, by fold-run or folder.
    """

    counted: dict[tuple[str, int, int], Retrained] = field(default_factory=dict)
    others: dict[str, str] = field(default_factory=dict)
    other_launches: int = 0
    reasons: dict[str, str] = field(default_factory=dict)


def select_runs(root: Path, launch: str, arms: Sequence[str], rounds: Collection[int]) -> Selection:
    """Each expected fold-run's retrained run of this launch, read from run.json alone.

    A folder runs/wordfree/wordfree-<arm>-r<round>-f<fold>-<time> with no run.json stopped
    before its record was written, so it never trained: it is listed. A record of a round
    read that cannot be read, or one of this launch that names another fold-run than its
    folder, keeps the numbers unread, since which run counts cannot be told. Records of
    other launches (exploratory.launch) are counted and left aside. Of this launch's done
    runs of a fold-run, the one that started first (started_utc, then the folder's name)
    counts; the later ones, runs that did not finish and runs of a round not read are
    listed.

    Args:
        root: The workspace root.
        launch: The build job's ID, which names the launch.
        arms: The arms trained again: b1 and cpg.
        rounds: The rounds read.

    Returns:
        The selection; a fold-run without a done run is one of its reasons.
    """
    selection = Selection()
    done: dict[tuple[str, int, int], list[Retrained]] = {}
    folder = root / "runs" / STUDY
    found = sorted(folder.glob(f"{STUDY}-*")) if folder.is_dir() else []
    for path in found:
        name = path.name
        match = RUN_NAME.fullmatch(name)
        if not path.is_dir() or match is None or match.group(1) not in arms:
            continue
        key = (str(match.group(1)), int(match.group(2)), int(match.group(3)))
        if not (path / "run.json").is_file():
            selection.others[name] = (
                "no run.json: it stopped before its record was written, so it never trained"
            )
            continue
        try:
            record = json.loads((path / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = None
        if not isinstance(record, dict):
            if key[1] in rounds:
                selection.reasons[name] = (
                    "its run.json cannot be read, so which run of its fold-run counts cannot be"
                    " told"
                )
            else:
                selection.others[name] = f"its run.json cannot be read; round {key[1]} is not read"
            continue
        if nested(record, "exploratory", "launch") != launch:
            selection.other_launches += 1
            continue
        if (
            (record.get("arm"), record.get("round"), record.get("fold")) != key
            or record.get("run_id") != name
            or record.get("step") != "train"
            or record.get("study") != STUDY
            or record.get("timing") is not False
        ):
            selection.reasons[name] = (
                "its run.json is not the training record of the fold-run that its folder names"
            )
            continue
        if key[1] not in rounds:
            selection.others[name] = f"round {key[1]} is not read"
            continue
        if record.get("status") != "done":
            selection.others[name] = (
                f"its run.json says {record.get('status')!r}: it did not finish, so it does not"
                " count"
            )
            continue
        started = record.get("started_utc")
        if not isinstance(started, str) or not started:
            selection.reasons[name] = (
                "its run.json does not say when it started, so it cannot be ordered beside the"
                " other runs of its fold-run"
            )
            continue
        done.setdefault(key, []).append(Retrained(key, f"runs/{STUDY}/{name}", record))
    for arm in arms:
        for round_number in sorted(rounds):
            for fold in FOLDS:
                key = (arm, round_number, fold)
                runs = sorted(
                    done.get(key, []), key=lambda run: (run.record["started_utc"], run.run)
                )
                if not runs:
                    selection.reasons[fold_run_label(*key)] = (
                        f"no done run of {arm} with the chosen version, round {round_number},"
                        f" fold {fold}, in this launch"
                    )
                    continue
                selection.counted[key] = runs[0]
                for later in runs[1:]:
                    selection.others[PurePosixPath(later.run).name] = (
                        f"a later done run of its fold-run: {PurePosixPath(runs[0].run).name}"
                        " started first and counts"
                    )
    return selection


def run_problems(run: Retrained, config: Mapping[str, Any], chosen: str) -> list[str]:
    """What keeps a counted run from being read: anything but a clean run of its arm file
    with W in x2's place that passed check F1, made from the pinned labels and partitions
    and listing its scores."""
    record = run.record
    arm = run.key[0]
    problems = []
    if nested(record, "exploratory", "chosen") != chosen:
        problems.append(f"it did not train with {chosen} in x2's place")
    file = nested(record, "config", "file")
    if not isinstance(file, str) or PurePosixPath(file).parts[-3:] != (
        "configs",
        "pilot",
        f"{arm}.yaml",
    ):
        problems.append(f"it did not run the arm file configs/pilot/{arm}.yaml")
    git = record.get("git")
    if (
        record.get("allow_dirty") is not False
        or not isinstance(git, Mapping)
        or git.get("dirty") is not False
    ):
        problems.append(
            "it ran with --allow-dirty or from a checkout with uncommitted changes, or its"
            " run.json does not say"
        )
    passes = nested(record, "results", "rules", "f1", "passes")
    if passes is not True:
        problems.append(
            "it fails check F1" if passes is False else "its run.json does not say that F1 passed"
        )
    for name in ("labels", "partitions"):
        if canonical(nested(record, "inputs", name)) != canonical(config.get(name)):
            problems.append(f"it was made from other {name} than data.yaml pins")
    listed = nested(record, "outputs", SCORES)
    if not isinstance(listed, str) or not SHA256.fullmatch(listed):
        problems.append(f"its run.json lists no {SCORES}")
    return problems


def run_facts(run: Retrained) -> dict[str, Any]:
    """A counted run's training hours and, for CPG-w, its gain-alive share: reported only."""
    results = run.record.get("results")
    hours = nested(results, "hours", "training")
    known = isinstance(hours, int | float) and not isinstance(hours, bool)
    facts: dict[str, Any] = {
        "run": run.run,
        "training_hours": float(hours) if known and math.isfinite(hours) else None,
    }
    if run.key[0] == "cpg":
        alive = nested(results, "rules", "alive")
        counts = [nested(alive, name) for name in ("active", "bags")]
        if all(isinstance(value, int) and not isinstance(value, bool) for value in counts):
            facts["gain_alive"] = {
                "share": nested(alive, "share"),
                "active": counts[0],
                "bags": counts[1],
                "f2_passes": nested(alive, "f2_passes"),
            }
        else:
            facts["gain_alive"] = "not recorded"
    return facts


# The scores files of this test -------------------------------------------------------------------


def listed(folder: str, sha256: str) -> Kept:
    """A folder of a scores file and the file's listed SHA-256, as followup.read_scores reads.

    read_scores reads a file of a run folder against a SHA-256; a scores file of this test
    is handed to it that way, so that it gets the same checks as the pilot's runs.
    """
    return Kept(("listed", 0, 0), RunPin(folder, sha256, sha256), {}, "listed by its record")


def record_problems(
    record: Mapping[str, Any], launch: str, chosen: str, tolerance: float, run: str | None
) -> list[str]:
    """What keeps the record of a scores file of this test from being read.

    A record counts only if it says all that scripts/wordfree_score.py writes: status done,
    no flagged part and no z that is not finite, an x0 check whose largest gap is a finite
    number within the tolerance, the chosen version as its view, this launch
    (exploratory.launch) and, for a pilot run's file (``run`` given), that run. A key that
    is missing is a problem, as a wrong value is.
    """
    problems = []
    status = record.get("status")
    if status != "done":
        problems.append(f"it says {status!r}, not 'done'")
    for key in ("watch_flagged", "non_finite"):
        if key not in record:
            problems.append(f"it does not record {key}")
            continue
        value = record[key]
        if value:
            count = len(value) if isinstance(value, list | dict) else value
            problems.append(f"{key} is {count}")
    gap = nested(record, "x0_check", "largest_gap")
    if (
        isinstance(gap, bool)
        or not isinstance(gap, int | float)
        or not math.isfinite(gap)
        or gap > tolerance
    ):
        problems.append(f"its x0 check found a gap above {tolerance:g}, or none")
    if run is not None and record.get("run") != run:
        problems.append(f"it names another run than {run}, or none")
    if record.get("view") != chosen:
        problems.append(f"it holds another view than {chosen}, or names none")
    if nested(record, "exploratory", "launch") != launch:
        problems.append("it belongs to another launch, or names none")
    return problems


def read_listed(
    workspace: Workspace,
    launch: str,
    chosen: str,
    tolerance: float,
    name: str,
    segments: Mapping[str, Mapping[str, int]],
    labelled: Collection[int],
    run: str | None = None,
) -> tuple[dict[str, pd.Series], str]:
    """A scores file of this test, scores-<build>/<name>.parquet, by its record <name>.json.

    The record must list the file's SHA-256 (scores_sha256) and say all that a done record
    of this launch, version and run says (``record_problems``); the file must hold exactly
    the segments given of each view, each z finite (followup.read_scores).

    Returns:
        Each participant's exact score by view, and the file's SHA-256.

    Raises:
        StepError: If any of this does not hold; the message names files and counts.
    """
    folder = scores_dir(workspace, launch)
    relative = folder.relative_to(workspace.root).as_posix()
    path = folder / f"{name}.json"
    if not path.is_file():
        raise StepError(f"{relative}/{name}.json is missing: not scored")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = None
    if not isinstance(record, dict):
        raise StepError(f"{relative}/{name}.json cannot be read as a JSON object")
    sha256 = record.get("scores_sha256")
    if not isinstance(sha256, str) or not SHA256.fullmatch(sha256):
        raise StepError(f"{relative}/{name}.json lists no SHA-256 of its scores (scores_sha256)")
    problems = record_problems(record, launch, chosen, tolerance, run)
    if problems:
        raise StepError(f"{relative}/{name}.json: {'; '.join(problems)}")
    if not (folder / f"{name}.parquet").is_file():
        raise StepError(f"{relative}/{name}.parquet is missing")
    found = read_scores(
        workspace.root, listed(relative, sha256), segments, labelled, f"{name}.parquet", sha256
    )
    return found, sha256


# The job ----------------------------------------------------------------------------------------


@dataclass
class Job:
    """The analysis being made: its launch, rounds, settings, inputs, folder and record."""

    job: str
    build: str
    rounds: tuple[int, ...]
    chosen: str
    settings: Settings
    workspace: Workspace
    config: dict[str, Any]
    pilot: EvaluateSettings
    run_dir: Path
    info: dict[str, Any]
    started: float

    def save(self) -> None:
        """Write run.json as it stands."""
        write_json(self.run_dir / "run.json", self.info)

    @property
    def inputs(self) -> dict[str, Any]:
        return self.info["inputs"]

    @property
    def results(self) -> dict[str, Any]:
        return self.info["results"]

    @property
    def relative(self) -> str:
        """The run folder, relative to the workspace."""
        return self.run_dir.relative_to(self.workspace.root).as_posix()


def shown(path: Path) -> str:
    """A config file as run.json names it: relative to the checkout where it lies there."""
    resolved = path.resolve()
    return str(resolved.relative_to(REPO)) if resolved.is_relative_to(REPO) else str(path)


def start(state: Progress, argv: Sequence[str]) -> Job:
    """Refuse to run outside a clean checkout of the test's branch or without a chosen version;
    then the folder and run.json (running)."""
    stop_on_sigterm()
    started = time.monotonic()
    if len(argv) != 2:
        raise StepError(USAGE)
    build = whole_id(argv[0], "the build job")
    job = job_id()
    settings = load_settings()
    rounds = parse_rounds(argv[1], settings)
    git = check_checkout(settings)
    workspace = get_workspace()
    verdict = read_verdict(workspace, build, settings)
    chosen = str(verdict["chosen"])
    content, evaluate_sha256 = read_settings(EVALUATE)
    pilot = EvaluateSettings.from_config(content)
    arms = settings.step3.scored_pilot_arms
    wanted = {(arm, number, fold) for arm in arms for number in rounds for fold in FOLDS}
    pinned = len(wanted & set(pilot.runs))
    if pinned != len(wanted):
        raise StepError(
            f"evaluate.yaml pins {pinned} of the {len(wanted)} kept runs of"
            f" {', '.join(arms)} in round(s) {', '.join(map(str, rounds))} that step 3 scores"
        )
    config = read_data_config(CONFIG)
    run_dir = workspace.derived / FOLDER / f"analysis-{job}"
    run_dir.mkdir(parents=True, exist_ok=False)
    state.run_dir = run_dir
    machine = environment(PACKAGES)
    verdict_path = verdict_dir(workspace, build) / "verdict.json"
    info: dict[str, Any] = {
        "run_id": run_dir.name,
        "step": STEP,
        "status": "running",
        "started_utc": utc_now(),
        "launch": build,
        "rounds": list(rounds),
        "chosen": chosen,
        "git": git,
        "release": release_note(git),
        "data_config": {"file": shown(CONFIG), "sha256": sha256_file(CONFIG)},
        "evaluate_config": {"file": shown(EVALUATE), "sha256": evaluate_sha256},
        "slurm": {
            "job_id": job,
            "node": socket.gethostname(),
            "cpu": machine["cpu"],
            "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        },
        "seeds": {},
        "inputs": {
            "verdict": {
                "file": verdict_path.relative_to(workspace.root).as_posix(),
                "sha256": sha256_file(verdict_path),
                "outcome": verdict.get("outcome"),
            }
        },
        "environment": machine,
        "results": {},
        "outputs": {},
        "exploratory": exploratory_record(
            STEP, git, build, settings, chosen=chosen, rounds=list(rounds)
        ),
    }
    state.info = info
    run = Job(
        job, build, rounds, chosen, settings, workspace, config, pilot, run_dir, info, started
    )
    run.save()
    say(NOTE)
    say(
        f"the analysis of launch {build}: version {chosen} in x2's place, round(s)"
        f" {', '.join(map(str, rounds))}; commit {str(git.get('commit'))[:12]} on"
        f" {git.get('branch')}; job {job} on {socket.gethostname()}"
    )
    return run


@dataclass(frozen=True)
class People:
    """The labelled participants, the partitions and the test folds of the rounds read."""

    labels: pd.Series
    partitions: pd.DataFrame
    folds: list[Fold]

    @property
    def labelled(self) -> set[int]:
        return {int(session) for session in self.labels.index}


def fold_sessions(partitions: pd.DataFrame, number: int, fold: int) -> list[int]:
    chosen = partitions[(partitions["round"] == number) & (partitions["fold"] == fold)]
    return sorted(int(session) for session in chosen["session"])


def read_people(job: Job) -> People:
    """The labels with their PHQ-8 totals, checked, the partitions and the test folds."""
    try:
        table = load_pinned_labels(job.workspace, job.config, phq8_total=True)
        partitions = load_pinned_partitions(job.workspace, job.config)
    except ValueError as error:
        # Only the checks of clips.py raise a plain ValueError, with a message of rules and
        # counts; a reader's own error is named by its type.
        reason = str(error) if type(error) is ValueError else type(error).__name__
        raise StepError(f"the pinned labels and partitions do not hold: {reason}") from None
    labels, _ = checked_labels(table)
    folds = [
        Fold(number, fold, labels.reindex(fold_sessions(partitions, number, fold)).astype("int64"))
        for number in job.rounds
        for fold in FOLDS
    ]
    job.inputs.update(labels=dict(job.config["labels"]), partitions=dict(job.config["partitions"]))
    job.results["counts"] = {
        "participants": len(labels),
        "positives": int(labels.sum()),
        "negatives": int(len(labels) - labels.sum()),
        "fold_runs": len(folds),
    }
    job.save()
    return People(labels, partitions, folds)


def draw(job: Job, people: People) -> pd.DataFrame:
    """The bootstrap's draws, from the labels and both rounds' partitions alone."""
    step3 = job.settings.step3
    rng = np.random.default_rng(item_seed(step3.bootstrap_seed, *BOOTSTRAP_KEYS))
    counts, redraws = draw_counts(people.labels, people.partitions, rng, step3.resamples)
    keys = ", ".join(f'"{key}"' for key in BOOTSTRAP_KEYS)
    job.info["seeds"]["bootstrap"] = {
        "seed": step3.bootstrap_seed,
        "stream": f"runinfo.item_seed({step3.bootstrap_seed}, {keys})",
        "resamples": step3.resamples,
        "redraws": redraws,
        "draws_sha256": draws_sha256(counts),
        "folds": "both rounds' test folds, as the pilot analysis draws for every version",
    }
    job.save()
    say(
        f"draws: {step3.resamples:,} resamples ({redraws} drawn again), seed {step3.bootstrap_seed}"
    )
    return counts


def part(pairs: Mapping[str, int], fold: Fold) -> dict[str, int]:
    """The segments of a fold's participants, with their session."""
    chosen = {int(session) for session in fold.labels.index}
    return {segment: session for segment, session in pairs.items() if session in chosen}


def pairs_of(rows: pd.DataFrame) -> dict[str, int]:
    """Each row's segment with its session."""
    return {
        str(segment): int(session)
        for segment, session in zip(rows["segment"], rows["session"], strict=True)
    }


@dataclass
class Scores:
    """Each arm's participants' exact scores by view and fold-run, and what keeps them unread."""

    by_arm: dict[tuple[str, str], dict[tuple[int, int], pd.Series]] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)
    rows: dict[str, int] = field(default_factory=dict)  # score rows read on W, by arm

    def add(self, arm: str, view: str, key: tuple[int, int], values: pd.Series) -> None:
        self.by_arm.setdefault((arm, view), {})[key] = values


def read_pinned(
    job: Job, people: People
) -> tuple[dict[str, dict[str, int]], dict[tuple[str, int, int], Kept], Scores]:
    """The inputs fixed before step 3: the zero-shot scores, W's clips and the pilot's runs.

    Any fault here refuses the job: these inputs come from the pilot and from steps 1 and 2.
    """
    root = job.workspace.root
    chosen = job.chosen
    labelled = people.labelled
    table = load_zeroshot_scores(job.workspace, job.config)
    job.inputs["zeroshot_scores"] = dict(job.config["zeroshot_scores"])
    segments: dict[str, dict[str, int]] = {}
    for view in ("x0", "rev"):
        segments[view] = pairs_of(table.loc[table["view"] == view])
        found = set(segments[view].values())
        if found != labelled:
            raise StepError(
                f"the pinned zero-shot scores of {view} name {len(found - labelled)} participants"
                f" without a label and lack {len(labelled - found)} labelled ones"
            )
    pins = built_view_pins(job.workspace, job.build, [chosen])
    manifest = load_view_manifest(job.workspace, {"view_runs": pins}, chosen)
    segments[chosen] = pairs_of(manifest)
    if len(segments[chosen]) != len(manifest) or segments[chosen] != segments["x0"]:
        extra = len(set(segments[chosen]) - set(segments["x0"]))
        missing = len(set(segments["x0"]) - set(segments[chosen]))
        raise StepError(
            f"the clips of {chosen} ({pins[chosen]['run']}) do not hold the segments of x0 with"
            f" their sessions, once each: {extra} others, {missing} missing"
        )
    job.inputs["view"] = {chosen: pins[chosen]}
    scores = Scores()
    exact = person_scores(table, "x0")
    for fold in people.folds:
        scores.add(ZEROSHOT, "x0", fold.key, exact.reindex(list(fold.labels.index)))
    kept: dict[tuple[str, int, int], Kept] = {}
    for arm in job.settings.step3.scored_pilot_arms:
        for fold in people.folds:
            key = (arm, *fold.key)
            run = pinned_run(
                root, key, job.pilot.runs[key], job.config, job.pilot.first_runs_commit
            )
            kept[key] = run
            wanted = {view: part(segments[view], fold) for view in ("x0", "rev")}
            scores.add(arm, "x0", fold.key, read_scores(root, run, wanted, labelled)["x0"])
    job.inputs["pilot_runs"] = {
        f"{arm}_r{number}_f{fold}": {
            "run": run.run,
            "scores_sha256": run.pin.scores_sha256,
            "record_sha256": run.pin.record_sha256,
            "counts_by": run.counts_by,
        }
        for (arm, number, fold), run in kept.items()
    }
    job.save()
    say(
        f"inputs: the pinned zero-shot scores, the clips of {chosen} (the segments of x0) and"
        f" the pilot's {len(kept)} kept runs of {', '.join(job.settings.step3.scored_pilot_arms)},"
        " each with exactly its test fold's segments, every z finite"
    )
    return segments, kept, scores


def read_step3(
    job: Job,
    people: People,
    segments: Mapping[str, Mapping[str, int]],
    kept: Mapping[tuple[str, int, int], Kept],
    scores: Scores,
) -> Selection:
    """Step 3's outputs: the scores of W and the retrained runs; a fault is a reason, not a stop."""
    root = job.workspace.root
    chosen = job.chosen
    labelled = people.labelled
    tolerance = job.settings.step3.check_tolerance
    folds = {fold.key: fold for fold in people.folds}
    files: dict[str, str] = {}
    try:
        found, sha256 = read_listed(
            job.workspace,
            job.build,
            chosen,
            tolerance,
            ZEROSHOT_SCORES,
            {chosen: segments[chosen]},
            labelled,
        )
    except StepError as error:
        scores.reasons[ZEROSHOT_SCORES] = str(error)
    else:
        files[f"{ZEROSHOT_SCORES}.parquet"] = sha256
        scores.rows[ZEROSHOT] = len(segments[chosen])
        for fold in people.folds:
            scores.add(ZEROSHOT, chosen, fold.key, found[chosen].reindex(list(fold.labels.index)))
    for (arm, number, fold_number), run in kept.items():
        name = PurePosixPath(run.run).name
        fold = folds[(number, fold_number)]
        wanted = {chosen: part(segments[chosen], fold)}
        try:
            found, sha256 = read_listed(
                job.workspace, job.build, chosen, tolerance, name, wanted, labelled, run.run
            )
        except StepError as error:
            scores.reasons[name] = str(error)
            continue
        files[f"{name}.parquet"] = sha256
        scores.rows[arm] = scores.rows.get(arm, 0) + len(wanted[chosen])
        scores.add(arm, chosen, fold.key, found[chosen])
    selection = select_runs(root, job.build, job.settings.step3.arms, job.rounds)
    scores.reasons.update(selection.reasons)
    runs: dict[str, dict[str, Any]] = {}
    for key, trained in selection.counted.items():
        fold = folds[key[1:]]
        problems = run_problems(trained, job.config, job.chosen)
        if problems:
            scores.reasons[trained.label] = f"{trained.run}: {'; '.join(problems)}"
            continue
        sha256 = str(nested(trained.record, "outputs", SCORES))
        wanted = {view: part(segments[view], fold) for view in ("x0", chosen)}
        if not (root / trained.run / SCORES).is_file():
            scores.reasons[trained.label] = f"{trained.run}: its {SCORES} is missing"
            continue
        try:
            found = read_scores(root, listed(trained.run, sha256), wanted, labelled, SCORES, sha256)
        except StepError as error:
            scores.reasons[trained.label] = str(error)
            continue
        name = retrained(key[0])
        scores.rows[name] = scores.rows.get(name, 0) + len(wanted[chosen])
        for view in ("x0", chosen):
            scores.add(name, view, fold.key, found[view])
        runs[trained.label] = {
            "run": trained.run,
            "record_sha256": sha256_file(root / trained.run / "run.json"),
            "scores_sha256": sha256,
        }
    job.inputs["scores"] = {
        "folder": scores_dir(job.workspace, job.build).relative_to(root).as_posix(),
        "files": files,
    }
    job.inputs["retrained_runs"] = runs
    job.results["runs"] = {
        "counted": len(selection.counted),
        "others": dict(selection.others),
        "other_launches": selection.other_launches,
    }
    job.save()
    expected = len(job.settings.step3.arms) * len(people.folds)
    say(
        f"step 3: {len(files)} scores files of {chosen} read of"
        f" {1 + len(kept)} expected; {len(runs)} retrained runs read of {expected} expected;"
        f" {len(selection.others)} other runs of this launch listed, not read;"
        f" {selection.other_launches} runs of other launches left aside"
    )
    for name, why in selection.others.items():
        say(f"  {name}: {why}")
    return selection


# The numbers -------------------------------------------------------------------------------------


def restricted(number: Number, keys: Sequence[tuple[int, int]]) -> Number:
    """A number on some of its fold-runs only, in this order."""
    order = list(number.folds)
    columns = [order.index(key) for key in keys]
    return Number(
        number.name,
        number.kind,
        number.view,
        {key: number.folds[key] for key in keys},
        number.resampled[:, columns],
    )


def paired(first: Number, second: Number) -> Number | None:
    """First minus second on the fold-runs that both have, paired; None if they share none."""
    keys = [key for key in first.folds if key in second.folds]
    if not keys:
        return None
    return restricted(first, keys).minus(restricted(second, keys))


def differences(chosen: str) -> list[tuple[str, str, str, str]]:
    """The differences, first minus second, with their view and what reads them."""
    return [
        ("cpg", "b0", chosen, "R1"),
        ("b1w", "b0", chosen, "R2"),
        ("cpgw", "b1w", chosen, "R3 and the outcome (Green)"),
        ("cpgw", "b0", "x0", "R4 and the outcome (Red)"),
        ("cpgw", "cpg", "x0", REPORTED_ONLY),
        ("cpgw", "cpg", chosen, REPORTED_ONLY),
        ("b1w", "b1", "x0", REPORTED_ONLY),
        ("b1w", "b1", chosen, REPORTED_ONLY),
        ("cpgw", "b0", chosen, REPORTED_ONLY),
        ("b1w", "b0", "x0", REPORTED_ONLY),
    ]


def read_by(name: str, view: str, chosen: str) -> str:
    """Which rule reads a number, or that it is reported only."""
    if view == chosen and name in ("auroc_b0", "auroc_b1", "auroc_cpg"):
        return "R1"
    if view == chosen and name in ("auroc_b1w", "auroc_cpgw"):
        return "the outcome (Amber)"
    for first, second, own, rule in differences(chosen):
        if (name, view) == (f"{first}_minus_{second}", own):
            return rule
    return REPORTED_ONLY


def numbers_of(
    job: Job,
    people: People,
    scores: Mapping[tuple[str, str], Mapping[tuple[int, int], pd.Series]],
    counts: pd.DataFrame,
) -> dict[tuple[str, str], Number]:
    """Each arm's AUROC on x0 and W on the fold-runs it has, and the paired differences."""
    found: dict[tuple[str, str], Number] = {}
    for arm in ARMS:
        for view in ("x0", job.chosen):
            have = scores.get((arm, view)) or {}
            folds = [fold for fold in people.folds if fold.key in have]
            if folds:
                found[(f"auroc_{arm}", view)] = auroc_number(arm, view, folds, have, counts)
    for first, second, view, _ in differences(job.chosen):
        one, two = found.get((f"auroc_{first}", view)), found.get((f"auroc_{second}", view))
        number = paired(one, two) if one is not None and two is not None else None
        if number is not None:
            found[(number.name, view)] = number
    return found


def table_row(number: Number, rounds: Sequence[int], levels: Sequence[float]) -> dict[str, Any]:
    """A number's row: its fold-runs, mean, each round's mean, intervals and standard error."""
    mean = number.mean()
    row: dict[str, Any] = {
        "number": number.name,
        "view": number.view,
        "kind": number.kind,
        "fold_runs": len(number.folds),
        "mean": float(mean),
        "mean_exact": f"{mean.numerator}/{mean.denominator}",
    }
    for round_number in rounds:
        present = any(key[0] == round_number for key in number.folds)
        row[f"round_{round_number}"] = (
            float(number.mean((round_number,))) if present else NO_FOLD_RUN
        )
    means = number.means()
    for level in levels:
        low, high = interval(means, level)
        row[f"low_{level * 100:g}"] = low
        row[f"high_{level * 100:g}"] = high
    row["se"] = standard_error(means)
    return row


def read_numbers(
    job: Job, numbers: Mapping[tuple[str, str], Number]
) -> tuple[dict[tuple[str, str], tuple[str, tuple[Fraction, ...]]], str]:
    """The readings R1 to R4 with the bounds each is read against, and the outcome."""
    bars = job.settings.step3
    chosen = job.chosen

    def mean(name: str, view: str) -> Fraction:
        return numbers[(name, view)].mean()

    voice = (bars.uses_voice,)
    found: dict[tuple[str, str], tuple[str, tuple[Fraction, ...]]] = {}
    for arm in (*bars.scored_pilot_arms, "b1w", "cpgw"):
        found[(f"auroc_{arm}", chosen)] = (r1_arm(mean(f"auroc_{arm}", chosen), bars), voice)
    found[("cpg_minus_b0", chosen)] = (
        r1_delta(mean("cpg_minus_b0", chosen), bars),
        (bars.visible,),
    )
    found[("b1w_minus_b0", chosen)] = (r2(mean("b1w_minus_b0", chosen), bars), (bars.visible,))
    found[("cpgw_minus_b1w", chosen)] = (
        r3(mean("cpgw_minus_b1w", chosen), bars),
        (bars.visible, -bars.visible),
    )
    found[("cpgw_minus_b0", "x0")] = (
        r4(mean("cpgw_minus_b0", "x0"), bars),
        (bars.visible, -bars.worse),
    )
    name = outcome(
        mean("cpgw_minus_b0", "x0"),
        mean("cpgw_minus_b1w", chosen),
        mean("auroc_b1w", chosen),
        mean("auroc_cpgw", chosen),
        bars,
        job.rounds,
    )
    return found, name


def problems_text(count: int) -> str:
    return f"{count} problem{'' if count == 1 else 's'} with step 3's runs or scores"


def not_read(reasons: Mapping[str, str]) -> str:
    """The outcome when a check before reading fails: the count and the first reason."""
    first = next(iter(reasons.values()))
    return (
        f"not read: {problems_text(len(reasons))} (all in run.json, results.reasons); the"
        f" first: {first}"
    )


def cell(value: Any) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def number_line(
    row: Mapping[str, Any], rounds: Sequence[int], levels: Sequence[float], mean: str
) -> str:
    """One number's log line: the mean, each round's, the intervals, the SE and the reading."""
    parts = ", ".join(f"round {number} {cell(row[f'round_{number}'])}" for number in rounds)
    ends = "; ".join(
        f"{level * 100:g}% {row[f'low_{level * 100:g}']:.4f} to {row[f'high_{level * 100:g}']:.4f}"
        for level in levels
    )
    rule = row["read_by"]
    reading = row["reading"] if rule == REPORTED_ONLY else f"{rule}: {row['reading']}"
    return (
        f"{row['number']} on {row['view']}: mean {mean} ({parts}; {row['fold_runs']} fold-runs);"
        f" {ends}; SE {row['se']:.4f}; {reading}"
    )


def facts_of(selection: Selection) -> dict[str, Any]:
    """The counted runs' training hours and the CPG-w runs' gain-alive shares: reported only."""
    runs = {run.label: run_facts(run) for run in selection.counted.values()}
    hours = [fact["training_hours"] for fact in runs.values() if fact["training_hours"] is not None]
    alive = [
        fact["gain_alive"] for fact in runs.values() if isinstance(fact.get("gain_alive"), Mapping)
    ]
    active = sum(item["active"] for item in alive)
    bags = sum(item["bags"] for item in alive)
    return {
        "runs": runs,
        "training_hours": {
            "runs": len(hours),
            "total": float(math.fsum(hours)),
            "mean": float(math.fsum(hours) / len(hours)) if hours else None,
            "lowest": min(hours) if hours else None,
            "highest": max(hours) if hours else None,
        },
        "gain_alive_pooled": {
            "runs": len(alive),
            "active": active,
            "bags": bags,
            "share": float(Fraction(active, bags)) if bags else None,
            "judged": "no: reported only (check F2 is reported, not read)",
        },
    }


def print_facts(facts: Mapping[str, Any]) -> None:
    for label, fact in facts["runs"].items():
        hours = fact["training_hours"]
        line = f"{label}: training part {'not recorded' if hours is None else f'{hours:.3f} h'}"
        alive = fact.get("gain_alive")
        if isinstance(alive, Mapping):
            share = alive["share"]
            verdict = {True: "passes", False: "fails"}.get(alive["f2_passes"], "not recorded")
            line += (
                f"; gain-alive share {'none' if share is None else f'{share:.4f}'}"
                f" ({alive['active']} of {alive['bags']} bags), F2 {verdict} as the run read it"
            )
        elif alive is not None:
            line += "; gain-alive share not recorded"
        say(line)
    hours = facts["training_hours"]
    pooled = facts["gain_alive_pooled"]
    if hours["runs"]:
        say(
            f"training: {hours['runs']} runs, {hours['total']:.2f} hours in all (mean"
            f" {hours['mean']:.3f}, lowest {hours['lowest']:.3f}, highest {hours['highest']:.3f})"
        )
    if pooled["share"] is not None:
        say(
            f"gain-alive share of the {pooled['runs']} CPG-w runs, pooled: {pooled['share']:.4f}"
            f" ({pooled['active']} of {pooled['bags']} bags); reported, not read"
        )


def finish(
    job: Job,
    people: People,
    scores: Scores,
    selection: Selection,
    numbers: Mapping[tuple[str, str], Number],
) -> None:
    """The readings if every check passed, the table, run.json (done) and the log."""
    complete = not scores.reasons
    levels = job.settings.step3.levels
    if complete:
        wanted = [(f"auroc_{arm}", view) for arm in ARMS for view in ("x0", job.chosen)] + [
            (f"{first}_minus_{second}", view) for first, second, view, _ in differences(job.chosen)
        ]
        short = [
            key
            for key in wanted
            if key not in numbers or len(numbers[key].folds) != len(people.folds)
        ]
        if short:
            raise StepError(
                f"{len(short)} numbers lack fold-runs although every check passed: a fault of"
                " this job"
            )
        readings, name = read_numbers(job, numbers)
    else:
        readings, name = {}, not_read(scores.reasons)
    rows = []
    for (number_name, view), number in numbers.items():
        row = table_row(number, job.rounds, levels)
        row["read_by"] = read_by(number_name, view, job.chosen)
        reading = readings.get((number_name, view))
        row["reading"] = reading[0] if reading else (REPORTED if complete else NOT_READ)
        mean = printed(number.mean(), reading[1]) if reading else f"{row['mean']:.4f}"
        say(number_line(row, job.rounds, levels, mean))
        rows.append(row)
    columns = [
        "number",
        "view",
        "kind",
        "read_by",
        "fold_runs",
        "mean",
        "mean_exact",
        *(f"round_{number}" for number in job.rounds),
        *(f"{end}_{level * 100:g}" for level in levels for end in ("low", "high")),
        "se",
        "reading",
    ]
    job.info["outputs"][TABLE] = write_table(
        pd.DataFrame(rows, columns=columns), job.run_dir / TABLE
    )
    facts = facts_of(selection)
    print_facts(facts)
    job.results["retrained"] = facts
    job.results["score_rows"] = dict(scores.rows)
    job.results["numbers"] = {
        f"{row['number']}@{row['view']}": {
            key: value for key, value in row.items() if key not in ("number", "view")
        }
        for row in rows
    }
    job.results["readings"] = {
        f"{number_name}@{view}": statement
        for (number_name, view), (statement, _) in readings.items()
    }
    job.results["reasons"] = dict(scores.reasons)
    job.results["outcome"] = name
    minutes = (time.monotonic() - job.started) / 60
    job.info.update(outcome=name, status="done", finished_utc=utc_now(), minutes=round(minutes, 2))
    job.save()
    if not complete:
        say(f"no number is read: {problems_text(len(scores.reasons))}")
        for key, reason in scores.reasons.items():
            say(f"  {key}: {reason}")
    say(f"outcome: {name}")
    say(f"table {TABLE} in {job.relative}; done in {minutes:.1f} min")


def analyse(state: Progress, argv: Sequence[str]) -> None:
    """The job: guards, participants and draws, the inputs, step 3's outputs, the numbers."""
    job = start(state, argv)
    people = read_people(job)
    counts = draw(job, people)
    segments, kept, scores = read_pinned(job, people)
    selection = read_step3(job, people, segments, kept, scores)
    numbers = numbers_of(job, people, scores.by_arm, counts)
    finish(job, people, scores, selection, numbers)


def main() -> None:
    os.umask(0o077)
    sys.unraisablehook = quiet_unraisable  # a finaliser's message could hold anything
    progress = Progress()
    try:
        analyse(progress, sys.argv[1:])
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
