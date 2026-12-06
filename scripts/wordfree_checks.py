"""Step 2 of the word-free test, an exploratory test outside the pilot: the checks and the verdict.

The rules are in docs/wordfree_test.md and the settings in configs/wordfree/wordfree.yaml.
scripts/wordfree_submit.sh submits each command as a Slurm job:

  wordcheck <build>        (GPU) the pilot's word check, scripts/check_views.py --views, on
                           the versions that the build job <build> made: Whisper large-v3 and
                           wav2vec2 read its pinned sample of 943 segments, the five leakage
                           classifiers score what they read, and check F4's rule judges each
  voice <build> <version>  (CPU) the voice model, scripts/fit_voice_model.py with
                           configs/pilot/voice_model.yaml, its folds and draws, on the clips
                           of one version
  verdict <build> <word-check job> <voice job of each version, in the settings' order>
                           (CPU) the bars of step 2 on every version, and the choice

The pilot's two jobs run unchanged, with their own guards, but for what this script sets
before they start: the data config that they read, written for the job
(derived/wordfree/configs/data-<job>.yaml: the pilot's data.yaml with the versions' pins
added); the block ``exploratory`` in their run.json, which also records the version of the
code that the environment holds beside the branch's own (a line warns if they differ); and,
for the voice model, the version that it measures in place of x0, its own folder and step,
the branch's state in place of the release guard (the branch has no release tag), this
test's way back when its time guard stops it, and no band and no reading, which the
follow-up page fixes for x0 only. The bar of step 2 on the voice model's rows is recorded
in its run.json (results.reading.wordfree_voice) as exact fractions. Outputs:
  derived/wordcheck/run-<job>/                       the word check (its own layout)
  derived/wordfree/voice_model_<version>/run-<job>/  the voice model on one version
  derived/wordfree/verdict-<build>/                  verdict.json, once every input is done;
                                                     else incomplete-<job>.json; and each
                                                     verdict job's run-<job>/ (run.json and
                                                     verdict.csv)
Every job prints aggregate numbers only. The verdict ends 0 when no version passes, and
when an input is missing or failed: then the verdict is "incomplete" and says how to finish
it (docs/wordfree_test.md, section "If a job fails"), and a later verdict job of the launch
may write verdict.json. It fails only on its own faults, such as a word check whose own
verdicts disagree with the bars of the settings.
"""

import contextlib
import json
import math
import os
import re
import sys
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
from wordfree_common import (
    NOTE,
    REPO,
    Settings,
    built_view_pins,
    check_checkout,
    exploratory_record,
    job_id,
    load_settings,
    release_note,
    verdict_dir,
    view_run,
    voice_folder,
    voice_run,
    whole_id,
    wordcheck_run,
    write_data_config,
)

from listening_beyond_words.reports import write_table
from listening_beyond_words.runinfo import (
    Progress,
    StepError,
    installed_version,
    quiet_unraisable,
    record_failure,
    sha256_file,
    utc_now,
    write_json,
)
from listening_beyond_words.settings import Workspace, get_workspace
from listening_beyond_words.wordcheck import FAIL, PASS, RECOGNISERS

WORDCHECK_STEP = "wordfree_wordcheck"  # the step that the word check's block "exploratory" names
VOICE_STEP = "wordfree_voice_model"  # the voice model's step, in its run.json and its block
VERDICT_STEP = "wordfree_verdict"
CHECK_VIEWS_STEP = "check_views"  # the word check's own step (scripts/check_views.py, STEP)
VIEWS_MODE = "views"  # the word check's mode of named views (scripts/check_views.py, VIEWS)
VERDICT_FILE = "verdict.json"  # the complete verdict, once per launch
INCOMPLETE_FILE = "incomplete-{job}.json"  # a verdict that misses an input, one per verdict job
TABLE = "verdict.csv"
NOT_READ = "not read: exploratory, on {version}"
NO_READING = "no reading: the page fixes its reading for x0 only"
NOT_AVAILABLE = "not available"
STEP3 = "bash scripts/wordfree_submit.sh train"
IF_A_JOB_FAILS = 'docs/wordfree_test.md, section "If a job fails"'
# The voice model's time guard ends its reason with this, then gives the pilot's advice.
STOPS_NOW = ": the job stops now"
TOO_LITTLE_TIME = "the voice model's time guard leaves too little time"  # if it says no reason
LONGER_LIMIT = "--partition=medium --time=20:00:00"  # the pilot's voice model's longer limit
USAGE = (
    "usage: wordfree_checks.py wordcheck <build job> | voice <build job> <version> | verdict"
    " <build job> <word-check job> <voice job of each version, in the settings' order>"
)
EXACT = re.compile(r"-?[0-9]+/[0-9]+")  # a fraction as the voice model writes it: p/q


def relative(workspace: Workspace, path: Path) -> str:
    """A path in the workspace, as run.json records it."""
    return path.relative_to(workspace.root).as_posix()


def marked_start(
    original: Callable[[Progress], Any], record: Mapping[str, Any], line: str
) -> Callable[[Progress], Any]:
    """A pilot job's stage 1, then the block ``exploratory`` in its run.json and a line in its log."""

    def start(state: Progress) -> Any:
        run = original(state)
        run.info["exploratory"] = dict(record)
        run.save()
        print(line)
        return run

    return start


def code_versions() -> dict[str, str]:
    """The version of the code that the environment holds, and this branch's (pyproject.toml).

    The jobs run this checkout's code (wordfree_common puts its src/ first), in the
    environment of the main clone, which may be built again at another release while the
    test runs; the packages around the code are then that release's. A line warns of it, and
    the block ``exploratory`` records both versions; nothing is refused.
    """
    with (REPO / "pyproject.toml").open("rb") as handle:
        branch = str(tomllib.load(handle)["project"]["version"])
    installed = installed_version()
    if installed != branch:
        print(
            f"warning: the environment holds version {installed} of the code, not this branch's"
            f" {branch} (pyproject.toml): the code runs from this checkout, but the packages"
            " around it are those of the environment"
        )
    return {"installed": installed, "branch": branch}


# The word check -------------------------------------------------------------------------------


def prepare_word_check(
    module: ModuleType,
    workspace: Workspace,
    settings: Settings,
    git: Mapping[str, Any],
    build: str,
    job: str,
) -> Path:
    """Set scripts/check_views.py on the versions of a build; return the data config it reads.

    The word check then runs as in the pilot, in its mode of named views: its guards, its
    public guard, its sample, its classifiers and its verdict of check F4 on each version.
    """
    names = list(settings.names)
    pins = built_view_pins(workspace, build, names)
    package = code_versions()
    path, _ = write_data_config(workspace, job, pins)
    record = exploratory_record(
        WORDCHECK_STEP,
        git,
        build,
        settings,
        versions=names,
        data_config=relative(workspace, path),
        package=package,
    )
    line = f"word-free test, launch {build}: the word check of {', '.join(names)}; {NOTE}"
    module.CONFIG = path
    module.start = marked_start(module.start, record, line)
    sys.argv = ["check_views.py", "--views", *names]
    return path


def word_check(args: Sequence[str]) -> Callable[[], None]:
    """The command ``wordcheck <build>``: the pilot's word check, set and ready to run."""
    if len(args) != 1:
        raise StepError(USAGE)
    build = whole_id(args[0], "the build job")
    settings = load_settings()
    job = job_id()
    git = check_checkout(settings)
    workspace = get_workspace()
    import check_views  # the pilot's word check, from this checkout (wordfree_common's paths)

    prepare_word_check(check_views, workspace, settings, git, build, job)
    return check_views.main


# The voice model ------------------------------------------------------------------------------


def voice_record(rows: Sequence[Any], settings: Settings) -> dict[str, Any]:
    """Step 2's bar on the voice model's rows: each row's exact mean, and whether one reaches it.

    The rows are those of scripts/fit_voice_model.py (``Row``), whose ``mean()`` is the exact
    mean AUROC over the 10 fold-runs; they are found by name.
    """
    by_name = {str(row.name): row for row in rows}
    missing = [name for name in settings.voice_rows if name not in by_name]
    if missing:
        raise StepError(f"the voice model fitted no row {', '.join(missing)}")
    means: dict[str, Fraction] = {}
    for name in settings.voice_rows:
        mean = by_name[name].mean()
        if not isinstance(mean, Fraction):
            raise StepError(f"the voice model's mean of {name} is not an exact fraction")
        means[name] = mean
    record: dict[str, Any] = {
        name: {"mean": float(mean), "exact": f"{mean.numerator}/{mean.denominator}"}
        for name, mean in means.items()
    }
    record["min_auroc"] = float(settings.min_voice_auroc)
    record["keeps_voice"] = max(means.values()) >= settings.min_voice_auroc
    return record


def voice_reading(
    original: Callable[[Any, Sequence[Any]], dict[str, Any]],
    reads: Sequence[str],
    version: str,
    settings: Settings,
) -> Callable[[Any, Sequence[Any]], dict[str, Any]]:
    """The voice model's ``read_rows`` with no band and no reading, and step 2's bar beside them."""

    def read_rows(job: Any, rows: Sequence[Any]) -> dict[str, Any]:
        found = original(job, rows)
        for name in reads:
            found[name]["band"] = NOT_READ.format(version=version)
        found["statement"] = NO_READING
        record = voice_record(rows, settings)
        found["wordfree_voice"] = record
        means = ", ".join(f"{name} {record[name]['mean']:.4f}" for name in settings.voice_rows)
        kept = "keeps the voice" if record["keeps_voice"] else "does not keep the voice"
        print(
            f"word-free test, {version}: mean AUROC {means}; the bar of step 2 is"
            f" {record['min_auroc']:.4f} on either row: {version} {kept}"
        )
        return found

    return read_rows


def branch_guard(checkout: Mapping[str, Any]) -> Callable[[Mapping[str, Any], str, str, str], str]:
    """In place of the release guard: the test runs from its branch, which has no release tag."""
    note = release_note(checkout)

    def release_guard(git: Mapping[str, Any], installed: str, what: str, source: str) -> str:
        if git.get("commit") != checkout.get("commit"):
            raise StepError("the checkout moved after this job checked it: submit the job again")
        return note

    return release_guard


def time_guard(
    original: Callable[[Any, int, int, float], None], build: str, version: str
) -> Callable[[Any, int, int, float], None]:
    """The voice model's time guard, with this test's way back when it stops the job.

    Its own advice runs the pilot's voice model on x0 again. Here the version's voice job
    goes again with a longer limit, then a new verdict job with its new ID
    (docs/wordfree_test.md, section "If a job fails").
    """

    def check_time(job: Any, done: int, total: int, clip_seconds: float) -> None:
        reason = None
        try:
            original(job, done, total, clip_seconds)
        except StepError as error:  # its reason is kept, its advice replaced
            head, stops, _ = str(error).partition(STOPS_NOW)
            reason = head if stops and head else TOO_LITTLE_TIME
        if reason is not None:  # raised here, so that nothing chains to the guard's error
            raise StepError(
                f"{reason}{STOPS_NOW}. Submit this version's voice job again with a longer"
                f" limit, then a new verdict job with its new ID ({IF_A_JOB_FAILS}):"
                f" scripts/slurm/submit.sh {LONGER_LIMIT} wordfree_voice {build} {version}"
            )

    return check_time


def prepare_voice_model(
    module: ModuleType,
    workspace: Workspace,
    settings: Settings,
    git: Mapping[str, Any],
    build: str,
    job: str,
    version: str,
) -> Path:
    """Set scripts/fit_voice_model.py on one version of a build; return the data config it reads."""
    pins = built_view_pins(workspace, build, [version])
    package = code_versions()
    path, _ = write_data_config(workspace, job, pins)
    record = exploratory_record(
        VOICE_STEP,
        git,
        build,
        settings,
        version=version,
        data_config=relative(workspace, path),
        package=package,
    )
    line = f"word-free test, launch {build}: the voice model on {version}; {NOTE}"
    module.CONFIG = path
    module.VIEW = version
    module.FOLDER = voice_folder(version)
    module.STEP = VOICE_STEP
    module.release_guard = branch_guard(git)
    module.check_time = time_guard(module.check_time, build, version)
    module.start = marked_start(module.start, record, line)
    module.read_rows = voice_reading(module.read_rows, tuple(module.READ), version, settings)
    sys.argv = ["fit_voice_model.py"]
    return path


def voice(args: Sequence[str]) -> Callable[[], None]:
    """The command ``voice <build> <version>``: the voice model, set and ready to run."""
    if len(args) != 2:
        raise StepError(USAGE)
    build = whole_id(args[0], "the build job")
    settings = load_settings()
    version = settings.version(args[1]).name
    job = job_id()
    git = check_checkout(settings)
    workspace = get_workspace()
    import fit_voice_model  # the pilot's voice model, from this checkout (wordfree_common's paths)

    prepare_voice_model(fit_voice_model, workspace, settings, git, build, job, version)
    return fit_voice_model.main


# The verdict: reading the inputs -------------------------------------------------------------


def finished(
    workspace: Workspace, run: str, what: str
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """A run's run.json if it says done, and what the verdict records of the run.

    A run that is missing or did not finish is no fault of the verdict: the record says
    why, and the verdict is incomplete.
    """
    path = workspace.root / run / "run.json"
    if not path.is_file():
        return None, {"run": run, "status": "missing", "reason": f"{what} has no run.json ({run})"}
    info = json.loads(path.read_text(encoding="utf-8"))
    status = info.get("status")
    record: dict[str, Any] = {"run": run, "status": status, "run_json_sha256": sha256_file(path)}
    if status != "done":
        record["reason"] = f"{what} did not finish: its run.json says {status!r} ({run})"
        return None, record
    return info, record


def check_exploratory(
    info: Mapping[str, Any], step: str, build: str, settings: Settings, what: str
) -> Mapping[str, Any]:
    """A run's block ``exploratory``: the step, the launch and the settings of this verdict."""
    block = info.get("exploratory")
    if not isinstance(block, Mapping) or block.get("step") != step:
        raise StepError(f"{what} is not a run of {step} of the word-free test")
    if block.get("launch") != build:
        raise StepError(f"{what} belongs to launch {block.get('launch')}, not to launch {build}")
    if (block.get("settings") or {}).get("sha256") != settings.sha256:
        raise StepError(f"{what} ran under other settings than configs/wordfree/wordfree.yaml")
    return block


def per_recogniser(values: Any, what: str) -> dict[str, float]:
    """One finite number for each ASR system."""
    if not isinstance(values, Mapping) or set(values) != set(RECOGNISERS):
        raise StepError(f"{what} needs one number for each of {', '.join(RECOGNISERS)}")
    found: dict[str, float] = {}
    for name in RECOGNISERS:
        value = values[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise StepError(f"{what} ({name}) is not a finite number")
        found[name] = float(value)
    return found


def bound(value: Any) -> Fraction | None:
    """A bound that a run records, as the exact decimal it stands for; None if it is no number."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return Fraction(str(value))


def fraction_of(text: Any) -> Fraction | None:
    """An exact fraction written as p/q; None if the text is no such fraction."""
    if not isinstance(text, str) or not EXACT.fullmatch(text):
        return None
    numerator, denominator = (int(part) for part in text.split("/"))
    return Fraction(numerator, denominator) if denominator else None


@dataclass(frozen=True)
class Words:
    """What the word check found for one version: WER and leakage by ASR system, its verdict."""

    wer: dict[str, float]
    leakage: dict[str, float]
    verdict: str


@dataclass(frozen=True)
class Voice:
    """What the voice model found for one version: each row's exact mean, and its own bar."""

    means: dict[str, Fraction]
    kept: bool

    @property
    def best(self) -> Fraction:
        """The higher of the rows' means, which the choice reads."""
        return max(self.means.values())


def word_check_numbers(
    info: Mapping[str, Any],
    settings: Settings,
    build: str,
    pins: Mapping[str, Mapping[str, str]] | None,
) -> dict[str, Words]:
    """Each version's numbers from the word check's run.json, checked against its own record."""
    names = list(settings.names)
    what = "the word check"
    if info.get("step") != CHECK_VIEWS_STEP or info.get("mode") != {
        "name": VIEWS_MODE,
        "views": names,
    }:
        raise StepError(
            f"{what} is not scripts/check_views.py --views {' '.join(names)}, in this order"
        )
    check_exploratory(info, WORDCHECK_STEP, build, settings, what)
    if pins is not None:
        expected = {
            name: {"file": pins[name]["run"], "sha256": pins[name]["sha256"]} for name in names
        }
        if (info.get("inputs") or {}).get("views") != expected:
            raise StepError(f"{what} read other clips than those of build job {build}")
    verdicts = info.get("verdicts") or {}
    results = info.get("results") or {}
    wers = results.get("wer") or {}
    leakages = results.get("leakage") or {}
    found: dict[str, Words] = {}
    for name in names:
        f4 = verdicts.get(name)
        if not isinstance(f4, Mapping) or f4.get("view") != name:
            raise StepError(f"{what} gives no verdict of check F4 on {name}")
        wer = per_recogniser(f4.get("wer"), f"{what}: the WER of {name}")
        leakage = per_recogniser(f4.get("leakage"), f"{what}: the leakage AUROC of {name}")
        means = {
            recogniser: entry.get("mean") if isinstance(entry, Mapping) else None
            for recogniser, entry in (leakages.get(name) or {}).items()
        }
        if (
            per_recogniser(wers.get(name), f"{what}: the results' WER of {name}") != wer
            or per_recogniser(means, f"{what}: the results' leakage of {name}") != leakage
        ):
            raise StepError(f"{what}: its verdict on {name} and its results hold other numbers")
        if (
            bound(f4.get("min_wer")) != settings.min_wer
            or bound(f4.get("max_leakage_auroc")) != settings.max_leakage_auroc
        ):
            raise StepError(
                f"{what} judged {name} with other bounds than the settings'"
                f" ({float(settings.min_wer)} and {float(settings.max_leakage_auroc)})"
            )
        found[name] = Words(wer, leakage, str(f4.get("verdict")))
    return found


def voice_numbers(
    info: Mapping[str, Any],
    settings: Settings,
    build: str,
    version: str,
    pin: Mapping[str, str] | None,
) -> Voice:
    """One version's numbers from its voice model's run.json, checked against its own record."""
    what = f"the voice model of {version}"
    if info.get("step") != VOICE_STEP:
        raise StepError(f"{what} is not a run of {VOICE_STEP}")
    block = check_exploratory(info, VOICE_STEP, build, settings, what)
    if block.get("version") != version:
        raise StepError(f"{what} measured another version: {block.get('version')!r}")
    if pin is not None and (info.get("inputs") or {}).get("clips") != {version: dict(pin)}:
        raise StepError(f"{what} read other clips than those of build job {build}")
    reading = (info.get("results") or {}).get("reading") or {}
    record = reading.get("wordfree_voice")
    if not isinstance(record, Mapping):
        raise StepError(f"{what} records no bar of step 2 (results.reading.wordfree_voice)")
    means: dict[str, Fraction] = {}
    for row in settings.voice_rows:
        entry = record.get(row)
        exact = fraction_of(entry.get("exact")) if isinstance(entry, Mapping) else None
        if exact is None or not isinstance(entry, Mapping) or entry.get("mean") != float(exact):
            raise StepError(f"{what} records no exact mean of {row}")
        own = reading.get(row)
        if isinstance(own, Mapping) and own.get("exact") != entry.get("exact"):
            raise StepError(f"{what} records two different means of {row}")
        means[row] = exact
    kept = record.get("keeps_voice")
    if not isinstance(kept, bool):
        raise StepError(f"{what} records no answer to the bar of step 2")
    return Voice(means, kept)


# The verdict: judging --------------------------------------------------------------------------


@dataclass
class Step2:
    """The verdict: what was read, each version's numbers and bars, the choice and the outcome.

    ``complete`` is False when an input is missing or did not finish: the verdict is then
    incomplete, and chooses nothing.
    """

    inputs: dict[str, Any]
    versions: dict[str, dict[str, Any]]
    chosen: str | None
    outcome: str
    complete: bool


def judge_version(
    name: str, words: Words | None, voice: Voice | None, settings: Settings
) -> dict[str, Any]:
    """One version's bars, on what exists of its numbers; ``passes`` needs both checks."""
    found: dict[str, Any] = {
        "wer": None,
        "leakage": None,
        "words_hidden": None,
        "word_check_verdict": None,
        **dict.fromkeys(settings.voice_rows),
        "voice_mean": None,
        "voice_kept": None,
        "passes": None,
        "failed": [],
    }
    failed: list[str] = []
    if words is not None:
        missed = [
            f"{recogniser} WER"
            for recogniser in RECOGNISERS
            if Fraction(words.wer[recogniser]) < settings.min_wer
        ]
        missed += [
            f"{recogniser} leakage"
            for recogniser in RECOGNISERS
            if Fraction(words.leakage[recogniser]) > settings.max_leakage_auroc
        ]
        expected = FAIL if missed else PASS
        if words.verdict != expected:
            raise StepError(
                f"the word check judged {name} {words.verdict}, but the bars of the settings give"
                f" {expected}: a fault, so no verdict is given"
            )
        found.update(
            wer=dict(words.wer),
            leakage=dict(words.leakage),
            words_hidden=not missed,
            word_check_verdict=words.verdict,
        )
        failed += missed
    if voice is not None:
        kept = voice.best >= settings.min_voice_auroc
        if kept is not voice.kept:
            raise StepError(
                f"the voice model of {name} recorded another answer to the bar of step 2 than"
                " its means give: a fault, so no verdict is given"
            )
        for row, mean in voice.means.items():
            found[row] = {"mean": float(mean), "exact": f"{mean.numerator}/{mean.denominator}"}
        found.update(voice_mean=float(voice.best), voice_kept=kept)
        if not kept:
            failed.append("voice")
    if words is not None and voice is not None:
        found["passes"] = not failed
    found["failed"] = failed
    return found


def judge_step2(
    workspace: Workspace,
    settings: Settings,
    build: str,
    checked: str,
    voice_jobs: Mapping[str, str],
) -> Step2:
    """Read every input of step 2, judge each version and choose (docs/wordfree_test.md, step 2)."""
    names = settings.names
    reasons: list[str] = []
    inputs: dict[str, Any] = {"builds": {}, "word_check": {}, "voice": {}}
    for name in names:
        info, record = finished(workspace, view_run(name, build), f"the clips of {name}")
        inputs["builds"][name] = record
        if info is None:
            reasons.append(record["reason"])
    pins = None if reasons else built_view_pins(workspace, build, names)
    for name, pin in (pins or {}).items():
        inputs["builds"][name]["manifest_sha256"] = pin["sha256"]
    info, record = finished(workspace, wordcheck_run(checked), f"the word check (job {checked})")
    inputs["word_check"] = record
    words: dict[str, Words] = {}
    if info is None:
        reasons.append(record["reason"])
    else:
        words = word_check_numbers(info, settings, build, pins)
    voices: dict[str, Voice] = {}
    for name in names:
        job = voice_jobs[name]
        info, record = finished(
            workspace, voice_run(name, job), f"the voice model of {name} (job {job})"
        )
        inputs["voice"][name] = record
        if info is None:
            reasons.append(record["reason"])
        else:
            voices[name] = voice_numbers(info, settings, build, name, (pins or {}).get(name))
    versions = {
        name: judge_version(name, words.get(name), voices.get(name), settings) for name in names
    }
    if reasons:
        return Step2(inputs, versions, None, "incomplete: " + "; ".join(reasons), complete=False)
    passing = [name for name in names if versions[name]["passes"]]
    chosen: str | None = None
    for name in passing:  # in the settings' order: a tie goes to the earlier version
        if chosen is None or voices[name].best > voices[chosen].best:
            chosen = name
    if chosen is None:
        outcome = "no version passes: " + "; ".join(
            f"{name} fails {', '.join(versions[name]['failed'])}" for name in names
        )
    else:
        outcome = (
            f"{chosen} chosen: {len(passing)} of {len(names)} versions pass"
            f" ({', '.join(passing)}), and {chosen} has the highest voice mean,"
            f" {float(voices[chosen].best):.4f}"
        )
    return Step2(inputs, versions, chosen, outcome, complete=True)


# The verdict: writing -----------------------------------------------------------------------------


def cell(value: Any) -> Any:
    """A cell of verdict.csv: a value that does not exist is written as text."""
    return NOT_AVAILABLE if value is None else value


def verdict_table(step2: Step2, settings: Settings) -> pd.DataFrame:
    """verdict.csv: one row per version, in the settings' order."""
    rows = []
    for name in settings.names:
        found = step2.versions[name]
        row: dict[str, Any] = {"version": name}
        for kind in ("wer", "leakage"):
            for recogniser in RECOGNISERS:
                row[f"{kind}_{recogniser}"] = cell((found[kind] or {}).get(recogniser))
        row["words_hidden"] = cell(found["words_hidden"])
        row["word_check_verdict"] = cell(found["word_check_verdict"])
        for voice_row in settings.voice_rows:
            row[voice_row] = cell((found[voice_row] or {}).get("mean"))
            row[f"{voice_row}_exact"] = cell((found[voice_row] or {}).get("exact"))
        row["voice_mean"] = cell(found["voice_mean"])
        row["voice_kept"] = cell(found["voice_kept"])
        row["passes"] = cell(found["passes"])
        row["chosen"] = name == step2.chosen
        row["failed"] = ", ".join(found["failed"]) or "none"
        rows.append(row)
    return pd.DataFrame(rows)


def shown(value: Any) -> str:
    """A number of the printed table, at 4 decimals; a yes or no; n/a where it does not exist."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return f"{value:.4f}"


def print_verdict(
    step2: Step2, settings: Settings, build: str, checked: str, voice_jobs: Mapping[str, str]
) -> None:
    """The short table of step 2, the outcome and, if a version was chosen, step 3's command."""
    jobs = ", ".join(f"{name} {job}" for name, job in voice_jobs.items())
    print(f"step 2 of launch {build}: the word check, job {checked}; the voice model, jobs {jobs}")
    print(
        f"bars: each ASR system's WER at least {float(settings.min_wer):.4f} and leakage AUROC at"
        f" most {float(settings.max_leakage_auroc):.4f}; {' or '.join(settings.voice_rows)} at"
        f" least {float(settings.min_voice_auroc):.4f}; compared exactly, shown at 4 decimals"
    )
    first, second = settings.voice_rows
    print(
        f"{'version':<8} {'WER whisper':>11} {'WER wav2vec2':>12} {'leak whisper':>12}"
        f" {'leak wav2vec2':>13} {'hidden':>6} {first:>9} {second:>12} {'kept':>4} {'passes':>6}"
    )
    for name in settings.names:
        found = step2.versions[name]
        wer, leakage = found["wer"] or {}, found["leakage"] or {}
        print(
            f"{name:<8} {shown(wer.get('whisper')):>11} {shown(wer.get('wav2vec2')):>12}"
            f" {shown(leakage.get('whisper')):>12} {shown(leakage.get('wav2vec2')):>13}"
            f" {shown(found['words_hidden']):>6} {shown((found[first] or {}).get('mean')):>9}"
            f" {shown((found[second] or {}).get('mean')):>12} {shown(found['voice_kept']):>4}"
            f" {shown(found['passes']):>6}"
        )
    print(f"outcome: {step2.outcome}")
    if step2.chosen is not None:
        print(f"step 3 runs on {step2.chosen}: {STEP3} --launch {build}")
    elif step2.complete:
        print("step 3 does not run")
    else:
        print("step 3 does not run yet: the verdict is incomplete")
        for line in recovery(step2, settings, build, checked, voice_jobs):
            print(line)


def recovery(
    step2: Step2, settings: Settings, build: str, checked: str, voice_jobs: Mapping[str, str]
) -> list[str]:
    """How an incomplete verdict is finished, by hand (docs/wordfree_test.md, "If a job fails").

    Each job of step 2 that did not finish is submitted again with the same job file and
    arguments, then a new verdict job with the new IDs. Clips that did not finish need a
    new launch: the build job's ID names every output of the launch.
    """
    inputs = step2.inputs
    unbuilt = [name for name in settings.names if inputs["builds"][name]["status"] != "done"]
    if unbuilt:
        return [
            f"the clips of {', '.join(unbuilt)} did not finish, so no job of launch {build} can"
            f" read them: launch steps 1 and 2 again, bash scripts/wordfree_submit.sh checks"
            f" ({IF_A_JOB_FAILS})"
        ]
    again: list[str] = []
    word = checked
    if inputs["word_check"]["status"] != "done":
        again.append(f"scripts/slurm/submit.sh wordfree_wordcheck {build}")
        word = "<new word-check job>"
    voices: list[str] = []
    for name in settings.names:
        if inputs["voice"][name]["status"] == "done":
            voices.append(voice_jobs[name])
        else:
            again.append(f"scripts/slurm/submit.sh wordfree_voice {build} {name}")
            voices.append(f"<new voice job of {name}>")
    return [
        f"to finish it ({IF_A_JOB_FAILS}): submit each job that did not finish again, with the"
        " same job file and arguments (a voice job that its time guard stopped also gets"
        f" {LONGER_LIMIT}); each gets a new ID:",
        *(f"  {line}" for line in again),
        "then a new verdict job, with the new IDs in place of the old ones:",
        "  scripts/slurm/submit.sh --dependency=afterany:<new IDs, joined by :>"
        f" wordfree_verdict {build} {word} {' '.join(voices)}",
    ]


def write_verdict(
    workspace: Workspace,
    settings: Settings,
    git: Mapping[str, Any],
    build: str,
    checked: str,
    voice_jobs: Mapping[str, str],
    job: str,
    progress: Progress,
) -> Step2:
    """Judge step 2 and write its verdict in derived/wordfree/verdict-<build>/.

    Each verdict job keeps its run.json and its verdict.csv in its own run-<job>/ there. A
    complete verdict, with a chosen version or none, is verdict.json, written once per
    launch: a verdict job refuses if it exists. A verdict that misses an input (missing or
    not finished) is incomplete-<job>.json, with the same fields, so that a later verdict
    job of the launch, after the job that failed ran again, may still write verdict.json.
    """
    clock = time.monotonic()
    folder = verdict_dir(workspace, build)
    final = folder / VERDICT_FILE
    if final.exists():
        raise StepError(
            f"the verdict of launch {build} exists already ({relative(workspace, final)}): a"
            " verdict is written once"
        )
    run_dir = folder / f"run-{job}"
    try:
        run_dir.mkdir(parents=True)
    except FileExistsError:
        raise StepError(
            f"verdict job {job} has written {relative(workspace, run_dir)} already"
        ) from None
    progress.run_dir = run_dir
    block = exploratory_record(
        VERDICT_STEP, git, build, settings, word_check_job=checked, voice_jobs=dict(voice_jobs)
    )
    info: dict[str, Any] = {
        "step": VERDICT_STEP,
        "status": "running",
        "started_utc": utc_now(),
        "launch": build,
        "job": job,
        "git": dict(git),
        "settings_sha256": settings.sha256,
        "exploratory": block,
        "inputs": {},
    }
    progress.info = info
    write_json(run_dir / "run.json", info)
    step2 = judge_step2(workspace, settings, build, checked, voice_jobs)
    info["inputs"] = step2.inputs
    outputs = {TABLE: write_table(verdict_table(step2, settings), run_dir / TABLE)}
    path = final if step2.complete else folder / INCOMPLETE_FILE.format(job=job)
    if path.exists():  # a verdict job of this launch wrote it while this one ran
        raise StepError(
            f"the verdict of launch {build} exists already ({relative(workspace, path)}): a"
            " verdict is written once"
        )
    write_json(
        path,
        {
            "status": "done",
            "step": VERDICT_STEP,
            "launch": build,
            "settings_sha256": settings.sha256,
            "exploratory": block,
            "inputs": step2.inputs,
            "versions": step2.versions,
            "chosen": step2.chosen,
            "outcome": step2.outcome,
            "job": job,
            "finished_utc": utc_now(),
        },
    )
    info.update(
        status="done",
        finished_utc=utc_now(),
        minutes=round((time.monotonic() - clock) / 60, 2),
        chosen=step2.chosen,
        outcome=step2.outcome,
        complete=step2.complete,
        verdict={"file": relative(workspace, path), "sha256": sha256_file(path)},
        outputs=outputs,
    )
    write_json(run_dir / "run.json", info)
    print_verdict(step2, settings, build, checked, voice_jobs)
    print(f"verdict: {relative(workspace, path)}")
    return step2


def verdict(args: Sequence[str], progress: Progress) -> None:
    """The command ``verdict <build> <word-check job> <voice jobs>``."""
    settings = load_settings()
    names = settings.names
    if len(args) != 2 + len(names):
        raise StepError(
            f"{USAGE}: the verdict needs the build job, the word-check job and one voice job for"
            f" each of the {len(names)} versions ({', '.join(names)}): {len(args)} arguments"
            f" given, not {2 + len(names)}"
        )
    build = whole_id(args[0], "the build job")
    checked = whole_id(args[1], "the word-check job")
    voice_jobs = {
        name: whole_id(value, f"the voice job of {name}")
        for name, value in zip(names, args[2:], strict=True)
    }
    job = job_id()
    git = check_checkout(settings)
    workspace = get_workspace()
    write_verdict(workspace, settings, git, build, checked, voice_jobs, job, progress)


# The job ----------------------------------------------------------------------------------------


def command(args: Sequence[str], progress: Progress) -> Callable[[], None] | None:
    """Run a command, or set up the pilot's job that it runs and return that job's main."""
    name, rest = (args[0], args[1:]) if args else ("", [])
    if name == "wordcheck":
        return word_check(rest)
    if name == "voice":
        return voice(rest)
    if name == "verdict":
        verdict(rest, progress)
        return None
    raise StepError(USAGE)


def main() -> None:
    os.umask(0o077)
    sys.unraisablehook = quiet_unraisable  # a finaliser's message could hold a word
    progress = Progress()
    error: BaseException | None = None
    handed: Callable[[], None] | None = None
    try:
        handed = command(sys.argv[1:], progress)
    except BaseException as caught:
        error = caught  # reported below, outside this clause, so that nothing chains to it
    if error is None:
        if handed is not None:
            handed()  # the pilot's job: it records and reports its own failure, then exits 1
        return
    with contextlib.suppress(BaseException):  # nothing here may print the error's message
        failure = record_failure(error, progress)
        print(failure.line)
        if failure.frames is not None:  # no errors.log holds them: frames and types only
            print(failure.frames, end="", file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
