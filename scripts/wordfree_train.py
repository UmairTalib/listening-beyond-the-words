"""Step 3 of the word-free test, exploratory: the chosen version's cache, its check, and training.

The word-free test is an exploratory test outside the pilot (docs/wordfree_test.md, settings in
configs/wordfree/wordfree.yaml). Step 2's verdict (scripts/wordfree_checks.py verdict) chose a
clip version W. This script runs the pilot's own jobs on W, unchanged, by setting their module
globals, as scripts/explore_voice_model_x2.py runs the voice model on x2:

  cache <build job>
      scripts/build_caches.py --view W: Voxtral's frozen encoder on every clip of W, stored as
      the pilot's caches are (cache/W/run-<job>/).
  verify <build job> <cache job>
      scripts/build_caches.py --verify cache/W/run-<cache job>: the pilot's check of a cache,
      a sample computed again from the audio and compared byte for byte, then the language
      model watched on the longest clips (derived/cache_check/run-<job>/).
  train <build job> <cache job> <verify job> <rounds>
      scripts/train.py --config configs/pilot/<arm>.yaml --round R --fold F, for the array
      task in SLURM_ARRAY_TASK_ID: task t trains train_tasks(rounds)[t], B1 then CPG, each
      round, folds 1 to 5 (20 tasks for rounds 1,2; 10 for round 1).

Each job first reads the verdict of its launch (the build job's ID) and writes its own data
config, the pilot's data.yaml with W's pins added (wordfree_common.write_data_config); every
pin of the pilot stays as it is.

B1-w and CPG-w train exactly as the pilot's B1 and CPG (configs/pilot/b1.yaml and cpg.yaml,
unchanged: the same seeds, bags, start and statistics of each fold-run), with W's cache in
x2's place, so that the loss is CE(x0) + 0.25 CE(x1) + 0.5 CE(W), plus the gain for CPG.
Each run scores its test fold on x0 and W, not on x0 and rev, and writes
runs/wordfree/wordfree-<arm>-r<round>-f<fold>-<time>/. Only these globals of train.py change:
  CONFIG               the job's data config
  check_config_folder  configs/pilot/b1.yaml or cpg.yaml of this checkout only; the study is
                       "wordfree", so the pilot's first-run, rules and F5 bookkeeping
                       (earlier_readings, RULES_FOLD_RUN) never reads or counts these runs
  release_guard        no release tag: the branch and its commit (wordfree_common.release_note)
  pinned_cache         asked for x2, it gives W's pinned cache under the name x2
  read_pins            W's cache also under its own name, which the scoring reads
  start                the scored views x0 and W; the block "exploratory" in run.json, which
                       names them (scoring_views; config.resolved keeps the arm file's rev)
  rules_lines          one log line names this study instead of the second pilot
A run of the study "wordfree" gets check F1 on every run and F2 on every CPG run
(train.rule_readings); no allowed rule and no F5 is read. Its run.json records F1 in
results.rules.f1.passes, the gain-alive share in results.rules.alive.share, F2 (CPG) in
results.rules.alive.f2_passes and the hours in results.hours.

The jobs print aggregate numbers only; per-segment scores stay in the workspace.
Submitted by scripts/wordfree_submit.sh train, with the job files
scripts/slurm/wordfree_cache.sbatch (cache, verify) and scripts/slurm/wordfree_train.sbatch.
"""

import contextlib
import dataclasses
import importlib
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

# wordfree_common before the package: it puts this checkout's src/ and scripts/ first on sys.path.
from wordfree_common import (
    NOTE,
    REPO,
    STUDY,
    Settings,
    StepError,
    built_cache_pin,
    built_view_pins,
    cache_run,
    check_checkout,
    exploratory_record,
    job_id,
    load_settings,
    read_done,
    read_verdict,
    release_note,
    verdict_dir,
    whole_id,
    write_data_config,
)

from listening_beyond_words.runinfo import Progress, quiet_unraisable, record_failure
from listening_beyond_words.settings import Workspace, get_workspace

ARMS = ("b1", "cpg")  # retrained, in the order of the array's tasks
FOLDS = (1, 2, 3, 4, 5)
ROUNDS = {"1,2": (1, 2), "1": (1,)}  # the launcher's <rounds>; --round1-only gives "1"
TRAINED_VIEWS = ("x1", "x0", "x2")  # B1's and CPG's, in the order a bag goes through the model
SLOT = "x2"  # the view whose place W takes in training
# The arm files that train, in this checkout (train.py reads them relative to the clone's root).
ARM_FILES = Path("configs/pilot")
CACHE_STEP = "wordfree_cache"
VERIFY_STEP = "wordfree_verify"
TRAIN_STEP = "wordfree_train"
# train.rules_lines says this of every study but the pilot's; a word-free run says its own.
SECOND_PILOT = " (the second pilot reads no rule)"
OWN_STUDY = " (the word-free test reads no rule)"
USAGE = (
    "usage: wordfree_train.py cache <build job> | verify <build job> <cache job> | train"
    " <build job> <cache job> <verify job> <rounds> (rounds 1,2 or 1; the task from"
    " SLURM_ARRAY_TASK_ID); submitted by bash scripts/wordfree_submit.sh train"
)


def say(line: str) -> None:
    print(line, flush=True)


# The array's tasks -----------------------------------------------------------------------------


def parse_rounds(text: str) -> tuple[int, ...]:
    """The rounds that step 3 trains: "1,2", or "1" with the launcher's --round1-only."""
    if text not in ROUNDS:
        raise StepError(f"<rounds> must be one of {', '.join(ROUNDS)}, not {text!r}")
    return ROUNDS[text]


def train_tasks(rounds: Sequence[int]) -> list[tuple[str, int, int]]:
    """Every (arm, round, fold) of the training array, task t at position t."""
    return [(arm, number, fold) for arm in ARMS for number in rounds for fold in FOLDS]


def train_task(task: int, rounds: Sequence[int]) -> tuple[str, int, int]:
    """The arm, round and fold that one array task trains."""
    tasks = train_tasks(rounds)
    if isinstance(task, bool) or not 0 <= task < len(tasks):
        raise StepError(
            f"task {task} is none of the {len(tasks)} training tasks of rounds"
            f" {','.join(map(str, rounds))} (0 to {len(tasks) - 1})"
        )
    return tasks[task]


def array_task() -> int:
    """This array task's number (SLURM_ARRAY_TASK_ID)."""
    value = os.environ.get("SLURM_ARRAY_TASK_ID", "")
    if not value.isdigit():
        raise StepError(
            "SLURM_ARRAY_TASK_ID is not set: submit this as an array job (bash"
            " scripts/wordfree_submit.sh train)"
        )
    return int(value)


# The launch and its inputs ---------------------------------------------------------------------


@dataclass(frozen=True)
class Launch:
    """What every mode reads first: the launch, its settings, the checkout and the chosen version."""

    build: str
    job: str
    settings: Settings
    git: dict[str, Any]
    workspace: Workspace
    chosen: str


def read_launch(build: str) -> Launch:
    """The launch of a build job, refused unless its verdict chose a version (step 2)."""
    build = whole_id(build, "the build job")
    job = job_id()
    if Path.cwd().resolve() != REPO:
        raise StepError("run this from the checkout's root, as the job files do (scripts/slurm/)")
    settings = load_settings()
    git = check_checkout(settings)
    workspace = get_workspace()
    verdict = read_verdict(workspace, build, settings)
    return Launch(build, job, settings, git, workspace, str(verdict["chosen"]))


def of_launch(launch: Launch, run: str) -> dict[str, Any]:
    """The run.json of an earlier job of this launch, which must say done."""
    info = read_done(launch.workspace, run)
    if (info.get("exploratory") or {}).get("launch") != launch.build:
        raise StepError(f"{run} is not a run of the word-free launch {launch.build}")
    return info


def data_config(launch: Launch, cache_pin: Mapping[str, str] | None = None) -> tuple[Path, str]:
    """Write this job's data config with W's pins; return it and its path in the workspace."""
    views = built_view_pins(launch.workspace, launch.build, [launch.chosen])
    caches = None if cache_pin is None else {launch.chosen: dict(cache_pin)}
    path, _ = write_data_config(launch.workspace, launch.job, views, caches)
    return path, path.relative_to(launch.workspace.root).as_posix()


def load_job(name: str) -> ModuleType:
    """The pilot's job scripts/<name>.py of this checkout, imported as a module."""
    module = importlib.import_module(name)
    if Path(module.__file__ or "").resolve() != REPO / "scripts" / f"{name}.py":
        raise StepError(f"{name} was not imported from this checkout's scripts/")
    return module


# The cache job (scripts/build_caches.py) --------------------------------------------------------


def patch_cache_job(module: ModuleType, config: Path, record: Mapping[str, Any]) -> None:
    """Point the cache job at this job's data config and mark its run.json exploratory."""
    original = module.start

    def start(state: Progress) -> Any:
        run = original(state)
        run.info["exploratory"] = dict(record)
        run.save()
        say(NOTE)
        return run

    module.CONFIG = config
    module.start = start


def prepare_cache(build: str) -> Callable[[], None]:
    """cache: the encoder cache of W (build_caches.py --view W)."""
    launch = read_launch(build)
    path, relative = data_config(launch)
    record = exploratory_record(
        CACHE_STEP,
        launch.git,
        launch.build,
        launch.settings,
        chosen=launch.chosen,
        verdict=(verdict_dir(launch.workspace, launch.build) / "verdict.json")
        .relative_to(launch.workspace.root)
        .as_posix(),
        data_config=relative,
    )
    module = load_job("build_caches")
    patch_cache_job(module, path, record)
    sys.argv = ["build_caches.py", "--view", launch.chosen]
    say(
        f"word-free test, launch {launch.build}: the encoder cache of {launch.chosen}, the"
        f" version that step 2 chose; data config {relative}"
    )
    return module.main


def prepare_verify(build: str, cache_job: str) -> Callable[[], None]:
    """verify: the pilot's check of W's cache (build_caches.py --verify)."""
    launch = read_launch(build)
    run = cache_run(launch.chosen, whole_id(cache_job, "the cache job"))
    of_launch(launch, run)
    path, relative = data_config(launch)
    record = exploratory_record(
        VERIFY_STEP,
        launch.git,
        launch.build,
        launch.settings,
        chosen=launch.chosen,
        cache_run=run,
        data_config=relative,
    )
    module = load_job("build_caches")
    patch_cache_job(module, path, record)
    sys.argv = ["build_caches.py", "--verify", run]
    say(f"word-free test, launch {launch.build}: the check of {run}; data config {relative}")
    return module.main


# The train job (scripts/train.py) --------------------------------------------------------------


def check_config_folder(config: Path) -> str:
    """train.check_config_folder of a word-free run: B1's or CPG's arm file of the checkout only."""
    allowed = {(REPO / ARM_FILES / f"{arm}.yaml").resolve() for arm in ARMS}
    if Path(config).resolve() not in allowed:
        raise StepError(
            f"a word-free run trains {ARM_FILES}/b1.yaml or {ARM_FILES}/cpg.yaml of this"
            f" checkout only, not {config}"
        )
    return STUDY


def release_guard_of(checkout: Mapping[str, Any], pilot_study: str) -> Callable[..., str]:
    """train.release_guard of a word-free run: no release tag, the branch and commit instead.

    ``checkout`` is the wrapper's own record of the checkout (wordfree_common.check_checkout),
    which names the branch; train.py passes its own record, which must name the same commit.
    """

    def release_guard(
        git: Mapping[str, Any],
        arm: str,
        round_number: int,
        fold: int,
        study: str = pilot_study,
    ) -> str:
        if study != STUDY:
            raise StepError(f"a word-free run is of the study {STUDY}, not {study}")
        if git.get("commit") != checkout.get("commit"):
            raise StepError("the checkout moved since this job started: submit it again")
        return release_note(checkout)

    return release_guard


def x2_slot_of(original: Callable[..., Any], chosen: str) -> Callable[..., Any]:
    """train.pinned_cache of a word-free run: asked for x2, W's pinned cache under the name x2."""

    def pinned_cache(
        workspace: Workspace, config: Mapping[str, Any], view: str, voxtral: Any
    ) -> Any:
        if view == SLOT:
            return dataclasses.replace(original(workspace, config, chosen, voxtral), view=SLOT)
        return original(workspace, config, view, voxtral)

    return pinned_cache


def read_pins_of(original: Callable[[Any], Any], chosen: str) -> Callable[[Any], Any]:
    """train.read_pins of a word-free run: W's cache also under its own name, for the scoring."""

    def read_pins(run: Any) -> Any:
        pins = original(run)
        slot = pins.caches.get(SLOT)
        if slot is None or slot.run.view != chosen:
            held = None if slot is None else slot.run.view
            raise StepError(f"the {SLOT} slot holds the cache of {held}, not that of {chosen}")
        if chosen in pins.caches:
            raise StepError(f"the pinned caches hold {chosen} already")
        pins.caches[chosen] = dataclasses.replace(slot, view=chosen)
        return pins

    return read_pins


def scoring_views(arm: Any, chosen: str) -> Any:
    """The arm with x0 and W as its scored views; its trained views and every setting stay."""
    shared = arm.shared
    scoring = dataclasses.replace(shared.scoring, views=("x0", chosen))
    return dataclasses.replace(arm, shared=dataclasses.replace(shared, scoring=scoring))


def start_of(
    original: Callable[[Any, float], Any],
    chosen: str,
    record: Mapping[str, Any],
    log: Callable[[str], None],
) -> Callable[[Any, float], Any]:
    """train.start of a word-free run: the scored views x0 and W, and run.json's exploratory block."""

    def start(state: Any, started: float) -> Any:
        run = original(state, started)
        if run.study != STUDY or run.arm.arm not in ARMS or tuple(run.arm.views) != TRAINED_VIEWS:
            raise StepError(
                f"a word-free run trains B1 or CPG on {', '.join(TRAINED_VIEWS)} in the study"
                f" {STUDY}, not {run.arm.arm} on {', '.join(run.arm.views)} in {run.study}"
            )
        run.arm = scoring_views(run.arm, chosen)
        # The views that the run scores, from the arm that scores them (train.score); the
        # resolved config in run.json is the arm file as it stands, which names rev.
        views = list(run.arm.shared.scoring.views)
        run.info["exploratory"] = {**record, "scoring_views": views}
        run.save()
        log(NOTE)
        log(
            f"word-free test: {chosen} takes the place of {SLOT} in training (CE weight"
            f" {run.arm.shared.loss.x2_weight}); the test fold is scored on"
            f" {', '.join(run.arm.shared.scoring.views)}"
        )
        return run

    return start


def rules_lines_of(
    original: Callable[..., list[str]], pilot_study: str
) -> Callable[..., list[str]]:
    """train.rules_lines of a word-free run: its log lines name this study, not the second pilot."""

    def rules_lines(
        measures: Mapping[str, Any],
        readings: Mapping[str, Any],
        *,
        rules_fold_run: bool = False,
        withheld: str | None = None,
        study: str = pilot_study,
    ) -> list[str]:
        lines = original(
            measures, readings, rules_fold_run=rules_fold_run, withheld=withheld, study=study
        )
        if study != STUDY:
            return lines
        return [line.replace(SECOND_PILOT, OWN_STUDY) for line in lines]

    return rules_lines


def patch_train_job(
    module: ModuleType,
    chosen: str,
    git: Mapping[str, Any],
    config: Path,
    record: Mapping[str, Any],
) -> None:
    """Set the globals of train.py for a word-free run (the list in this script's docstring)."""
    pilot_study = module.STUDY
    module.start = start_of(module.start, chosen, record, module.logger.info)
    module.read_pins = read_pins_of(module.read_pins, chosen)
    module.pinned_cache = x2_slot_of(module.pinned_cache, chosen)
    module.rules_lines = rules_lines_of(module.rules_lines, pilot_study)
    module.release_guard = release_guard_of(git, pilot_study)
    module.check_config_folder = check_config_folder
    module.CONFIG = config


def prepare_train(
    build: str, cache_job: str, verify_job: str, rounds_text: str
) -> Callable[[], None]:
    """train: one array task trains B1 or CPG on one fold-run with W in x2's place."""
    rounds = parse_rounds(rounds_text)
    task = array_task()
    arm, round_number, fold = train_task(task, rounds)
    launch = read_launch(build)
    step3 = launch.settings.step3
    if step3.arms != ARMS or not set(rounds) <= set(step3.rounds):
        raise StepError(f"wordfree.yaml retrains {list(step3.arms)} in rounds {list(step3.rounds)}")
    cache_pin = built_cache_pin(
        launch.workspace,
        launch.chosen,
        whole_id(cache_job, "the cache job"),
        whole_id(verify_job, "the verify job"),
    )
    of_launch(launch, cache_pin["run"])
    of_launch(launch, cache_pin["verified_by"])
    path, relative = data_config(launch, cache_pin)
    record = exploratory_record(
        TRAIN_STEP,
        launch.git,
        launch.build,
        launch.settings,
        chosen=launch.chosen,
        x2_slot=launch.chosen,
        scoring_views=["x0", launch.chosen],
        data_config=relative,
        cache=dict(cache_pin),
        rounds=list(rounds),
        task=task,
    )
    module = load_job("train")
    patch_train_job(module, launch.chosen, launch.git, path, record)
    sys.argv = [
        "train.py",
        "--config",
        str(ARM_FILES / f"{arm}.yaml"),
        "--round",
        str(round_number),
        "--fold",
        str(fold),
    ]
    say(
        f"word-free test, launch {launch.build}: task {task} of {len(train_tasks(rounds))} trains"
        f" {arm} on round {round_number}, fold {fold} with {launch.chosen} in {SLOT}'s place"
        f" ({cache_pin['run']}, checked by {cache_pin['verified_by']}); data config {relative}"
    )
    return module.main


# The job ------------------------------------------------------------------------------------


def prepare(args: Sequence[str]) -> Callable[[], None]:
    """The pilot's job that the command line asks for, with its globals set."""
    if len(args) == 2 and args[0] == "cache":
        return prepare_cache(args[1])
    if len(args) == 3 and args[0] == "verify":
        return prepare_verify(args[1], args[2])
    if len(args) == 5 and args[0] == "train":
        return prepare_train(args[1], args[2], args[3], args[4])
    raise StepError(USAGE)


def main() -> None:
    os.umask(0o077)
    sys.unraisablehook = quiet_unraisable  # a finaliser's message could hold anything
    progress = Progress()
    try:
        job = prepare(sys.argv[1:])
    except BaseException as caught:
        error = caught  # reported below, outside this clause, so that nothing chains to it
    else:
        job()  # the pilot's job records and reports its own failure, and exits with 1
        return
    with contextlib.suppress(BaseException):  # nothing here may print the error's message
        failure = record_failure(error, progress)
        print(failure.line)
        if failure.frames is not None:
            print(failure.frames, end="", file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
