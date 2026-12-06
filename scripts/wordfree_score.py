"""Exploratory, outside the pilot: the word-free test's scores on the chosen version (GPU array).

Step 3 of the word-free test (docs/wordfree_test.md; settings in configs/wordfree/wordfree.yaml).
Once step 2's verdict chose a version W, and its encoder cache was built and checked
(scripts/wordfree_train.py cache and verify), this job scores W from the caches with the
pilot's own scoring code (scoring.score_views: one clip per call, z = logit("Yes") -
logit("No"), the overflow watch on the adapter, the language model and the logits).

Arguments: <build job> <cache job> <verify job> <rounds>, where <rounds> is 1,2 (both rounds)
or 1 (round 1 only). The task comes from SLURM_ARRAY_TASK_ID (task_group):
  task 0       the untrained Voxtral, loaded as scripts/score_zeroshot.py loads it, scores
               every segment of W, after the first 8 segments of x0 (sorted) scored again
               match the pinned zero-shot scores within 0.001;
  task t >= 1  [(arm, round) for arm in (b0, b1, cpg) for round in rounds][t - 1]: the five
               kept runs of that arm and round (configs/pilot/evaluate.yaml) score their own
               test folds on W with their saved weights (training.load_for_scoring), each
               after the first 8 segments of its test fold on x0 (sorted) scored again match
               its own scores.parquet within 0.001.
So 7 tasks with both rounds and 4 with round 1 only (scripts/wordfree_submit.sh sets the
array).

Checks before any score: the verdict chose W under the current settings; the clips of W,
their cache and its check are this launch's (wordfree_common; the run.json of the cache and
of its check say done and name this launch, as the training job checks them); the caches of
x0 and W hold this job's numeric settings (voxtral.set_numerics with
encoder_cache.cpu_threads threads, the 4 CPUs of the job file) and no cache check flagged the
language model; each kept run matches its pin and counts (followup.pinned_run), and its
saved weights match its run.json. A flagged part, a z that is not finite or a mismatch on x0
stops the task with counts only; nothing is written for that run (docs/wordfree_test.md,
step 3, "Checks before any reading"), and the task can run again once the cause is fixed.
Between two kept runs, the task stops before the next model loads while more than
training.MAX_LEFT_BYTES stay allocated on the GPU, as train.release_scoring does: two
scoring models would not fit on one GPU of 16 GB.

Writes, in $LBW_WORKSPACE/derived/wordfree/scores-<build job>/ (wordfree_common.scores_dir):
  zeroshot.parquet, zeroshot.json        the untrained model's scores of W, and their record
  <run name>.parquet, <run name>.json    a kept run's scores of its test fold of W, and record
  task-<t>/run-<job>/run.json            each task's own record: running, done or failed
and its data config, derived/wordfree/configs/data-<job>.yaml. A scores file holds one row
per segment (zeroshot.SCORE_COLUMNS); its record lists its SHA-256 (scores_sha256), the x0
check, the watch's flagged parts (watch_flagged) and the z that are not finite (non_finite),
which the analysis (scripts/wordfree_analyse.py) reads. A pair is written once: a task that
runs again keeps the pairs that exist, if their record names its launch, chosen version,
cache job and check job, and scores the rest; a pair made from other inputs stops the task
before any model loads. Per-segment scores stay in the workspace; the job prints and records
aggregate numbers only (counts, gaps, times and label-free summaries); a failure line may
name a segment.

Submitted by scripts/wordfree_submit.sh (step 3) through scripts/slurm/wordfree_score.sbatch.
"""

import contextlib
import gc
import json
import os
import re
import socket
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

# Before anything of listening_beyond_words: it puts this checkout's src/ first on sys.path.
from wordfree_common import (
    REPO,
    Settings,
    built_cache_pin,
    built_view_pins,
    check_checkout,
    exploratory_record,
    job_id,
    load_settings,
    read_done,
    read_verdict,
    scores_dir,
    whole_id,
    write_data_config,
)

from listening_beyond_words.cache import CacheSettings, PinnedCache, pinned_cache
from listening_beyond_words.clips import load_pinned_partitions
from listening_beyond_words.config import read_settings
from listening_beyond_words.evaluation import EvaluateSettings
from listening_beyond_words.followup import Kept, pinned_run
from listening_beyond_words.models import ModelPin, load_pins, local_snapshot, snapshot_record
from listening_beyond_words.runinfo import (
    Progress,
    StepError,
    environment,
    gpu_facts,
    peak_memory_gb,
    quiet_unraisable,
    record_failure,
    sha256_file,
    stop_on_sigterm,
    utc_now,
    write_json,
)
from listening_beyond_words.scoring import label_free, score_views, watch_summary
from listening_beyond_words.settings import Workspace, get_workspace
from listening_beyond_words.training import ADAPTER_FILE, MAX_LEFT_BYTES, load_for_scoring
from listening_beyond_words.voxtral import (
    LayerWatch,
    answer_token_ids,
    language_model_layers,
    load_model,
    prompt_inputs,
    restore_encoder,
    set_numerics,
    use_cached_encoder,
    watch_layers,
)
from listening_beyond_words.zeroshot import SCORE_COLUMNS, SCORES, load_zeroshot_scores

STEP = "wordfree_score"
ARMS = ("b0", "b1", "cpg")  # the pilot's arms whose kept runs score W (step3.scored_pilot_arms)
FOLDS = (1, 2, 3, 4, 5)
ROUNDS = {"1,2": (1, 2), "1": (1,)}  # the launcher's <rounds>: both rounds, or round 1 only
CHECK_VIEW = "x0"  # scored again before W, against the scores that exist
UNTRAINED = "zeroshot"  # the untrained model's files: zeroshot.parquet and zeroshot.json
ADAPTER = "adapter"  # a kept run's saved weights, as scripts/train.py names their folder
MODELS = REPO / "configs" / "pilot" / "models.yaml"
EVALUATE = REPO / "configs" / "pilot" / "evaluate.yaml"
PROGRESS_EVERY = 1000  # clips between two progress lines
# What a scores record names of the inputs that made it, in its block "exploratory": a pair
# is kept only if these equal the task's own.
MADE_FROM = ("launch", "chosen", "cache_job", "verify_job")
TASK_ID = re.compile(r"[0-9]+")
USAGE = (
    "usage: wordfree_score.py <build job> <cache job> <verify job> <rounds: 1,2 or 1>, as a"
    " task of an array (scripts/wordfree_submit.sh train)"
)
PACKAGES = (
    "torch",
    "transformers",
    "peft",
    "mistral-common",
    "safetensors",
    "tokenizers",
    "nvidia-cudnn-cu12",
    "nvidia-cublas-cu12",
    "numpy",
    "pandas",
    "pyarrow",
    "pyyaml",
)


def say(line: str) -> None:
    """Print one line at once: the Slurm log is read while the job runs."""
    print(line, flush=True)


def utc_in(seconds: float) -> str:
    """The UTC time this many seconds from now, to the minute."""
    return (datetime.now(UTC) + timedelta(seconds=seconds)).strftime("%H:%M UTC")


# The task map --------------------------------------------------------------------------------


def task_groups(rounds: Sequence[int]) -> list[tuple[str, int]]:
    """The arm and round of each task from 1 on: the five kept runs of one arm and round."""
    return [(arm, number) for arm in ARMS for number in rounds]


def task_count(rounds: Sequence[int]) -> int:
    """The array's size: the untrained model, then one task per arm and round."""
    return 1 + len(task_groups(rounds))


def task_group(task: int, rounds: Sequence[int]) -> tuple[str, int] | None:
    """What a task scores: None for task 0 (the untrained model), else its arm and round."""
    count = task_count(rounds)
    if not 0 <= task < count:
        raise StepError(
            f"task {task} is none of the {count} tasks of rounds"
            f" {','.join(map(str, rounds))} (0 to {count - 1})"
        )
    return None if task == 0 else task_groups(rounds)[task - 1]


@dataclass(frozen=True)
class Request:
    """What a task was asked for: the launch, its cache and check, the rounds and the task."""

    build: str
    cache_job: str
    verify_job: str
    rounds: tuple[int, ...]
    task: int
    group: tuple[str, int] | None  # None: the untrained model

    @property
    def scores(self) -> str:
        """What the task scores on W, for the log and the record."""
        if self.group is None:
            return "the untrained model"
        arm, number = self.group
        return f"the kept runs of {arm}, round {number}"


def parse_request(args: Sequence[str], task_text: str | None) -> Request:
    """The arguments and the array task (SLURM_ARRAY_TASK_ID), checked."""
    if len(args) != 4:
        raise StepError(USAGE)
    build = whole_id(args[0], "the build job")
    cache_job = whole_id(args[1], "the cache job")
    verify_job = whole_id(args[2], "the verify job")
    rounds = ROUNDS.get(args[3])
    if rounds is None:
        raise StepError(f"<rounds> is 1,2 or 1, not {args[3]!r}")
    if task_text is None or not TASK_ID.fullmatch(task_text):
        raise StepError(
            "SLURM_ARRAY_TASK_ID gives no task: submit this job as an array"
            " (scripts/wordfree_submit.sh train)"
        )
    task = int(task_text)
    return Request(build, cache_job, verify_job, rounds, task, task_group(task, rounds))


# The checks ----------------------------------------------------------------------------------


def largest_gap(again: pd.DataFrame, kept: pd.DataFrame, view: str = CHECK_VIEW) -> float:
    """The largest |z| difference between segments scored again and their kept z of a view.

    Infinite if a segment scored again has no kept z of that view, or a z is not finite, so
    that the check refuses it. Kept scores that hold a segment twice, or nothing scored
    again, are refused.
    """
    if again.empty:
        raise StepError(f"no segment of {view} was scored again: there is nothing to compare")
    rows = kept.loc[kept["view"] == view]
    segments = [str(segment) for segment in rows["segment"]]
    twice = len(segments) - len(set(segments))
    if twice:
        raise StepError(f"the kept scores hold {twice} segments of {view} twice")
    known = dict(zip(segments, rows["z"].to_numpy(dtype=np.float64).tolist(), strict=True))
    largest = 0.0
    for segment, z in zip(again["segment"], again["z"], strict=True):
        other = known.get(str(segment))
        gap = float("inf") if other is None else abs(float(z) - other)
        if not np.isfinite(gap):
            return float("inf")
        largest = max(largest, gap)
    return largest


def check_gap(gap: float, tolerance: float, what: str) -> None:
    """Stop unless the largest gap is at most the tolerance; a gap that is not finite never is."""
    if not gap <= tolerance:
        raise StepError(
            f"{what}: {CHECK_VIEW} scored again differs from the scores that exist (largest gap"
            f" {gap:.3g}, above {tolerance:g}): other weights or other code than those that made"
            " them; nothing is written"
        )


def check_watch(watch: LayerWatch, what: str) -> None:
    """Stop if the overflow watch flagged a part so far."""
    flagged = watch.flagged()
    if flagged:
        raise StepError(
            f"{what}: the watch flagged {len(flagged)} parts (a value at the clamp or not finite,"
            " the logits included): nothing is written"
        )


def non_finite_count(table: pd.DataFrame) -> int:
    """How many z of a table of scores are not finite."""
    return int((~np.isfinite(table["z"].to_numpy(dtype=np.float64))).sum())


# The files -----------------------------------------------------------------------------------


def scored_already(folder: Path, name: str, made_from: Mapping[str, str]) -> bool:
    """True if <name>.parquet and its record <name>.json exist and match: the scores are kept.

    False if no <name>.parquet exists: a record alone is a write that did not finish, and the
    scores are made again. A <name>.parquet without a record that says done and lists its
    SHA-256 is refused: the analysis could not read it, and this job never overwrites scores.
    So is a pair whose record (its block "exploratory") names another launch, chosen version,
    cache job or check job than ``made_from``, the task's own: other inputs made its scores.
    """
    scores = folder / f"{name}.parquet"
    if not scores.exists():
        return False
    record = folder / f"{name}.json"
    info: Any = None
    if record.is_file():
        with contextlib.suppress(ValueError):
            info = json.loads(record.read_text(encoding="utf-8"))
    if (
        not isinstance(info, dict)
        or info.get("status") != "done"
        or info.get("scores_sha256") != sha256_file(scores)
    ):
        raise StepError(
            f"{name}.parquet exists without a record {name}.json that says done and lists it:"
            " this job never overwrites scores; set the two files aside and run the task again"
        )
    made = info.get("exploratory")
    other = [
        key for key in MADE_FROM if not isinstance(made, dict) or made.get(key) != made_from[key]
    ]
    if other:
        wanted = ", ".join(f"{key} {made_from[key]}" for key in other)
        raise StepError(
            f"{name}.parquet was made from other inputs than this task's: its record"
            f" {name}.json does not name this task's {wanted}; this job keeps only scores of"
            " its own launch, version, cache and check, and never overwrites scores; set the"
            " two files aside and run the task again"
        )
    return True


def write_scores(folder: Path, name: str, table: pd.DataFrame, record: dict[str, Any]) -> str:
    """Write <name>.parquet and its record <name>.json (status done); return the SHA-256.

    The scores go to a temporary file that must read back bit for bit; then the record that
    lists their SHA-256; the scores take their name last, so <name>.parquet exists only with
    its record.
    """
    temporary = folder / f"{name}.parquet.tmp"
    table.to_parquet(temporary, index=False)
    back = pd.read_parquet(temporary)
    if (
        tuple(back.columns) != SCORE_COLUMNS
        or not back.equals(table)
        or [float(z).hex() for z in back["z"]] != [float(z).hex() for z in table["z"]]
    ):
        raise StepError(f"{name}.parquet does not read back as written")
    sha256 = sha256_file(temporary)
    write_json(folder / f"{name}.json", {**record, "status": "done", "scores_sha256": sha256})
    temporary.replace(folder / f"{name}.parquet")
    return sha256


# The task and its inputs ---------------------------------------------------------------------


@dataclass
class Task:
    """One task of the array: what it was asked, what it read and where it writes."""

    request: Request
    job: str
    workspace: Workspace
    settings: Settings
    chosen: str  # W
    out: Path  # derived/wordfree/scores-<build>/
    run_dir: Path  # its own record's folder
    info: dict[str, Any]
    started: float
    voxtral: ModelPin
    config: dict[str, Any] = field(default_factory=dict)
    caches: dict[str, PinnedCache] = field(default_factory=dict)
    width: int = 0

    def save(self) -> None:
        """Write the task's run.json as it stands."""
        write_json(self.run_dir / "run.json", self.info)

    def relative(self, path: Path) -> str:
        """A path below the workspace, relative to its root."""
        return path.relative_to(self.workspace.root).as_posix()

    @property
    def results(self) -> dict[str, Any]:
        return self.info["results"]

    @property
    def check_segments(self) -> int:
        return self.settings.step3.check_segments

    @property
    def tolerance(self) -> float:
        return self.settings.step3.check_tolerance

    @property
    def made_from(self) -> dict[str, str]:
        """The inputs that a scores record of this task names (MADE_FROM of its exploratory)."""
        return {key: self.info["exploratory"][key] for key in MADE_FROM}

    def record(self, **values: Any) -> dict[str, Any]:
        """The fields that every scores record holds, with the given ones first."""
        return {
            "step": STEP,
            **values,
            "launch": self.request.build,
            "task": self.request.task,
            "job": self.job,
            "task_record": self.relative(self.run_dir / "run.json"),
            "data_config": self.info["exploratory"].get("data_config"),
            "finished_utc": utc_now(),
            "exploratory": self.info["exploratory"],
        }


def start(
    request: Request,
    job: str,
    workspace: Workspace,
    settings: Settings,
    git: Mapping[str, Any],
    gpu: Mapping[str, Any],
    verdict: Mapping[str, Any],
    progress: Progress,
) -> Task:
    """The task's own folder and run.json (running), so that a failure from here is recorded."""
    chosen = str(verdict["chosen"])
    out = scores_dir(workspace, request.build)
    run_dir = out / f"task-{request.task}" / f"run-{job}"
    run_dir.mkdir(parents=True, exist_ok=False)
    progress.run_dir = run_dir
    machine = environment(PACKAGES)
    info: dict[str, Any] = {
        "step": STEP,
        "task": request.task,
        "scores": {"arm": UNTRAINED}
        if request.group is None
        else {"arm": request.group[0], "round": request.group[1]},
        "status": "running",
        "started_utc": utc_now(),
        "git": dict(git),
        "launch": request.build,
        "chosen": chosen,
        "arguments": {
            "build_job": request.build,
            "cache_job": request.cache_job,
            "verify_job": request.verify_job,
            "rounds": list(request.rounds),
        },
        "verdict": {
            "outcome": verdict.get("outcome"),
            "chosen": chosen,
            "settings_sha256": verdict.get("settings_sha256"),
        },
        "slurm": {
            "job_id": job,
            "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "node": socket.gethostname(),
            "cpu": machine["cpu"],
            "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        },
        "environment": {
            **machine,
            **gpu,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        },
        "inputs": {},
        "settings": {
            "check_segments": settings.step3.check_segments,
            "check_tolerance": settings.step3.check_tolerance,
        },
        "results": {"scored": [], "kept": []},
        "exploratory": exploratory_record(
            STEP,
            git,
            request.build,
            settings,
            chosen=chosen,
            task=request.task,
            rounds=list(request.rounds),
            cache_job=request.cache_job,
            verify_job=request.verify_job,
        ),
    }
    progress.info = info
    voxtral = load_pins(MODELS)["voxtral"]
    task = Task(
        request, job, workspace, settings, chosen, out, run_dir, info, time.monotonic(), voxtral
    )
    task.save()
    say(
        f"word-free test, launch {request.build}, task {request.task} of"
        f" {task_count(request.rounds)}: {request.scores} on {chosen}; job {job} on"
        f" {socket.gethostname()}, {gpu.get('gpu')}; CPU {machine['cpu']}"
    )
    say(f"record: {task.relative(run_dir / 'run.json')}")
    return task


def of_launch(workspace: Workspace, build: str, run: str) -> None:
    """Refuse a run whose run.json does not say done or names another launch than ``build``.

    The training job (wordfree_train.of_launch) checks W's cache and its check the same way.
    """
    made = read_done(workspace, run).get("exploratory")
    if not isinstance(made, dict) or made.get("launch") != build:
        raise StepError(f"{run} is not a run of the word-free launch {build}")


def read_inputs(task: Task) -> None:
    """The pins of W, the data config, the numeric settings and the checked caches of x0 and W.

    Raises:
        StepError: If a pin does not hold, W's cache or its check is not of this launch, a
            cache holds other numeric settings than this job, a cache check flagged the
            language model, or the caches differ in width.
    """
    request, workspace, chosen = task.request, task.workspace, task.chosen
    view_pin = built_view_pins(workspace, request.build, [chosen])[chosen]
    cache_pin = built_cache_pin(workspace, chosen, request.cache_job, request.verify_job)
    for run in (cache_pin["run"], cache_pin["verified_by"]):
        of_launch(workspace, request.build, run)
    path, config = write_data_config(workspace, task.job, {chosen: view_pin}, {chosen: cache_pin})
    task.config = config
    task.info["exploratory"]["data_config"] = task.relative(path)
    task.info["data_config"] = {"file": task.relative(path), "sha256": sha256_file(path)}
    # First, before any model or score: z from the cache equals z from the audio only under
    # the caches' own numeric settings (pilot protocol, "Encoder caches and zero-shot scores").
    numerics = set_numerics(CacheSettings.from_config(config).cpu_threads)
    task.info["settings"]["numerics"] = numerics
    task.save()
    caches = {
        view: pinned_cache(workspace, config, view, task.voxtral) for view in (CHECK_VIEW, chosen)
    }
    task.info["inputs"].update(
        view=dict(view_pin),
        caches={view: cache.pin for view, cache in caches.items()},
        cache_checks={
            view: {"run": cache.check, "lm_flagged": list(cache.lm_flagged)}
            for view, cache in caches.items()
        },
        models_config={"file": relative_to_repo(MODELS), "sha256": sha256_file(MODELS)},
    )
    task.save()
    for view, cache in caches.items():
        if cache.run.info["settings"]["numerics"] != numerics:
            raise StepError(
                f"{cache.run.run} was built with other numeric settings than this job's: score"
                " with the job file, whose CPUs are those of the cache jobs"
                " (scripts/slurm/wordfree_score.sbatch)"
            )
        if cache.lm_flagged:
            raise StepError(
                f"{cache.check}, the check of the cache of {view}, flagged"
                f" {len(cache.lm_flagged)} parts of the language model: no score is computed"
            )
    widths = {cache.run.info["settings"].get("width") for cache in caches.values()}
    if len(widths) != 1 or not all(isinstance(width, int) for width in widths):
        raise StepError(f"the caches of {CHECK_VIEW} and {chosen} hold outputs of other widths")
    task.caches = caches
    task.width = int(widths.pop())
    task.info["settings"]["width"] = task.width
    task.save()
    for view, cache in caches.items():
        two = int((cache.manifest["chunks"] > 1).sum())
        say(
            f"cache {view}: {cache.run.run}, {len(cache.manifest):,} clips ({two} of two chunks),"
            f" checked by {cache.check}; no part flagged; the job's numeric settings"
        )


def relative_to_repo(path: Path) -> str:
    """A file of this checkout relative to its root; any other file by its full path."""
    resolved = path.resolve()
    return resolved.relative_to(REPO).as_posix() if resolved.is_relative_to(REPO) else str(resolved)


def segments_of(cache: PinnedCache, sessions: Sequence[int]) -> list[str]:
    """The segments of some participants in a cache, sorted."""
    manifest = cache.manifest
    return sorted(map(str, manifest.loc[manifest["session"].isin(set(sessions)), "segment"]))


def fold_sessions(partitions: pd.DataFrame, number: int, fold: int) -> list[int]:
    """The participants of one round's test fold, sorted."""
    chosen = partitions[(partitions["round"] == number) & (partitions["fold"] == fold)]
    return sorted(int(session) for session in chosen["session"])


def prompts_of(
    processor: Any, caches: Mapping[str, PinnedCache], segments: Mapping[str, Sequence[str]]
) -> dict[int, dict[str, Any]]:
    """The token IDs and mask of a clip of each chunk count among the segments to score."""
    counts: set[int] = set()
    for view, wanted in segments.items():
        manifest = caches[view].manifest
        listed = manifest["segment"].astype(str).isin({str(segment) for segment in wanted})
        counts |= {int(count) for count in manifest.loc[listed, "chunks"]}
    return {count: prompt_inputs(processor, count) for count in sorted(counts)}


def encoder_width(model: Any) -> int:
    """The audio encoder's width of a loaded model, or of the model inside a PEFT wrapper."""
    unwrap = getattr(model, "get_base_model", None)
    base = unwrap() if callable(unwrap) else model
    return int(base.config.audio_config.hidden_size)


def progress_lines(total: int, clock: float) -> Callable[[int], None]:
    """A progress line every PROGRESS_EVERY clips, with the projected end."""

    def report(done: int) -> None:
        if done % PROGRESS_EVERY == 0 and done < total:
            elapsed = max(time.monotonic() - clock, 1e-9)
            say(
                f"scores: {done:,} of {total:,} clips, {done / elapsed:.1f} per second;"
                f" projected end {utc_in(elapsed / done * (total - done))}"
            )

    return report


def free_memory(previous: str) -> None:
    """Free the GPU memory of the scoring model that scored ``previous``, before the next loads.

    As train.release_scoring does between two scoring models in one process: the garbage
    collector runs, PyTorch's cache is emptied, and the task stops while more than
    training.MAX_LEFT_BYTES stay allocated on the GPU, since two scoring models would not
    fit on one GPU of 16 GB. Without a GPU only the collector runs.
    """
    gc.collect()
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    left = int(torch.cuda.memory_allocated())
    if left > MAX_LEFT_BYTES:
        raise StepError(
            f"{left:,} bytes stay allocated on the GPU after the scoring model of {previous}:"
            " it was not freed, so the next one does not load; the scores written so far are"
            " kept, and the task can run again"
        )


# Task 0: the untrained model ---------------------------------------------------------------


def score_untrained(task: Task, progress: Progress) -> None:
    """Every segment of W scored by the untrained model, after its x0 check."""
    chosen, voxtral = task.chosen, task.voxtral
    if scored_already(task.out, UNTRAINED, task.made_from):
        task.results["kept"].append(f"{UNTRAINED}.parquet")
        task.save()
        say(f"{UNTRAINED}.parquet: already scored, kept")
        return
    pinned = load_zeroshot_scores(task.workspace, task.config)  # checked before the model loads
    against = f"{task.config['zeroshot_scores']['run']}/{SCORES}"
    check = sorted(map(str, task.caches[CHECK_VIEW].manifest["segment"]))[: task.check_segments]
    every = [str(segment) for segment in task.caches[chosen].manifest["segment"]]
    snapshot = local_snapshot(voxtral, task.workspace.hf_home)
    task.info["inputs"]["voxtral"] = snapshot_record(voxtral, snapshot)
    task.save()
    clock = time.monotonic()
    loaded = load_model(snapshot)
    load_seconds = time.monotonic() - clock
    if encoder_width(loaded.model) != task.width:
        raise StepError(f"the model's encoder width is not the caches' ({task.width})")
    answer_ids = answer_token_ids(loaded.processor.tokenizer)
    prompts = prompts_of(loaded.processor, task.caches, {CHECK_VIEW: check, chosen: every})
    what = "the untrained model"
    clock = time.monotonic()
    with watch_layers(language_model_layers(loaded.model, logits=True)) as watch:
        encoder = use_cached_encoder(loaded.model)
        try:
            again = score_views(
                loaded.model,
                {CHECK_VIEW: task.caches[CHECK_VIEW]},
                prompts,
                answer_ids,
                task.width,
                {CHECK_VIEW: check},
                state=progress,
            )
            gap = largest_gap(again, pinned)
            check_gap(gap, task.tolerance, what)
            check_watch(watch, what)
            say(
                f"{what}: {CHECK_VIEW} check on {len(again)} clips against {against}: largest gap"
                f" {gap:.3g}; now every clip of {chosen}"
            )
            table = score_views(
                loaded.model,
                {chosen: task.caches[chosen]},
                prompts,
                answer_ids,
                task.width,
                {chosen: every},
                state=progress,
                on_clip=progress_lines(len(every), time.monotonic()),
            )
        finally:
            restore_encoder(loaded.model, encoder)
    seconds = time.monotonic() - clock
    summary = watch_summary(watch)
    non_finite = non_finite_count(table)
    if summary["flagged"] or non_finite:
        raise StepError(
            f"{what}: the watch flagged {len(summary['flagged'])} parts and {non_finite} z of"
            f" {chosen} are not finite: nothing is written"
        )
    if sorted(map(str, table["segment"])) != sorted(every) or len(table) != len(every):
        raise StepError(f"{what}: the scores of {chosen} do not hold every segment once")
    numbers = label_free(table["z"].to_numpy(dtype=np.float64))
    record = task.record(
        arm=UNTRAINED,
        view=chosen,
        clips=len(table),
        participants=int(table["session"].nunique()),
        x0_check={
            "segments": len(again),
            "largest_gap": gap,
            "exact": gap == 0.0,
            "tolerance": task.tolerance,
            "against": against,
        },
        watch_flagged=len(summary["flagged"]),
        watch_parts=summary["parts"],
        non_finite=non_finite,
        label_free=numbers,
        load_seconds=round(load_seconds, 1),
        seconds=round(seconds, 1),
        largest_weight=float(loaded.largest_weight),
    )
    sha256 = write_scores(task.out, UNTRAINED, table, record)
    task.results["scored"].append(f"{UNTRAINED}.parquet")
    task.results["watch"] = {"parts": summary["parts"], "largest": summary["largest"]}
    task.save()
    say(
        f"{UNTRAINED}.parquet: {len(table):,} clips of {chosen} in {seconds / 60:.1f} min; watch"
        f" flagged 0; all finite; SHA-256 {sha256}"
    )
    say(
        f"z of {chosen}: mean {numbers['mean']:.4f}, SD {numbers['sd']:.4f}; percentiles 5, 50"
        f" and 95: {numbers['p5']:.4f}, {numbers['p50']:.4f}, {numbers['p95']:.4f}; share above"
        f" 0 {numbers['share_above_0']:.4f}"
    )


# Tasks from 1: the pilot's kept runs ------------------------------------------------------------


def kept_runs(task: Task, arm: str, number: int) -> list[Kept]:
    """The five kept runs of an arm and round, each checked against its pin and its record."""
    pilot = EvaluateSettings.from_config(read_settings(EVALUATE)[0])
    wanted = {(name, r, f) for name in ARMS for r in task.request.rounds for f in FOLDS}
    pinned = len(wanted & set(pilot.runs))
    if pinned != len(wanted):
        raise StepError(
            f"{pinned} of the {len(wanted)} kept runs that this launch scores are pinned in"
            f" {relative_to_repo(EVALUATE)}, not all"
        )
    task.info["inputs"]["evaluate"] = {
        "file": relative_to_repo(EVALUATE),
        "sha256": sha256_file(EVALUATE),
        "first_runs_commit": pilot.first_runs_commit,
    }
    task.save()
    root = task.workspace.root
    first = pilot.first_runs_commit
    keys = [(arm, number, fold) for fold in FOLDS]
    return [pinned_run(root, key, pilot.runs[key], task.config, first) for key in keys]


def saved_weights(root: Path, run: Kept) -> str:
    """The SHA-256 of a kept run's saved weights, which must be the one its run.json lists."""
    path = root / run.run / ADAPTER / ADAPTER_FILE
    listed = (run.record.get("outputs") or {}).get(f"{ADAPTER}/{ADAPTER_FILE}")
    found = sha256_file(path) if path.is_file() else None
    if not listed or listed != found:
        raise StepError(f"{run.run}: its saved weights are not the ones its run.json lists")
    return found


def score_kept_runs(task: Task, arm: str, number: int, progress: Progress) -> None:
    """The five kept runs of an arm and round, each on its test fold of W after its x0 check."""
    root = task.workspace.root
    runs = kept_runs(task, arm, number)
    waiting = []
    for run in runs:
        name = Path(run.run).name
        if scored_already(task.out, name, task.made_from):
            task.results["kept"].append(f"{name}.parquet")
            say(f"{name}: already scored, kept")
        else:
            waiting.append((run, saved_weights(root, run)))
    task.save()
    if not waiting:
        return
    partitions = load_pinned_partitions(task.workspace, task.config)
    snapshot = local_snapshot(task.voxtral, task.workspace.hf_home)
    task.info["inputs"]["voxtral"] = snapshot_record(task.voxtral, snapshot)
    task.save()
    previous: str | None = None
    for run, adapter_sha256 in waiting:
        if previous is not None:
            free_memory(previous)  # the last scoring model leaves the GPU before the next loads
        test = fold_sessions(partitions, number, run.key[2])
        score_run(task, run, adapter_sha256, test, snapshot, progress)
        previous = run.run


def score_run(
    task: Task,
    run: Kept,
    adapter_sha256: str,
    test: Sequence[int],
    snapshot: Path,
    progress: Progress,
) -> None:
    """One kept run: its x0 check against its own scores, then its test fold of W."""
    chosen, root = task.chosen, task.workspace.root
    arm, number, fold = run.key
    name = Path(run.run).name
    clock = time.monotonic()
    loaded = load_for_scoring(snapshot, root / run.run / ADAPTER)
    load_seconds = time.monotonic() - clock
    if encoder_width(loaded.model) != task.width:
        raise StepError(f"the model's encoder width is not the caches' ({task.width})")
    answer_ids = answer_token_ids(loaded.processor.tokenizer)
    check = segments_of(task.caches[CHECK_VIEW], test)[: task.check_segments]
    every = segments_of(task.caches[chosen], test)
    prompts = prompts_of(loaded.processor, task.caches, {CHECK_VIEW: check, chosen: every})
    kept = pd.read_parquet(root / run.run / SCORES)
    against = f"{run.run}/{SCORES}"
    clock = time.monotonic()
    with watch_layers(language_model_layers(loaded.model, logits=True)) as watch:
        again = score_views(
            loaded.model,
            {CHECK_VIEW: task.caches[CHECK_VIEW]},
            prompts,
            answer_ids,
            task.width,
            {CHECK_VIEW: check},
            state=progress,
        )
        gap = largest_gap(again, kept)
        check_gap(gap, task.tolerance, run.run)
        check_watch(watch, run.run)
        table = score_views(
            loaded.model,
            {chosen: task.caches[chosen]},
            prompts,
            answer_ids,
            task.width,
            {chosen: every},
            state=progress,
        )
    seconds = time.monotonic() - clock
    summary = watch_summary(watch)
    non_finite = non_finite_count(table)
    if summary["flagged"] or non_finite:
        raise StepError(
            f"{run.run}: the watch flagged {len(summary['flagged'])} parts and {non_finite} z of"
            f" {chosen} are not finite: nothing is written"
        )
    if set(table["session"].astype(int)) != set(test) or len(table) != len(every):
        raise StepError(f"{run.run}: the scores of {chosen} do not hold exactly its test fold")
    record = task.record(
        run=run.run,
        arm=arm,
        round=number,
        fold=fold,
        view=chosen,
        clips=len(table),
        participants=len(test),
        x0_check={
            "segments": len(again),
            "largest_gap": gap,
            "exact": gap == 0.0,
            "tolerance": task.tolerance,
            "against": against,
        },
        watch_flagged=len(summary["flagged"]),
        watch_parts=summary["parts"],
        non_finite=non_finite,
        adapter_sha256=adapter_sha256,
        counts_by=run.counts_by,
        load_seconds=round(load_seconds, 1),
        seconds=round(seconds, 1),
    )
    write_scores(task.out, name, table, record)
    task.results["scored"].append(f"{name}.parquet")
    task.save()
    say(
        f"{name}: {len(table):,} clips of {chosen} from {len(test)} participants in"
        f" {seconds:.0f} s (load {load_seconds:.0f} s); {CHECK_VIEW} check on {len(again)} clips:"
        f" largest gap {gap:.3g}; watch flagged 0; all finite"
    )


# The job -------------------------------------------------------------------------------------


def score_job(args: Sequence[str], progress: Progress) -> None:
    """Guards, the task's record and inputs, then its scores."""
    stop_on_sigterm()
    # Before transformers loads, which reads it for its own progress bars too.
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    request = parse_request(args, os.environ.get("SLURM_ARRAY_TASK_ID"))
    job = job_id()
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise StepError(
            "HF_HUB_OFFLINE is not 1: the job must run offline (scripts/slurm/common.sh)"
        )
    settings = load_settings()
    if settings.step3.scored_pilot_arms != ARMS:
        raise StepError(f"wordfree.yaml: step 3 scores the kept runs of {', '.join(ARMS)}")
    if not set(request.rounds) <= set(settings.step3.rounds):
        raise StepError("wordfree.yaml: the rounds asked for are not those of step 3")
    git = check_checkout(settings)
    gpu = gpu_facts()
    if not gpu.get("gpu"):
        raise StepError(
            "no CUDA GPU: submit this as a GPU job (scripts/slurm/wordfree_score.sbatch)"
        )
    workspace = get_workspace()
    verdict = read_verdict(workspace, request.build, settings)
    task = start(request, job, workspace, settings, git, gpu, verdict, progress)
    read_inputs(task)
    if request.group is None:
        score_untrained(task, progress)
    else:
        score_kept_runs(task, *request.group, progress)
    minutes = (time.monotonic() - task.started) / 60
    task.results["peak_gpu_memory_gb"] = peak_memory_gb()
    task.info.update(status="done", finished_utc=utc_now(), minutes=round(minutes, 2))
    task.save()
    scored, kept = task.results["scored"], task.results["kept"]
    say(
        f"task {request.task} done in {minutes:.1f} min: {len(scored)} files scored, {len(kept)}"
        f" kept, in {task.relative(task.out)}"
    )


def main() -> None:
    os.umask(0o077)
    sys.unraisablehook = quiet_unraisable  # a finaliser's message could hold anything
    progress = Progress()
    try:
        score_job(sys.argv[1:], progress)
        return
    except BaseException as caught:
        error = caught  # reported below, outside this clause, so that nothing chains to it
    with contextlib.suppress(BaseException):  # nothing here may print the error's message
        failure = record_failure(error, progress)
        print(failure.line, flush=True)
        if failure.frames is not None:  # no errors.log holds them: frames and types only
            print(failure.frames, end="", file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
