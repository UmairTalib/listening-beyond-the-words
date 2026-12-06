"""The word-free test's scoring job (scripts/wordfree_score.py), on the CPU without a model.

The analysis job's synthetic workspace (evaluate_fakes: labels, partitions, the caches'
manifests of x0, x1 and rev, the pinned zero-shot scores and the 30 kept runs pinned in an
evaluate.yaml of its own), with saved weights added to each kept run, and the outputs of one
launch that step 3 reads: the clips of the chosen version, its cache, the cache's check and a
verdict that chose it. What needs a GPU or the model is a stand-in (StandIn): the cache reader
gives each cache its manifest with chunk counts, and the loaders give a model whose z on x0
are the scores that exist (the pinned zero-shot scores, or the kept run's own) and on the
chosen version a function of the segment. So the job's own guards, files and records run as
on OMNI. The helpers and every library call of the job are checked against their signatures.
"""

import contextlib
import copy
import inspect
import io
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
import pandas as pd
import pytest
import wordfree_common
import yaml

from evaluate_fakes import (
    PLANTED_RUN,
    PLANTED_Z,
    EvaluateWorkspace,
    make_evaluate_workspace,
    sha256_of,
    write_parquet,
)
from evaluate_fakes import write_json as write_fake_json
from listening_beyond_words.cache import CACHE_COLUMNS, NUMERICS, CacheRun, PinnedCache
from listening_beyond_words.evaluation import EvaluateSettings, RunPin
from listening_beyond_words.followup import Kept
from listening_beyond_words.runinfo import Failure, Progress, StepError
from listening_beyond_words.scoring import label_free, watch_summary
from listening_beyond_words.settings import Workspace
from listening_beyond_words.training import ADAPTER_FILE, MAX_LEFT_BYTES
from listening_beyond_words.voxtral import LayerWatch, LoadedModel
from listening_beyond_words.zeroshot import SCORE_COLUMNS, SCORES
from wordcheck_fakes import assert_only_aggregates_leave
from x1_fakes import REPO, load_script

BUILD, CACHE_JOB, VERIFY_JOB = "5001", "5002", "5003"
JOB = "5100"
CHOSEN = "shuf"
WIDTH = 1280
LONG_SEGMENT = "303_001"  # two chunks in every cache
ARGS = (BUILD, CACHE_JOB, VERIFY_JOB, "1,2")
NUMERIC_RECORD = {
    **NUMERICS,
    "torch_threads": 4,
    "omp_num_threads": "4",
    "cublas_workspace_config": ":4096:8",
}
ENCODER_CACHE = {
    "cpu_threads": 4,
    "verify": {"segments_per_view": 25, "seed": 108, "lm_watch_clips": 25},
}
GIT = {
    "commit": "a" * 40,
    "dirty": False,
    "describe": "a" * 7,
    "tags": [],
    "release_tags": ["v0.1.6"],
    "branch": "exp/word-free-clips",
}
GPU = {
    "gpu": "Synthetic GPU",
    "gpu_capability": "7.0",
    "gpu_memory_gb": 16.0,
    "cuda": "12.6",
    "cudnn": 91002,
    "driver": "550.00",
}
ANSWER_IDS = (7, 8)
FLAG = "model.language_model.layers.0/output"
SETTINGS = wordfree_common.load_settings()
TASKS = [
    None,
    ("b0", 1),
    ("b0", 2),
    ("b1", 1),
    ("b1", 2),
    ("cpg", 1),
    ("cpg", 2),
]  # the brief's map: task 0, then (arm, round) for arm in (b0, b1, cpg) for round in (1, 2)


@pytest.fixture(scope="module")
def module() -> ModuleType:
    return load_script("wordfree_score")


# The launch's workspace -------------------------------------------------------------------------


@dataclass
class Launch:
    """The synthetic workspace with one launch's inputs of step 3, and the pilot's data config."""

    base: EvaluateWorkspace
    config: dict[str, Any]  # as wordfree_common.read_data_config gives it

    @property
    def root(self) -> Path:
        return self.base.root

    @property
    def out(self) -> Path:
        return self.root / "derived" / "wordfree" / f"scores-{BUILD}"

    def copy_to(self, folder: Path) -> "Launch":
        return Launch(self.base.copy_to(folder), copy.deepcopy(self.config))

    def x0_manifest(self) -> pd.DataFrame:
        """The manifest of x0's cache: every segment with its session."""
        return pd.read_parquet(
            self.root / self.config["cache_runs"]["x0"]["run"] / "manifest.parquet"
        )

    def segments(self, sessions: Any = None) -> list[str]:
        """The segments of the caches (all, or those of some participants), sorted."""
        manifest = self.x0_manifest()
        if sessions is not None:
            manifest = manifest[manifest["session"].isin(set(sessions))]
        return sorted(map(str, manifest["segment"]))

    def adapter(self, key: tuple[str, int, int]) -> Path:
        return self.base.folder(key) / "adapter" / ADAPTER_FILE


def cache_manifest(segments: pd.DataFrame) -> pd.DataFrame:
    """A cache manifest (CACHE_COLUMNS) of the segments: one chunk each, two for LONG_SEGMENT."""
    rows = []
    for segment, session in zip(segments["segment"], segments["session"], strict=True):
        chunks = 2 if segment == LONG_SEGMENT else 1
        rows.append(
            {
                "segment": str(segment),
                "session": int(session),
                "file": f"{session}/{segment}.npy",
                "chunks": chunks,
                "samples": 480_000 * chunks - 1_000,
                "sha256": "0" * 64,
                "audio_sha256": "1" * 64,
                "features_sha256": "2" * 64,
                "max_abs": 1.0,
            }
        )
    return pd.DataFrame(rows, columns=list(CACHE_COLUMNS))


def make_launch(folder: Path) -> Launch:
    """The analysis fakes, saved weights in every kept run, and steps 1 to 3's outputs of W."""
    base = make_evaluate_workspace(folder)
    root = base.root
    for number, key in enumerate(base.pinned()):
        path = base.folder(key) / "adapter" / ADAPTER_FILE
        path.parent.mkdir()
        path.write_bytes(bytes([number]) * 64)
        record = base.record(key)
        record["outputs"][f"adapter/{ADAPTER_FILE}"] = sha256_of(path)
        (base.folder(key) / "run.json").write_text(json.dumps(record, indent=2), "utf-8")
    base.pin(base.pinned())  # every record changed: pinned again
    segments = pd.read_parquet(root / base.config["cache_runs"]["x0"]["run"] / "manifest.parquet")
    view = root / "views" / CHOSEN / f"run-{BUILD}"
    clips = pd.DataFrame({"segment": segments["segment"], "session": segments["session"]})
    write_fake_json(
        view / "run.json",
        {
            "step": "wordfree_build",
            "status": "done",
            "view": CHOSEN,
            "outputs": {"manifest.parquet": write_parquet(view / "manifest.parquet", clips)},
        },
    )
    write_cache(root, segments, CACHE_JOB, VERIFY_JOB, BUILD)
    write_verdict(root, CHOSEN)
    return Launch(base, {**copy.deepcopy(base.config), "encoder_cache": ENCODER_CACHE})


def write_cache(
    root: Path, segments: pd.DataFrame, cache_job: str, verify_job: str, launch: str | None
) -> None:
    """W's cache and its check, as the cache and verify jobs of a launch write their run.json;
    with no launch, as build_caches.py writes them outside the test (no block "exploratory")."""

    def made(step: str) -> dict[str, Any]:
        return {} if launch is None else {"exploratory": {"step": step, "launch": launch}}

    cache = root / "cache" / CHOSEN / f"run-{cache_job}"
    write_fake_json(
        cache / "run.json",
        {
            "step": "build_caches",
            "status": "done",
            "mode": {"name": "view", "view": CHOSEN},
            "settings": {"numerics": NUMERIC_RECORD, "width": WIDTH},
            "outputs": {
                "manifest.parquet": write_parquet(
                    cache / "manifest.parquet", cache_manifest(segments)
                )
            },
            **made("wordfree_cache"),
        },
    )
    write_fake_json(
        root / "derived" / "cache_check" / f"run-{verify_job}" / "run.json",
        {
            "step": "build_caches",
            "status": "done",
            "mode": {"name": "verify"},
            **made("wordfree_verify"),
        },
    )


def write_verdict(root: Path, chosen: str | None) -> None:
    path = root / "derived" / "wordfree" / f"verdict-{BUILD}" / "verdict.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    verdict = {
        "status": "done",
        "step": "wordfree_verdict",
        "launch": BUILD,
        "settings_sha256": SETTINGS.sha256,
        "chosen": chosen,
        "outcome": f"{chosen} passes" if chosen else "no version passes",
    }
    path.write_text(json.dumps(verdict), encoding="utf-8")


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Launch:
    return make_launch(tmp_path_factory.mktemp("built"))


@pytest.fixture
def launch(built: Launch, tmp_path: Path) -> Launch:
    return built.copy_to(tmp_path)


# Stand-ins for the GPU and the model --------------------------------------------------------------


class FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [dict(zip(("Yes", "No"), ANSWER_IDS, strict=True))[text]]


@dataclass
class FakeModel:
    """A loaded model: the run folder of its saved weights, or None for the untrained model."""

    source: Path | None
    cached: bool = False  # the pass-through stands in for the encoder
    config: Any = field(
        default_factory=lambda: SimpleNamespace(audio_config=SimpleNamespace(hidden_size=WIDTH))
    )


class FakePeft(FakeModel):
    def get_base_model(self) -> FakeModel:
        return self


class FakeWatch:
    """The overflow watch: flags what the stand-in's scoring says."""

    def __init__(self) -> None:
        self.flags: list[str] = []

    def __enter__(self) -> "FakeWatch":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def flagged(self) -> list[str]:
        return list(self.flags)

    def record(self) -> dict[str, Any]:
        numbers = {"calls": 1, "max_abs": 2.5, "at_clamp": len(self.flags), "non_finite": 0}
        return {"model.language_model.layers.0": {"output": numbers}}

    def largest(self, n: int = 5) -> list[tuple[str, float]]:
        return [(FLAG, 2.5)][:n]


@dataclass
class FakeCuda:
    """torch.cuda as the job reads it between two models: no GPU, or ``left`` bytes allocated."""

    left: int | None = None  # None: no GPU
    calls: list[str] = field(default_factory=list)

    def is_available(self) -> bool:
        return self.left is not None

    def synchronize(self) -> None:
        self.calls.append("synchronize")

    def empty_cache(self) -> None:
        self.calls.append("empty_cache")

    def memory_allocated(self) -> int:
        assert self.left is not None
        self.calls.append("memory_allocated")
        return self.left


@dataclass
class StandIn:
    """What needs a GPU or the model, on the synthetic workspace; knobs for the refusals."""

    launch: Launch
    numerics: dict[str, Any] = field(default_factory=lambda: dict(NUMERIC_RECORD))
    flagged_cache: str | None = None  # a view whose cache check flagged the language model
    x0_shift: float = 0.0  # added to every z on x0
    flag_on: str | None = None  # a view on whose scoring the watch flags a part
    non_finite_on: str | None = None  # a view whose first z is not finite
    cuda: FakeCuda = field(default_factory=FakeCuda)  # what stays allocated between models
    loads: list[str] = field(default_factory=list)  # "untrained" or a kept run's folder
    scored: list[tuple[str, int]] = field(default_factory=list)  # each call: view and clips
    prompts: set[int] = field(default_factory=set)
    restored: int = 0
    watch: FakeWatch | None = None
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)

    def install(self, module: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
        launch = self.launch
        monkeypatch.setattr(
            wordfree_common, "read_data_config", lambda: copy.deepcopy(launch.config)
        )
        monkeypatch.setattr(module, "torch", SimpleNamespace(cuda=self.cuda))
        monkeypatch.setattr(module, "EVALUATE", launch.base.evaluate_path)
        monkeypatch.setattr(module, "check_checkout", lambda settings: copy.deepcopy(GIT))
        monkeypatch.setattr(module, "gpu_facts", lambda: dict(GPU))
        monkeypatch.setattr(module, "stop_on_sigterm", lambda: None)
        monkeypatch.setattr(module, "set_numerics", self.set_numerics)
        monkeypatch.setattr(module, "pinned_cache", self.pinned_cache)
        monkeypatch.setattr(module, "local_snapshot", lambda pin, hf_home: hf_home / "snapshot")
        monkeypatch.setattr(
            module,
            "snapshot_record",
            lambda pin, snapshot: {"repo_id": pin.repo_id, "revision": pin.revision, "blobs": {}},
        )
        monkeypatch.setattr(module, "load_model", self.load_model)
        monkeypatch.setattr(module, "load_for_scoring", self.load_for_scoring)
        monkeypatch.setattr(module, "use_cached_encoder", self.use_cached_encoder)
        monkeypatch.setattr(module, "restore_encoder", self.restore_encoder)
        monkeypatch.setattr(module, "prompt_inputs", self.prompt_inputs)
        monkeypatch.setattr(module, "language_model_layers", self.language_model_layers)
        monkeypatch.setattr(module, "watch_layers", self.watch_layers)
        monkeypatch.setattr(module, "score_views", self.score_views)

    def set_numerics(self, threads: int) -> dict[str, Any]:
        assert threads == ENCODER_CACHE["cpu_threads"]
        return dict(self.numerics)

    def pinned_cache(
        self, workspace: Workspace, config: dict[str, Any], view: str, voxtral: Any
    ) -> PinnedCache:
        assert voxtral.name == "voxtral"
        pin = config["cache_runs"][view]
        folder = workspace.resolve(pin["run"])
        found = pd.read_parquet(folder / "manifest.parquet", columns=["segment", "session"])
        manifest = cache_manifest(found)
        info = {"settings": {"numerics": dict(NUMERIC_RECORD), "width": WIDTH}}
        run = CacheRun(pin["run"], folder, view, info, manifest, pin["sha256"], pd.DataFrame())
        flagged = (FLAG,) if view == self.flagged_cache else ()
        return PinnedCache(
            view,
            dict(pin),
            run,
            manifest.sort_values("segment", ignore_index=True),
            pin["verified_by"],
            flagged,
        )

    def load_model(self, snapshot: Path, device: str = "cuda") -> LoadedModel:
        assert snapshot.name == "snapshot"
        self.loads.append("untrained")
        processor = SimpleNamespace(tokenizer=FakeTokenizer())
        return LoadedModel(FakeModel(None), processor, 1.5)

    def load_for_scoring(self, snapshot: Path, folder: Path, device: str = "cuda") -> LoadedModel:
        assert snapshot.name == "snapshot"
        assert folder.name == "adapter"
        self.loads.append(folder.parent.relative_to(self.launch.root.resolve()).as_posix())
        processor = SimpleNamespace(tokenizer=FakeTokenizer())
        return LoadedModel(FakePeft(folder.parent, cached=True), processor, 1.5)

    def use_cached_encoder(self, model: FakeModel) -> str:
        assert not model.cached
        model.cached = True
        return "the encoder"

    def restore_encoder(self, model: FakeModel, encoder: str) -> None:
        assert model.cached
        assert encoder == "the encoder"
        model.cached = False
        self.restored += 1

    def prompt_inputs(self, processor: Any, n_chunks: int) -> dict[str, Any]:
        self.prompts.add(n_chunks)
        return {"input_ids": ("ids", n_chunks), "attention_mask": ("mask", n_chunks)}

    def language_model_layers(self, model: FakeModel, logits: bool = False) -> dict[str, Any]:
        assert logits
        return {}

    def watch_layers(self, layers: dict[str, Any]) -> FakeWatch:
        self.watch = FakeWatch()
        return self.watch

    def kept_scores(self, source: Path | None) -> pd.DataFrame:
        """The scores that exist: the pinned zero-shot scores, or a kept run's own."""
        if source is None:
            path = self.launch.root / self.launch.config["zeroshot_scores"]["run"] / SCORES
        else:
            path = source / SCORES
        if str(path) not in self.tables:
            self.tables[str(path)] = pd.read_parquet(path)
        return self.tables[str(path)]

    def z_of(self, model: FakeModel, view: str, segment: str) -> float:
        if view == "x0":
            table = self.kept_scores(model.source)
            rows = table[(table["view"] == "x0") & (table["segment"] == segment)]
            return float(rows["z"].iloc[0]) + self.x0_shift
        offset = 0 if model.source is None else len(model.source.name)
        return ((sum(map(ord, segment)) + offset) % 13) / 8 - 0.75

    def score_views(
        self,
        model: FakeModel,
        caches: dict[str, PinnedCache],
        prompts: dict[int, Any],
        answer_ids: tuple[int, int],
        width: int,
        segments: dict[str, list[str]] | None = None,
        state: Progress | None = None,
        on_clip: Callable[[int], None] | None = None,
    ) -> pd.DataFrame:
        assert model.cached, "scored with the model's own encoder in place"
        assert answer_ids == ANSWER_IDS
        assert width == WIDTH
        assert segments is not None
        assert set(segments) == set(caches)
        assert self.watch is not None
        parts = []
        done = 0
        for view, cache in caches.items():
            listed = [str(segment) for segment in segments[view]]
            rows = cache.manifest.set_index("segment")
            z = []
            for segment in listed:
                assert int(rows.loc[segment, "chunks"]) in prompts
                if state is not None:
                    state.segment = segment
                z.append(self.z_of(model, view, segment))
                done += 1
                if on_clip is not None:
                    on_clip(done)
            if view == self.non_finite_on:
                z[0] = float("nan")
            if view == self.flag_on:
                self.watch.flags.append(FLAG)
            self.scored.append((view, len(listed)))
            parts.append(
                pd.DataFrame(
                    {
                        "segment": listed,
                        "session": np.asarray(
                            [int(rows.loc[segment, "session"]) for segment in listed],
                            dtype=np.int64,
                        ),
                        "view": view,
                        "z": np.asarray(z, dtype=np.float64),
                    },
                    columns=list(SCORE_COLUMNS),
                )
            )
        if state is not None:
            state.segment = None
        return pd.concat(parts, ignore_index=True)


@dataclass
class Ended:
    """A run of the job that ended, and what it wrote to its two streams."""

    launch: Launch
    stand_in: StandIn
    out: str
    err: str
    ended: str  # "done" or "failed"
    task: int | None
    job: str

    @property
    def streams(self) -> str:
        return self.out + self.err

    @property
    def run_json(self) -> Path:
        return self.launch.out / f"task-{self.task}" / f"run-{self.job}" / "run.json"

    @property
    def info(self) -> dict[str, Any]:
        return json.loads(self.run_json.read_text(encoding="utf-8"))

    def failed_with(self, words: str) -> bool:
        lines = [line for line in self.out.splitlines() if line.startswith("FAILED: StepError")]
        return self.ended == "failed" and len(lines) == 1 and words in lines[0]


def run_job(
    launch: Launch,
    task: int | None,
    *,
    args: tuple[str, ...] = ARGS,
    job: str | None = JOB,
    stand_in: StandIn | None = None,
) -> Ended:
    """Run the job on the launch's workspace in a patch context of its own; it may fail."""
    used = stand_in or StandIn(launch)
    out, err = io.StringIO(), io.StringIO()
    ended = "done"
    with pytest.MonkeyPatch.context() as monkeypatch:
        module = load_script("wordfree_score")
        used.install(module, monkeypatch)
        monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)  # main() replaces it
        monkeypatch.setenv("LBW_WORKSPACE", str(launch.root))
        if job is None:
            monkeypatch.delenv("SLURM_JOB_ID", raising=False)
        else:
            monkeypatch.setenv("SLURM_JOB_ID", job)
        monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # the job sets it
        if task is None:
            monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
        else:
            monkeypatch.setenv("SLURM_ARRAY_TASK_ID", str(task))
        monkeypatch.setattr(sys, "argv", ["wordfree_score.py", *args])
        umask = os.umask(0o022)
        os.umask(umask)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                module.main()
            except SystemExit:
                ended = "failed"
            finally:
                os.umask(umask)  # main() sets the job's own
    return Ended(launch, used, out.getvalue(), err.getvalue(), ended, task, job or "")


def read_record(launch: Launch, name: str) -> dict[str, Any]:
    return json.loads((launch.out / f"{name}.json").read_text(encoding="utf-8"))


def fold_sessions(launch: Launch, number: int, fold: int) -> list[int]:
    return launch.base.fold_sessions(number, fold)


def run_of(launch: Launch, key: tuple[str, int, int]) -> str:
    return launch.base.evaluate["runs"][key[0]][f"r{key[1]}"][f"f{key[2]}"]["run"]


def written(launch: Launch) -> list[str]:
    """The scores files and records in the launch's scores folder, by name."""
    if not launch.out.is_dir():
        return []
    return sorted(path.name for path in launch.out.iterdir() if path.is_file())


# The task map and the request ---------------------------------------------------------------------


def test_task_map_has_seven_tasks_with_both_rounds(module: ModuleType) -> None:
    assert module.task_count((1, 2)) == 7  # the launcher's --array=0-6
    assert [module.task_group(task, (1, 2)) for task in range(7)] == TASKS


def test_task_map_has_four_tasks_with_round_one(module: ModuleType) -> None:
    assert module.task_count((1,)) == 4  # the launcher's --array=0-3
    assert [module.task_group(task, (1,)) for task in range(4)] == [
        None,
        ("b0", 1),
        ("b1", 1),
        ("cpg", 1),
    ]


@pytest.mark.parametrize(("task", "rounds"), [(7, (1, 2)), (4, (1,)), (-1, (1, 2)), (99, (1,))])
def test_task_map_refuses_a_task_out_of_range(module: ModuleType, task: int, rounds: tuple) -> None:
    with pytest.raises(StepError, match="is none of the"):
        module.task_group(task, rounds)


def test_task_map_covers_every_kept_run_once(module: ModuleType) -> None:
    for rounds in ((1, 2), (1,)):
        groups = module.task_groups(rounds)
        runs = [(arm, number, fold) for arm, number in groups for fold in module.FOLDS]
        assert len(runs) == len(set(runs)) == 15 * len(rounds)
        assert {arm for arm, _ in groups} == set(SETTINGS.step3.scored_pilot_arms)


def test_request_reads_arguments_and_task(module: ModuleType) -> None:
    request = module.parse_request(list(ARGS), "6")
    assert (request.build, request.cache_job, request.verify_job) == (BUILD, CACHE_JOB, VERIFY_JOB)
    assert (request.rounds, request.task, request.group) == ((1, 2), 6, ("cpg", 2))
    request = module.parse_request([BUILD, CACHE_JOB, VERIFY_JOB, "1"], "0")
    assert (request.rounds, request.task, request.group) == ((1,), 0, None)


@pytest.mark.parametrize(
    ("args", "task", "words"),
    [
        (ARGS[:3], "0", "usage"),
        ((*ARGS, "extra"), "0", "usage"),
        (("50a1", CACHE_JOB, VERIFY_JOB, "1,2"), "0", "the build job must be a Slurm job ID"),
        ((BUILD, "", VERIFY_JOB, "1,2"), "0", "the cache job must be a Slurm job ID"),
        ((BUILD, CACHE_JOB, "../x", "1,2"), "0", "the verify job must be a Slurm job ID"),
        ((BUILD, CACHE_JOB, VERIFY_JOB, "2"), "0", "<rounds> is 1,2 or 1"),
        ((BUILD, CACHE_JOB, VERIFY_JOB, "2,1"), "0", "<rounds> is 1,2 or 1"),
        ((BUILD, CACHE_JOB, VERIFY_JOB, "1, 2"), "0", "<rounds> is 1,2 or 1"),
        (ARGS, None, "submit this job as an array"),
        (ARGS, "", "submit this job as an array"),
        (ARGS, "-1", "submit this job as an array"),
        (ARGS, "7", "task 7 is none of the 7 tasks"),
        ((BUILD, CACHE_JOB, VERIFY_JOB, "1"), "4", "task 4 is none of the 4 tasks"),
    ],
)
def test_request_refuses(module: ModuleType, args: tuple, task: str | None, words: str) -> None:
    with pytest.raises(StepError, match=re.escape(words)):
        module.parse_request(list(args), task)


# The gap check --------------------------------------------------------------------------------------


def scores(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [(segment, int(segment[:3]), view, z) for segment, view, z in rows],
        columns=list(SCORE_COLUMNS),
    )


KEPT = scores(
    [
        ("300_000", "x0", 0.5),
        ("300_001", "x0", -1.25),
        ("300_000", "rev", 9.0),
        ("301_000", "x0", 2.0),
    ]
)


def test_gap_is_zero_when_every_score_is_met_again(module: ModuleType) -> None:
    again = scores([("300_001", "x0", -1.25), ("300_000", "x0", 0.5)])
    assert module.largest_gap(again, KEPT) == 0.0


def test_gap_is_the_largest_difference_on_x0_only(module: ModuleType) -> None:
    again = scores([("300_000", "x0", 0.5 + 2**-10), ("301_000", "x0", 2.0 - 2**-9)])
    assert module.largest_gap(again, KEPT) == 2**-9  # rev's 9.0 for 300_000 is not read


def test_gap_check_takes_the_tolerance_itself(module: ModuleType) -> None:
    module.check_gap(0.0, 1e-3, "a run")
    module.check_gap(2**-10, 2**-10, "a run")
    with pytest.raises(StepError, match="a run: x0 scored again differs"):
        module.check_gap(2**-9, 2**-10, "a run")


def test_gap_check_tolerance_is_the_settings(module: ModuleType) -> None:
    assert SETTINGS.step3.check_tolerance == 1e-3
    assert SETTINGS.step3.check_segments == 8
    module.check_gap(2**-10, SETTINGS.step3.check_tolerance, "a run")  # 0.0009765625
    with pytest.raises(StepError):
        module.check_gap(0.0011, SETTINGS.step3.check_tolerance, "a run")


@pytest.mark.parametrize(
    "again",
    [
        scores([("300_000", "x0", 0.5), ("302_000", "x0", 0.5)]),  # no kept z
        scores([("300_000", "x0", float("nan"))]),
        scores([("300_000", "x0", float("inf"))]),
        scores([("300_000", "x0", 0.5), ("300_001", "x0", -float("inf"))]),
    ],
)
def test_gap_is_infinite_without_a_finite_kept_score(
    module: ModuleType, again: pd.DataFrame
) -> None:
    gap = module.largest_gap(again, KEPT)
    assert gap == float("inf")
    with pytest.raises(StepError, match="differs"):
        module.check_gap(gap, 1e-3, "a run")


def test_gap_of_a_kept_score_that_is_not_finite_is_refused(module: ModuleType) -> None:
    kept = scores([("300_000", "x0", float("nan"))])
    gap = module.largest_gap(scores([("300_000", "x0", 0.5)]), kept)
    with pytest.raises(StepError):
        module.check_gap(gap, 1e-3, "a run")


def test_gap_check_refuses_nan(module: ModuleType) -> None:
    with pytest.raises(StepError):
        module.check_gap(float("nan"), 1e-3, "a run")


def test_gap_refuses_nothing_scored_again_and_kept_scores_twice(module: ModuleType) -> None:
    with pytest.raises(StepError, match="nothing to compare"):
        module.largest_gap(scores([]), KEPT)
    twice = scores([("300_000", "x0", 0.5), ("300_000", "x0", 0.5)])
    with pytest.raises(StepError, match="1 segments of x0 twice"):
        module.largest_gap(scores([("300_000", "x0", 0.5)]), twice)


# Writing once, and keeping what exists ----------------------------------------------------------


def a_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "segment": ["300_000", "300_001"],
            "session": np.asarray([300, 300], dtype=np.int64),
            "view": "shuf",
            "z": np.asarray([0.125, -2.5], dtype=np.float64),
        },
        columns=list(SCORE_COLUMNS),
    )


MADE_FROM = {"launch": BUILD, "chosen": CHOSEN, "cache_job": CACHE_JOB, "verify_job": VERIFY_JOB}


def test_nothing_written_is_not_scored(module: ModuleType, tmp_path: Path) -> None:
    assert not module.scored_already(tmp_path, "zeroshot", MADE_FROM)


def test_written_pair_is_kept(module: ModuleType, tmp_path: Path) -> None:
    made = {"arm": "zeroshot", "exploratory": {"step": "wordfree_score", **MADE_FROM}}
    sha256 = module.write_scores(tmp_path, "zeroshot", a_table(), made)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["zeroshot.json", "zeroshot.parquet"]
    record = json.loads((tmp_path / "zeroshot.json").read_text(encoding="utf-8"))
    assert record == {**made, "status": "done", "scores_sha256": sha256}
    assert sha256_of(tmp_path / "zeroshot.parquet") == sha256
    back = pd.read_parquet(tmp_path / "zeroshot.parquet")
    assert back.equals(a_table())
    assert module.scored_already(tmp_path, "zeroshot", MADE_FROM)


@pytest.mark.parametrize("key", [*MADE_FROM, None])
def test_a_pair_made_from_other_inputs_is_refused(
    module: ModuleType, tmp_path: Path, key: str | None
) -> None:
    exploratory: dict[str, Any] = {"step": "wordfree_score", **MADE_FROM}
    if key is None:
        exploratory = {}  # a record that names none of its inputs
    else:
        exploratory[key] = "6999"
    module.write_scores(tmp_path, "zeroshot", a_table(), {"exploratory": exploratory})
    named = list(MADE_FROM) if key is None else [key]
    wanted = ", ".join(f"{name} {MADE_FROM[name]}" for name in named)
    with pytest.raises(StepError, match=re.escape(f"does not name this task's {wanted};")):
        module.scored_already(tmp_path, "zeroshot", MADE_FROM)
    assert tuple(MADE_FROM) == module.MADE_FROM


def test_a_record_alone_is_scored_again(module: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "zeroshot.json").write_text('{"status": "done"}', encoding="utf-8")
    assert not module.scored_already(tmp_path, "zeroshot", MADE_FROM)


@pytest.mark.parametrize(
    "record",
    [
        None,  # no record
        "not json {",
        '["a list"]',
        '{"status": "running", "scores_sha256": "SHA"}',
        '{"status": "done", "scores_sha256": "0000"}',
        '{"status": "done"}',
    ],
)
def test_scores_without_a_matching_record_are_refused(
    module: ModuleType, tmp_path: Path, record: str | None
) -> None:
    a_table().to_parquet(tmp_path / "zeroshot.parquet", index=False)
    if record is not None:
        text = record.replace("SHA", sha256_of(tmp_path / "zeroshot.parquet"))
        (tmp_path / "zeroshot.json").write_text(text, encoding="utf-8")
    with pytest.raises(StepError, match="never overwrites scores"):
        module.scored_already(tmp_path, "zeroshot", MADE_FROM)


# The untrained model (task 0) ---------------------------------------------------------------------


def test_untrained_model_scores_every_segment_of_the_chosen_version(launch: Launch) -> None:
    ended = run_job(launch, 0)
    assert ended.ended == "done", ended.streams
    every = launch.segments()
    assert ended.stand_in.loads == ["untrained"]
    assert ended.stand_in.scored == [("x0", 8), (CHOSEN, len(every))]
    assert ended.stand_in.restored == 1  # the model's own encoder back after scoring
    assert ended.stand_in.prompts == {1, 2}  # the long segment's two chunks too
    assert written(launch) == ["zeroshot.json", "zeroshot.parquet"]
    table = pd.read_parquet(launch.out / "zeroshot.parquet")
    assert tuple(table.columns) == SCORE_COLUMNS
    assert list(table["segment"]) == every
    assert set(table["view"]) == {CHOSEN}
    assert np.isfinite(table["z"]).all()
    record = read_record(launch, "zeroshot")
    assert record["status"] == "done"
    assert record["scores_sha256"] == sha256_of(launch.out / "zeroshot.parquet")
    assert (record["step"], record["arm"], record["view"]) == ("wordfree_score", "zeroshot", CHOSEN)
    assert (record["clips"], record["participants"]) == (len(every), 40)
    assert record["x0_check"] == {
        "segments": 8,
        "largest_gap": 0.0,
        "exact": True,
        "tolerance": 1e-3,
        "against": f"{launch.config['zeroshot_scores']['run']}/scores.parquet",
    }
    assert (record["watch_flagged"], record["non_finite"]) == (0, 0)
    assert record["label_free"] == label_free(table["z"].to_numpy())
    assert (record["launch"], record["task"], record["job"]) == (BUILD, 0, JOB)
    exploratory = record["exploratory"]
    assert exploratory["step"] == "wordfree_score"
    assert exploratory["launch"] == BUILD
    assert exploratory["chosen"] == CHOSEN
    assert exploratory["data_config"] == f"derived/wordfree/configs/data-{JOB}.yaml"
    assert exploratory["settings"]["sha256"] == SETTINGS.sha256
    assert record["task_record"] == ended.run_json.relative_to(launch.root).as_posix()
    info = ended.info
    assert info["status"] == "done"
    assert info["results"]["scored"] == ["zeroshot.parquet"]
    assert info["results"]["kept"] == []
    assert info["settings"]["numerics"] == NUMERIC_RECORD
    assert info["settings"]["width"] == WIDTH
    assert set(info["inputs"]["caches"]) == {"x0", CHOSEN}
    assert info["exploratory"] == exploratory
    assert_only_aggregates_leave(ended.run_json, ended.streams)
    assert_only_aggregates_leave(launch.out / "zeroshot.json", "")
    assert not list(launch.out.rglob("*.tmp"))


def test_data_config_pins_the_chosen_version(launch: Launch) -> None:
    ended = run_job(launch, 0)
    assert ended.ended == "done", ended.streams
    path = launch.root / "derived" / "wordfree" / "configs" / f"data-{JOB}.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    view = launch.root / "views" / CHOSEN / f"run-{BUILD}" / "manifest.parquet"
    cache = launch.root / "cache" / CHOSEN / f"run-{CACHE_JOB}" / "manifest.parquet"
    assert config["view_runs"][CHOSEN] == {
        "run": f"views/{CHOSEN}/run-{BUILD}",
        "sha256": sha256_of(view),
    }
    assert config["cache_runs"][CHOSEN] == {
        "run": f"cache/{CHOSEN}/run-{CACHE_JOB}",
        "sha256": sha256_of(cache),
        "verified_by": f"derived/cache_check/run-{VERIFY_JOB}",
    }
    for key in ("labels", "partitions", "zeroshot_scores", "encoder_cache"):
        assert config[key] == launch.config[key]
    assert ended.info["data_config"]["sha256"] == sha256_of(path)


def test_untrained_model_scores_are_kept_when_the_task_runs_again(launch: Launch) -> None:
    first = run_job(launch, 0)
    assert first.ended == "done", first.streams
    sha256 = sha256_of(launch.out / "zeroshot.parquet")
    again = run_job(launch, 0, job="5101")
    assert again.ended == "done", again.streams
    assert again.stand_in.loads == []  # no model loaded
    assert "zeroshot.parquet: already scored, kept" in again.out
    assert again.info["results"]["scored"] == []
    assert again.info["results"]["kept"] == ["zeroshot.parquet"]
    assert sha256_of(launch.out / "zeroshot.parquet") == sha256


def test_untrained_model_within_the_tolerance_passes(launch: Launch) -> None:
    ended = run_job(launch, 0, stand_in=StandIn(launch, x0_shift=2**-10))
    assert ended.ended == "done", ended.streams
    check = read_record(launch, "zeroshot")["x0_check"]
    assert (check["largest_gap"], check["exact"]) == (2**-10, False)


def test_untrained_model_that_misses_the_pinned_scores_writes_nothing(launch: Launch) -> None:
    ended = run_job(launch, 0, stand_in=StandIn(launch, x0_shift=0.01))
    assert ended.failed_with("the untrained model: x0 scored again differs")
    assert ended.stand_in.scored == [("x0", 8)]  # W never scored
    assert ended.stand_in.restored == 1
    assert written(launch) == []
    info = ended.info
    assert info["status"] == "failed"
    assert "differs" in info["error"]["message"]
    assert_only_aggregates_leave(ended.run_json, ended.streams)


@pytest.mark.parametrize("view", ["x0", CHOSEN])
def test_a_flagged_part_writes_nothing(launch: Launch, view: str) -> None:
    ended = run_job(launch, 0, stand_in=StandIn(launch, flag_on=view))
    assert ended.failed_with("the watch flagged 1 parts")
    expected = [("x0", 8)] if view == "x0" else [("x0", 8), (CHOSEN, len(launch.segments()))]
    assert ended.stand_in.scored == expected
    assert written(launch) == []
    assert ended.info["status"] == "failed"


def test_a_score_that_is_not_finite_writes_nothing(launch: Launch) -> None:
    ended = run_job(launch, 0, stand_in=StandIn(launch, non_finite_on=CHOSEN))
    assert ended.failed_with(f"1 z of {CHOSEN} are not finite")
    assert written(launch) == []


def test_a_score_that_is_not_finite_on_x0_is_a_mismatch(launch: Launch) -> None:
    ended = run_job(launch, 0, stand_in=StandIn(launch, non_finite_on="x0"))
    assert ended.failed_with("x0 scored again differs")
    assert written(launch) == []


def test_half_written_scores_are_refused(launch: Launch) -> None:
    launch.out.mkdir(parents=True)
    a_table().to_parquet(launch.out / "zeroshot.parquet", index=False)
    ended = run_job(launch, 0)
    assert ended.failed_with("never overwrites scores")
    assert ended.stand_in.loads == []
    assert written(launch) == ["zeroshot.parquet"]


def another_cache(launch: Launch) -> tuple[str, ...]:
    """A second cache of W and its check of the launch, and the arguments of a task on them."""
    write_cache(launch.root, launch.x0_manifest(), "5004", "5005", BUILD)
    return (BUILD, "5004", "5005", "1,2")


@pytest.mark.parametrize("task", [0, 1])
def test_scores_made_from_another_cache_are_refused_when_the_task_runs_again(
    launch: Launch, task: int
) -> None:
    first = run_job(launch, task)
    assert first.ended == "done", first.streams
    before = {name: sha256_of(launch.out / name) for name in written(launch)}
    again = run_job(launch, task, args=another_cache(launch), job="5101")
    assert again.failed_with("does not name this task's cache_job 5004, verify_job 5005;")
    assert again.stand_in.loads == []
    assert {name: sha256_of(launch.out / name) for name in written(launch)} == before
    assert again.info["status"] == "failed"


# The pilot's kept runs (tasks from 1) -------------------------------------------------------------


def test_kept_runs_score_their_test_folds(launch: Launch) -> None:
    ended = run_job(launch, 1)  # b0, round 1: the first runs' commit
    assert ended.ended == "done", ended.streams
    keys = [("b0", 1, fold) for fold in range(1, 6)]
    names = [Path(run_of(launch, key)).name for key in keys]
    assert ended.stand_in.loads == [run_of(launch, key) for key in keys]
    assert written(launch) == sorted(
        f"{name}.{suffix}" for name in names for suffix in ("json", "parquet")
    )
    for key, name in zip(keys, names, strict=True):
        test = fold_sessions(launch, 1, key[2])
        table = pd.read_parquet(launch.out / f"{name}.parquet")
        assert tuple(table.columns) == SCORE_COLUMNS
        assert list(table["segment"]) == launch.segments(test)
        assert set(table["session"]) == set(test)
        assert set(table["view"]) == {CHOSEN}
        record = read_record(launch, name)
        assert record["status"] == "done"
        assert record["scores_sha256"] == sha256_of(launch.out / f"{name}.parquet")
        assert (record["run"], record["arm"], record["round"], record["fold"]) == (
            run_of(launch, key),
            *key,
        )
        assert (record["view"], record["clips"], record["participants"]) == (
            CHOSEN,
            len(table),
            len(test),
        )
        assert record["x0_check"] == {
            "segments": 8,
            "largest_gap": 0.0,
            "exact": True,
            "tolerance": 1e-3,
            "against": f"{run_of(launch, key)}/scores.parquet",
        }
        assert (record["watch_flagged"], record["non_finite"]) == (0, 0)
        assert record["adapter_sha256"] == sha256_of(launch.adapter(key))
        assert record["counts_by"].startswith("the first runs' commit")
        assert record["exploratory"]["launch"] == BUILD
        assert_only_aggregates_leave(launch.out / f"{name}.json", "")
    assert ended.stand_in.scored == [
        (view, count)
        for key in keys
        for view, count in (
            ("x0", 8),
            (CHOSEN, len(launch.segments(fold_sessions(launch, 1, key[2])))),
        )
    ]
    info = ended.info
    assert info["status"] == "done"
    assert info["scores"] == {"arm": "b0", "round": 1}
    assert info["results"]["scored"] == [f"{name}.parquet" for name in names]
    assert info["inputs"]["evaluate"]["sha256"] == sha256_of(launch.base.evaluate_path)
    assert_only_aggregates_leave(ended.run_json, ended.streams)


def test_kept_runs_of_a_released_arm(launch: Launch) -> None:
    ended = run_job(launch, 4)  # b1, round 2: runs of the release tag
    assert ended.ended == "done", ended.streams
    keys = [("b1", 2, fold) for fold in range(1, 6)]
    for key in keys:
        record = read_record(launch, Path(run_of(launch, key)).name)
        assert record["counts_by"] == "the newest release tag of its clone, v0.1.0"


def test_the_planted_score_never_leaves(launch: Launch) -> None:
    ended = run_job(launch, 6)  # cpg, round 2: the planted run's first participant on x0
    assert ended.ended == "done", ended.streams
    name = Path(run_of(launch, PLANTED_RUN)).name
    planted = fold_sessions(launch, *PLANTED_RUN[1:])[0]
    assert any(segment.startswith(f"{planted}_") for segment in launch.segments([planted]))
    texts = [ended.streams, ended.run_json.read_text(encoding="utf-8")]
    texts += [path.read_text(encoding="utf-8") for path in launch.out.glob("*.json")]
    for text in texts:
        assert "12.345" not in text
        assert "12.346" not in text
    assert f"{PLANTED_Z}" not in ended.streams
    assert read_record(launch, name)["x0_check"]["largest_gap"] == 0.0


def test_round_one_only(launch: Launch) -> None:
    ended = run_job(launch, 3, args=(BUILD, CACHE_JOB, VERIFY_JOB, "1"))
    assert ended.ended == "done", ended.streams
    assert ended.info["scores"] == {"arm": "cpg", "round": 1}
    assert ended.info["arguments"]["rounds"] == [1]
    assert len(ended.stand_in.loads) == 5
    assert all("/pilot-cpg-r1-" in load for load in ended.stand_in.loads)


def test_kept_runs_are_kept_when_the_task_runs_again(launch: Launch) -> None:
    first = run_job(launch, 2)
    assert first.ended == "done", first.streams
    before = {name: sha256_of(launch.out / name) for name in written(launch)}
    again = run_job(launch, 2, job="5101")
    assert again.ended == "done", again.streams
    assert again.stand_in.loads == []
    assert again.out.count("already scored, kept") == 5
    assert {name: sha256_of(launch.out / name) for name in written(launch)} == before
    assert len(again.info["results"]["kept"]) == 5


def test_a_run_scored_before_is_kept_and_the_rest_scored(launch: Launch) -> None:
    first = run_job(launch, 5)
    assert first.ended == "done", first.streams
    names = [Path(run_of(launch, ("cpg", 1, fold))).name for fold in range(1, 6)]
    for name in names[1:]:
        (launch.out / f"{name}.parquet").unlink()
        (launch.out / f"{name}.json").unlink()
    again = run_job(launch, 5, job="5101")
    assert again.ended == "done", again.streams
    assert again.info["results"]["kept"] == [f"{names[0]}.parquet"]
    assert again.info["results"]["scored"] == [f"{name}.parquet" for name in names[1:]]
    assert len(again.stand_in.loads) == 4


def test_a_kept_run_that_misses_its_own_scores_writes_nothing(launch: Launch) -> None:
    ended = run_job(launch, 1, stand_in=StandIn(launch, x0_shift=0.002))
    first = run_of(launch, ("b0", 1, 1))
    assert ended.failed_with(f"{first}: x0 scored again differs")
    assert ended.stand_in.scored == [("x0", 8)]
    assert written(launch) == []
    assert ended.info["status"] == "failed"


def test_a_kept_run_flagged_on_the_chosen_version_writes_nothing(launch: Launch) -> None:
    ended = run_job(launch, 1, stand_in=StandIn(launch, flag_on=CHOSEN))
    assert ended.failed_with("the watch flagged 1 parts")
    assert written(launch) == []


@dataclass
class DropsOne(StandIn):
    """A stand-in whose scores of the chosen version lack their last segment."""

    def score_views(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
        table = super().score_views(*args, **kwargs)
        return table.iloc[:-1] if set(table["view"]) == {CHOSEN} else table


@pytest.mark.parametrize(
    ("task", "words"),
    [(0, "do not hold every segment once"), (1, "do not hold exactly its test fold")],
)
def test_scores_of_the_chosen_version_without_a_segment_write_nothing(
    launch: Launch, task: int, words: str
) -> None:
    ended = run_job(launch, task, stand_in=DropsOne(launch))
    assert ended.failed_with(words)
    assert written(launch) == []


def test_a_scoring_model_left_on_the_gpu_stops_the_next_load(launch: Launch) -> None:
    stand_in = StandIn(launch, cuda=FakeCuda(left=MAX_LEFT_BYTES + 1))
    ended = run_job(launch, 1, stand_in=stand_in)
    first = run_of(launch, ("b0", 1, 1))
    assert ended.failed_with(
        f"{MAX_LEFT_BYTES + 1:,} bytes stay allocated on the GPU after the scoring model of {first}"
    )
    assert ended.stand_in.loads == [first]  # the next model never loads
    name = Path(first).name
    assert written(launch) == [f"{name}.json", f"{name}.parquet"]  # kept for the next run
    assert ended.stand_in.cuda.calls == ["synchronize", "empty_cache", "memory_allocated"]
    assert ended.info["results"]["scored"] == [f"{name}.parquet"]


def test_at_most_the_bound_left_on_the_gpu_lets_each_next_model_load(launch: Launch) -> None:
    ended = run_job(launch, 1, stand_in=StandIn(launch, cuda=FakeCuda(left=MAX_LEFT_BYTES)))
    assert ended.ended == "done", ended.streams
    assert len(ended.stand_in.loads) == 5
    # Checked before each load but the first, as train.release_scoring checks between epochs.
    assert ended.stand_in.cuda.calls == ["synchronize", "empty_cache", "memory_allocated"] * 4


def test_saved_weights_that_changed_are_refused_before_any_model(launch: Launch) -> None:
    launch.adapter(("b0", 1, 3)).write_bytes(b"other weights")
    ended = run_job(launch, 1)
    assert ended.failed_with("its saved weights are not the ones its run.json lists")
    assert ended.stand_in.loads == []
    assert written(launch) == []


def test_a_kept_run_that_does_not_match_its_pin_is_refused(launch: Launch) -> None:
    folder = launch.base.folder(("b1", 1, 2))
    (folder / "scores.parquet").write_bytes((folder / "scores.parquet").read_bytes() + b"\0")
    ended = run_job(launch, 3)
    assert ended.failed_with("does not match its pin")
    assert ended.stand_in.loads == []


# What stops a task before any model ---------------------------------------------------------------


def test_a_cache_check_that_flagged_the_language_model_stops_the_job(launch: Launch) -> None:
    ended = run_job(launch, 0, stand_in=StandIn(launch, flagged_cache=CHOSEN))
    assert ended.failed_with("flagged 1 parts of the language model")
    assert ended.stand_in.loads == []
    assert ended.info["status"] == "failed"
    assert ended.info["inputs"]["cache_checks"][CHOSEN]["lm_flagged"] == [FLAG]


def test_other_numeric_settings_stop_the_job(launch: Launch) -> None:
    numerics = {**NUMERIC_RECORD, "omp_num_threads": "8"}
    ended = run_job(launch, 1, stand_in=StandIn(launch, numerics=numerics))
    assert ended.failed_with("other numeric settings than this job's")
    assert ended.stand_in.loads == []


@pytest.mark.parametrize(
    ("task", "args", "words"),
    [
        (None, ARGS, "submit this job as an array"),
        (7, ARGS, "task 7 is none of the 7 tasks"),
        (4, (BUILD, CACHE_JOB, VERIFY_JOB, "1"), "task 4 is none of the 4 tasks"),
        (0, ARGS[:3], "usage"),
        (0, (BUILD, CACHE_JOB, VERIFY_JOB, "3"), "<rounds> is 1,2 or 1"),
        (0, ("6001", CACHE_JOB, VERIFY_JOB, "1,2"), "no verdict of launch 6001"),
        (0, (BUILD, "6002", VERIFY_JOB, "1,2"), f"cache/{CHOSEN}/run-6002 has no run.json"),
        (0, (BUILD, CACHE_JOB, "6003", "1,2"), "derived/cache_check/run-6003 has no run.json"),
    ],
)
def test_a_wrong_request_is_refused(
    launch: Launch, task: int | None, args: tuple, words: str
) -> None:
    ended = run_job(launch, task, args=args)
    assert ended.failed_with(words), ended.streams
    assert ended.stand_in.loads == []
    assert written(launch) == []


@pytest.mark.parametrize(
    ("which", "launch_of"),
    [("cache", "4999"), ("check", "4999"), ("cache", None), ("check", None)],
)
def test_a_cache_or_check_of_another_launch_stops_the_job(
    launch: Launch, which: str, launch_of: str | None
) -> None:
    """As the training job: W's cache and its check must name this launch, not another or none
    (a cache that build_caches.py made outside the test names none)."""
    cache_job, verify_job = ("5004", VERIFY_JOB) if which == "cache" else (CACHE_JOB, "5005")
    write_cache(launch.root, launch.x0_manifest(), "5004", "5005", launch_of)
    run = f"cache/{CHOSEN}/run-5004" if which == "cache" else "derived/cache_check/run-5005"
    ended = run_job(launch, 0, args=(BUILD, cache_job, verify_job, "1,2"))
    assert ended.failed_with(f"{run} is not a run of the word-free launch {BUILD}")
    assert ended.stand_in.loads == []
    assert written(launch) == []


def test_no_chosen_version_stops_the_job(launch: Launch) -> None:
    write_verdict(launch.root, None)
    ended = run_job(launch, 0)
    assert ended.failed_with("step 2 chose no version in launch 5001")
    assert not launch.out.exists()


def test_a_job_outside_slurm_is_refused(launch: Launch) -> None:
    ended = run_job(launch, 0, job=None)
    assert ended.failed_with("submit this as a Slurm job")
    assert not launch.out.exists()


def test_the_script_refuses_without_arguments() -> None:
    """The entry point as the job file runs it: its imports resolve, and it refuses cleanly."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("SLURM_")}
    result = subprocess.run(
        [sys.executable, "scripts/wordfree_score.py"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 1
    assert result.stdout.strip().splitlines()[-1].startswith("FAILED: StepError: usage:")
    assert result.stderr == "" or "Traceback" not in result.stderr


# Contracts with the code that the job calls -------------------------------------------------------

# Each call of the job: the function, the names of the positional arguments that it passes, in
# their order, and the keywords that it passes.
CALLS: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
    ("pinned_cache", ("workspace", "config", "view", "voxtral"), ()),
    ("set_numerics", ("threads",), ()),
    ("load_pins", ("path",), ()),
    ("local_snapshot", ("pin", "hf_home"), ()),
    ("snapshot_record", ("pin", "snapshot"), ()),
    ("load_model", ("snapshot",), ()),
    ("load_for_scoring", ("snapshot", "folder"), ()),
    ("answer_token_ids", ("tokenizer",), ()),
    ("prompt_inputs", ("processor", "n_chunks"), ()),
    ("watch_layers", ("layers",), ()),
    ("language_model_layers", ("model",), ("logits",)),
    ("use_cached_encoder", ("model",), ()),
    ("restore_encoder", ("model", "encoder"), ()),
    (
        "score_views",
        ("model", "caches", "prompts", "answer_ids", "width", "segments"),
        ("state", "on_clip"),
    ),
    ("watch_summary", ("watch",), ()),
    ("label_free", ("z",), ()),
    ("load_zeroshot_scores", ("workspace", "config"), ()),
    ("read_settings", ("path",), ()),
    ("pinned_run", ("root", "key", "pin", "config", "first_runs_commit"), ()),
    ("load_pinned_partitions", ("workspace", "config"), ()),
    ("environment", ("packages",), ()),
    ("gpu_facts", (), ()),
    ("peak_memory_gb", (), ()),
    ("record_failure", ("error", "progress"), ()),
    ("write_json", ("path", "data"), ()),
    ("sha256_file", ("path",), ()),
    ("stop_on_sigterm", (), ()),
    ("utc_now", (), ()),
    ("get_workspace", (), ()),
    ("built_view_pins", ("workspace", "build_job", "versions"), ()),
    ("built_cache_pin", ("workspace", "version", "cache_job", "verify_job"), ()),
    ("read_done", ("workspace", "run"), ()),
    ("write_data_config", ("workspace", "job", "view_runs", "cache_runs"), ()),
    ("read_verdict", ("workspace", "build_job", "settings"), ()),
    ("exploratory_record", ("step", "git", "launch", "settings"), ("chosen", "task", "rounds")),
    ("scores_dir", ("workspace", "build_job"), ()),
    ("check_checkout", ("settings",), ()),
    ("job_id", (), ()),
    ("whole_id", ("value", "name"), ()),
    ("load_settings", (), ()),
]


@pytest.mark.parametrize(("name", "positional", "keywords"), CALLS, ids=[call[0] for call in CALLS])
def test_each_call_fits_its_signature(
    module: ModuleType, name: str, positional: tuple[str, ...], keywords: tuple[str, ...]
) -> None:
    signature = inspect.signature(getattr(module, name))
    assert list(signature.parameters)[: len(positional)] == list(positional)
    signature.bind(*positional, **dict.fromkeys(keywords))


def test_each_call_is_the_library_own(module: ModuleType) -> None:
    for name, _, _ in CALLS:
        function = getattr(module, name)
        owner = function.__module__
        assert owner.startswith("listening_beyond_words.") or owner == "wordfree_common", name


def test_class_methods_fit(module: ModuleType) -> None:
    assert list(inspect.signature(module.CacheSettings.from_config).parameters) == ["config"]
    assert list(inspect.signature(module.EvaluateSettings.from_config).parameters) == ["config"]
    for method in ("flagged", "record", "largest", "__enter__", "__exit__"):
        assert callable(getattr(LayerWatch, method))


def test_fields_that_the_job_reads() -> None:
    def names(cls: type) -> set[str]:
        return {item.name for item in fields(cls)}

    assert {"view", "pin", "run", "manifest", "check", "lm_flagged"} <= names(PinnedCache)
    assert {"run", "folder", "view", "info", "manifest"} <= names(CacheRun)
    assert {"key", "pin", "record", "counts_by"} <= names(Kept)
    assert isinstance(Kept.run, property)
    assert {"run", "scores_sha256", "record_sha256"} <= names(RunPin)
    assert {"model", "processor", "largest_weight"} <= names(LoadedModel)
    assert {"runs", "first_runs_commit"} <= names(EvaluateSettings)
    assert {"run_dir", "info", "segment"} <= names(Progress)
    assert {"line", "frames"} <= names(Failure)
    assert {"check_segments", "check_tolerance", "scored_pilot_arms", "rounds"} <= names(
        type(SETTINGS.step3)
    )
    for name in ("root", "derived", "hf_home"):
        assert hasattr(Workspace(Path("/")), name)
    assert {"segment", "session", "chunks"} <= set(CACHE_COLUMNS)


def test_constants_that_the_job_shares(module: ModuleType) -> None:
    assert SCORE_COLUMNS == ("segment", "session", "view", "z")
    assert SCORES == "scores.parquet"
    assert ADAPTER_FILE == "adapter_model.safetensors"
    train = (REPO / "scripts" / "train.py").read_text(encoding="utf-8")
    assert re.search(rf'^ADAPTER = "{module.ADAPTER}"$', train, re.MULTILINE)  # its folder
    assert SETTINGS.step3.scored_pilot_arms == module.ARMS
    assert module.ROUNDS["1,2"] == SETTINGS.step3.rounds
    assert module.scores_dir is wordfree_common.scores_dir
    # The bound between two scoring models is the one train.release_scoring reads.
    assert module.MAX_LEFT_BYTES == MAX_LEFT_BYTES
    assert re.search(r"^    MAX_LEFT_BYTES,$", train, re.MULTILINE)  # imported from training
    assert "left > MAX_LEFT_BYTES" in train


def test_summaries_hold_what_the_job_reads() -> None:
    with LayerWatch({}) as watch:
        summary = watch_summary(watch)
    assert {"parts", "flagged", "largest"} <= set(summary)
    numbers = label_free(np.asarray([0.5, -1.0, 2.0]))
    assert {"count", "mean", "sd", "p5", "p50", "p95", "share_above_0"} <= set(numbers)


def test_every_kept_run_to_score_is_pinned(module: ModuleType) -> None:
    from listening_beyond_words.config import read_settings

    pilot = EvaluateSettings.from_config(read_settings(module.EVALUATE)[0])
    wanted = {
        (arm, number, fold) for arm in module.ARMS for number in (1, 2) for fold in module.FOLDS
    }
    assert wanted <= set(pilot.runs)


# The job file -----------------------------------------------------------------------------------


def test_job_file() -> None:
    path = REPO / "scripts" / "slurm" / "wordfree_score.sbatch"
    text = path.read_text(encoding="utf-8")
    options = dict(re.findall(r"^#SBATCH --([a-z-]+)=(\S+)$", text, re.MULTILINE))
    assert options == {
        "job-name": "lbw-wf-score",
        "partition": "gpu",
        "gres": "gpu:1",
        "nodes": "1",
        "ntasks": "1",
        "cpus-per-task": "4",
        "mem": "48G",
        "time": "02:00:00",
    }
    data = yaml.safe_load((REPO / "configs" / "pilot" / "data.yaml").read_text(encoding="utf-8"))
    assert int(options["cpus-per-task"]) == data["encoder_cache"]["cpu_threads"]
    commands = [line for line in text.splitlines() if line and not line.startswith("#")]
    assert commands == [
        "set -euo pipefail",
        "source scripts/slurm/common.sh",
        ': "${SLURM_ARRAY_TASK_ID:?submit this job as an array}"',
        "nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv",
        'python scripts/wordfree_score.py "$@"',
    ]
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "submitted by scripts/wordfree_submit.sh" in text.lower()
    subprocess.run(["bash", "-n", str(path)], check=True)
