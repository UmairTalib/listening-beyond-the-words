"""Exploratory, not fixed in advance: keep the words, remove the voice (GPU scoring, CPU analysis).

Asked for on 2026-12-05, after the pilot's follow-up checks showed that neither clip
version without words (rev, x2) keeps the voice signal: do the trained models use more
than the words? This tests it from the other side. Each kept run of the pilot (B0, B1 and
CPG, pinned in configs/pilot/evaluate.yaml) and of cpg_noref (configs/pilot/noref.yaml)
scores its own test fold on the re-voiced clips x1, the same words in a synthetic voice of
the same gender, from the pinned x1 encoder cache, with the run's saved weights and the
training job's scoring code (training.load_for_scoring, scoring.score_views). The
untrained model's x1 scores already exist (the pinned zero-shot scores). The analysis then
compares each model's AUROC on x0 with its AUROC on x1, participant for participant.

The bar, fixed and posted before any number existed (2026-12-05): an arm's drop is its
AUROC on x0 minus its AUROC on x1, the mean of the 10 per-fold differences. A drop of at
least +0.03 means that the model uses more than the words; between -0.03 and +0.03, no
visible use; at most -0.03, it does better on x1. CPG's question: CPG's drop minus B1's
drop at least +0.03 means that the gain makes the model lean on the voice (B1 has the same
clips and training, without the gain). Read on point estimates, compared exactly; 80% and
95% intervals from 10,000 draws beside, as a check.

Known limits: B1, CPG and cpg_noref saw x1 in training, B0 and the untrained model did not;
x1 has no fillers and its own timing, so "the voice" is voice, rhythm and fillers together.

Before it scores x1, each run scores the first segments of its test fold on x0 again and
must give the z that its scores.parquet holds, so the weights and the code are those that
made the pilot's numbers. Per-segment scores stay in the workspace; only aggregates are
printed and written outside it.

Usage, on OMNI from a clean checkout of the branch exp/voice-swap-x1:
    scripts/slurm/submit.sh explore_voice_swap_score            (GPU array: 8 tasks of 5 runs)
    scripts/slurm/submit.sh --dependency=afterok:<array id> explore_voice_swap_analyse
"""

import contextlib
import gc
import hashlib
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from listening_beyond_words.cache import CacheSettings, PinnedCache, pinned_cache
from listening_beyond_words.clips import load_pinned_labels, load_pinned_partitions
from listening_beyond_words.config import read_settings
from listening_beyond_words.evaluation import (
    EvaluateSettings,
    RunPin,
    checked_labels,
    draw_counts,
    interval,
    person_scores,
    standard_error,
)
from listening_beyond_words.followup import Fold, NorefSettings, Number, auroc_number, pinned_run
from listening_beyond_words.models import load_pins, local_snapshot
from listening_beyond_words.reports import write_table
from listening_beyond_words.runinfo import (
    Progress,
    StepError,
    item_seed,
    quiet_unraisable,
    record_failure,
    utc_now,
    write_json,
)
from listening_beyond_words.scoring import score_views, watch_summary
from listening_beyond_words.settings import get_workspace
from listening_beyond_words.training import ADAPTER_FILE, load_for_scoring
from listening_beyond_words.voxtral import (
    answer_token_ids,
    language_model_layers,
    prompt_inputs,
    set_numerics,
    watch_layers,
)
from listening_beyond_words.zeroshot import SCORE_COLUMNS, load_zeroshot_scores

CONFIG = Path("configs/pilot/data.yaml")
EVALUATE = Path("configs/pilot/evaluate.yaml")
NOREF = Path("configs/pilot/noref.yaml")
MODELS = Path("configs/pilot/models.yaml")
FOLDER = "voice_swap"
ARMS = ("b0", "b1", "cpg", "cpg_noref")  # the trained arms scored on x1
GROUPS = [(arm, number) for arm in ARMS for number in (1, 2)]  # one array task each
ROUNDS = (1, 2)
FOLDS = range(1, 6)
CHECK_SEGMENTS = 8  # x0 segments scored again per run and compared with its scores.parquet
CHECK_TOLERANCE = 1e-3  # larger than any rounding, far below any change of weights or code
VISIBLE = Fraction(3, 100)  # the bar's size, the pilot's own threshold
SEED, RESAMPLES, LEVELS = 115, 10_000, (0.8, 0.95)
NOTE = (
    "exploratory, not fixed in advance (asked for on 2026-12-05): keep the words, remove the"
    " voice; the trained arms and the untrained model on x0 against x1; the bar was posted"
    " before any number existed"
)


def say(line: str) -> None:
    print(line, flush=True)


def settings() -> tuple[Any, dict[str, Any], Mapping[tuple[str, int, int], RunPin], str]:
    """The workspace, the data config, the pins of the 40 runs and the first runs' commit."""
    workspace = get_workspace()
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    pilot = EvaluateSettings.from_config(read_settings(EVALUATE)[0])
    noref = NorefSettings.from_config(read_settings(NOREF)[0])
    pins: dict[tuple[str, int, int], RunPin] = {}
    for key, pin in pilot.runs.items():
        if key[0] in ARMS:
            pins[key] = pin
    pins.update(noref.runs)
    wanted = {(arm, number, fold) for arm in ARMS for number in ROUNDS for fold in FOLDS}
    if set(pins) != wanted:
        raise StepError(f"{len(set(pins) & wanted)} of the 40 runs are pinned, not all")
    return workspace, config, pins, pilot.first_runs_commit


def test_sessions(partitions: pd.DataFrame, number: int, fold: int) -> list[int]:
    chosen = partitions[(partitions["round"] == number) & (partitions["fold"] == fold)]
    return sorted(int(session) for session in chosen["session"])


def segments_of(cache: PinnedCache, sessions: Sequence[int]) -> list[str]:
    manifest = cache.manifest
    return sorted(map(str, manifest.loc[manifest["session"].isin(set(sessions)), "segment"]))


# Scoring (GPU) ---------------------------------------------------------------------------------


def score_task(task: int) -> None:
    """Score the five runs of one arm and round on x1, after checking each on x0."""
    if not 0 <= task < len(GROUPS):
        raise StepError(f"task {task} is none of the {len(GROUPS)} tasks")
    arm, number = GROUPS[task]
    workspace, config, pins, first_commit = settings()
    voxtral = load_pins(MODELS)["voxtral"]
    numerics = set_numerics(CacheSettings.from_config(config).cpu_threads)
    caches = {view: pinned_cache(workspace, config, view, voxtral) for view in ("x0", "x1")}
    for view, cache in caches.items():
        if cache.run.info["settings"]["numerics"] != numerics:
            raise StepError(f"the cache of {view} holds other numeric settings than this job's")
        if cache.lm_flagged:
            raise StepError(f"the check of the cache of {view} flagged the language model")
    width = int(caches["x1"].run.info["settings"]["width"])
    partitions = load_pinned_partitions(workspace, config)
    snapshot = local_snapshot(voxtral, workspace.hf_home)
    out = workspace.derived / FOLDER / "scores"
    out.mkdir(parents=True, exist_ok=True)
    say(f"{NOTE}\ntask {task}: {arm}, round {number}; caches {caches['x1'].run.run} (x1)")
    for fold in FOLDS:
        key = (arm, number, fold)
        run = pinned_run(workspace.root, key, pins[key], config, first_commit)
        name = Path(run.run).name
        target = out / f"{name}.parquet"
        if target.exists():
            say(f"{name}: already scored, kept")
            continue
        adapter = workspace.root / run.run / "adapter"
        listed = (run.record.get("outputs") or {}).get(f"adapter/{ADAPTER_FILE}")
        found = hashlib.sha256((adapter / ADAPTER_FILE).read_bytes()).hexdigest()
        if listed != found:
            raise StepError(f"{run.run}: its saved weights are not the ones its run.json lists")
        test = test_sessions(partitions, number, fold)
        clock = time.monotonic()
        loaded = load_for_scoring(snapshot, adapter)
        answer_ids = answer_token_ids(loaded.processor.tokenizer)
        base = loaded.model.get_base_model()
        if int(base.config.audio_config.hidden_size) != width:
            raise StepError(f"the model's encoder width is not the caches' ({width})")
        wanted = {"x0": segments_of(caches["x0"], test)[:CHECK_SEGMENTS]}
        wanted["x1"] = segments_of(caches["x1"], test)
        counts = {
            int(row.chunks)
            for view in ("x0", "x1")
            for row in caches[view].manifest.itertuples(index=False)
            if str(row.segment) in set(wanted[view])
        }
        prompts = {count: prompt_inputs(loaded.processor, count) for count in sorted(counts)}
        with watch_layers(language_model_layers(loaded.model, logits=True)) as watch:
            again = score_views(
                loaded.model, {"x0": caches["x0"]}, prompts, answer_ids, width, {"x0": wanted["x0"]}
            )
            table = score_views(
                loaded.model, {"x1": caches["x1"]}, prompts, answer_ids, width, {"x1": wanted["x1"]}
            )
        summary = watch_summary(watch)
        kept = pd.read_parquet(workspace.root / run.run / "scores.parquet")
        kept = kept.loc[kept["view"] == "x0"].set_index("segment")["z"]
        gap = float(
            np.max(np.abs(again["z"].to_numpy() - kept.reindex(again["segment"]).to_numpy()))
        )
        non_finite = int((~np.isfinite(table["z"].to_numpy())).sum())
        if not np.isfinite(gap) or gap > CHECK_TOLERANCE:
            raise StepError(f"{run.run}: x0 scored again differs from its scores.parquet")
        if summary["flagged"] or non_finite:
            raise StepError(f"{run.run}: the watch flagged parts or a score is not finite on x1")
        if set(table["session"].astype(int)) != set(test):
            raise StepError(f"{run.run}: the x1 scores do not hold exactly its test fold")
        table.to_parquet(target, index=False)
        sha = hashlib.sha256(target.read_bytes()).hexdigest()
        seconds = time.monotonic() - clock
        write_json(
            out / f"{name}.json",
            {
                "run": run.run,
                "arm": arm,
                "round": number,
                "fold": fold,
                "view": "x1",
                "clips": len(table),
                "participants": len(test),
                "x0_check": {"segments": len(again), "largest_gap": gap, "exact": gap == 0.0},
                "watch_flagged": len(summary["flagged"]),
                "non_finite": non_finite,
                "seconds": round(seconds, 1),
                "scores_sha256": sha,
                "finished_utc": utc_now(),
                "note": NOTE,
            },
        )
        say(
            f"{name}: {len(table):,} x1 clips of {len(test)} participants in {seconds:.0f} s; x0"
            f" check on {len(again)} clips: largest gap {gap:.3g}; watch flagged 0; all finite"
        )
        del loaded, base, watch  # the watch holds the model's layers until it is dropped
        gc.collect()
        with contextlib.suppress(Exception):
            import torch

            torch.cuda.empty_cache()


# Analysis (CPU) --------------------------------------------------------------------------------


def difference(first: Number, second: Number, name: str) -> tuple[dict[Any, Fraction], np.ndarray]:
    """First minus second, fold by fold and resample by resample (the same draws: paired)."""
    if list(first.folds) != list(second.folds):
        raise StepError("a difference needs the same fold-runs on both sides")
    folds = {key: first.folds[key] - second.folds[key] for key in first.folds}
    return folds, first.resampled - second.resampled


def row(name: str, folds: Mapping[Any, Fraction], resampled: np.ndarray) -> dict[str, Any]:
    values = list(folds.values())
    mean = sum(values, Fraction(0)) / len(values)
    means = resampled.mean(axis=1)
    found: dict[str, Any] = {"number": name, "mean": float(mean), "mean_exact": str(mean)}
    for number in ROUNDS:
        own = [value for key, value in folds.items() if key[0] == number]
        found[f"round_{number}"] = float(sum(own, Fraction(0)) / len(own))
    for level in LEVELS:
        low, high = interval(means, level)
        found[f"low_{round(level * 100)}"] = low
        found[f"high_{round(level * 100)}"] = high
    found["se"] = standard_error(means)
    found["_exact"] = mean
    return found


def drop_reading(mean: Fraction) -> str:
    if mean >= VISIBLE:
        return "uses more than the words"
    if mean <= -VISIBLE:
        return "does better on x1"
    return "no visible use of the voice"


def analyse() -> None:
    """Each arm's AUROC on x0 and x1, the drops, CPG's question, against the bar."""
    job = os.environ.get("SLURM_JOB_ID", "login")
    workspace, config, pins, first_commit = settings()
    run_dir = workspace.derived / FOLDER / f"analysis-{job}"
    run_dir.mkdir(parents=True, exist_ok=False)
    labels, _ = checked_labels(load_pinned_labels(workspace, config, phq8_total=True))
    partitions = load_pinned_partitions(workspace, config)
    folds = [
        Fold(number, fold, labels.reindex(test_sessions(partitions, number, fold)).astype("int64"))
        for number in ROUNDS
        for fold in FOLDS
    ]
    rng = np.random.default_rng(item_seed(SEED, FOLDER, "bootstrap"))
    counts, redraws = draw_counts(labels, partitions, rng, RESAMPLES)
    zeroshot = load_zeroshot_scores(workspace, config)
    scores: dict[tuple[str, str], dict[tuple[int, int], pd.Series]] = {}
    for view in ("x0", "x1"):
        exact = person_scores(zeroshot, view)
        scores[("zeroshot", view)] = {
            fold.key: exact.reindex(list(fold.labels.index)) for fold in folds
        }
    clips: dict[str, int] = {}
    for arm in ARMS:
        for fold in folds:
            key = (arm, *fold.key)
            run = pinned_run(workspace.root, key, pins[key], config, first_commit)
            sessions = list(fold.labels.index)
            data = (workspace.root / run.run / "scores.parquet").read_bytes()
            if hashlib.sha256(data).hexdigest() != run.pin.scores_sha256:
                raise StepError(f"{run.run}: its scores.parquet does not match its pin")
            x0 = pd.read_parquet(workspace.root / run.run / "scores.parquet")
            name = Path(run.run).name
            record = json.loads(
                (workspace.derived / FOLDER / "scores" / f"{name}.json").read_text()
            )
            path = workspace.derived / FOLDER / "scores" / f"{name}.parquet"
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["scores_sha256"]:
                raise StepError(f"{name}: its x1 scores do not match their record")
            if record["watch_flagged"] or record["non_finite"]:
                raise StepError(f"{name}: its x1 scores were flagged")
            x1 = pd.read_parquet(path)
            if tuple(x1.columns) != SCORE_COLUMNS:
                raise StepError(f"{name}: its x1 scores have other columns")
            clips[arm] = clips.get(arm, 0) + len(x1)
            for view, table in (("x0", x0), ("x1", x1)):
                exact = person_scores(table, view)
                if set(exact.index.astype(int)) != set(sessions):
                    raise StepError(f"{name}: its {view} scores do not hold exactly its test fold")
                scores.setdefault((arm, view), {})[fold.key] = exact.reindex(sessions)
    numbers = {
        (arm, view): auroc_number(arm, view, folds, scores[(arm, view)], counts)
        for arm in ("zeroshot", *ARMS)
        for view in ("x0", "x1")
    }
    rows = []
    drops: dict[str, tuple[dict[Any, Fraction], np.ndarray]] = {}
    for arm in ("zeroshot", *ARMS):
        for view in ("x0", "x1"):
            number = numbers[(arm, view)]
            rows.append(row(f"auroc_{arm}_{view}", number.folds, number.resampled))
        drops[arm] = difference(numbers[(arm, "x0")], numbers[(arm, "x1")], arm)
        rows.append(row(f"drop_{arm}", *drops[arm]))
        rows[-1]["reading"] = drop_reading(rows[-1]["_exact"])
    for first, second in (("cpg", "b1"), ("cpg_noref", "b1"), ("cpg", "b0"), ("b1", "b0")):
        folds_a, res_a = drops[first]
        folds_b, res_b = drops[second]
        diff = {key: folds_a[key] - folds_b[key] for key in folds_a}
        rows.append(row(f"drop_{first}_minus_drop_{second}", diff, res_a - res_b))
        if (first, second) == ("cpg", "b1"):
            leans = rows[-1]["_exact"] >= VISIBLE
            rows[-1]["reading"] = (
                "the gain makes the model lean on the voice"
                if leans
                else "the gain does not make the model lean on the voice"
            )
    for found in rows:
        found.setdefault("reading", "reported only")
        say(
            f"{found['number']}: mean {found['mean']:.4f} (round 1 {found['round_1']:.4f}, round 2"
            f" {found['round_2']:.4f}); 80% {found['low_80']:.4f} to {found['high_80']:.4f}, 95%"
            f" {found['low_95']:.4f} to {found['high_95']:.4f}; SE {found['se']:.4f};"
            f" {found['reading']}"
        )
    table = pd.DataFrame([{k: v for k, v in found.items() if k != "_exact"} for found in rows])
    sha = write_table(table, run_dir / "voice_swap.csv")
    write_json(
        run_dir / "run.json",
        {
            "step": "explore_voice_swap",
            "status": "done",
            "note": NOTE,
            "job": job,
            "finished_utc": utc_now(),
            "bootstrap": {"seed": SEED, "resamples": RESAMPLES, "redraws": redraws},
            "clips_x1": clips,
            "outputs": {"voice_swap.csv": sha},
        },
    )
    say(f"table voice_swap.csv in {run_dir.relative_to(workspace.root)}; {redraws} redraws")


def main() -> None:
    os.umask(0o077)
    sys.unraisablehook = quiet_unraisable
    args = sys.argv[1:]
    progress = Progress()
    try:
        if args[:1] == ["score"] and len(args) == 2:
            score_task(int(args[1]))
        elif args == ["analyse"]:
            analyse()
        else:
            raise StepError("usage: explore_voice_swap.py score <task> | analyse")
        return
    except BaseException as caught:
        error = caught
    with contextlib.suppress(BaseException):
        failure = record_failure(error, progress)
        print(failure.line)
        if failure.frames is not None:
            print(failure.frames, end="", file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
