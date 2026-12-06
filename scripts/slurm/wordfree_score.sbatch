#!/usr/bin/env bash
# Slurm job (GPU array), exploratory and outside the pilot: step 3 of the word-free test
# (docs/wordfree_test.md), the scores on the chosen version W (scripts/wordfree_score.py).
# Task 0: the untrained Voxtral scores every segment of W, after 8 segments of x0 scored again
# match the pinned zero-shot scores. Task t >= 1: the pilot's kept runs of one arm and round
# (b0, b1 and cpg; rounds 1,2 or 1) score their test folds on W, each after 8 segments of its
# test fold on x0 scored again match its own scores.parquet. Per-segment scores go to
# $LBW_WORKSPACE/derived/wordfree/scores-<build job>/ and stay there; the job prints
# aggregate numbers only. The 4 CPUs are those of the cache jobs (encoder_cache.cpu_threads),
# so that the numeric settings are the caches' own. Estimate: task 0 about 20 min, each other
# task about 20 to 30 min (five models loaded, about 1,200 clips), about 2.5 GPU-hours in all;
# the limit leaves room.
#
# Submitted by scripts/wordfree_submit.sh (step 3) once the cache of W and its check have
# finished, as an array of 7 tasks with both rounds or 4 with round 1 only; the training
# array waits for it to end:
#   scripts/slurm/submit.sh --array=0-6 --dependency=afterok:<verify job> wordfree_score \
#     <build job> <cache job> <verify job> 1,2
# A failed task goes again alone, with --array=<task> and the same arguments; it keeps the
# runs scored already (docs/wordfree_test.md, "If a job fails").
#
#SBATCH --job-name=lbw-wf-score
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -euo pipefail
source scripts/slurm/common.sh

: "${SLURM_ARRAY_TASK_ID:?submit this job as an array}"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
python scripts/wordfree_score.py "$@"
