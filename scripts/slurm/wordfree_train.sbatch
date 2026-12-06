#!/usr/bin/env bash
# Slurm job (GPU array), exploratory: step 3 of the word-free test (docs/wordfree_test.md),
# outside the pilot. Each array task runs the pilot's training job (scripts/train.py) on one
# fold-run of B1 or CPG, exactly as the pilot's run of that fold-run (configs/pilot/b1.yaml and
# cpg.yaml, unchanged), except that the chosen clip version W takes the place of x2 in training
# and the test fold is scored on x0 and W (scripts/wordfree_train.py). Task t trains, of
# B1 then CPG, each round, folds 1 to 5: tasks 0-19 for rounds 1,2, tasks 0-9 for round 1. It
# writes $LBW_WORKSPACE/runs/wordfree/wordfree-<arm>-r<round>-f<fold>-<YYYYmmdd-HHMMSS>/ and logs
# aggregate numbers only. A pilot run of B1 or CPG took 1.15 GPU-hours on average; the limit,
# 2.5 h, is the pilot's. The 4 CPUs are those of the cache jobs (encoder_cache.cpu_threads), so
# that the numeric settings match the caches' record; 48G holds the scoring model built on the
# CPU.
#
# Submitted by scripts/wordfree_submit.sh train, once the cache's check has passed and the
# scoring array has ended (so that the test never holds more than 10 GPUs), as
#   scripts/slurm/submit.sh --job-name=lbw-wf-train --array=0-19%10 \
#     --dependency=afterok:<verify job>,afterany:<score array> --kill-on-invalid-dep=yes \
#     wordfree_train <build job> <cache job> <verify job> 1,2
# (--array=0-9%10 and 1 for round 1 only). A failed task goes again alone, with
# --array=<task> and the same arguments (docs/wordfree_test.md, "If a job fails").
#
#SBATCH --job-name=lbw-wf-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:30:00
set -euo pipefail
source scripts/slurm/common.sh

: "${SLURM_ARRAY_TASK_ID:?submit this job as an array}"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
python scripts/wordfree_train.py train "$@"
