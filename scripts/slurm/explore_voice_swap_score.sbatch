#!/usr/bin/env bash
# Slurm job (GPU array), exploratory and not fixed in advance (asked for on 2026-12-05): keep
# the words, remove the voice. Task t scores the five kept runs of one arm and round (B0,
# B1, CPG and cpg_noref, rounds 1 and 2: 8 tasks) on the re-voiced clips x1, after each run
# scores the first segments of its test fold on x0 again and matches its scores.parquet
# (scripts/explore_voice_swap.py). Per-segment scores go to
# $LBW_WORKSPACE/derived/voice_swap/scores/ and stay there; it prints aggregates only.
#
# Submit from an OMNI login node, from a clean checkout of the branch exp/voice-swap-x1:
#   scripts/slurm/submit.sh explore_voice_swap_score
#
#SBATCH --job-name=lbw-explore-swap
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --array=0-7
set -euo pipefail
source scripts/slurm/common.sh

task="${SLURM_ARRAY_TASK_ID:?submit this job as an array}"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
python scripts/explore_voice_swap.py score "$task"
