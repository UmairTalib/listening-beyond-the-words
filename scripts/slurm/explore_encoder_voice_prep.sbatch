#!/usr/bin/env bash
# Slurm job (CPU array), exploratory and not fixed in advance (asked for on 2026-12-05): does
# Voxtral's encoder pass the voice on? Task t takes its eighth of the 5,883 segments (sorted)
# and stores, per segment, the affect model's three ratings of the x0 clip and the pooled
# encoder outputs of x0 and x1 (scripts/explore_encoder_voice.py prep). The parts go to
# $LBW_WORKSPACE/derived/encoder_voice/prep/ and stay there; it prints aggregates only. A task
# whose part is already whole skips it, so a failed task can be run again alone.
#
# Submit from an OMNI login node, from a clean checkout of the branch exp/encoder-voice-probe,
# with one log per task:
#   scripts/slurm/submit.sh --output="$LBW_WORKSPACE/logs/slurm/%x-%A_%a.log" \
#     explore_encoder_voice_prep
#
#SBATCH --job-name=lbw-explore-encvoice-prep
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --array=0-7
set -euo pipefail
source scripts/slurm/common.sh

task="${SLURM_ARRAY_TASK_ID:?submit this job as an array}"
python scripts/explore_encoder_voice.py prep "$task"
