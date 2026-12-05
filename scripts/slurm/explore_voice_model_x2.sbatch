#!/usr/bin/env bash
# Slurm job (CPU), exploratory and not fixed in advance (asked for on 2026-12-05): the voice
# model's job on the x2 clips (each part low-passed at 400 Hz) instead of x0, to see whether
# the muffled clips keep the voice signal (scripts/explore_voice_model_x2.py). The same code,
# guards, folds and draws as scripts/slurm/fit_voice_model.sbatch, the same resources and
# time guard; no rule reads it. It writes $LBW_WORKSPACE/derived/voice_model_x2/run-<job id>/
# and prints aggregate numbers only. The voice model took 146.8 minutes on x0 (job 12703323)
# and 131.6 on rev (job 12704520).
#
# Submit from an OMNI login node, from a checkout at the newest v0.1.x tag, once:
#   scripts/slurm/submit.sh explore_voice_model_x2
#
#SBATCH --job-name=lbw-explore-voice-x2
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=06:00:00
set -euo pipefail
source scripts/slurm/common.sh

# The job's own limit, read by the job (empty if squeue cannot tell; then nothing stops early).
LBW_TIME_LIMIT="$(squeue -h -j "${SLURM_JOB_ID:-}" -o %l 2> /dev/null || true)"
export LBW_TIME_LIMIT

python scripts/explore_voice_model_x2.py "$@"
