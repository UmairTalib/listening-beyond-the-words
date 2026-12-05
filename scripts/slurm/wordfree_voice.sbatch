#!/usr/bin/env bash
# Slurm job (CPU) of the word-free test, an exploratory test outside the pilot
# (docs/wordfree_test.md, step 2, "Voice kept"): the voice model of the follow-up checks,
# unchanged (scripts/fit_voice_model.py with configs/pilot/voice_model.yaml, its folds and
# draws), on the clips of one version instead of x0 (scripts/wordfree_checks.py voice). Its
# bands and its reading, fixed for x0 only, are not applied; the bar of step 2 is recorded
# beside them. It writes $LBW_WORKSPACE/derived/wordfree/voice_model_<version>/run-<job id>/
# and its data config $LBW_WORKSPACE/derived/wordfree/configs/data-<job id>.yaml, and prints
# aggregate numbers only. The same resources and time guard as
# scripts/slurm/fit_voice_model.sbatch: the voice model took 146.8 minutes on x0 (job
# 12703323) and 131.6 on rev (job 12704520).
#
# Submitted by scripts/wordfree_submit.sh (checks), once per version, after the build job, as
#   scripts/slurm/submit.sh --dependency=afterok:<build job> wordfree_voice <build job> <version>
#
#SBATCH --job-name=lbw-wf-voice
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

python scripts/wordfree_checks.py voice "$@"
