#!/usr/bin/env bash
# Slurm job: the voice model of the pilot's follow-up checks (CPU): does the voice carry the
# label in the pilot's data at all? A fixed logistic regression from 119 voice measures per
# participant to the label, on the 10 fold-runs of both rounds, with its intervals and its
# reading (docs/pilot_followup.md, section "The voice model"). It writes
# $LBW_WORKSPACE/derived/voice_model/run-<job id>/ and prints aggregate numbers only. Submit
# from a checkout at the newest v0.1.x tag with its environment built there (git checkout
# v0.1.x, then bash scripts/setup_omni_env.sh, which installs opensmile), once the affect
# model is fetched on a login node:
#   "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/fetch_models.py configs/pilot/models_followup.yaml
# The job refuses any other checkout. One process; opensmile uses one thread and the affect
# model all 16. Not yet timed on OMNI: opensmile on every x0 clip took 71.5 minutes in the
# probe (job 12633359); a model of the affect model's size took 0.70 s per clip of 14.2 s
# with 4 threads on a laptop (Apple M2, random weights), about 1.2 hours for all 5,883
# clips (a review timed 0.92 s on the same laptop, about 1.5 hours); the fits and their
# 10,000 resamples take minutes. So about 2.5 to 3 hours at the laptop's speed, and the limit
# is short's 6 hours. After every 500 clips the job prints, in minutes since its start, when
# its last clip would be measured at the pace so far. If that leaves less than 20 minutes
# for the fits before the job's own limit, which it reads from squeue, the job stops at once
# and ends failed: it then runs once more, from the same release into a new folder, with a
# longer limit, as the rules page allows a job that fails without a code fault (section
# "Order", point 4), for example
#   scripts/slurm/submit.sh --partition=medium --time=20:00:00 fit_voice_model
# Nothing needs watching. A failed folder is never read.
#
# Submit from an OMNI login node, once:
#   scripts/slurm/submit.sh fit_voice_model
#
#SBATCH --job-name=lbw-fit-voice-model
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
python scripts/fit_voice_model.py "$@"
