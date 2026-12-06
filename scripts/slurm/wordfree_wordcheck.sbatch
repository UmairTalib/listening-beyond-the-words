#!/usr/bin/env bash
# Slurm job (GPU) of the word-free test, an exploratory test outside the pilot
# (docs/wordfree_test.md, step 2, "Words hidden"): the pilot's word check, unchanged
# (scripts/check_views.py --views), reads the clip versions that the build job made, on its
# pinned sample of 943 segments, with Whisper large-v3 and wav2vec2, and the five leakage
# classifiers score what they read; check F4's rule judges each version
# (scripts/wordfree_checks.py wordcheck). It writes
# $LBW_WORKSPACE/derived/wordcheck/run-<job id>/ and its data config
# $LBW_WORKSPACE/derived/wordfree/configs/data-<job id>.yaml, and prints aggregate numbers
# only. In the pilot the word check of four views, the voice measures of two among them, took
# 99 minutes; three versions without voice measures take about 1.3 hours, up to about 5 if
# Whisper loops on the new clips. The limit, 12 hours, is that of check_views.sbatch: a job
# killed at its limit loses the whole run.
#
# Submitted by scripts/wordfree_submit.sh (checks), after the build job, as
#   scripts/slurm/submit.sh --dependency=afterok:<build job> wordfree_wordcheck <build job>
#
#SBATCH --job-name=lbw-wf-wordcheck
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
set -euo pipefail
source scripts/slurm/common.sh

nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
python scripts/wordfree_checks.py wordcheck "$@"
