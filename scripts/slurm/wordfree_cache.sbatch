#!/usr/bin/env bash
# Slurm job (GPU), exploratory: step 3 of the word-free test (docs/wordfree_test.md), outside
# the pilot. With "cache <build job>" it runs the pilot's cache job (scripts/build_caches.py
# --view) on the clip version that step 2's verdict chose, W: Voxtral's frozen encoder on every
# clip of W, stored in $LBW_WORKSPACE/cache/<W>/run-<job id>/. With "verify <build job> <cache
# job>" it runs the pilot's check of that cache (build_caches.py --verify): a sample computed
# again from the audio and compared byte for byte, then the language model watched on the
# longest clips; it writes $LBW_WORKSPACE/derived/cache_check/run-<job id>/ only
# (scripts/wordfree_train.py). A cache of one view took 26 to 38 minutes in the pilot, its
# check about 3. The 4 CPUs are the 4 PyTorch threads of encoder_cache.cpu_threads, as in the
# pilot's cache jobs, so that the numeric settings match those of the pilot's caches. The job
# prints aggregate numbers only.
#
# Submitted by scripts/wordfree_submit.sh train, as
#   scripts/slurm/submit.sh --job-name=lbw-wf-cache wordfree_cache cache <build job>
#   scripts/slurm/submit.sh --job-name=lbw-wf-verify --time=01:00:00 \
#     --dependency=afterok:<cache job> wordfree_cache verify <build job> <cache job>
#
#SBATCH --job-name=lbw-wf-cache
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail
source scripts/slurm/common.sh

nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
python scripts/wordfree_train.py "$@"
