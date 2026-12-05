#!/usr/bin/env bash
# Slurm job (CPU), exploratory and not fixed in advance (asked for on 2026-12-05): the
# analysis of keep the words, remove the voice. Each arm's AUROC on x0 and x1, the drops and
# CPG's drop minus B1's, read against the bar posted before any number existed
# (scripts/explore_voice_swap.py). It writes $LBW_WORKSPACE/derived/voice_swap/analysis-<job
# id>/ and prints aggregates only.
#
# Submit from an OMNI login node, from a clean checkout of the branch exp/voice-swap-x1, once
# the scoring array has ended:
#   scripts/slurm/submit.sh --dependency=afterok:<array job id> explore_voice_swap_analyse
#
#SBATCH --job-name=lbw-explore-swap-analyse
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
source scripts/slurm/common.sh

python scripts/explore_voice_swap.py analyse
