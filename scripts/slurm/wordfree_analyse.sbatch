#!/usr/bin/env bash
# Slurm job (CPU), exploratory and outside the pilot (asked for on 2026-12-05): step 3 of the
# word-free test, the analysis (scripts/wordfree_analyse.py; rules in docs/wordfree_test.md).
# Each arm's AUROC on x0 and on the chosen version W (the untrained model, the pilot's kept
# runs of B0, B1 and CPG, and B1-w and CPG-w trained again with W in x2's place), the paired
# differences with their intervals, readings R1 to R4 and the outcome, read only if every
# run and scores file of step 3 is there and passed its checks. Arguments: <build job>
# <rounds> (1,2, or 1 with --round1-only). It writes
# $LBW_WORKSPACE/derived/wordfree/analysis-<job id>/ and prints aggregate numbers only.
#
# Submitted by scripts/wordfree_submit.sh (step 3: bash scripts/wordfree_submit.sh train),
# once the scoring and training arrays have ended:
#   scripts/slurm/submit.sh --dependency=afterany:<score array>:<train array> \
#       wordfree_analyse <build job> <rounds>
#
#SBATCH --job-name=lbw-wf-analyse
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
source scripts/slurm/common.sh

python scripts/wordfree_analyse.py "$@"
