#!/usr/bin/env bash
# Slurm job (CPU) of the word-free test, an exploratory test outside the pilot
# (docs/wordfree_test.md, step 2, "Pass and choice"): reads the word check and the voice
# model of every version, applies the bars of configs/wordfree/wordfree.yaml exactly and
# chooses the version that step 3 uses, if one passes (scripts/wordfree_checks.py verdict).
# It writes $LBW_WORKSPACE/derived/wordfree/verdict-<build job>/ (verdict.json, verdict.csv
# and run.json), once per launch, and prints aggregate numbers only. It ends 0 when no version
# passes or an input is missing (the verdict then says so) and fails only on its own faults.
#
# Submitted by scripts/wordfree_submit.sh (checks), after the word check and every voice job
# have ended, as
#   scripts/slurm/submit.sh --dependency=afterany:<word-check job>:<voice jobs> \
#     wordfree_verdict <build job> <word-check job> <voice job of each version, in order>
#
#SBATCH --job-name=lbw-wf-verdict
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
set -euo pipefail
source scripts/slurm/common.sh

python scripts/wordfree_checks.py verdict "$@"
