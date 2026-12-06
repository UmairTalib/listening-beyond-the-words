#!/usr/bin/env bash
# Slurm job (CPU) of the word-free test, an exploratory test outside the pilot
# (docs/wordfree_test.md, step 2, "Pass and choice"): reads the word check and the voice
# model of every version, applies the bars of configs/wordfree/wordfree.yaml exactly and
# chooses the version that step 3 uses, if one passes (scripts/wordfree_checks.py verdict).
# Once every input is done, it writes verdict.json in
# $LBW_WORKSPACE/derived/wordfree/verdict-<build job>/, once per launch. If an input is
# missing or did not finish, it writes incomplete-<job id>.json there instead, which does not
# block a later verdict job of the launch, and prints how to recover (docs/wordfree_test.md,
# "If a job fails"). It prints aggregate numbers only, ends 0 when no version passes or an
# input is missing, and fails only on its own faults.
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
