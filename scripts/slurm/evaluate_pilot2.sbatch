#!/usr/bin/env bash
# Slurm job: analyse the second pilot (CPU): checks F1 to F3, Δ = CPG − B0 at the validated
# stopping point with the paired bootstrap's intervals, the pilot's rule and its reading,
# and, reported only, every saved epoch's numbers and the rule with the untrained model as
# a fourth candidate (docs/pilot_followup.md, section "The second pilot"). It writes
# $LBW_WORKSPACE/derived/pilot2/run-<job id>/ and prints aggregate numbers only. Submit from
# a checkout at the newest v0.1.x tag with its environment built there (git checkout
# v0.1.x, then bash scripts/setup_omni_env.sh), once the 20 runs are pinned in
# configs/pilot2/evaluate.yaml and squeue shows no lbw-train job; the job refuses any other
# checkout. It reads four scores files per run where the pilot's analysis read one; a few
# minutes at most, so the limit is 30 minutes.
#
# Submit from an OMNI login node, once:
#   scripts/slurm/submit.sh evaluate_pilot2
#
#SBATCH --job-name=lbw-evaluate-pilot2
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
source scripts/slurm/common.sh

python scripts/evaluate_pilot2.py "$@"
