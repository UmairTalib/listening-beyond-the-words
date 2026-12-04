#!/usr/bin/env bash
# Slurm job: analyse cpg_noref beside the pilot's arms (CPU): fold AUROCs, D = CPG − cpg_noref,
# E = cpg_noref − B1 and cpg_noref − B0, the paired bootstrap's intervals and the reading
# (docs/pilot_followup.md, section "CPG without its reference"). It writes
# $LBW_WORKSPACE/derived/noref/run-<job id>/ and prints aggregate numbers only. Submit from a
# checkout at the newest v0.1.x tag with its environment built there (git checkout v0.1.x,
# then bash scripts/setup_omni_env.sh), once the 10 runs of cpg_noref are pinned in
# configs/pilot/noref.yaml and squeue shows no lbw-train job; the job refuses any other
# checkout. Like the pilot's analysis (10,000 resamples of 10 fold-runs, about 38
# participants each, here five arms), a few minutes at most, so the limit is 30 minutes.
#
# Submit from an OMNI login node, once:
#   scripts/slurm/submit.sh evaluate_noref
#
#SBATCH --job-name=lbw-evaluate-noref
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
source scripts/slurm/common.sh

python scripts/evaluate_noref.py "$@"
