#!/usr/bin/env bash
# Slurm job (CPU) of the word-free test, an exploratory test outside the pilot
# (docs/wordfree_test.md): step 1, the clip versions shuf, shufl and flat of every segment,
# built part by part from the pinned x0 clips (scripts/wordfree_views.py). It writes
# $LBW_WORKSPACE/views/<version>/run-<job id>/ for each version and a few listening copies in
# $LBW_WORKSPACE/derived/wordfree/listen-<job id>/, and prints aggregate numbers only. The
# job's ID names the whole test (the launch ID). Building the three versions and writing and
# reading back their files took 0.06 s per segment on a laptop core (synthetic clips of 15 s),
# about 6 minutes for the 5,883 segments; in the pilot, x0, x2 and rev took 9.7 minutes on
# OMNI. The limit leaves ample room.
#
# The job is submitted by scripts/wordfree_submit.sh (bash scripts/wordfree_submit.sh
# checks), from a clean checkout of the test's branch; the word check and the voice model
# of each version follow it.
#
#SBATCH --job-name=lbw-wf-build
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
set -euo pipefail
source scripts/slurm/common.sh

python scripts/wordfree_views.py
