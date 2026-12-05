#!/usr/bin/env bash
# Slurm job (CPU), exploratory and not fixed in advance (asked for on 2026-12-05): the
# analysis of "does Voxtral's encoder pass the voice on?". It checks the prep's parts and the
# references (the kept x0 vectors, gender alone and the real affect measures must come out
# as before), then fits the label probes on x0, x1 and the voice-only residuals and the
# rebuilt affect measures, and reads them against the bar posted before any number existed
# (scripts/explore_encoder_voice.py analyse). It writes
# $LBW_WORKSPACE/derived/encoder_voice/analysis-<job id>/ and prints aggregates only.
#
# Submit from an OMNI login node, from a clean checkout of the branch exp/encoder-voice-probe,
# once the prep array has ended:
#   scripts/slurm/submit.sh --dependency=afterok:<array job id> explore_encoder_voice_analyse
#
#SBATCH --job-name=lbw-explore-encvoice-analyse
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
set -euo pipefail
source scripts/slurm/common.sh

python scripts/explore_encoder_voice.py analyse
