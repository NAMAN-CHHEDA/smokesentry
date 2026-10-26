#!/bin/bash
# Template: SJSU HPC job for one temporal-head run (E2/E3/E4). Adjust partition, time and paths.
# Submit:  sbatch scripts/hpc/train_temporal.sbatch temporal=cfc T=4 seed=0
#SBATCH --job-name=smokesentry-temporal
#SBATCH --partition=gpu            # TODO: your HPC GPU partition name
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
mkdir -p logs

# TODO: point these at your copies
export SMOKESENTRY_DATA="${SMOKESENTRY_DATA:-$HOME/smokesentry_data}"
REPO="${REPO:-$HOME/smokesentry}"

cd "$REPO"
source .venv/bin/activate        # python 3.11 venv with requirements.txt + pip install -e .

ENCODER_ID="${ENCODER_ID:-mnv3l-v1}"
python -m smokesentry.temporal.train encoder_id="$ENCODER_ID" "$@"

# After training, write C5 and C8 for val (tune on val only; test once per finished model):
# RUN=runs/<run_id printed above>
# python -m smokesentry.temporal.predict --run "$RUN" --split val
# python -m smokesentry.eval.run_eval --run "$RUN" --split val
