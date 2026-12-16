#!/bin/bash
#SBATCH --job-name=acu_det
#SBATCH --partition=q_ai8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/ibmgpfs/cuizaixu_lab/dongjingyi/yuanzheXu/.npm/acupoint/logs/%x_%j.out
#SBATCH --error=/ibmgpfs/cuizaixu_lab/dongjingyi/yuanzheXu/.npm/acupoint/logs/%x_%j.err

set -e
ROOT=/ibmgpfs/cuizaixu_lab/dongjingyi/yuanzheXu/.npm/acupoint
cd "$ROOT"
export OMP_NUM_THREADS=4
export PYTHONPATH="$ROOT/src"
DATASET=${1:-hand}; SEED=${2:-0}; EPOCHS=${3:-30}; SPLIT=${4:-grouped}; EXTRA=${5:-}
"$ROOT/venv/bin/python" src/train_detect.py --dataset "$DATASET" --split "$SPLIT" \
  --seed "$SEED" --epochs "$EPOCHS" $EXTRA
