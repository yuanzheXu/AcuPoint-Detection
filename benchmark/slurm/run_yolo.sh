#!/bin/bash
#SBATCH --job-name=acu_yolo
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
MODEL=$1; DATASET=${2:-hand}; SEED=${3:-0}; EPOCHS=${4:-100}; SPLIT=${5:-grouped}; EXTRA=${6:-}
"$ROOT/venv/bin/python" src/train_yolo.py --model "$MODEL" --dataset "$DATASET" \
  --split "$SPLIT" --seed "$SEED" --epochs "$EPOCHS" --device 0 $EXTRA
