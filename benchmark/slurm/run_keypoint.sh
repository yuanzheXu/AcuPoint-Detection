#!/bin/bash
#SBATCH --job-name=acu_kp
#SBATCH --partition=q_ai8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/ibmgpfs/cuizaixu_lab/dongjingyi/yuanzheXu/.npm/acupoint/logs/%x_%j.out
#SBATCH --error=/ibmgpfs/cuizaixu_lab/dongjingyi/yuanzheXu/.npm/acupoint/logs/%x_%j.err

set -e
ROOT=/ibmgpfs/cuizaixu_lab/dongjingyi/yuanzheXu/.npm/acupoint
cd "$ROOT"
export HF_ENDPOINT=https://hf-mirror.com
export OMP_NUM_THREADS=4
export PYTHONPATH="$ROOT/src"

MODEL=$1; DATASET=${2:-hand}; SEED=${3:-0}; EPOCHS=${4:-100}; SPLIT=${5:-grouped}; EXTRA=${6:-}

# Per-model optimiser settings. Pretrained backbones use a lower LR; the
# from-scratch classics need 1e-3; the linear classical baseline needs 5e-3.
case "$MODEL" in
  simple_baseline|san|convnextv2_t|swin_t|vitpose_s|simcc_res50|pipnet_r18) LR=5e-4 ;;
  classical_hog) LR=2e-3 ;;
  *) LR=1e-3 ;;
esac

"$ROOT/venv/bin/python" src/train.py --model "$MODEL" --dataset "$DATASET" \
  --split "$SPLIT" --seed "$SEED" --epochs "$EPOCHS" --batch 32 --lr "$LR" \
  --num-workers 4 $EXTRA
