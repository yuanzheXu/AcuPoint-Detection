#!/bin/bash
# Full benchmark campaign: 16 models x datasets x seeds.
# Usage: ./submit_campaign.sh [grouped|official] [seeds="0 1 2"] [datasets="hand face ear"] [epochs_kp=100] [epochs_yolo=100]
set -e
ROOT=/ibmgpfs/cuizaixu_lab/dongjingyi/yuanzheXu/.npm/acupoint
cd "$ROOT"
SPLIT=${1:-grouped}
SEEDS=${2:-"0 1 2"}
DATASETS=${3:-"hand face ear"}
EP_KP=${4:-100}
EP_YOLO=${5:-100}

KP_MODELS="hourglass cpm simple_baseline san hrnet_w32 convnextv2_t swin_t vitpose_s simcc_res50 rtmpose_s pipnet_r18 classical_hog"

for DS in $DATASETS; do
  for SEED in $SEEDS; do
    for m in $KP_MODELS; do
      sbatch --job-name="acu_${DS}_${m}_s${SEED}" slurm/run_keypoint.sh \
        "$m" "$DS" "$SEED" "$EP_KP" "$SPLIT" >/dev/null
    done
    sbatch --job-name="acu_${DS}_rcnn_s${SEED}" slurm/run_detect.sh \
      "$DS" "$SEED" 30 "$SPLIT" >/dev/null
    for m in yolov5u yolov8_pose yolo11_pose; do
      sbatch --job-name="acu_${DS}_${m}_s${SEED}" slurm/run_yolo.sh \
        "$m" "$DS" "$SEED" "$EP_YOLO" "$SPLIT" >/dev/null
    done
  done
done
echo "submitted $(echo $DATASETS | wc -w) datasets x $(echo $SEEDS | wc -w) seeds x 16 models (split=$SPLIT)"
squeue -u "$USER" -o "%.12i %.22j %.8T %.10M %R" | head -25
