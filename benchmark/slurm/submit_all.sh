#!/bin/bash
# Submit the 16-model roster on the chosen dataset.
# Usage: ./submit_all.sh [dataset=hand] [seed=0]
set -e
ROOT=/ibmgpfs/cuizaixu_lab/dongjingyi/yuanzheXu/.npm/acupoint
cd "$ROOT"
DS=${1:-hand}; SEED=${2:-0}
mkdir -p logs runs

KP_MODELS="hourglass cpm simple_baseline san hrnet_w32 convnextv2_t swin_t vitpose_s simcc_res50 rtmpose_s pipnet_r18 classical_hog"
for m in $KP_MODELS; do
  sbatch --job-name="acu_${m}" slurm/run_keypoint.sh "$m" "$DS" "$SEED" 100
done
sbatch --job-name=acu_rcnn slurm/run_detect.sh "$DS" "$SEED" 30
for m in yolov5u yolov8_pose yolo11_pose; do
  sbatch --job-name="acu_${m}" slurm/run_yolo.sh "$m" "$DS" "$SEED" 100
done
echo "submitted 16 jobs for dataset=$DS seed=$SEED"
squeue -u "$USER"
