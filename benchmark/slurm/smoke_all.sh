#!/bin/bash
# One-domain smoke test for all three training paths.
set -e
ROOT=/ibmgpfs/cuizaixu_lab/dongjingyi/yuanzheXu/.npm/acupoint
cd "$ROOT"
sbatch --job-name=smoke_kp slurm/run_keypoint.sh hrnet_w32 hand 0 1 grouped "--limit 16 --out $ROOT/runs/_smoke_kp --num-workers 0"
sbatch --job-name=smoke_det slurm/run_detect.sh hand 0 1 grouped "--smoke"
sbatch --job-name=smoke_yolo slurm/run_yolo.sh yolov8_pose hand 0 100 grouped "--smoke"
squeue -u "$USER"
