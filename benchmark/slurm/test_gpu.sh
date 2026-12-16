#!/bin/bash
#SBATCH --job-name=acu_test
#SBATCH --partition=q_ai8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/ibmgpfs/cuizaixu_lab/dongjingyi/yuanzheXu/.npm/acupoint/logs/%x_%j.out
#SBATCH --error=/ibmgpfs/cuizaixu_lab/dongjingyi/yuanzheXu/.npm/acupoint/logs/%x_%j.err
set -x
hostname
nvidia-smi | head -12
ROOT=/ibmgpfs/cuizaixu_lab/dongjingyi/yuanzheXu/.npm/acupoint
"$ROOT/venv/bin/python" - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
import torchvision, timm, ultralytics, cv2
print("imports ok")
EOF
curl -s -o /dev/null -w "hf-mirror %{http_code}\n" --max-time 20 https://hf-mirror.com || echo "no internet"
