"""在真实权重上试不同的检测输入尺寸，判断能否靠 imgsz 改善小目标。

只跑检测头（hand YOLO11-pose / ear YOLO detector），不跑热图，速度快。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

ROOT = Path(r"D:\acupoint_web")
MODELS = ROOT / "models"
SAMPLES = ROOT / "web" / "assets" / "samples"
SCALES = [0.65, 0.50, 0.40, 0.30]
IMGSZ = [320, 640, 960]
DEV = 0 if torch.cuda.is_available() else "cpu"


def frame(img: Image.Image, scale: float, cw: int = 1280, ch: int = 720) -> np.ndarray:
    canvas = Image.new("RGB", (cw, ch), (24, 22, 20))
    w, h = img.size
    s = min(cw / w, ch / h) * scale
    nw, nh = max(2, round(w * s)), max(2, round(h * s))
    canvas.paste(img.convert("RGB").resize((nw, nh), Image.BILINEAR), ((cw - nw) // 2, (ch - nh) // 2))
    # 与浏览器一致的送帧尺寸
    long_side = 512
    s2 = min(1.0, long_side / max(cw, ch))
    small = canvas.resize((round(cw * s2), round(ch * s2)), Image.BILINEAR)
    return np.asarray(small)


def probe(kind: str) -> None:
    if kind == "hand":
        model = YOLO(str(MODELS / "hand_yolo11n.pt"))
        files = sorted((SAMPLES / "hand").glob("*.jpg"))[:4]
        conf_floor = 0.02
    else:
        model = YOLO(str(MODELS / "ear_detector.pt"))
        files = sorted((SAMPLES / "ear").glob("*.jpg"))[:4]
        conf_floor = 0.02

    print(f"\n=== {kind} detector: 出框率 / 平均框置信度 (conf_floor={conf_floor}) ===")
    header = f"{'scale':>6} | " + " | ".join(f"imgsz {z:>3}" for z in IMGSZ)
    print(header)
    for scale in SCALES:
        cells = []
        for z in IMGSZ:
            hits, scores = 0, []
            for f in files:
                arr = frame(Image.open(f).convert("RGB"), scale)
                r = model.predict(arr, imgsz=z, conf=conf_floor, verbose=False, device=DEV, max_det=5)[0]
                if r.boxes is not None and len(r.boxes):
                    hits += 1
                    scores.append(float(r.boxes.conf.max()))
            cells.append(f"{hits/len(files):>5.0%}/{sum(scores)/len(scores) if scores else 0:.2f}")
        print(f"{scale:>6.2f} | " + " | ".join(f"{c:>11}" for c in cells))
    sys.stdout.flush()


if __name__ == "__main__":
    for k in (sys.argv[1:] or ["hand", "ear"]):
        probe(k)
