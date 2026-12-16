"""Evaluate the trained hand YOLO11-pose model with the benchmark PCK protocol."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from common import image_paths, load_pair

WEIGHTS = Path(r"D:/acupoint_web/train/runs/hand_yolo11n_g/weights/best.pt")
K = 5
ALPHAS = [0.01, 0.02, 0.05, 0.10]


def main():
    from ultralytics import YOLO
    import torch

    model = YOLO(str(WEIGHTS))
    device = 0 if torch.cuda.is_available() else "cpu"
    imgs = image_paths("hand", "test")
    errs, pck_hits = [], {a: 0 for a in ALPHAS}
    n = 0
    per_point = [[] for _ in range(K)]
    for img_path in imgs:
        im, lab = load_pair("hand", "test", img_path)
        if lab is None:
            continue
        _, pts = lab
        w, h = im.size
        gtb = lab[0]
        diag = math.hypot(gtb[2] * w, gtb[3] * h)
        res = model.predict(np.array(im), imgsz=320, conf=0.05, verbose=False, device=device, max_det=5)
        r = res[0]
        if r.keypoints is None or len(r.keypoints.xy) == 0:
            continue
        best = int(r.boxes.conf.argmax()) if r.boxes is not None else 0
        xy = r.keypoints.xy[best].detach().cpu().numpy()
        for k in range(K):
            if pts[k, 2] <= 0:
                continue
            gx, gy = pts[k, 0] * w, pts[k, 1] * h
            e = float(np.hypot(xy[k, 0] - gx, xy[k, 1] - gy) / diag)
            errs.append(e)
            per_point[k].append(e)
            n += 1
            for a in ALPHAS:
                if e <= a:
                    pck_hits[a] += 1
    print(f"n_visible={n} images={len(imgs)}")
    print(f"NME={np.mean(errs):.4f} median={np.median(errs):.4f}")
    for a in ALPHAS:
        print(f"PCK@{a:.2f}={pck_hits[a]/n:.4f}")
    print("per-point PCK@0.05:", [round(float(np.mean([e <= .05 for e in per_point[k]])), 3) for k in range(K)])


if __name__ == "__main__":
    main()
