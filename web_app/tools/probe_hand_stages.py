"""手部三种推理方式对比，验证两段式（检测→裁框→关键点）是否回到训练分布。

a) 整图 imgsz=320   —— 原实现
b) 整图 imgsz=960   —— 现在的实时实现（小目标能检出，但主体大时关键点退化）
c) 960 检测 + 裁框 + 320 关键点 —— 候选方案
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
DEV = 0 if torch.cuda.is_available() else "cpu"
CODES = ["TE3", "LI4", "LI5", "LU10", "HT7"]


def phone(img: Image.Image, scale: float, cw: int = 1280, ch: int = 720, cap: int = 640) -> Image.Image:
    canvas = Image.new("RGB", (cw, ch), (24, 22, 20))
    w, h = img.size
    s = min(cw / w, ch / h) * scale
    nw, nh = max(2, round(w * s)), max(2, round(h * s))
    canvas.paste(img.convert("RGB").resize((nw, nh), Image.BILINEAR), ((cw - nw) // 2, (ch - nh) // 2))
    s2 = min(1.0, cap / max(cw, ch))
    return canvas.resize((round(cw * s2), round(ch * s2)), Image.BILINEAR)


def run(model: YOLO, arr: np.ndarray, imgsz: int):
    r = model.predict(arr, imgsz=imgsz, conf=0.02, verbose=False, device=DEV, max_det=5)[0]
    if r.keypoints is None or r.keypoints.xy is None or len(r.keypoints.xy) == 0:
        return None, None, None, None
    confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.ones(len(r.keypoints.xy))
    best = int(np.argmax(confs))
    xy = r.keypoints.xy[best].cpu().numpy()
    kc = r.keypoints.conf[best].cpu().numpy() if r.keypoints.conf is not None else np.ones(len(xy))
    box = r.boxes.xyxy[best].cpu().numpy() if r.boxes is not None else None
    return (xy, kc, box, float(confs[best]))


def stage_crop(model: YOLO, img: Image.Image, margin: float = 1.18):
    arr = np.asarray(img.convert("RGB"))
    xy, kc, box, score = run(model, arr, 960)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    w, h = img.size
    side = max(x2 - x1, y2 - y1) * margin
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x0 = max(0.0, cx - side / 2); y0 = max(0.0, cy - side / 2)
    x3 = min(float(w), x0 + side); y3 = min(float(h), y0 + side)
    x0 = max(0.0, x3 - side); y0 = max(0.0, y3 - side)
    crop = img.crop((int(x0), int(y0), int(x3), int(y3)))
    out = run(model, np.asarray(crop.convert("RGB")), 320)
    if out[0] is None:
        return None
    xy, kc, box2, score2 = out
    cw, ch = x3 - x0, y3 - y0
    mapped = np.stack([(xy[:, 0] + x0) / w, (xy[:, 1] + y0) / h], axis=1)
    return mapped, kc, score, (cw, ch)


def fmt(vals) -> str:
    return " ".join(f"{v:.2f}" for v in vals)


def main() -> None:
    model = YOLO(str(MODELS / "hand_yolo11n.pt"))
    files = sorted((SAMPLES / "hand").glob("*.jpg"))[:3]
    print("每行：三种方式的 5 个关键点置信度（TE3 LI4 LI5 LU10 HT7）\n")
    for f in files:
        img = Image.open(f).convert("RGB")
        print(f"--- {f.name}  {img.size} ---")
        arr = np.asarray(img)
        for label, fn in (
            ("a 整图320", lambda: run(model, arr, 320)),
            ("b 整图960", lambda: run(model, arr, 960)),
        ):
            xy, kc, box, score = fn()
            print(f"  {label:10s} score={score if score else 0:.2f} conf=[{fmt(kc) if kc is not None else 'none'}]")
        out = stage_crop(model, img)
        if out:
            xy, kc, score, crop = out
            print(f"  {'c 裁框320':10s} score={score:.2f} crop={crop[0]:.0f}x{crop[1]:.0f} conf=[{fmt(kc)}]")
        print()
    print("=== 手机取景（主体占画面 50% / 30%）===")
    for f in files[:2]:
        base = Image.open(f).convert("RGB")
        for scale in (0.5, 0.3):
            img = phone(base, scale)
            print(f"--- {f.name} scale={scale}  {img.size} ---")
            arr = np.asarray(img)
            for label, fn in (("a 整图320", lambda: run(model, arr, 320)),
                              ("b 整图960", lambda: run(model, arr, 960))):
                xy, kc, box, score = fn()
                print(f"  {label:10s} score={score if score else 0:.2f} conf=[{fmt(kc) if kc is not None else 'none'}]")
            out = stage_crop(model, img)
            if out:
                xy, kc, score, crop = out
                print(f"  {'c 裁框320':10s} score={score:.2f} crop={crop[0]:.0f}x{crop[1]:.0f} conf=[{fmt(kc)}]")
            print()
        sys.stdout.flush()


if __name__ == "__main__":
    main()
