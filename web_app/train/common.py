"""Shared dataset helpers for YOLO-pose folders."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(r"D:/acupoint/datasets/yolo")
K = {"hand": 5, "face": 12, "ear": 13}


def read_yolo_pose(path: Path, k: int):
    line = path.read_text(encoding="utf-8").strip().splitlines()
    if not line:
        return None
    v = [float(x) for x in line[0].split()]
    bbox = v[1:5]
    pts = np.array(v[5:5 + 3 * k], dtype=np.float32).reshape(k, 3)
    return bbox, pts


def image_paths(dataset: str, split: str):
    d = ROOT / dataset / "pose" / "images" / split
    return sorted(d.glob("*.jpg"))


def label_path(dataset: str, split: str, img: Path):
    return ROOT / dataset / "pose" / "labels" / split / (img.stem + ".txt")


def load_pair(dataset: str, split: str, img: Path):
    im = Image.open(img).convert("RGB")
    lab = read_yolo_pose(label_path(dataset, split, img), K[dataset])
    return im, lab
