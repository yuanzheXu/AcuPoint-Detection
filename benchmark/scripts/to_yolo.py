#!/usr/bin/env python3
"""Export manifests to YOLO pose + detection layouts (symlinked images)."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datasets" / "yolo"

SCHEME = "grouped"


def link(src, dst):
    if dst.exists() or dst.is_symlink():
        return
    os.symlink(os.path.abspath(src), dst)


def export(name, box_frac=0.06, min_box=28):
    m = json.load(open(ROOT / "datasets" / f"{name}.json"))
    if SCHEME == "official":
        m = dict(m)
        m["splits"] = m["splits_official"]
    elif SCHEME == "strict":
        m = dict(m)
        m["splits"] = m["splits_strict"]
    base = OUT / name
    for sub in ["pose", "det"]:
        for s in ["train", "val", "test"]:
            (base / sub / "images" / s).mkdir(parents=True, exist_ok=True)
            (base / sub / "labels" / s).mkdir(parents=True, exist_ok=True)
    K = m["num_keypoints"]
    for split in ["train", "val", "test"]:
        for i in m["splits"][split]:
            s = m["samples"][i]
            stem = f"{name}_{i:06d}"
            # pose
            link(s["image"], base / "pose" / "images" / split / (stem + Path(s["image"]).suffix))
            bx, by, bw, bh = s["bbox"]
            W, H = s["width"], s["height"]
            cx, cy = (bx + bw / 2) / W, (by + bh / 2) / H
            nw, nh = bw / W, bh / H
            parts = [f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"]
            for x, y, v in s["keypoints"]:
                parts.append(f"{x/W:.6f} {y/H:.6f} {2 if v > 0 else 0}")
            (base / "pose" / "labels" / split / (stem + ".txt")).write_text(" ".join(parts) + "\n")
            # det: one small box per visible keypoint
            link(s["image"], base / "det" / "images" / split / (stem + Path(s["image"]).suffix))
            diag = (bw * bw + bh * bh) ** 0.5
            side = max(min_box, box_frac * diag)
            lines = []
            for k, (x, y, v) in enumerate(s["keypoints"]):
                if v <= 0:
                    continue
                lines.append(f"{k} {x/W:.6f} {y/H:.6f} {side/W:.6f} {side/H:.6f}")
            (base / "det" / "labels" / split / (stem + ".txt")).write_text("\n".join(lines) + "\n")
    yaml_pose = base / "pose" / f"{name}_pose.yaml"
    yaml_pose.write_text(
        f"path: {base/'pose'}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(m["keypoint_names"]))
        + f"kpt_shape: [{K}, 3]\nflip_idx: {list(range(K))}\n")
    yaml_det = base / "det" / f"{name}_det.yaml"
    yaml_det.write_text(
        f"path: {base/'det'}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(m["keypoint_names"])))
    print(name, "exported to", base)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="grouped", choices=["grouped", "official", "strict"])
    a = ap.parse_args()
    SCHEME = a.scheme
    OUT = ROOT / "datasets" / ("yolo" if SCHEME == "grouped" else f"yolo_{SCHEME}")
    names = ["hand"] if SCHEME == "strict" else ["hand", "face", "ear"]
    for n in names:
        export(n)
