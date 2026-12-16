#!/usr/bin/env python3
"""Convert raw acupoint datasets into a unified JSON manifest.

Output per dataset:
  datasets/<name>.json
    {name, num_keypoints, keypoint_names, splits: {train:[idx], val:[idx], test:[idx]},
     samples: [{image, width, height, bbox:[x,y,w,h], keypoints:[[x,y,v],...]}]}

Run:  python scripts/prepare_data.py
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "datasets"
OUT.mkdir(exist_ok=True)

# Hand COCO keypoint order (from dataset categories: ['1','2','3'] / ['4','5'])
HAND_NAMES = ["TE3", "LI4", "LI5", "LU10", "HT7"]


def load_coco(ann_path, img_dir, side):
    """COCO keypoint annotations -> list of sample dicts (5-slot with missing=0)."""
    d = json.load(open(ann_path))
    id2img = {im["id"]: im for im in d["images"]}
    # accumulate per image (one annotation per image in this dataset)
    per = {}
    for a in d["annotations"]:
        im = id2img[a["image_id"]]
        kp = a["keypoints"]
        pts = [[kp[i], kp[i + 1], kp[i + 2]] for i in range(0, len(kp), 3)]
        slot = [None] * 5
        if side == "dorsum":      # dataset order: TE3, LI4, LI5 -> slots 0,1,2
            for j in range(min(3, len(pts))):
                slot[j] = pts[j]
        else:                     # palm: LU10, HT7 -> slots 3,4
            for j in range(min(2, len(pts))):
                slot[3 + j] = pts[j]
        full = [s if s is not None else [0.0, 0.0, 0] for s in slot]
        per[im["id"]] = {
            "image": str(Path(img_dir) / im["file_name"]),
            "width": im["width"],
            "height": im["height"],
            "bbox": a["bbox"],
            "keypoints": full,
            "side": side,
        }
    # keep in image order
    return [per[im["id"]] for im in d["images"] if im["id"] in per]


def split_indices(n, val_frac=0.1, seed=0):
    """Deterministic train/val split of a training list."""
    import random
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    nval = max(1, int(round(n * val_frac)))
    val = sorted(idx[:nval])
    tr = sorted(idx[nval:])
    return tr, val


def build_hand():
    samples = []
    splits = {}
    for side in ["dorsum", "palm"]:
        base = DATA / "hand" / f"{side}_coco"
        tr = load_coco(base / "train_coco.json", base / "images", side)
        va = load_coco(base / "val_coco.json", base / "images", side)
        off = len(samples)
        samples.extend(tr + va)
        n_tr = len(tr)
        tr_idx, inner_val = split_indices(n_tr, val_frac=0.1, seed=0)
        splits.setdefault("train", []).extend([off + i for i in tr_idx])
        splits.setdefault("val", []).extend([off + i for i in inner_val])
        splits.setdefault("test", []).extend([off + n_tr + i for i in range(len(va))])
        print(f"hand/{side}: train {len(tr_idx)} val {len(inner_val)} test {len(va)}")
    return {
        "name": "hand",
        "num_keypoints": 5,
        "keypoint_names": HAND_NAMES,
        "samples": samples,
        "splits": splits,
    }


def yolo_pose_to_sample(img_path, label_path, num_kpts):
    h, w = __import__("PIL.Image", fromlist=["Image"]).open(img_path).size[::-1]
    lines = [l for l in open(label_path).read().strip().splitlines() if l.strip()]
    if not lines:
        return None
    # multiple objects: keep the line with the largest bbox area
    def area(l):
        p = l.split()
        return float(p[3]) * float(p[4])
    p = max(lines, key=area).split()
    cx, cy, bw, bh = map(float, p[1:5])
    bbox = [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h]
    kp = []
    for i in range(num_kpts):
        x, y, v = float(p[5 + 3 * i]), float(p[6 + 3 * i]), float(p[7 + 3 * i])
        kp.append([x * w, y * h, 2 if v > 0 else 0])
    return {"image": str(img_path), "width": w, "height": h,
            "bbox": bbox, "keypoints": kp}


def build_yolo_pose(name, sub, num_kpts, names):
    base = DATA / "face_ear" / sub
    samples = []
    splits = {}
    for split, out in [("train", "train"), ("val", "test")]:
        img_dir = base / "images" / split
        lab_dir = base / "labels" / split
        idxs = []
        for img in sorted(img_dir.glob("*.jpg")):
            lab = lab_dir / (img.stem + ".txt")
            if not lab.exists():
                continue
            s = yolo_pose_to_sample(img, lab, num_kpts)
            if s is None:
                continue
            idxs.append(len(samples))
            samples.append(s)
        splits[out] = idxs
        print(f"{name}/{split}: {len(idxs)}")
    # inner val from train (10%)
    tr, va = split_indices(len(splits["train"]), 0.1, seed=0)
    orig = splits.pop("train")
    splits["train"] = [orig[i] for i in tr]
    splits["val"] = [orig[i] for i in va]
    return {"name": name, "num_keypoints": num_kpts,
            "keypoint_names": names, "samples": samples, "splits": splits}


def main():
    hand = build_hand()
    json.dump(hand, open(OUT / "hand.json", "w"))

    face = build_yolo_pose("face", "face", 12, [f"f{i+1:02d}" for i in range(12)])
    json.dump(face, open(OUT / "face.json", "w"))

    ear = build_yolo_pose("ear", "ear", 13, [f"e{i+1:02d}" for i in range(13)])
    json.dump(ear, open(OUT / "ear.json", "w"))

    for n in ["hand", "face", "ear"]:
        d = json.load(open(OUT / f"{n}.json"))
        print(n, {k: len(v) for k, v in d["splits"].items()},
              "kpts", d["num_keypoints"], "total", len(d["samples"]))


if __name__ == "__main__":
    main()
