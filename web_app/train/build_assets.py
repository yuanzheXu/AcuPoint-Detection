"""Build static data + sample images for the acupoint web app."""
from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(r"D:/acupoint")
OUT = Path(r"D:/acupoint_web/web")
DATA = OUT / "data"
SAMPLES = OUT / "assets" / "samples"

DISPLAY = {
    "convnextv2_t": "ConvNeXtV2-T",
    "vitpose_s": "ViTPose-S",
    "swin_t": "Swin-T",
    "hourglass": "Hourglass",
    "simple_baseline": "SimpleBaseline-R50",
    "hrnet_w32": "HRNet-W32",
    "san": "SAN-R50",
    "pipnet_r18": "PIPNet-R18",
    "faster_rcnn": "Faster R-CNN",
    "yolo11_pose": "YOLO11-pose",
    "yolov8_pose": "YOLOv8-pose",
    "yolov5u": "YOLOv5u",
    "simcc_res50": "SimCC-R50",
    "cpm": "CPM",
    "rtmpose_s": "RTMPose-S",
    "classical_hog": "Pixel-Linear",
}
ID_BY_DISPLAY = {v: k for k, v in DISPLAY.items()}

METRICS = ["nme", "nme_median", "pck01", "pck02", "pck05", "pck10", "auc_pck", "fail10"]
DATASETS = ["hand", "face", "ear"]
SPLITS = ["grouped", "strict", "official"]

HAND_POINTS = [
    ("TE3", "中渚", "手背，第 4、5 掌骨间，第 4 掌指关节后方凹陷处",
     "握拳时第 4、5 掌骨间可触及凹陷", "头痛、耳鸣、咽喉肿痛、手指屈伸不利"),
    ("LI4", "合谷", "手背，第 1、2 掌骨间，第 2 掌骨桡侧中点处",
     "拇食指并拢时肌肉隆起最高点", "头面五官诸疾、牙痛、发热、上肢疼痛"),
    ("LI5", "阳溪", "腕背横纹桡侧，拇指上翘时两筋之间的凹陷中",
     "拇指翘起，鼻烟窝中央", "头痛、目赤、齿痛、腕关节疼痛"),
    ("LU10", "鱼际", "手掌，第 1 掌骨中点桡侧，赤白肉际处",
     "大鱼际肌中点赤白肉际", "咳嗽、咽干、掌中热、咯血"),
    ("HT7", "神门", "腕掌侧横纹尺侧端，尺侧腕屈肌腱桡侧凹陷处",
     "掌心向上，腕横纹尺侧端肌腱内侧", "心悸、失眠、健忘、腕部疼痛"),
]

POSITION_HINT = {
    "face": {(0, 0): "面上部左侧", (1, 0): "面上部右侧", (2, 0): "面上部中央",
             (0, 1): "面中部左侧", (1, 1): "面中部中央", (2, 1): "面中部右侧",
             (0, 2): "面下部左侧", (1, 2): "面下部中央", (2, 2): "面下部右侧"},
    "ear": {(0, 0): "耳廓上部前侧", (1, 0): "耳廓上部中央", (2, 0): "耳廓上部后侧",
            (0, 1): "耳廓中部前侧", (1, 1): "耳甲区", (2, 1): "耳廓中部后侧",
            (0, 2): "耳廓下部前侧", (1, 2): "耳垂区", (2, 2): "耳廓下部后侧"},
}


def mean_std(vals):
    n = len(vals)
    if n == 0:
        return None
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / n
    return {"mean": m, "std": math.sqrt(var), "n": n}


def read_results():
    rows = list(csv.DictReader(open(ROOT / "results_all.csv", encoding="utf-8")))
    agg = {}
    meta = {}
    for ds in DATASETS:
        for split in SPLITS:
            per_model = defaultdict(list)
            for r in rows:
                if r["dataset"] == ds and r["split"] == split:
                    per_model[r["model"]].append(r)
            if not per_model:
                continue
            agg.setdefault(ds, {})[split] = {}
            for model, rs in per_model.items():
                agg[ds][split][model] = {m: mean_std([float(x[m]) for x in rs]) for m in METRICS}
                agg[ds][split][model]["seeds"] = len(rs)
                meta[model] = {"params_M": float(rs[0]["params_m"]), "latency_ms": float(rs[0]["latency_ms"])}
    # latency/params are model-level; fill any missing from all rows
    for r in rows:
        meta.setdefault(r["model"], {"params_M": float(r["params_m"]), "latency_ms": float(r["latency_ms"])})
    return agg, meta


def parse_per_point():
    text = (ROOT / "RESULTS.md").read_text(encoding="utf-8").splitlines()
    out = {}
    hand_seen = 0
    current_ds = None
    in_strict = False
    i = 0
    while i < len(text):
        line = text[i]
        if line.startswith("### "):
            low = line.lower()
            if "strict cross-session" in low:
                in_strict = True
            elif line.startswith("### Hand") and "per-acupoint" not in low:
                in_strict = False
            if "per-acupoint" in low:
                if line.startswith("### Hand"):
                    current_ds = ("hand", "strict" if in_strict else "grouped")
                    hand_seen += 1
                elif line.startswith("### Face"):
                    current_ds = ("face", "grouped")
                elif line.startswith("### Ear"):
                    current_ds = ("ear", "grouped")
                # next table
                j = i + 1
                while j < len(text) and not text[j].startswith("|"):
                    j += 1
                if j < len(text):
                    header = [c.strip() for c in text[j].strip("|").split("|")]
                    j += 2  # skip separator
                    points = header[1:]
                    table = {}
                    while j < len(text) and text[j].startswith("|"):
                        cells = [c.strip().replace("<u>", "").replace("</u>", "").replace("**", "")
                                 for c in text[j].strip("|").split("|")]
                        model = cells[0]
                        mid = ID_BY_DISPLAY.get(model)
                        if mid:
                            vals = {}
                            for p, c in zip(points, cells[1:]):
                                try:
                                    vals[p.lower()] = float(c)
                                except ValueError:
                                    pass
                            table[mid] = vals
                        j += 1
                    if current_ds:
                        out.setdefault(current_ds[0], {})[current_ds[1]] = {"points": [p.lower() for p in points],
                                                                           "values": table}
                i = j
                continue
        i += 1
    return out


def parse_misc_tables():
    text = (ROOT / "RESULTS.md").read_text(encoding="utf-8")
    det = []
    sec = re.search(r"### Detection-paradigm models\n\n(\|.*?)\n\n", text, re.S)
    if sec:
        lines = [l for l in sec.group(1).splitlines() if l.startswith("|")]
        for l in lines[2:]:
            c = [x.strip() for x in l.strip("|").split("|")]
            det.append({"dataset": c[0], "model": ID_BY_DISPLAY.get(c[1], c[1]),
                        "det_rate": float(c[2]), "pck05": float(c[3]), "nme": float(c[4])})
    leak = []
    sec = re.search(r"### Hand — official vs grouped split.*?\n\n(\|.*?)\n\n", text, re.S)
    if sec:
        lines = [l for l in sec.group(1).splitlines() if l.startswith("|")]
        for l in lines[2:]:
            c = [x.strip() for x in l.strip("|").split("|")]
            leak.append({"model": ID_BY_DISPLAY.get(c[0], c[0]),
                         "official_pck": float(c[1]), "grouped_pck": float(c[2]),
                         "official_nme": float(c[3]), "grouped_nme": float(c[4])})
    return det, leak


def read_labels(path: Path, kpt_count: int):
    pts = []
    if not path.exists():
        return pts
    line = path.read_text(encoding="utf-8").strip().splitlines()[0]
    nums = line.split()
    # cls cx cy w h then kpts (x y v)*
    vals = [float(x) for x in nums[5:]]
    for k in range(kpt_count):
        x, y, v = vals[3 * k:3 * k + 3]
        pts.append({"x": x, "y": y, "v": int(v)})
    return pts


def autocrop_white(im: Image.Image, pts, thresh=244, ratio=0.985):
    """Trim near-white letterboxing and remap normalized keypoints."""
    arr = np.asarray(im)
    h, w = arr.shape[:2]
    white = arr.min(axis=2) >= thresh

    def row_ok(y):
        return white[y].mean() >= ratio

    def col_ok(x):
        return white[:, x].mean() >= ratio

    top = 0
    while top < int(h * 0.32) and row_ok(top):
        top += 1
    bottom = h - 1
    while bottom > int(h * 0.68) and row_ok(bottom):
        bottom -= 1
    left = 0
    while left < int(w * 0.32) and col_ok(left):
        left += 1
    right = w - 1
    while right > int(w * 0.68) and col_ok(right):
        right -= 1
    if top == 0 and bottom == h - 1 and left == 0 and right == w - 1:
        return im, pts
    pad = 3
    top = max(0, top - pad); left = max(0, left - pad)
    bottom = min(h - 1, bottom + pad); right = min(w - 1, right + pad)
    nw, nh = right - left + 1, bottom - top + 1
    if nw < w * 0.5 or nh < h * 0.5:
        return im, pts
    out = []
    for p in pts:
        px, py = p["x"] * w, p["y"] * h
        out.append({**p, "x": round((px - left) / nw, 5), "y": round((py - top) / nh, 5)})
    return im.crop((left, top, right + 1, bottom + 1)), out


def sample_images():
    side_by_name = {}
    meta = json.loads((ROOT / "datasets" / "hand.json").read_text(encoding="utf-8"))
    for s in meta["samples"]:
        side_by_name[Path(s["image"]).stem] = s.get("side")
    kpts = {"hand": 5, "face": 12, "ear": 13}
    manifest = {}
    for ds in DATASETS:
        img_dir = ROOT / "datasets" / "yolo" / ds / "pose" / "images" / "test"
        lbl_dir = ROOT / "datasets" / "yolo" / ds / "pose" / "labels" / "test"
        files = sorted(img_dir.glob("*.jpg"))
        step = max(1, len(files) // 13)
        pick = files[::step][:13]
        items = []
        out_dir = SAMPLES / ds
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in pick:
            try:
                im = Image.open(f)
                im = ImageOps.exif_transpose(im).convert("RGB")
            except Exception:
                continue
            w0, h0 = im.size
            pts = read_labels(lbl_dir / (f.stem + ".txt"), kpts[ds])
            im, pts = autocrop_white(im, pts)
            w0, h0 = im.size
            max_side = 920
            if max(w0, h0) > max_side:
                scale = max_side / max(w0, h0)
                im = im.resize((round(w0 * scale), round(h0 * scale)), Image.LANCZOS)
            out_name = f"{f.stem}.jpg"
            im.save(out_dir / out_name, "JPEG", quality=80, optimize=True, progressive=True)
            side = None
            if ds == "hand" and len(pts) == 5:
                side = "palm" if (pts[3]["v"] or pts[4]["v"]) else "dorsum"
            items.append({
                "file": f"assets/samples/{ds}/{out_name}",
                "w": im.size[0], "h": im.size[1],
                "side": side,
                "points": [{"name": (HAND_POINTS[k][0] if ds == "hand" else
                                     f"{'f' if ds == 'face' else 'e'}{k + 1:02d}"),
                            "x": round(p["x"], 5), "y": round(p["y"], 5), "v": p["v"]}
                           for k, p in enumerate(pts)],
            })
        manifest[ds] = items
    return manifest


def point_metadata(manifest, per_point):
    """Build per-point metadata, deriving coarse location zones from annotations."""
    out = {}
    for ds in DATASETS:
        n = {"hand": 5, "face": 12, "ear": 13}[ds]
        acc = [[] for _ in range(n)]
        for item in manifest[ds]:
            for k, p in enumerate(item["points"]):
                if p["v"]:
                    acc[k].append((p["x"], p["y"]))
        pts = []
        for k in range(n):
            if ds == "hand":
                code, name, loc, how, ind = HAND_POINTS[k]
                pts.append({"code": code, "name": name, "location": loc, "how": how, "indication": ind})
            else:
                xs = [a for a, b in acc[k]]
                ys = [b for a, b in acc[k]]
                cx = sum(xs) / len(xs) if xs else 0.5
                cy = sum(ys) / len(ys) if ys else 0.5
                col = 0 if cx < 0.4 else (2 if cx > 0.6 else 1)
                row = 0 if cy < 0.38 else (2 if cy > 0.66 else 1)
                zone = POSITION_HINT[ds][(col, row)]
                code = f"{'F' if ds == 'face' else 'E'}{k + 1:02d}"
                pts.append({"code": code, "name": f"{'面部' if ds == 'face' else '耳部'}点位 {k + 1:02d}",
                            "location": zone, "how": "点位编号沿用公开数据集的标注顺序",
                            "indication": "名称与主治信息待数据集文档补充", "zone": zone})
        out[ds] = pts
    return out


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    agg, meta = read_results()
    per_point = parse_per_point()
    det, leak = parse_misc_tables()
    manifest = sample_images()
    points = point_metadata(manifest, per_point)

    # model order: by hand grouped pck05 desc
    hand = agg["hand"]["grouped"]
    order = sorted(hand, key=lambda m: -hand[m]["pck05"]["mean"])

    payload = {
        "updated": "2026-11-21",
        "models": [{"id": m, "name": DISPLAY[m], **meta.get(m, {})} for m in order],
        "results": agg,
        "per_point": per_point,
        "detection": det,
        "leakage": leak,
        "points": points,
        "dataset_meta": {
            "hand": {"name": "手部", "images": 1717, "points": 5, "splits": {"train": 1205, "val": 171, "test": 341},
                     "official": {"train": 1238, "val": 137, "test": 342},
                     "source": "https://github.com/fly199123/hand_acupuncture_points_dataset",
                     "source_name": "Hand Acupuncture Points Dataset"},
            "face": {"name": "面部", "images": 211, "points": 12, "splits": {"train": 147, "val": 22, "test": 42},
                     "official": {"train": 152, "val": 17, "test": 42},
                     "source": "https://github.com/CS688/Acupuncture_points_datasets_face_and_ear",
                     "source_name": "Acupuncture Points (Face & Ear)"},
            "ear": {"name": "耳部", "images": 210, "points": 13, "splits": {"train": 147, "val": 21, "test": 42},
                    "official": {"train": 151, "val": 17, "test": 42},
                    "source": "https://github.com/CS688/Acupuncture_points_datasets_face_and_ear",
                    "source_name": "Acupuncture Points (Face & Ear)"},
        },
        "samples": manifest,
    }
    (DATA / "benchmark.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (DATA / "samples.json").write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (DATA / "points.json").write_text(json.dumps(points, ensure_ascii=False, indent=1), encoding="utf-8")
    print("models", len(order), "sample items", {k: len(v) for k, v in manifest.items()})
    print("per_point", {d: list(v) for d, v in per_point.items()})
    print("det", len(det), "leak", len(leak))


if __name__ == "__main__":
    main()
