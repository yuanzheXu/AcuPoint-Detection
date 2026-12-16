"""Data access for the acupoint-benchmark figure suite."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:/acupoint")
OUT = ROOT / "figures_ppt"
LINUX_PREFIX = "/ibmgpfs/cuizaixu_lab/dongjingyi/yuanzheXu/.npm/acupoint/"

DISPLAY = {
    "hourglass": "Hourglass", "cpm": "CPM", "simple_baseline": "SimpleBaseline-R50",
    "san": "SAN-R50", "hrnet_w32": "HRNet-W32", "convnextv2_t": "ConvNeXtV2-T",
    "swin_t": "Swin-T", "vitpose_s": "ViTPose-S", "simcc_res50": "SimCC-R50",
    "rtmpose_s": "RTMPose-S", "pipnet_r18": "PIPNet-R18",
    "classical_hog": "Pixel-Linear", "faster_rcnn": "Faster R-CNN",
    "yolov5u": "YOLOv5u", "yolov8_pose": "YOLOv8-pose", "yolo11_pose": "YOLO11-pose",
}

FAMILY = {
    "hourglass": "Heatmap regression", "cpm": "Heatmap regression",
    "simple_baseline": "Heatmap regression", "san": "Heatmap regression",
    "hrnet_w32": "Heatmap regression", "convnextv2_t": "Heatmap regression",
    "swin_t": "Heatmap regression", "vitpose_s": "Heatmap regression",
    "simcc_res50": "Coordinate classification", "rtmpose_s": "Coordinate classification",
    "pipnet_r18": "Regression / classical", "classical_hog": "Regression / classical",
    "faster_rcnn": "Detection", "yolov5u": "Detection",
    "yolov8_pose": "Detection", "yolo11_pose": "Detection",
}

FAMILY_SHADE = {
    "Heatmap regression": ["#12355B", "#1F4E79", "#2F6DB5", "#427FC2",
                           "#5B93D2", "#78A9DF", "#97C0EA", "#B6D4F2"],
    "Coordinate classification": ["#A8701A", "#C8871B", "#E3A83F"],
    "Regression / classical": ["#574C7E", "#7A6FA8", "#9C93C4"],
    "Detection": ["#8C2D22", "#B03A2E", "#CB5B4C", "#E37F70"],
}

DATASETS = ["hand", "face", "ear"]
PRIMARY_SPLIT = {"hand": "strict", "face": "grouped", "ear": "grouped"}

# acupoint names (hand from the dataset card; face/ear are unlabelled indices)
KEYPOINT_NAMES = {
    "hand": ["TE3", "LI4", "LI5", "LU10", "HT7"],
    "face": [f"f{i:02d}" for i in range(1, 13)],
    "ear": [f"e{i:02d}" for i in range(1, 14)],
}
KEYPOINT_CN = {
    "TE3": "中渚", "LI4": "合谷", "LI5": "阳溪", "LU10": "鱼际", "HT7": "神门",
}


def local_image(p):
    p = str(p)
    if p.startswith(LINUX_PREFIX):
        p = str(ROOT) + "/" + p[len(LINUX_PREFIX):]
    return Path(p)


@lru_cache(maxsize=1)
def results():
    d = pd.read_csv(ROOT / "results_all.csv")
    d["display"] = d["model"].map(DISPLAY)
    d["family"] = d["model"].map(FAMILY)
    return d


@lru_cache(maxsize=1)
def model_table():
    """Seed-mean metrics for the primary split of each dataset."""
    d = results()
    tab = {}
    for ds, sp in PRIMARY_SPLIT.items():
        sub = d[(d.dataset == ds) & (d.split == sp)]
        g = sub.groupby("model").agg(
            nme=("nme", "mean"), nme_std=("nme", "std"),
            nme_median=("nme_median", "mean"),
            pck01=("pck01", "mean"), pck02=("pck02", "mean"),
            pck05=("pck05", "mean"), pck05_std=("pck05", "std"),
            pck10=("pck10", "mean"), auc=("auc_pck", "mean"),
            fail10=("fail10", "mean"), params=("params_m", "mean"),
            latency=("latency_ms", "mean"), seeds=("seed", "count"),
        ).reset_index()
        g["dataset"] = ds
        g["display"] = g.model.map(DISPLAY)
        g["family"] = g.model.map(FAMILY)
        tab[ds] = g
    return tab


def ranked(dataset, metric="pck05", ascending=False):
    g = model_table()[dataset]
    return g.sort_values(metric, ascending=ascending).reset_index(drop=True)


def model_colors(dataset):
    """Stable per-model colour: family hue + shade ordered by accuracy."""
    g = model_table()[dataset].sort_values("pck05", ascending=False)
    cols, seen = {}, {}
    for _, r in g.iterrows():
        fam = r.family
        i = seen.get(fam, 0)
        shades = FAMILY_SHADE[fam]
        cols[r.model] = shades[min(i, len(shades) - 1)]
        seen[fam] = i + 1
    return cols


# --------------------------------------------------------------- run files
@lru_cache(maxsize=256)
def run_dirs(dataset, model, split=None):
    """All completed run directories for a (dataset, model, split)."""
    split = split or PRIMARY_SPLIT[dataset]
    out = []
    for p in ROOT.glob(f"runs/**/*{model}*/result.json"):
        try:
            r = json.load(open(p))
        except Exception:
            continue
        if r.get("dataset") != dataset or r.get("model") != model:
            continue
        if "smoke" in str(p):
            continue
        sp = r.get("split", "grouped")
        if sp != split:
            continue
        out.append(p.parent)
    return sorted(out)


@lru_cache(maxsize=512)
def load_result(run):
    return json.load(open(Path(run) / "result.json"))


@lru_cache(maxsize=512)
def train_log(run):
    """Parse train.log JSONL -> dict of arrays; forward-fill validation."""
    p = Path(run) / "train.log"
    rows = []
    for line in open(p, errors="ignore"):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    if not rows:
        return None
    ep = np.array([r.get("epoch", i + 1) for i, r in enumerate(rows)], float)
    loss = np.array([r.get("loss", np.nan) for r in rows], float)
    keys = ["val_nme", "val_pck05", "val_pck10", "val_auc_pck"]
    d = {"epoch": ep, "loss": loss}
    for k in keys:
        v = np.array([r.get(k, np.nan) for r in rows], float)
        # forward fill so every epoch has a value
        idx = np.where(~np.isnan(v), np.arange(len(v)), -1)
        np.maximum.accumulate(idx, out=idx)
        v = np.where(idx >= 0, v[np.clip(idx, 0, None)], np.nan)
        d[k] = v
    d["val_epochs"] = np.array([r.get("epoch") for r in rows if "val_pck05" in r], float)
    return d


def yolo_curves(run):
    p = Path(run) / "results.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d.columns = [c.strip() for c in d.columns]
    return d


@lru_cache(maxsize=256)
def model_runs(dataset, model, split=None):
    return [d for d in run_dirs(dataset, model, split) if (Path(d) / "result.json").exists()]


@lru_cache(maxsize=1024)
def npz(dataset, model, split=None, seed=0):
    split = split or PRIMARY_SPLIT[dataset]
    for d in run_dirs(dataset, model, split):
        r = load_result(d)
        if int(r.get("seed", -1)) == seed:
            z = Path(d) / "test_pred.npz"
            if z.exists():
                return np.load(z, allow_pickle=True)
    return None


def npz_any_seed(dataset, model, split=None):
    """Prefer seed 0, fall back to the first available seed."""
    for s in (0, 1, 2):
        z = npz(dataset, model, split, s)
        if z is not None:
            return z
    return None


def errors(z):
    """(err[N,K], mask[N,K]) with err normalised by the bbox diagonal."""
    pred, gt, mask, diag = z["pred"], z["gt"], z["mask"], z["diag"]
    e = np.linalg.norm(pred - gt, axis=-1)
    e = e / diag[:, None]
    return e, mask


@lru_cache(maxsize=1)
def manifests():
    out = {}
    for ds in DATASETS:
        out[ds] = json.load(open(ROOT / "datasets" / f"{ds}.json"))
    return out


def manifest(dataset):
    return manifests()[dataset]


def split_sizes(dataset, scheme=None):
    m = manifest(dataset)
    if scheme == "official":
        return {k: len(v) for k, v in m["splits_official"].items()}
    if scheme == "strict":
        return {k: len(v) for k, v in m["splits_strict"].items()}
    return {k: len(v) for k, v in m["splits"].items()}
