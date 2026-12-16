#!/usr/bin/env python3
"""Contact sheets built only from the held-out TEST split.

One 4x4 sheet per dataset/protocol using the best model's saved test
predictions (test_pred.npz): green circle = ground truth, red x = prediction,
yellow line = error. Outputs figures/test_<name>_best.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"

DISPLAY = {
    "hourglass": "Hourglass", "cpm": "CPM", "simple_baseline": "SimpleBaseline-R50",
    "san": "SAN-R50", "hrnet_w32": "HRNet-W32", "convnextv2_t": "ConvNeXtV2-T",
    "swin_t": "Swin-T", "vitpose_s": "ViTPose-S", "simcc_res50": "SimCC-R50",
    "rtmpose_s": "RTMPose-S", "pipnet_r18": "PIPNet-R18",
    "classical_hog": "Pixel-Linear", "faster_rcnn": "Faster R-CNN",
    "yolov5u": "YOLOv5u", "yolov8_pose": "YOLOv8-pose", "yolo11_pose": "YOLO11-pose",
}
GT_C = "#1B9E77"; PR_C = "#D7263D"; LINE_C = "#E6A817"
_MAN = {}


def exact_diag(d, meta):
    ds = meta["dataset"]
    if ds not in _MAN:
        _MAN[ds] = json.load(open(ROOT / "datasets" / f"{ds}.json"))
    by = {str(Path(s["image"])): s for s in _MAN[ds]["samples"]}
    out = []
    for path in [str(x) for x in d["image"]]:
        s = by[path]; bx, byy, bw, bh = s["bbox"]
        if meta.get("coord_space") == "input":
            S = float(meta["size"]); out.append(np.hypot(bw * S / s["width"], bh * S / s["height"]))
        else:
            out.append(np.hypot(bw, bh))
    return np.asarray(out)


def load(npz):
    d = np.load(npz, allow_pickle=False)
    meta = d["meta"].item()
    if isinstance(meta, bytes):
        meta = meta.decode()
    meta = json.loads(meta)
    pred, gt, mask = d["pred"], d["gt"], d["mask"] > 0
    diag = exact_diag(d, meta)
    err = np.linalg.norm(pred - gt, axis=-1) / diag[:, None]
    return meta, pred, gt, mask, err, [str(x) for x in d["image"]]


def sheet(run, out, name, n=16):
    meta, pred, gt, mask, err, paths = load(run["npz"])
    names = meta.get("keypoint_names", [])
    per = np.array([err[i][mask[i]].mean() if mask[i].any() else np.nan for i in range(len(paths))])
    order = np.argsort(per)
    qs = np.linspace(0.02, 0.95, n)
    pick = [order[int(q * (len(order) - 1))] for q in qs]
    cols, rows = 4, int(np.ceil(n / 4))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 2.7))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, pick):
        im = Image.open(paths[i]).convert("RGB")
        W, H = im.size
        if meta.get("coord_space") == "input":
            S = float(meta["size"])
            p = pred[i] * [W / S, H / S]
            g = gt[i] * [W / S, H / S]
        else:
            p, g = pred[i], gt[i]
        ax.imshow(im)
        for k in np.where(mask[i])[0]:
            ax.plot([g[k, 0], p[k, 0]], [g[k, 1], p[k, 1]], "-", color=LINE_C, lw=0.8)
            ax.plot(g[k, 0], g[k, 1], "o", mfc="none", mec=GT_C, ms=7, mew=1.3)
            ax.plot(p[k, 0], p[k, 1], "x", color=PR_C, ms=6, mew=1.5)
            if len(names) <= 5:
                ax.text(g[k, 0] + 4, g[k, 1] - 4, names[k], color=GT_C, fontsize=6)
        ax.set_title(f"NME {per[i]:.3f}", fontsize=8)
        ax.axis("off")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", mfc="none", mec=GT_C, ms=7, label="ground truth"),
               Line2D([], [], marker="x", ls="", color=PR_C, ms=6, label="prediction"),
               Line2D([], [], color=LINE_C, lw=1, label="error")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"TEST SET — {DISPLAY[run['model']]} — {name} (seed {run['seed']}, "
                 f"{len(paths)} test images)")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95), h_pad=2.4, w_pad=1.2)
    fig.savefig(out)
    plt.close(fig)


def best(runs, key):
    means = {}
    for r in runs:
        means.setdefault(r["model"], []).append(r["pck05"])
    means = {m: float(np.mean(v)) for m, v in means.items()}
    m = max(means, key=means.get)
    rr = sorted([r for r in runs if r["model"] == m], key=lambda r: r["pck05"])
    return rr[len(rr) // 2]


def main():
    runs = []
    for p in ROOT.rglob("result.json"):
        rel = str(p.relative_to(ROOT))
        if "_smoke" in rel or "runs_legacy" in rel:
            continue
        r = json.load(open(p))
        if r.get("split", "grouped") not in ("grouped", "strict"):
            continue
        npz = p.parent / "test_pred.npz"
        if not npz.exists():
            continue
        r["npz"] = npz
        meta, pred, gt, mask, err, paths = load(npz)
        e = err[mask]
        r["pck05"] = float((e <= 0.05).mean()) if e.size else np.nan
        runs.append(r)

    groups = {
        "hand": ("hand strict cross-session", [r for r in runs if r["dataset"] == "hand" and r["split"] == "strict"]),
        "hand_grouped": ("hand frame-group reference", [r for r in runs if r["dataset"] == "hand" and r["split"] == "grouped"]),
        "face": ("face", [r for r in runs if r["dataset"] == "face"]),
        "ear": ("ear", [r for r in runs if r["dataset"] == "ear"]),
    }
    for key, (label, rs) in groups.items():
        if not rs:
            continue
        run = best(rs, key)
        out = FIG / f"test_{key}_best.png"
        sheet(run, out, label)
        print("wrote", out)


if __name__ == "__main__":
    main()
