#!/usr/bin/env python3
"""Figures for the best model per dataset (and model comparison).

Reads test_pred.npz written by the trainers, so no checkpoint is needed.
Outputs to figures/.
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
})
GT_C = "#1B9E77"
PR_C = "#D7263D"
LINE_C = "#E6A817"
BLUE = "#2C6E9B"
GREY = "#8C8C8C"

DISPLAY = {
    "hourglass": "Hourglass", "cpm": "CPM", "simple_baseline": "SimpleBaseline-R50",
    "san": "SAN-R50", "hrnet_w32": "HRNet-W32", "convnextv2_t": "ConvNeXtV2-T",
    "swin_t": "Swin-T", "vitpose_s": "ViTPose-S", "simcc_res50": "SimCC-R50",
    "rtmpose_s": "RTMPose-S", "pipnet_r18": "PIPNet-R18",
    "classical_hog": "Pixel-Linear", "faster_rcnn": "Faster R-CNN",
    "yolov5u": "YOLOv5u", "yolov8_pose": "YOLOv8-pose", "yolo11_pose": "YOLO11-pose",
}
DS_TITLE = {"hand": "Hand (strict cross-session)", "hand_grouped": "Hand (frame-group, reference)",
            "face": "Face", "ear": "Ear"}


def collect():
    runs = []
    for p in ROOT.rglob("result.json"):
        rel = str(p.relative_to(ROOT))
        if "_smoke" in rel or "runs_legacy" in rel:
            continue
        r = json.load(open(p))
        if "test" not in r or r.get("split", "grouped") not in ("grouped", "strict"):
            continue
        npz = p.parent / "test_pred.npz"
        if not npz.exists():
            continue
        r["npz"] = npz
        _, _, _, mask, _, err, _ = load(npz)
        e = err[mask]
        r["pck05"] = float((e <= 0.05).mean()) if e.size else np.nan
        r["nme_exact"] = float(e.mean()) if e.size else np.nan
        runs.append(r)
    return runs


_MANIFESTS = {}


def exact_diag(d, meta):
    ds = meta["dataset"]
    if ds not in _MANIFESTS:
        _MANIFESTS[ds] = json.load(open(ROOT / "datasets" / f"{ds}.json"))
    by = {str(Path(s["image"])): s for s in _MANIFESTS[ds]["samples"]}
    out = []
    for path in [str(x) for x in d["image"]]:
        s = by[path]
        bx, by_, bw, bh = s["bbox"]
        if meta.get("coord_space") == "input":
            S = float(meta["size"])
            out.append(np.hypot(bw * S / s["width"], bh * S / s["height"]))
        else:
            out.append(np.hypot(bw, bh))
    return np.asarray(out)


def load(npz):
    d = np.load(npz, allow_pickle=False)
    meta = d["meta"].item()
    if isinstance(meta, bytes):
        meta = meta.decode()
    meta = json.loads(meta)
    pred, gt = d["pred"], d["gt"]
    mask = d["mask"] > 0
    diag = exact_diag(d, meta)
    err = np.linalg.norm(pred - gt, axis=-1) / diag[:, None]
    paths = [str(x) for x in d["image"]]
    return meta, pred, gt, mask, diag, err, paths


def to_original(xy, meta, im_w, im_h):
    if meta.get("coord_space") == "input":
        s = float(meta["size"])
        return np.stack([xy[..., 0] * im_w / s, xy[..., 1] * im_h / s], -1)
    return xy


def qualitative(run, out, n=12, only_fail=False, label=None):
    label = label or DS_TITLE[run["dataset"]]
    meta, pred, gt, mask, diag, err, paths = load(run["npz"])
    names = meta.get("keypoint_names", [])
    per_img = []
    for i in range(len(paths)):
        m = mask[i]
        per_img.append(err[i][m].mean() if m.any() else np.nan)
    per_img = np.array(per_img)
    order = np.argsort(per_img)
    if only_fail:
        pick = list(order[-n:])
        title = f"{DISPLAY[run['model']]} — worst test cases ({label})"
    else:
        qs = np.linspace(0.03, 0.93, n)
        pick = [order[int(q * (len(order) - 1))] for q in qs]
        title = (f"{DISPLAY[run['model']]} — test-set predictions "
                 f"({label}, seed {run['seed']})")
    cols = 4
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.1, rows * 2.5))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, pick):
        im = Image.open(paths[i]).convert("RGB")
        W, H = im.size
        p = to_original(pred[i], meta, W, H)
        g = to_original(gt[i], meta, W, H)
        ax.imshow(im)
        m = mask[i]
        for k in np.where(m)[0]:
            ax.plot([g[k, 0], p[k, 0]], [g[k, 1], p[k, 1]], "-", color=LINE_C, lw=0.7, alpha=0.9)
            ax.plot(g[k, 0], g[k, 1], "o", mfc="none", mec=GT_C, ms=7, mew=1.3)
            ax.plot(p[k, 0], p[k, 1], "x", color=PR_C, ms=6, mew=1.5)
            if len(names) <= 5:
                ax.text(g[k, 0] + 4, g[k, 1] - 4, names[k], color=GT_C, fontsize=6)
        ax.set_title(f"NME {per_img[i]:.3f}", fontsize=8)
        ax.axis("off")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", mfc="none", mec=GT_C, ms=7, label="ground truth"),
               Line2D([], [], marker="x", ls="", color=PR_C, ms=6, label="prediction"),
               Line2D([], [], color=LINE_C, lw=1, label="error")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(out)
    plt.close(fig)


def pck_curve(runs_ds, best_models, out, ds, label=None):
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    alphas = np.linspace(0, 0.1, 101)
    for m in best_models:
        rows = [r for r in runs_ds if r["model"] == m]
        rows.sort(key=lambda r: r["seed"])
        r = rows[len(rows) // 2]
        _, _, _, mask, _, err, _ = load(r["npz"])
        e = err[mask]
        curve = [(e <= a).mean() for a in alphas]
        ax.plot(alphas, curve, label=DISPLAY.get(m, m), lw=1.5)
    ax.set_xlabel(r"threshold $\alpha$ (fraction of bbox diagonal)")
    ax.set_ylabel("PCK")
    ax.set_xlim(0, 0.1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title(f"PCK curve — {label or DS_TITLE[ds]}")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def error_cdf(runs_ds, best_models, out, ds, label=None):
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    xs = np.linspace(0, 0.2, 201)
    for m in best_models:
        rows = [r for r in runs_ds if r["model"] == m]
        rows.sort(key=lambda r: r["seed"])
        r = rows[len(rows) // 2]
        _, _, _, mask, _, err, _ = load(r["npz"])
        e = np.sort(err[mask])
        cdf = np.searchsorted(e, xs, side="right") / len(e)
        ax.plot(xs, cdf, label=DISPLAY.get(m, m), lw=1.5)
    ax.set_xlabel("normalised error (NME)")
    ax.set_ylabel("cumulative fraction of acupoints")
    ax.set_xlim(0, 0.2)
    ax.set_ylim(0, 1.01)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title(f"Error CDF — {label or DS_TITLE[ds]}")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def per_keypoint(runs, out, ds, label=None):
    best = runs[0]
    meta, pred0, *_ = load(best["npz"])
    names = meta.get("keypoint_names") or [f"k{i}" for i in range(pred0.shape[1])]
    vals = []
    for r in runs:
        _, _, _, mask, _, err, _ = load(r["npz"])
        vals.append([(err[:, k][mask[:, k]] <= 0.05).mean()
                     if mask[:, k].any() else np.nan for k in range(len(names))])
    vals = np.array(vals)
    mu, sd = np.nanmean(vals, 0), np.nanstd(vals, 0)
    fig, ax = plt.subplots(figsize=(max(4.8, 0.34 * len(names) + 2), 3.2))
    x = np.arange(len(names))
    ax.bar(x, mu, yerr=sd, capsize=3, color=BLUE, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45 if len(names) > 8 else 0, ha="right" if len(names) > 8 else "center")
    ax.set_ylabel("PCK@0.05")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"Per-acupoint PCK@0.05 — {DISPLAY.get(best['model'], best['model'])} ({label or DS_TITLE[ds]})")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def model_comparison(runs_ds, means, out, ds, label=None):
    models = sorted(means, key=lambda m: means[m])
    mu = np.array([means[m] for m in models])
    sd = np.array([np.std([r["pck05"] for r in runs_ds if r["model"] == m]) for m in models])
    fig, ax = plt.subplots(figsize=(6.2, max(3.0, 0.32 * len(models) + 1)))
    y = np.arange(len(models))
    ax.barh(y, mu, xerr=sd, capsize=2, color=BLUE, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels([DISPLAY.get(m, m) for m in models])
    ax.invert_yaxis()
    ax.set_xlabel("PCK@0.05 (mean ± std over seeds)")
    ax.set_xlim(0, 1.0)
    ax.grid(axis="x", alpha=0.3)
    ax.set_title(f"Model comparison — {label or DS_TITLE[ds]}")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    runs = collect()
    if not runs:
        print("no runs yet")
        return
    by_ds = defaultdict(list)
    for r in runs:
        if r["dataset"] == "hand":
            key = "hand" if r.get("split") == "strict" else "hand_grouped"
        else:
            key = r["dataset"]
        by_ds[key].append(r)
    summary = ["# Best models (seed-mean PCK@0.05)\n"]
    for ds in ["hand", "face", "ear", "hand_grouped"]:
        rs = by_ds.get(ds, [])
        if not rs:
            continue
        label = DS_TITLE[ds]
        means = defaultdict(list)
        for r in rs:
            means[r["model"]].append(r["pck05"])
        means = {m: float(np.mean(v)) for m, v in means.items() if v}
        models = sorted(means, key=lambda m: -means[m])
        best = models[0]
        best_runs = sorted([r for r in rs if r["model"] == best], key=lambda r: r["seed"])
        best_runs.sort(key=lambda r: r["pck05"])
        run = best_runs[len(best_runs) // 2]
        qualitative(run, FIG / f"{ds}_best_qualitative.png", label=label)
        qualitative(run, FIG / f"{ds}_best_failures.png", n=8, only_fail=True, label=label)
        pck_curve([r for r in rs if r["model"] in models[:5]],
                  models[:5], FIG / f"{ds}_best_pck_curve.png", ds, label=label)
        error_cdf([r for r in rs if r["model"] in models[:5]],
                  models[:5], FIG / f"{ds}_best_error_cdf.png", ds, label=label)
        per_keypoint([r for r in rs if r["model"] == best],
                     FIG / f"{ds}_best_per_keypoint.png", ds, label=label)
        model_comparison([r for r in rs if r["model"] in models],
                         {m: means[m] for m in models},
                         FIG / f"{ds}_model_comparison.png", ds, label=label)
        summary.append(f"- **{label}**: {DISPLAY.get(best, best)} — "
                       f"PCK@0.05 {means[best]:.4f} (seed {run['seed']}, "
                       f"NME {run['nme_exact']:.4f}); top-3: " +
                       ", ".join(f"{DISPLAY.get(m, m)} {means[m]:.4f}" for m in models[:3]))
        print(ds, "best", best, means[best])
    (FIG / "BEST_MODELS.md").write_text("\n".join(summary) + "\n")
    print("wrote", FIG / "BEST_MODELS.md")


if __name__ == "__main__":
    main()
