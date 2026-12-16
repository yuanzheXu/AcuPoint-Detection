"""Qualitative figures: GT-vs-prediction galleries, same-image model
comparisons and failure cases."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

import collect as C
from style import (apply_rc, fig, title, footer, save, clean, title as _t,
                   INK, INK2, MUTED, GT_C, PR_C, LINK_C, PART_COLOR, PART_TITLE)

apply_rc()


def load_sample(z, i):
    """Return image array and keypoints in original image coordinates."""
    path = C.local_image(z["image"][i])
    img = np.array(Image.open(path).convert("RGB"))
    H, W = img.shape[:2]
    gt = z["gt"][i].copy()
    pr = z["pred"][i].copy()
    meta = json.loads(str(z["meta"]))
    if meta.get("coord_space", "input") == "input":
        size = float(meta.get("size", 224) or 224)
        gt[:, 0] *= W / size
        gt[:, 1] *= H / size
        pr[:, 0] *= W / size
        pr[:, 1] *= H / size
    return img, gt, pr, z["mask"][i]


def crop_box(gt, mask, W, H, ds):
    if ds == "hand" and mask.sum() > 0:
        x0, x1 = gt[mask > 0, 0].min(), gt[mask > 0, 0].max()
        y0, y1 = gt[mask > 0, 1].min(), gt[mask > 0, 1].max()
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        side = max(x1 - x0, y1 - y0) * 1.25 + 160
        return (max(0, cx - side / 2), max(0, cy - side / 2),
                min(W, cx + side / 2), min(H, cy + side / 2))
    return (0, 0, W, H)


def draw_points(ax, gt, pr, mask, ds, names, label_gt=False):
    for k in range(len(gt)):
        if mask[k] <= 0:
            continue
        ax.plot(*gt[k], "o", ms=6.5, mfc="none", mec=GT_C, mew=1.6, zorder=6)
        ax.plot(*pr[k], "x", ms=6.0, mec=PR_C, mew=1.8, zorder=7)
        if ds == "hand":
            ax.plot([gt[k, 0], pr[k, 0]], [gt[k, 1], pr[k, 1]], "-",
                    color=LINK_C, lw=1.0, alpha=0.9, zorder=5)
        if label_gt:
            ax.text(gt[k, 0] + 4, gt[k, 1] - 5, names[k], fontsize=5.8,
                    color="white", zorder=8,
                    bbox=dict(boxstyle="round,pad=0.14", fc=GT_C, ec="none",
                              alpha=0.9))


# ------------------------------------------------------------------ Q1
def gallery(ds, model=None, n=12, tag="success"):
    tab = C.ranked(ds)
    model = model or tab.iloc[0].model
    z = C.npz_any_seed(ds, model)
    e, mask = C.errors(z)
    per_img = np.array([(e[i][mask[i] > 0] <= 0.05).mean()
                        if mask[i].sum() else np.nan for i in range(e.shape[0])])
    order = np.argsort(-np.nan_to_num(per_img, nan=1.0))
    if tag == "success":
        # even spread over the accuracy distribution, not only the easiest
        idx = np.linspace(0, len(order) - 1, n).astype(int)
        pick = order[idx]
    else:
        pick = order[-n:]
        pick = pick[::-1]
    f = fig(13.333, 7.5)
    gs = f.add_gridspec(3, 4, left=0.035, right=0.98, top=0.80, bottom=0.08,
                        hspace=0.10, wspace=0.05)
    names = C.KEYPOINT_NAMES[ds]
    for j, i in enumerate(pick[:12]):
        ax = f.add_subplot(gs[j // 4, j % 4])
        img, gt, pr, m = load_sample(z, i)
        H, W = img.shape[:2]
        x0, y0, x1, y1 = crop_box(gt, m, W, H, ds)
        ax.imshow(img, extent=(0, W, H, 0))
        ax.set_aspect("auto")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        draw_points(ax, gt, pr, m, ds, names, label_gt=(j == 0 and ds == "hand"))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#D5DAE0")
            s.set_linewidth(0.8)
        hits = int((e[i][mask[i] > 0] <= 0.05).sum())
        tot = int(mask[i].sum())
        ax.text(0.02, 0.97, f"{hits}/{tot} within 0.05", transform=ax.transAxes,
                ha="left", va="top", fontsize=7, color="white",
                bbox=dict(boxstyle="round,pad=0.2", fc=INK, ec="none",
                          alpha=0.65))
    handles = [Line2D([], [], marker="o", ls="", ms=7, mfc="none", mec=GT_C,
                      mew=1.6, label="ground truth"),
               Line2D([], [], marker="x", ls="", ms=6, mec=PR_C, mew=1.8,
                      label="prediction"),
               Line2D([], [], color=LINK_C, lw=1.2, label="error")]
    f.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
             bbox_to_anchor=(0.5, 0.005), fontsize=8.5)
    main = (f"Best model on {PART_TITLE[ds]} — test examples" if tag == "success"
            else f"Failure cases — {PART_TITLE[ds]}")
    sub = (f"{C.DISPLAY[model]} (seed 0); images sampled across the test set; "
           "green = annotated, red = predicted"
           if tag == "success" else
           f"{C.DISPLAY[model]} (seed 0), sorted by per-image PCK@0.05")
    title(f, main, sub)
    footer(f, "Hand crops are centred on the annotated region; face and ear images "
              "are shown in full." if ds == "hand" else
              "Images are shown at their original aspect ratio.")
    save(f, f"qualitative/{tag}_{ds}.png")


# ------------------------------------------------------------------ Q2
def model_gallery(ds, models=None, n_img=4):
    tab = C.ranked(ds)
    models = models or tab.head(6).model.tolist()
    z0 = C.npz_any_seed(ds, models[0])
    e, mask = C.errors(z0)
    per_img = np.array([(e[i][mask[i] > 0] <= 0.05).mean()
                        if mask[i].sum() else 0 for i in range(e.shape[0])])
    # pick images where the best model is accurate, spread across the set
    good = np.where(per_img > 0.6)[0]
    pick = good[np.linspace(0, len(good) - 1, n_img).astype(int)] if len(good) >= n_img \
        else np.arange(min(n_img, len(per_img)))
    f = fig(13.333, 7.5)
    gs = f.add_gridspec(n_img, len(models) + 1, left=0.035, right=0.985,
                        top=0.80, bottom=0.10, wspace=0.03, hspace=0.06)
    names = C.KEYPOINT_NAMES[ds]
    for r, i in enumerate(pick):
        # column 0: GT only
        ax = f.add_subplot(gs[r, 0])
        img, gt, pr, m = load_sample(z0, i)
        H, W = img.shape[:2]
        x0, y0, x1, y1 = crop_box(gt, m, W, H, ds)
        ax.imshow(img, extent=(0, W, H, 0))
        ax.set_aspect("auto")
        for k in range(len(gt)):
            if m[k] > 0:
                ax.plot(*gt[k], "o", ms=6, mfc="none", mec=GT_C, mew=1.5)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if r == 0:
            ax.set_title("ground truth", fontsize=8, color=GT_C, pad=4)
        for c, model in enumerate(models, start=1):
            ax = f.add_subplot(gs[r, c])
            z = C.npz_any_seed(ds, model)
            img, gt, pr, m = load_sample(z, i)
            H, W = img.shape[:2]
            x0, y0, x1, y1 = crop_box(gt, m, W, H, ds)
            ax.imshow(img, extent=(0, W, H, 0))
            ax.set_aspect("auto")
            draw_points(ax, gt, pr, m, ds, names)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y1, y0)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor("#D5DAE0")
                s.set_linewidth(0.6)
            if r == 0:
                ax.set_title(C.DISPLAY[model], fontsize=8, color=INK, pad=4)
    title(f, f"Same image, six models — {PART_TITLE[ds]}",
          "Rows are test images; columns are models ordered by overall PCK@0.05")
    save(f, f"qualitative/model_gallery_{ds}.png")


# ------------------------------------------------------------------ Q3
def error_map(ds):
    """Per-keypoint error distribution: boxes pool the six strongest models,
    dots mark each model's median."""
    f = fig(13.333, 7.5)
    ax = f.add_axes([0.08, 0.17, 0.86, 0.60])
    names = C.KEYPOINT_NAMES[ds]
    cols = C.model_colors(ds)
    models = C.ranked(ds).head(6).model.tolist()
    data, medians = [], []
    for k in range(len(names)):
        vals, med = [], []
        for m in models:
            z = C.npz_any_seed(ds, m)
            e, mask = C.errors(z)
            v = e[:, k][mask[:, k] > 0]
            v = v[np.isfinite(v) & (v > 0)]
            vals.append(v)
            if v.size:
                med.append(np.median(v))
        data.append(np.concatenate(vals) if vals else np.array([1e-3]))
        medians.append(med)
    bp = ax.boxplot(data, positions=np.arange(len(names)), widths=0.5,
                    patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=1.2),
                    whiskerprops=dict(color=MUTED, lw=0.8),
                    capprops=dict(color=MUTED, lw=0.8))
    for patch in bp["boxes"]:
        patch.set_facecolor("#DCE7F3")
        patch.set_edgecolor("#7EA3C9")
    rng = np.random.default_rng(1)
    for j, m in enumerate(models):
        ax.scatter(np.arange(len(names)) + rng.uniform(-0.22, 0.22, len(names)),
                   medians_arr := np.array(medians)[:, j],
                   s=26, color=cols[m], edgecolor="white", lw=0.6, zorder=4)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 0.7)
    ax.axhline(0.05, color="#9AA4AE", lw=0.9, ls=(0, (3, 3)))
    ax.text(len(names) - 0.45, 0.055, "PCK@0.05", ha="right", fontsize=8,
            color=MUTED)
    ax.set_ylabel("normalised error (log scale)")
    clean(ax, grid="y")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=5, color=cols[m],
                              label=C.DISPLAY[m]) for m in models],
              loc="upper left", ncol=3, fontsize=7.5)
    title(f, f"Error distribution per acupoint — {PART_TITLE[ds]}",
          "Boxes pool the six strongest models; dots are per-model medians")
    footer(f, "Boxes show the interquartile range over all annotated keypoints; "
              "whiskers are 1.5 × IQR. Points above the dashed line fail PCK@0.05.")
    save(f, f"qualitative/error_map_{ds}.png")


if __name__ == "__main__":
    for ds in C.DATASETS:
        gallery(ds, tag="success")
        gallery(ds, tag="failure")
        model_gallery(ds, n_img=4)
        error_map(ds)
