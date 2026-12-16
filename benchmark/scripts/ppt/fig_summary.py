"""One-slide benchmark dashboard."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import collect as C
from style import (apply_rc, fig, title, footer, save, clean, titled, INK, INK2,
                   MUTED, GRID, FAMILY_COLOR, PART_COLOR, PART_TITLE)

apply_rc()
TAB = C.model_table()


def dashboard():
    f = fig(13.333, 7.5)
    gs = f.add_gridspec(2, 3, left=0.055, right=0.975, top=0.80, bottom=0.13,
                        hspace=0.58, wspace=0.32)

    # (a) best per dataset ---------------------------------------------------
    ax = f.add_subplot(gs[0, 0])
    for i, ds in enumerate(C.DATASETS):
        r = C.ranked(ds).iloc[0]
        ax.barh(i, r.pck05, color=PART_COLOR[ds], height=0.55, zorder=3)
        ax.text(r.pck05 + 0.02, i, f"{r.pck05:.3f}", va="center",
                fontsize=9, fontweight="bold", color=INK2)
        ax.text(0.02, i, r.display, va="center", fontsize=8.5, color="white")
    ax.set_yticks([])
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("PCK@0.05")
    clean(ax, grid="x", spines=("bottom",))
    ax.set_ylim(-0.6, 2.6)
    titled(ax, "a", "Best model per dataset")

    # (b) family spread ------------------------------------------------------
    ax = f.add_subplot(gs[0, 1])
    fams = list(FAMILY_COLOR)
    data = []
    for fam in fams:
        vals = []
        for ds in C.DATASETS:
            t = TAB[ds].copy()
            t["pct"] = t.pck05.rank(pct=True) * 100
            vals.append(t[t.family == fam].pct.values)
        data.append(np.concatenate(vals))
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, showfliers=False,
                    medianprops=dict(color=INK, lw=1.2),
                    whiskerprops=dict(color=MUTED, lw=0.8),
                    capprops=dict(color=MUTED, lw=0.8))
    for patch, fam in zip(bp["boxes"], fams):
        patch.set_facecolor(FAMILY_COLOR[fam])
        patch.set_alpha(0.30)
        patch.set_edgecolor(FAMILY_COLOR[fam])
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels(["heat-map", "coord.\nclassif.", "regress.\n/ class.",
                        "detection"], fontsize=7.6)
    ax.set_ylabel("percentile rank within dataset")
    ax.set_ylim(0, 105)
    clean(ax, grid="y")
    titled(ax, "b", "Relative accuracy by paradigm")

    # (c) leakage ------------------------------------------------------------
    ax = f.add_subplot(gs[0, 2])
    d = C.results()
    hand = d[d.dataset == "hand"]
    schemes = ["official", "grouped", "strict"]
    data = [hand[hand.split == s].pck05.values for s in schemes]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, showfliers=False,
                    medianprops=dict(color=INK, lw=1.2),
                    whiskerprops=dict(color=MUTED, lw=0.8),
                    capprops=dict(color=MUTED, lw=0.8))
    for patch, col in zip(bp["boxes"], ["#B03A2E", "#2F6DB5", "#1E8B84"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.28)
        patch.set_edgecolor(col)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["official", "frame-\ngroup", "strict"], fontsize=7.6)
    ax.set_ylabel("PCK@0.05")
    ax.set_ylim(0, 1.05)
    clean(ax, grid="y")
    ax.text(0.02, 0.06, "hand only", transform=ax.transAxes, fontsize=7,
            color=MUTED)
    titled(ax, "c", "Leakage inflates hand PCK")

    # (d) efficiency ---------------------------------------------------------
    ax = f.add_subplot(gs[1, 0])
    for ds in C.DATASETS:
        t = TAB[ds]
        ax.scatter(t.params, t.pck05, s=26, color=PART_COLOR[ds], alpha=0.75,
                   edgecolor="white", lw=0.5, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("parameters (M, log)")
    ax.set_ylabel("PCK@0.05")
    clean(ax, grid="both")
    ax.legend(handles=[Patch(facecolor=PART_COLOR[d], label=d) for d in C.DATASETS],
              fontsize=7, loc="upper left")
    titled(ax, "d", "Accuracy vs model size")

    # (e) convergence --------------------------------------------------------
    ax = f.add_subplot(gs[1, 1])
    # epochs to 95% of each model's best validation PCK
    x, y = [], []
    for ds in C.DATASETS:
        for _, r in C.ranked(ds).iterrows():
            runs = C.model_runs(ds, r.model)
            logs = [C.train_log(str(p)) for p in runs
                    if (Path(p) / "train.log").exists()]
            logs = [l for l in logs if l is not None]
            if not logs:
                continue
            v = np.mean([l["val_pck05"] for l in logs], axis=0)
            best = np.nanmax(v)
            if best < 0.1:
                continue
            idx = np.where(v >= 0.95 * best)[0]
            if len(idx):
                y.append(logs[0]["epoch"][idx[0]])
                x.append(ds)
    for i, ds in enumerate(C.DATASETS):
        v = [yy for xx, yy in zip(x, y) if xx == ds]
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.16, 0.16, len(v)),
                   v, s=26, color=PART_COLOR[ds], alpha=0.8, edgecolor="white",
                   lw=0.5, zorder=3)
        ax.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=INK, lw=1.4,
                zorder=4)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["hand", "face", "ear"], fontsize=8)
    ax.set_ylabel("epoch at 95% of best val PCK")
    clean(ax, grid="y")
    titled(ax, "e", "Convergence speed")

    # (f) key numbers --------------------------------------------------------
    ax = f.add_subplot(gs[1, 2])
    ax.axis("off")
    rows = [
        ("208", "training runs (16 models × 3 seeds × 4 splits)"),
        ("2,138", "physician-annotated images"),
        ("0.492", "best hand PCK@0.05 (strict, YOLO11-pose)"),
        ("0.827", "best face PCK@0.05 (Faster R-CNN)"),
        ("0.938", "best ear PCK@0.05 (ViTPose-S)"),
        ("0.99 → 0.33", "Swin-T on hand: official vs strict split"),
    ]
    for i, (num, txt) in enumerate(rows):
        yy = 0.93 - i * 0.163
        ax.text(0.0, yy, num, fontsize=13.5, fontweight="bold", color=INK,
                transform=ax.transAxes, va="center")
        ax.text(0.40, yy, txt, fontsize=7.4, color=INK2, transform=ax.transAxes,
                va="center")
        ax.plot([0, 1], [yy - 0.07, yy - 0.07], color=GRID, lw=0.8,
                transform=ax.transAxes, clip_on=False)
    titled(ax, "f", "At a glance")

    title(f, "Acupoint localisation benchmark — at a glance",
          "16 models, 3 body parts, leakage-controlled splits, 3 seeds")
    footer(f, "PCK@0.05 normalised by the annotated bounding-box diagonal. Hand: "
              "strict cross-session split; face/ear: frame-group split.")
    save(f, "summary/dashboard.png")


if __name__ == "__main__":
    dashboard()
