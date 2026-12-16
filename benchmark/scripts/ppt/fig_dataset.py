"""Dataset-level figures: split protocol, annotation coverage, sample gallery."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

import collect as C
from style import (apply_rc, fig, panel, titled, title, footer, save, clean, INK, INK2,
                   MUTED, GRID, PART_COLOR, GT_C, PR_C, SPLIT_COLOR)

apply_rc()


# ---------------------------------------------------------------- figure 1
def fig_splits():
    rows = [
        ("Hand · frame-group", "hand", "grouped", "reference"),
        ("Hand · strict cross-session", "hand", "strict", "primary"),
        ("Face · frame-group", "face", "grouped", "primary"),
        ("Ear · frame-group", "ear", "grouped", "primary"),
    ]
    sizes = []
    for label, ds, scheme, tag in rows:
        sizes.append((label, C.split_sizes(ds, scheme), tag))

    f = fig(13.333, 7.5)
    gs = f.add_gridspec(1, 2, width_ratios=[1.55, 1], left=0.13, right=0.97,
                        top=0.78, bottom=0.14, wspace=0.28)

    # (a) stacked composition ------------------------------------------------
    ax = f.add_subplot(gs[0, 0])
    ys = np.arange(len(sizes))[::-1]
    for y, (label, sz, tag) in zip(ys, sizes):
        left = 0
        total = sum(sz.values())
        for split in ("train", "val", "test"):
            v = sz[split] / total * 100
            ax.barh(y, v, left=left, height=0.55, color=SPLIT_COLOR[split],
                    edgecolor="white", lw=1.2, zorder=3)
            ax.text(left + v / 2, y, f"{sz[split]}", ha="center", va="center",
                    fontsize=8.6, color="white" if split != "train" else INK,
                    fontweight="bold", zorder=4)
            left += v
        ax.text(101.5, y, f"n = {total}", va="center", fontsize=8.4,
                color=INK2, fontweight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels([s[0] for s in sizes], fontsize=9.2)
    ax.set_xlabel("share of images (%)")
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100])
    clean(ax, grid="x", spines=("bottom",))
    ax.legend(handles=[Patch(facecolor=SPLIT_COLOR[s], label=s) for s in
                       ("train", "val", "test")],
              loc="lower right", ncol=3, bbox_to_anchor=(1.0, 1.0),
              fontsize=8)
    titled(ax, "a", "Split composition (near-duplicate-grouped)")

    # (b) leakage control ---------------------------------------------------
    ax = f.add_subplot(gs[0, 1])
    schemes = ["Official\n(random frames)", "Frame-group\n(this work)",
               "Strict cross-session\n(hand only)"]
    leak = [84, 0, 0]
    ntest = [342, 341, 383]
    cols = ["#B03A2E", "#2F6DB5", "#1E8B84"]
    bars = ax.bar(range(3), leak, width=0.55, color=cols, zorder=3,
                  edgecolor="white", lw=1)
    for i, (b, n) in enumerate(zip(bars, ntest)):
        ax.text(b.get_x() + b.get_width() / 2, 3.0, f"{leak[i]}%",
                ha="center", va="bottom", fontsize=12, fontweight="bold",
                color=cols[i])
        ax.text(b.get_x() + b.get_width() / 2, -9, f"n={n}",
                ha="center", va="top", fontsize=8, color=MUTED)
    ax.set_xticks(range(3))
    ax.set_xticklabels(schemes, fontsize=8.2)
    ax.set_ylabel("test images with a near-duplicate in train (%)")
    ax.set_ylim(0, 100)
    clean(ax, grid="y")
    ax.annotate("near-duplicate frames\ninflate PCK to ≈0.99",
                xy=(0, 84), xytext=(0.9, 78), fontsize=7.8, color="#B03A2E",
                arrowprops=dict(arrowstyle="-|>", color="#B03A2E", lw=0.8))
    titled(ax, "b", "Leakage control")

    title(f, "Benchmark dataset and evaluation protocol",
          "Hand, face and ear photographs with physician-annotated acupoints; "
          "near-duplicate-aware splits")
    footer(f, "Grouping: aHash 16×16, Hamming ≤ 6/256, union-find; whole groups assigned to one split. "
              "Face/ear: 70/10/20 image split, single session.")
    save(f, "dataset/split_protocol.png")


# ---------------------------------------------------------------- figure 2
def fig_coverage():
    f = fig(13.333, 7.5)
    gs = f.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.55, wspace=0.35,
                        left=0.075, right=0.97, top=0.79, bottom=0.11)

    # (a) hand: images per split by side
    ax = f.add_subplot(gs[0, 0])
    m = C.manifest("hand")
    splits = ["train", "val", "test"]
    sides = ["dorsum", "palm"]
    cols = {"dorsum": "#2F6DB5", "palm": "#E0A030"}
    bottom = np.zeros(3)
    for side in sides:
        vals = [sum(1 for i in m["splits_strict"][s] if m["samples"][i]["side"] == side)
                for s in splits]
        ax.bar(splits, vals, bottom=bottom, color=cols[side], width=0.55,
               label=side, edgecolor="white", lw=1.2, zorder=3)
        for j, v in enumerate(vals):
            if v > 100:
                ax.text(j, bottom[j] + v / 2, str(v), ha="center", va="center",
                        color="white" if side == "dorsum" else INK,
                        fontsize=8.6, fontweight="bold")
        bottom += np.array(vals)
    for j, tot in enumerate(bottom):
        ax.text(j, tot + 22, f"n = {int(tot)}", ha="center", fontsize=8,
                color=MUTED)
    ax.set_ylim(0, 1420)
    ax.set_ylabel("images")
    ax.legend(loc="upper right")
    clean(ax, grid="y")
    titled(ax, "a", "Hand · strict split, by hand side")

    # (b) hand: images carrying each acupoint, strict test set
    ax = f.add_subplot(gs[0, 1:])
    z = C.npz_any_seed("hand", "swin_t")
    mask = z["mask"]
    names = C.KEYPOINT_NAMES["hand"]
    counts = mask.sum(0)
    bar_cols = ["#2F6DB5"] * 3 + ["#E0A030"] * 2
    bars = ax.bar(names, counts, color=bar_cols, width=0.55, zorder=3,
                  edgecolor="white", lw=1)
    for b, v in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, v + 6, f"{int(v)}",
                ha="center", fontsize=9, color=INK2, fontweight="bold")
    ax.set_ylim(0, 268)
    ax.set_ylabel("test images annotated")
    ax.set_xlabel("acupoint")
    clean(ax, grid="y")

    def bracket(x0, x1, y, color, label):
        ax.plot([x0, x0, x1, x1], [y - 9, y, y, y - 9], color=color, lw=1.0,
                clip_on=False, zorder=4)
        ax.text((x0 + x1) / 2, y + 5, label, ha="center", va="bottom",
                fontsize=8, color=color)

    bracket(-0.42, 2.42, 236, "#2F6DB5", "dorsum images · 171")
    bracket(2.58, 4.42, 236, "#C8871B", "palm images · 212")
    ax.text(0.99, 0.995, "side-specific labels:\na dorsum image never carries LU10/HT7",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.6, color=MUTED)
    titled(ax, "b", "Hand acupoints are side-specific")

    # (c) face / ear landmarks: always annotated
    ax = f.add_subplot(gs[1, 0])
    for j, (ds, col) in enumerate([("face", "#1E8B84"), ("ear", "#C8871B")]):
        z = C.npz_any_seed(ds, "swin_t")
        k = z["pred"].shape[1]
        ax.bar(j, 100, color=col, width=0.5, zorder=3)
        ax.text(j, 101, f"{k} / {k} landmarks\n100% visible", ha="center",
                va="bottom", fontsize=8.2, color=INK2)
        ax.text(j, 50, f"K = {k}", ha="center", va="center", fontsize=13,
                color="white", fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Face", "Ear"])
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("visibility (%)")
    clean(ax, grid="y")
    titled(ax, "c", "Face / ear annotation completeness")

    # (d) labelled point instances per split (exact, from the manifests)
    ax = f.add_subplot(gs[1, 1])
    for j, ds in enumerate(C.DATASETS):
        m = C.manifest(ds)
        scheme = "strict" if ds == "hand" else "grouped"
        idxs = (m["splits_strict"] if scheme == "strict" else m["splits"])
        vals = [sum(sum(1 for p in m["samples"][i]["keypoints"] if p[2] > 0)
                    for i in idxs[s]) for s in ("train", "val", "test")]
        ax.bar(np.arange(3) + j * 0.26 - 0.26, vals, width=0.24,
               color=PART_COLOR[ds], label=ds, zorder=3)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["train", "val", "test"])
    ax.set_ylabel("labelled point instances")
    ax.legend(loc="upper right")
    clean(ax, grid="y")
    titled(ax, "d", "Annotation volume")

    # (e) test-set size vs seed spread note
    ax = f.add_subplot(gs[1, 2])
    sizes = [C.split_sizes(ds, C.PRIMARY_SPLIT[ds])["test"] for ds in C.DATASETS]
    bars = ax.barh(C.DATASETS[::-1], sizes[::-1], color=[PART_COLOR[d] for d in C.DATASETS[::-1]],
                   height=0.5, zorder=3)
    for b, v in zip(bars, sizes[::-1]):
        ax.text(v + 8, b.get_y() + b.get_height() / 2, f"{v}", va="center",
                fontsize=9, color=INK2, fontweight="bold")
    ax.set_xlabel("test images")
    ax.set_xlim(0, 450)
    clean(ax, grid="x")
    ax.text(0.98, 0.06, "face / ear test sets are small\n→ report 95% bootstrap CI",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6,
            color=MUTED)
    titled(ax, "e", "Evaluation set size")

    title(f, "Annotation structure of the three datasets",
          "Side-specific acupoints, landmark counts and evaluation-set size")
    footer(f, "Hand: three acupoints on each dorsum image and two on each palm image; "
              "face and ear landmarks are annotated in every image.")
    save(f, "dataset/annotation_structure.png")


# ---------------------------------------------------------------- figure 3
def _draw_sample(ax, ds, idx, rng, show_names=False):
    m = C.manifest(ds)
    s = m["samples"][idx]
    img = Image.open(C.local_image(s["image"])).convert("RGB")
    W, H = img.size
    kps = np.array([[p[0], p[1]] for p in s["keypoints"]], float)
    vis = np.array([p[2] > 0 for p in s["keypoints"]])
    if ds == "hand" and vis.sum() > 0:
        x0, x1 = kps[vis, 0].min(), kps[vis, 0].max()
        y0, y1 = kps[vis, 1].min(), kps[vis, 1].max()
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        side = max(x1 - x0, y1 - y0) * 1.15 + 120
        box = (int(cx - side / 2), int(cy - side / 2),
               int(cx + side / 2), int(cy + side / 2))
    else:
        box = (0, 0, W, H)
    pad = 24
    box = (max(0, box[0] - pad), max(0, box[1] - pad),
           min(W, box[2] + pad), min(H, box[3] + pad))
    crop = img.crop(box)
    ax.imshow(crop)
    off = np.array([box[0], box[1]])
    names = C.KEYPOINT_NAMES[ds]
    for k in range(len(kps)):
        if not vis[k]:
            continue
        x, y = kps[k] - off
        ax.plot(x, y, "o", ms=6.2, mfc=GT_C, mec="white", mew=1.3, zorder=5)
        if show_names:
            ax.text(x + 6, y - 6, names[k], fontsize=6.4, color="white",
                    bbox=dict(boxstyle="round,pad=0.16", fc=GT_C, ec="none",
                              alpha=0.95), zorder=6)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def fig_samples():
    f = fig(13.333, 7.5)
    gs = f.add_gridspec(4, 5, left=0.055, right=0.98, top=0.845, bottom=0.05,
                        hspace=0.10, wspace=0.04)
    rng = np.random.default_rng(7)
    rows = [("hand", "dorsum"), ("hand", "palm"), ("face", None), ("ear", None)]
    for r, (ds, side) in enumerate(rows):
        m = C.manifest(ds)
        test = m["splits_strict"]["test"] if (ds == "hand") else m["splits"]["test"]
        idxs = [i for i in test if side is None or m["samples"][i]["side"] == side]
        pick = rng.choice(idxs, size=5, replace=False)
        for c, idx in enumerate(pick):
            ax = f.add_subplot(gs[r, c])
            _draw_sample(ax, ds, idx, rng, show_names=(c == 0 and ds == 'hand'))
            if c == 0:
                lab = {"hand": f"Hand · {side}", "face": "Face",
                       "ear": "Ear"}[ds]
                ax.set_ylabel(lab, fontsize=10, fontweight="bold",
                              color=PART_COLOR[ds], rotation=90, labelpad=12)
    title(f, "Annotated samples from the test splits",
          "Green dots: physician-annotated acupoints / landmarks (hand crops "
          "centred on the annotated region)")
    footer(f, "Hand: TE3/LI4/LI5 on the dorsum and LU10/HT7 on the palm; "
              "face and ear landmarks are numbered f01–f12 / e01–e13.")
    save(f, "dataset/sample_gallery.png")


if __name__ == "__main__":
    fig_splits()
    fig_coverage()
    fig_samples()
