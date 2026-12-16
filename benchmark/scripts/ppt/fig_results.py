"""Result figures: rankings, threshold curves, error CDFs, radars, efficiency,
per-acupoint heat-maps, leakage and uncertainty."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import collect as C
from style import (apply_rc, fig, title, footer, save, clean, titled, INK, INK2,
                   MUTED, GRID, FAMILY_COLOR, PART_COLOR, PART_TITLE, CAT6)

apply_rc()
TAB = C.model_table()


# ------------------------------------------------------------------ helpers
def bar_panel(ax, df, metric, err, color_map, fmt="{:.3f}", xmax=None,
              label=None):
    names = df.display.tolist()
    vals = df[metric].to_numpy()
    errs = df[err].fillna(0).to_numpy() if err else None
    y = np.arange(len(df))
    cols = [color_map[m] for m in df.model]
    ax.barh(y, vals, xerr=errs, color=cols, height=0.62, zorder=3,
            error_kw=dict(ecolor=INK2, lw=0.8, capsize=2, capthick=0.8))
    for i, v in enumerate(vals):
        ax.text(v + (errs[i] if errs is not None else 0) + 0.008 * (xmax or 1),
                i, fmt.format(v), va="center", fontsize=7.2, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    if xmax:
        ax.set_xlim(0, xmax)
    if label:
        ax.set_xlabel(label)
    ax.invert_yaxis()
    clean(ax, grid="x", spines=("bottom",))


# ------------------------------------------------------------------ R1
def ranking(ds):
    df = C.ranked(ds)
    cols = C.model_colors(ds)
    f = fig(13.333, 7.5)
    gs = f.add_gridspec(1, 2, left=0.13, right=0.975, top=0.80, bottom=0.10,
                        wspace=0.38)
    ax = f.add_subplot(gs[0, 0])
    bar_panel(ax, df, "pck05", "pck05_std", cols,
              xmax=min(1.0, float(df.pck05.max()) * 1.22 + 0.04),
              label="PCK@0.05 (mean ± s.d. over 3 seeds)")
    titled(ax, "a", "Acupoint localisation accuracy")

    ax = f.add_subplot(gs[0, 1])
    df2 = df.sort_values("nme")
    bar_panel(ax, df2, "nme", None, cols, fmt="{:.3f}",
              xmax=float(df.nme.max() * 1.22),
              label="NME ↓ (normalised mean error)")
    titled(ax, "b", "Localisation error")

    title(f, f"Model ranking — {PART_TITLE[ds]}",
          "Sixteen models, identical preprocessing and three seeds; "
          "bars sorted by the panel metric")
    footer(f, "Hand uses the strict cross-session split (383 test images); face and ear use "
              "the frame-group split (42 test images each). PCK and NME disagree for detectors: "
              "YOLO is either very accurate or misses entirely (bimodal error).")
    save(f, f"results/ranking_{ds}.png")


# ------------------------------------------------------------------ R2
def thresholds_cdf(ds):
    f = fig(13.333, 7.5)
    gs = f.add_gridspec(1, 2, left=0.065, right=0.98, top=0.79, bottom=0.15,
                        wspace=0.26)
    cols = C.model_colors(ds)
    tab = C.ranked(ds)

    ax = f.add_subplot(gs[0, 0])
    thr = [0.01, 0.02, 0.05, 0.10]
    xs = np.arange(len(thr))
    top = tab.head(6)
    d = C.results()
    sub = d[(d.dataset == ds) & (d.split == C.PRIMARY_SPLIT[ds])]
    c6 = {m: CAT6[i] for i, m in enumerate(top.model)}
    for _, r in top.iterrows():
        vals = [sub[sub.model == r.model][c].mean()
                for c in ("pck01", "pck02", "pck05", "pck10")]
        ax.plot(xs, vals, "-o", ms=4, color=c6[r.model], lw=1.4,
                label=r.display)
    ax.set_xticks(xs)
    ax.set_xticklabels(["0.01", "0.02", "0.05", "0.10"])
    ax.set_xlabel("PCK threshold (fraction of bbox diagonal)")
    ax.set_ylabel("PCK")
    ax.set_ylim(0, 1.02)
    clean(ax, grid="y")
    ax.legend(fontsize=7.2, ncol=2, loc="upper left")
    titled(ax, "a", "Accuracy vs localisation tolerance")

    ax = f.add_subplot(gs[0, 1])
    for _, r in top.iterrows():
        z = C.npz_any_seed(ds, r.model)
        if z is None:
            continue
        e, m = C.errors(z)
        v = np.sort(e[m > 0])
        if v.size == 0:
            continue
        y = np.arange(1, v.size + 1) / v.size
        ax.plot(v, y, color=c6[r.model], lw=1.4, label=r.display)
    ax.axvline(0.05, color="#9AA4AE", lw=0.8, ls=(0, (3, 3)))
    ax.text(0.052, 0.04, "PCK@0.05", fontsize=7, color=MUTED)
    ax.set_xlim(0, 0.35)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("normalised error (bbox diagonal)")
    ax.set_ylabel("fraction of keypoints below error")
    clean(ax, grid="both")
    titled(ax, "b", "Error CDF")
    title(f, f"Where the models fail — {PART_TITLE[ds]}",
          "Six strongest models; CDF curves use the seed-0 test predictions")
    save(f, f"results/thresholds_cdf_{ds}.png")


# ------------------------------------------------------------------ R3
def radar_efficiency(ds):
    f = fig(13.333, 7.5)
    gs = f.add_gridspec(1, 2, width_ratios=[1, 1.15], left=0.105, right=0.97,
                        top=0.76, bottom=0.20, wspace=0.30)
    cols = C.model_colors(ds)
    tab = C.ranked(ds)
    top = tab.head(6)

    ax = f.add_subplot(gs[0, 0], projection="polar")
    cats = ["PCK@0.05", "AUC-PCK", "low NME", "low fail@0.1", "speed"]
    N = len(cats)
    ang = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    ang += ang[:1]
    c6 = {m: CAT6[i] for i, m in enumerate(top.model)}
    for _, r in top.iterrows():
        pct = []
        for metric, asc in [("pck05", False), ("auc", False), ("nme", True),
                            ("fail10", True), ("latency", True)]:
            rank = tab[metric].rank(ascending=asc, method="average")
            v = rank[tab.model == r.model].iloc[0]
            pct.append(1 - (v - 1) / (len(tab) - 1))
        pct += pct[:1]
        ax.plot(ang, pct, color=c6[r.model], lw=1.5, label=r.display)
        ax.fill(ang, pct, color=c6[r.model], alpha=0.07)
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels(cats, fontsize=8)
    ax.tick_params(axis="x", pad=13)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25", "50", "75", "100"], fontsize=6.5, color=MUTED)
    ax.set_rlabel_position(90)
    ax.grid(color=GRID, lw=0.7)
    ax.spines["polar"].set_color("#C6CDD6")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2,
              fontsize=7)
    titled(ax, "a", "Percentile profile (100 = best of 16)", pad=22)

    ax = f.add_subplot(gs[0, 1])
    for _, r in tab.iterrows():
        ax.scatter(r.params, r.pck05, s=35 + 650 / (1 + r.latency),
                   color=cols[r.model], alpha=0.85, edgecolor="white", lw=0.8,
                   zorder=3)
    offs = {"yolo11_pose": (8, 6), "yolov8_pose": (8, -12),
            "swin_t": (9, 5), "vitpose_s": (9, -13)}
    for _, r in tab.head(4).iterrows():
        ax.annotate(r.display, (r.params, r.pck05),
                    xytext=offs.get(r.model, (6, 4)),
                    textcoords="offset points", fontsize=7, color=INK2)
    fr = tab.set_index("model").loc["faster_rcnn"]
    ax.annotate("Faster R-CNN", (fr.params, fr.pck05), xytext=(10, -15),
                textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("parameters (M, log scale)")
    ax.set_ylabel("PCK@0.05")
    clean(ax, grid="both")
    ax.text(0.98, 0.03, "bubble size ∝ 1 / latency", transform=ax.transAxes,
            ha="right", fontsize=7, color=MUTED)
    titled(ax, "b", "Accuracy vs model size")
    title(f, f"Trade-offs — {PART_TITLE[ds]}",
          "Radar: rank percentile across the sixteen models; scatter: accuracy "
          "against parameter count")
    save(f, f"results/radar_efficiency_{ds}.png")


# ------------------------------------------------------------------ R4
def per_keypoint(ds):
    names = C.KEYPOINT_NAMES[ds]
    tab = C.ranked(ds)
    mat = np.full((len(tab), len(names)), np.nan)
    for i, (_, r) in enumerate(tab.iterrows()):
        vals = []
        for s in (0, 1, 2):
            z = C.npz(ds, r.model, None, s)
            if z is None:
                continue
            e, m = C.errors(z)
            v = [((e[:, k][m[:, k] > 0] <= 0.05).mean()
                  if m[:, k].sum() > 0 else np.nan) for k in range(len(names))]
            vals.append(v)
        if vals:
            mat[i] = np.nanmean(np.array(vals), axis=0)

    w = 13.333
    h = 7.5
    f = fig(w, h)
    ax = f.add_axes([0.13, 0.13, 0.70, 0.68])
    im = ax.imshow(mat, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8.4)
    ax.set_yticks(range(len(tab)))
    ax.set_yticklabels(tab.display, fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                        fontsize=6.6,
                        color="white" if mat[i, j] > 0.62 else INK)
    ax.set_xticks(np.arange(-.5, len(names), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(tab), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.4)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = f.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("PCK@0.05", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    title(f, f"Per-acupoint accuracy — {PART_TITLE[ds]}",
          "Each cell is PCK@0.05 for one acupoint, averaged over keypoints and three seeds")
    if ds == "hand":
        footer(f, "Hand: TE3/LI4/LI5 (dorsum) and LU10/HT7 (palm). Rows sorted "
                  "by overall PCK@0.05.")
    else:
        footer(f, "Landmark indices are dataset-specific (no anatomical names in "
                  "the source release). Rows sorted by overall PCK@0.05.")
    save(f, f"results/per_keypoint_{ds}.png")


# ------------------------------------------------------------------ R5
def family_summary():
    f = fig(13.333, 7.5)
    ax = f.add_axes([0.07, 0.17, 0.92, 0.63])
    fams = list(FAMILY_COLOR)
    width = 0.19
    xs = np.arange(3)
    for i, fam in enumerate(fams):
        vals, best_names = [], []
        for ds in C.DATASETS:
            t = TAB[ds][TAB[ds].family == fam]
            j = t.pck05.idxmax()
            vals.append(t.loc[j, "pck05"])
            best_names.append(t.loc[j, "display"])
        off = (i - 1.5) * width
        bars = ax.bar(xs + off, vals, width=width, color=FAMILY_COLOR[fam],
                      label=fam, zorder=3, edgecolor="white", lw=0.8)
        for b, v, nm in zip(bars, vals, best_names):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                    ha="center", fontsize=7.2, color=INK2, fontweight="bold")
            ax.text(b.get_x() + b.get_width() / 2, v / 2, nm.replace("-R50", "")
                    .replace("-W32", ""), ha="center", va="center",
                    fontsize=6.4, rotation=90, color="white")
    ax.set_xticks(xs)
    ax.set_xticklabels([PART_TITLE[d] for d in C.DATASETS], fontsize=9)
    ax.set_ylabel("PCK@0.05 (best model in family)")
    ax.set_ylim(0, 1.05)
    clean(ax, grid="y")
    ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.10))
    titled(ax, "a", "Best result achieved by each prediction paradigm")
    title(f, "No single paradigm wins everywhere",
          "Detection leads on hand and face; heat-map regression leads on ear")
    footer(f, "Bar label: best model of that family on that dataset; inner text: "
              "its name.")
    save(f, "results/family_summary.png")


# ------------------------------------------------------------------ R6
def leakage_side():
    f = fig(13.333, 7.5)
    gs = f.add_gridspec(1, 2, left=0.07, right=0.975, top=0.79, bottom=0.16,
                        wspace=0.30)
    d = C.results()
    hand = d[d.dataset == "hand"]
    schemes = ["official", "grouped", "strict"]
    cols = {"official": "#B03A2E", "grouped": "#2F6DB5", "strict": "#1E8B84"}
    labels = {"official": "official random split", "grouped": "frame-group",
              "strict": "strict cross-session"}

    ax = f.add_subplot(gs[0, 0])
    models = TAB["hand"].sort_values("pck05").model.tolist()
    for m in models:
        ys = [hand[(hand.model == m) & (hand.split == s)].pck05.mean()
              for s in schemes]
        if any(np.isnan(ys)):
            continue
        col = FAMILY_COLOR[C.FAMILY[m]]
        ax.plot(range(3), ys, "-o", ms=3.2, lw=1.0, color=col, alpha=0.55)
    for m in ("swin_t", "yolo11_pose", "faster_rcnn", "hrnet_w32"):
        ys = [hand[(hand.model == m) & (hand.split == s)].pck05.mean()
              for s in schemes]
        ax.plot(range(3), ys, "-o", ms=5, lw=1.8, color=FAMILY_COLOR[C.FAMILY[m]],
                zorder=4)
        ax.annotate(C.DISPLAY[m], (2, ys[2]), xytext=(6, 0),
                    textcoords="offset points", fontsize=7.4,
                    color=FAMILY_COLOR[C.FAMILY[m]], va="center")
    ax.set_xticks(range(3))
    ax.set_xticklabels([labels[s] for s in schemes], fontsize=8)
    ax.set_ylabel("PCK@0.05")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(-0.1, 2.55)
    clean(ax, grid="y")
    ax.legend(handles=[Line2D([], [], color=FAMILY_COLOR[f], lw=1.4, label=f)
                       for f in FAMILY_COLOR], loc="lower left", fontsize=7)
    titled(ax, "a", "Hand: the split determines the number")

    ax = f.add_subplot(gs[0, 1])
    man = C.manifest("hand")
    side_of = {str(C.local_image(s["image"])): s["side"] for s in man["samples"]}
    # compute dorsum/palm PCK from the npz predictions
    rows = []
    for m in TAB["hand"].sort_values("pck05", ascending=False).model:
        z = C.npz_any_seed("hand", m)
        if z is None:
            continue
        e, mask = C.errors(z)
        dors, palm = [], []
        for i in range(e.shape[0]):
            side_i = side_of.get(str(C.local_image(z["image"][i])), "dorsum")
            hit = (e[i][mask[i] > 0] <= 0.05).mean() if mask[i].sum() else np.nan
            (dors if side_i == "dorsum" else palm).append(hit)
        rows.append((m, np.nanmean(dors), np.nanmean(palm)))
    side = pd.DataFrame(rows, columns=["model", "dorsum", "palm"]).head(10)
    y = np.arange(len(side))[::-1]
    ax.barh(y + 0.19, side.dorsum, height=0.36, color="#2F6DB5", label="dorsum",
            zorder=3)
    ax.barh(y - 0.19, side.palm, height=0.36, color="#E0A030", label="palm",
            zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([C.DISPLAY[m] for m in side.model], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("PCK@0.05")
    clean(ax, grid="x", spines=("bottom",))
    ax.legend(loc="lower right")
    titled(ax, "b", "Hand: dorsum vs palm (top 10 models)")

    title(f, "Split design and hand side change the ranking",
          "Near-duplicate leakage inflates PCK by up to 0.2; dorsum and palm "
          "images behave differently for heat-map models")
    footer(f, "Strict split holds out 383 images from held-out sessions; the "
              "official split shares near-duplicate frames with training.")
    save(f, "results/leakage_side.png")


# ------------------------------------------------------------------ R7
def seed_stability():
    f = fig(13.333, 7.5)
    gs = f.add_gridspec(1, 2, width_ratios=[2.6, 1], left=0.13, right=0.97,
                        top=0.78, bottom=0.13, wspace=0.18)
    ax = f.add_subplot(gs[0, 0])
    tab = TAB["hand"].sort_values("pck05")
    y = np.arange(len(tab))
    for i, (_, r) in enumerate(tab.iterrows()):
        vals = [TAB[ds].set_index("model").loc[r.model, "pck05_std"]
                for ds in C.DATASETS]
        ax.scatter(vals, [i] * 3, s=40, c=[PART_COLOR[d] for d in C.DATASETS],
                   alpha=0.85, edgecolor="white", lw=0.7, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(tab.display, fontsize=8)
    ax.set_xlabel("standard deviation of PCK@0.05 across three seeds")
    clean(ax, grid="x", spines=("bottom",))
    ax.legend(handles=[Patch(facecolor=PART_COLOR[d], label=d) for d in C.DATASETS],
              loc="lower right")
    titled(ax, "a", "Seed-to-seed variability")

    ax = f.add_subplot(gs[0, 1])
    data = [TAB[ds].pck05_std.dropna().values for ds in C.DATASETS]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True,
                    medianprops=dict(color=INK, lw=1.3),
                    flierprops=dict(marker="o", ms=3, mfc=MUTED, mec="none"))
    for p, d in zip(bp["boxes"], C.DATASETS):
        p.set_facecolor(PART_COLOR[d])
        p.set_alpha(0.3)
        p.set_edgecolor(PART_COLOR[d])
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["hand", "face", "ear"], fontsize=8)
    ax.set_ylabel("s.d. across seeds")
    clean(ax, grid="y")
    titled(ax, "b", "Spread per dataset")
    title(f, "Stability of the three-seed estimates",
          "Seed standard deviation of PCK@0.05; ConvNeXtV2-T on hand is the "
          "least stable run in the benchmark")
    save(f, "results/seed_stability.png")


# ------------------------------------------------------------------ R8
def metric_heatmap():
    metrics = [("pck05", True, "PCK@0.05"), ("auc", True, "AUC-PCK"),
               ("nme", False, "NME"), ("fail10", False, "Fail@0.1"),
               ("params", False, "Params"), ("latency", False, "Latency")]
    f = fig(13.333, 7.5)
    gs = f.add_gridspec(1, 3, left=0.13, right=0.93, top=0.78, bottom=0.17,
                        wspace=0.18)
    axes = []
    for j, ds in enumerate(C.DATASETS):
        ax = f.add_subplot(gs[0, j])
        axes.append(ax)
        t = C.ranked(ds)
        z = np.zeros((len(t), len(metrics)))
        for k, (m, higher_better, _) in enumerate(metrics):
            v = t[m].to_numpy(float)
            mu, sd = np.nanmean(v), np.nanstd(v)
            zz = (v - mu) / (sd + 1e-9)
            z[:, k] = zz if higher_better else -zz
        im = ax.imshow(z, cmap="RdBu", vmin=-2.5, vmax=2.5, aspect="auto")
        ax.set_xticks(range(len(metrics)))
        ax.set_xticklabels([m[2] for m in metrics], fontsize=7.4, rotation=40,
                           ha="right")
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels(t.display if j == 0 else [""] * len(t),
                           fontsize=7.6)
        ax.set_xticks(np.arange(-.5, len(metrics), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(t), 1), minor=True)
        ax.grid(which="minor", color="white", lw=1.2)
        ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        titled(ax, "abc"[j], PART_TITLE[ds].split(" (")[0])
    cb = f.colorbar(im, ax=axes, fraction=0.02, pad=0.015)
    cb.set_label("z-score (blue = better)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    title(f, "One model, six metrics",
          "Metrics z-scored across the sixteen models within each dataset")
    footer(f, "NME, Fail@0.1, parameters and latency are inverted so that blue "
              "always means better.")
    save(f, "results/metric_heatmap.png")


# ------------------------------------------------------------------ R9
def bootstrap():
    f = fig(13.333, 7.5)
    ax = f.add_axes([0.22, 0.20, 0.72, 0.58])
    rng = np.random.default_rng(0)
    rows = []
    for ds in C.DATASETS:
        best = C.ranked(ds).iloc[0]
        z = C.npz_any_seed(ds, best.model)
        e, m = C.errors(z)
        n = e.shape[0]
        pcks = []
        for _ in range(2000):
            idx = rng.integers(0, n, n)
            ee, mm = e[idx], m[idx]
            pcks.append((ee[mm > 0] <= 0.05).mean())
        rows.append((ds, best.display, np.mean(pcks), np.percentile(pcks, 2.5),
                     np.percentile(pcks, 97.5), n))
    y = np.arange(len(rows))[::-1]
    for i, (ds, name, mu, lo, hi, n) in zip(y, rows):
        ax.plot([lo, hi], [i, i], color=PART_COLOR[ds], lw=2.4,
                solid_capstyle="round", zorder=3)
        ax.plot(mu, i, "o", ms=8, color=PART_COLOR[ds], mec="white", mew=1.2,
                zorder=4)
        ax.text(hi + 0.012, i, f"{mu:.3f}  [{lo:.3f}, {hi:.3f}]", va="center",
                fontsize=8, color=INK2)
        ax.text(0.02, i + 0.28, f"{name} · n={n} images", fontsize=8,
                color=INK2)
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(rows) - 0.25)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("PCK@0.05 (2000 bootstrap resamples over test images)")
    clean(ax, grid="x", spines=("bottom",))
    titled(ax, "a", "Uncertainty of the best model per dataset")
    title(f, "How much can we trust a single number?",
          "Bootstrap 95% confidence intervals; face/ear test sets have only 42 "
          "images")
    save(f, "results/bootstrap_ci.png")


# ------------------------------------------------------------------ R10
def leaderboard():
    f = fig(13.333, 7.5)
    ax = f.add_axes([0.05, 0.10, 0.92, 0.68])
    ax.axis("off")
    xs = [0.0, 0.34, 0.67]
    for j, ds in enumerate(C.DATASETS):
        t = C.ranked(ds).head(6)
        x = xs[j]
        ax.text(x, 0.97, PART_TITLE[ds].split(" (")[0], fontsize=13,
                fontweight="bold", color=PART_COLOR[ds], transform=ax.transAxes)
        ax.text(x, 0.92, "model · PCK@0.05", fontsize=7.4, color=MUTED,
                transform=ax.transAxes)
        for i, (_, r) in enumerate(t.iterrows()):
            yy = 0.90 - i * 0.145
            ax.add_patch(Rectangle((x, yy - 0.045), 0.30, 0.095,
                                   transform=ax.transAxes,
                                   facecolor=PART_COLOR[ds],
                                   alpha=0.10 * (1 - i / 8)))
            ax.text(x + 0.006, yy, f"{i+1}", fontsize=8, color=MUTED,
                    transform=ax.transAxes, va="center")
            ax.text(x + 0.024, yy, r.display, fontsize=9, color=INK,
                    transform=ax.transAxes, va="center", fontweight="bold")
            ax.text(x + 0.285, yy, f"{r.pck05:.3f}", fontsize=9, color=INK2,
                    transform=ax.transAxes, va="center", ha="right")
    title(f, "Leaderboard",
          "Top six models per dataset under the primary splits")
    footer(f, "Hand: strict cross-session. Face/ear: frame-group. 3 seeds each.")
    save(f, "results/leaderboard.png")


if __name__ == "__main__":
    for ds in C.DATASETS:
        ranking(ds)
        thresholds_cdf(ds)
        radar_efficiency(ds)
        per_keypoint(ds)
    family_summary()
    leakage_side()
    seed_stability()
    metric_heatmap()
    bootstrap()
    leaderboard()
