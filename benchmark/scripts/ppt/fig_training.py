"""Training-dynamics figures: loss curves, validation curves, convergence,
generalisation gap and YOLO component losses."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import collect as C
from style import (apply_rc, fig, title, footer, save, clean, titled, panel,
                   INK, INK2, MUTED, GRID, FAMILY_COLOR, PART_TITLE, PART_COLOR)

apply_rc()

LOG_MODELS = [m for m in C.DISPLAY if m not in ("yolov5u", "yolov8_pose", "yolo11_pose")]
YOLO_MODELS = ["yolov5u", "yolov8_pose", "yolo11_pose"]


def curves(ds, model, split=None):
    """Stack seed curves -> dict of 2-D arrays (n_seeds, n_epochs)."""
    split = split or C.PRIMARY_SPLIT[ds]
    runs = C.model_runs(ds, model, split)
    logs = [C.train_log(str(r)) for r in runs if (Path(r) / "train.log").exists()]
    logs = [l for l in logs if l is not None]
    if not logs:
        return None
    n = min(len(l["epoch"]) for l in logs)
    out = {"epoch": logs[0]["epoch"][:n], "n": len(logs)}
    for key in ("loss", "val_pck05", "val_nme", "val_auc_pck"):
        arr = np.stack([l[key][:n] for l in logs])
        out[key] = arr
    return out


def best_epochs(ds, model, split=None):
    split = split or C.PRIMARY_SPLIT[ds]
    out = []
    for r in C.model_runs(ds, model, split):
        try:
            out.append(C.load_result(r).get("best_epoch"))
        except Exception:
            pass
    return out


# ------------------------------------------------------------------ T1
def loss_grid(ds):
    models = LOG_MODELS
    ncol, nrow = 4, 4
    f = fig(13.333, 7.5)
    gs = f.add_gridspec(nrow, ncol, left=0.055, right=0.985, top=0.80,
                        bottom=0.105, hspace=0.42, wspace=0.26)
    for i, model in enumerate(models):
        ax = f.add_subplot(gs[i // ncol, i % ncol])
        cur = curves(ds, model)
        if cur is None:
            ax.axis("off")
            continue
        col = FAMILY_COLOR[C.FAMILY[model]]
        ep = cur["epoch"]
        loss = cur["loss"]
        for s in range(loss.shape[0]):
            ax.plot(ep, loss[s], color=col, lw=0.6, alpha=0.30, zorder=2)
        ax.plot(ep, loss.mean(0), color=col, lw=1.5, zorder=3)
        be = best_epochs(ds, model)
        be = [b for b in be if b]
        if be:
            ax.axvline(int(np.median(be)), color="#9AA4AE", lw=0.7, ls=(0, (2, 2)))
        ax.set_yscale("log")
        ax.set_title(C.DISPLAY[model], loc="left", fontsize=8.4, color=INK,
                     pad=3)
        clean(ax, grid="y")
        ax.tick_params(labelsize=6.6)
        fin = C.model_table()[ds]
        pck = fin[fin.model == model].pck05.iloc[0]
        ax.text(0.97, 0.93, f"PCK@.05 {pck:.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=6.6, color=MUTED)
        if i % ncol == 0:
            ax.set_ylabel("training loss", fontsize=7.6)
        if i // ncol == nrow - 1:
            ax.set_xlabel("epoch", fontsize=7.6)

    # legend / note panel
    ax = f.add_subplot(gs[3, 3])
    ax.axis("off")
    handles = [Patch(facecolor=FAMILY_COLOR[f], label=f) for f in FAMILY_COLOR]
    handles += [Line2D([], [], color=INK2, lw=0.6, alpha=0.4,
                       label="individual seed"),
                Line2D([], [], color=INK2, lw=1.6, label="seed mean"),
                Line2D([], [], color="#9AA4AE", lw=0.8, ls=(0, (2, 2)),
                       label="best epoch")]
    ax.legend(handles=handles, loc="center", fontsize=6.9, ncol=2,
              frameon=False, title="colour = family", title_fontsize=7.2,
              handlelength=1.4, columnspacing=1.0)

    title(f, f"Training loss on {PART_TITLE[ds]}",
          "Thirteen keypoint models, three seeds each; YOLO detectors are shown "
          "separately")
    footer(f, "Log scale. Absolute loss magnitude is not comparable across "
              "objectives (heat-map MSE, bin KL, coordinate L1).")
    save(f, f"training/loss_curves_{ds}.png")


# ------------------------------------------------------------------ T2
def loss_best():
    f = fig(13.333, 7.5)
    gs = f.add_gridspec(1, 3, left=0.06, right=0.985, top=0.79, bottom=0.17,
                        wspace=0.24)
    for j, ds in enumerate(C.DATASETS):
        ax = f.add_subplot(gs[0, j])
        top = C.ranked(ds)
        top = top[top.model.isin(LOG_MODELS)].head(5)
        mcols = C.model_colors(ds)
        for _, r in top.iterrows():
            cur = curves(ds, r.model)
            if cur is None:
                continue
            col = mcols[r.model]
            ep, loss = cur["epoch"], cur["loss"]
            # normalise each seed by its own early loss so objectives are comparable
            base = np.nanmedian(loss[:, :5], axis=1, keepdims=True)
            rel = loss / base
            for s_ in range(rel.shape[0]):
                ax.plot(ep, rel[s_], color=col, lw=0.55, alpha=0.35, zorder=2)
            ax.plot(ep, rel.mean(0), color=col, lw=1.5,
                    label=f"{r.display} · {r.pck05:.3f}", zorder=3)
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        if j == 0:
            ax.set_ylabel("loss relative to epoch 1–5 (log)")
        clean(ax, grid="y")
        ax.legend(loc="upper right", fontsize=7.0, title="model · test PCK@0.05",
                  title_fontsize=7.0)
        titled(ax, "abc"[j], PART_TITLE[ds])
    title(f, "Relative loss trajectories of the five strongest models per dataset",
          "Each curve is normalised by its own early loss, making objectives comparable; "
          "thin lines are individual seeds")
    save(f, "training/loss_best_models.png")


# ------------------------------------------------------------------ T3
def val_curves(ds):
    cols = C.model_colors(ds)
    tab = C.ranked(ds)
    models = [m for m in tab.model if m in LOG_MODELS
              and tab[tab.model == m].pck05.iloc[0] > 0.05][:8]
    f = fig(13.333, 7.5)
    gs = f.add_gridspec(1, 2, width_ratios=[1.15, 1], left=0.065, right=0.98,
                        top=0.79, bottom=0.15, wspace=0.28)
    ax = f.add_subplot(gs[0, 0])
    for model in models[:8]:
        cur = curves(ds, model)
        if cur is None:
            continue
        col = cols[model]
        ep, v = cur["epoch"], cur["val_pck05"]
        m, sd = v.mean(0), v.std(0)
        import pandas as pd
        ms = pd.Series(m).rolling(5, min_periods=1).mean().to_numpy()
        ax.fill_between(ep, m - sd, m + sd, color=col, alpha=0.10, lw=0)
        ax.plot(ep, ms, color=col, lw=1.5, label=C.DISPLAY[model])
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation PCK@0.05")
    clean(ax, grid="y")
    ax.legend(loc="lower right", fontsize=7.2, ncol=2)
    titled(ax, "a", f"Validation curves · {PART_TITLE[ds]}")

    ax = f.add_subplot(gs[0, 1])
    final = []
    for model in models:
        cur = curves(ds, model)
        if cur is None:
            continue
        m = cur["val_pck05"].mean(0)
        best = np.nanmax(m)
        ep = cur["epoch"]
        # first epoch within 95% of the best value
        thr = 0.95 * best
        idx = np.where(m >= thr)[0]
        reach = ep[idx[0]] if len(idx) else np.nan
        final.append((C.DISPLAY[model], reach, cols[model], best))
    final.sort(key=lambda t: t[1])
    for i, (name, reach, colr, best) in enumerate(final):
        ax.barh(i, reach, color=colr, height=0.62, zorder=3)
        ax.text(reach + 2, i, f"{int(reach)}", va="center", fontsize=7,
                color=INK2)
    ax.set_yticks(range(len(final)))
    ax.set_yticklabels([t[0] for t in final], fontsize=7.2)
    ax.set_xlabel("epoch reaching 95% of the best validation PCK")
    clean(ax, grid="x", spines=("bottom",))
    titled(ax, "b", "Convergence speed")
    title(f, f"Validation dynamics on {PART_TITLE[ds]}",
          "Eight strongest heat-map / coordinate models; shaded band: ±1 s.d. over seeds")
    save(f, f"training/val_curves_{ds}.png")


# ------------------------------------------------------------------ T4
def convergence_heatmap():
    f = fig(13.333, 7.5)
    ax = f.add_axes([0.155, 0.20, 0.72, 0.60])
    models = [m for m in LOG_MODELS
              if all(C.model_table()[d].set_index("model").loc[m, "pck05"] > 0.05
                     for d in C.DATASETS)]
    mat = np.full((len(models), 3), np.nan)
    for j, ds in enumerate(C.DATASETS):
        for i, model in enumerate(models):
            cur = curves(ds, model)
            if cur is None:
                continue
            m = cur["val_pck05"].mean(0)
            best = np.nanmax(m)
            idx = np.where(m >= 0.95 * best)[0]
            mat[i, j] = cur["epoch"][idx[0]] if len(idx) else np.nan
    im = ax.imshow(mat, cmap="Blues_r", aspect="auto", vmin=0, vmax=300)
    ax.set_xticks(range(3))
    ax.set_xticklabels([PART_TITLE[d] for d in C.DATASETS], fontsize=8.4)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([C.DISPLAY[m] for m in models], fontsize=8)
    for i in range(len(models)):
        for j in range(3):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{int(mat[i,j])}", ha="center", va="center",
                        fontsize=7.4,
                        color="white" if mat[i, j] > 170 else INK)
    ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(models), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = f.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("epoch at 95% of best validation PCK", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    title(f, "How quickly each model saturates",
          "Epoch at which validation PCK first reaches 95% of its own maximum")
    footer(f, "Hand split: 100 epochs; face/ear: 300 epochs. YOLO detectors do not "
              "log a validation PCK; Faster R-CNN logs it every 5 epochs.")
    save(f, "training/convergence.png")


# ------------------------------------------------------------------ T5
def gen_gap():
    f = fig(13.333, 7.5)
    gs = f.add_gridspec(1, 2, left=0.07, right=0.98, top=0.79, bottom=0.15,
                        wspace=0.3)
    ax = f.add_subplot(gs[0, 0])
    for ds in C.DATASETS:
        tab = C.model_table()[ds]
        for _, r in tab.iterrows():
            runs = C.model_runs(ds, r.model)
            vals = []
            for p in runs:
                rr = C.load_result(p)
                if "val" in rr and "test" in rr:
                    vals.append((rr["val"]["pck05"], rr["test"]["pck05"]))
            if not vals:
                continue
            v = np.array(vals).mean(0)
            ax.scatter(v[0], v[1], s=46, color=PART_COLOR[ds], alpha=0.85,
                       edgecolor="white", lw=0.8, zorder=3)
    lim = [0, 1]
    ax.plot(lim, lim, color="#9AA4AE", lw=0.9, ls=(0, (3, 3)), zorder=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("best validation PCK@0.05")
    ax.set_ylabel("test PCK@0.05")
    clean(ax, grid="both")
    ax.legend(handles=[Patch(facecolor=PART_COLOR[d], label=d) for d in C.DATASETS],
              loc="upper left")
    ax.text(0.98, 0.03, "points below the diagonal → test drop", ha="right",
            transform=ax.transAxes, fontsize=7.4, color=MUTED)
    titled(ax, "a", "Validation vs test accuracy")

    ax = f.add_subplot(gs[0, 1])
    gaps = {d: [] for d in C.DATASETS}
    for ds in C.DATASETS:
        for r in C.model_table()[ds].itertuples():
            runs = C.model_runs(ds, r.model)
            for p in runs:
                rr = C.load_result(p)
                if "val" in rr and "test" in rr:
                    gaps[ds].append(rr["val"]["pck05"] - rr["test"]["pck05"])
    data = [gaps[d] for d in C.DATASETS]
    bp = ax.boxplot(data, widths=0.45, patch_artist=True, showfliers=True,
                    medianprops=dict(color=INK, lw=1.4),
                    flierprops=dict(marker="o", ms=3, mfc=MUTED, mec="none",
                                    alpha=0.6),
                    whiskerprops=dict(color=MUTED, lw=0.8),
                    capprops=dict(color=MUTED, lw=0.8))
    for patch, ds in zip(bp["boxes"], C.DATASETS):
        patch.set_facecolor(PART_COLOR[ds])
        patch.set_alpha(0.35)
        patch.set_edgecolor(PART_COLOR[ds])
    ax.axhline(0, color="#9AA4AE", lw=0.8)
    ax.set_xticks(range(1, 4))
    ax.set_xticklabels([PART_TITLE[d] for d in C.DATASETS], fontsize=8.4)
    ax.set_ylabel("validation − test PCK@0.05")
    clean(ax, grid="y")
    titled(ax, "b", "Optimism of the validation split")
    title(f, "Validation performance tracks test performance",
          "Each point / box is one run; face and ear test sets have 42 images, so "
          "single runs can drop sharply")
    save(f, "training/generalization_gap.png")


# ------------------------------------------------------------------ T6
def yolo_curves_fig():
    f = fig(13.333, 7.5)
    gs = f.add_gridspec(1, 3, left=0.06, right=0.985, top=0.78, bottom=0.16,
                        wspace=0.25)
    specs = [
        ("yolov5u", ["train/box_loss", "train/cls_loss", "train/dfl_loss"]),
        ("yolov8_pose", ["train/box_loss", "train/pose_loss", "train/kobj_loss"]),
        ("yolo11_pose", ["train/box_loss", "train/pose_loss", "train/kobj_loss"]),
    ]
    cols = ["#8C2D22", "#C8871B", "#2F6DB5"]
    for j, (model, keys) in enumerate(specs):
        ax = f.add_subplot(gs[0, j])
        for ds in C.DATASETS:
            for p in C.model_runs(ds, model):
                d = C.yolo_curves(p)
                if d is None:
                    continue
                ax.plot(d["epoch"], d[keys[1]], color=PART_COLOR[ds], lw=0.7,
                        alpha=0.35)
                ax.plot(d["epoch"], d[keys[1]].rolling(5, min_periods=1).mean(),
                        color=PART_COLOR[ds], lw=1.5, alpha=0.95)
        ax.set_xlabel("epoch")
        ax.set_yscale("log")
        if j == 0:
            ax.set_ylabel(f"{keys[1].split('/')[-1].replace('_',' ')} (log)")
        clean(ax, grid="y")
        titled(ax, "abc"[j], f"{C.DISPLAY[model]} · {keys[1].split('/')[-1]}")
    handles = [Line2D([], [], color=PART_COLOR[d], label=d) for d in C.DATASETS]
    f.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
             bbox_to_anchor=(0.5, 0.055), fontsize=8)
    title(f, "Training curves of the Ultralytics detectors",
          "Keypoint / objectness loss, three seeds per dataset; thick line: 5-epoch moving average")
    footer(f, "YOLOv5u is a detector (box + class + DFL losses); YOLOv8/11-pose add "
              "a keypoint branch (pose loss).")
    save(f, "training/yolo_curves.png")


if __name__ == "__main__":
    for ds in C.DATASETS:
        loss_grid(ds)
        val_curves(ds)
    loss_best()
    convergence_heatmap()
    gen_gap()
    yolo_curves_fig()
