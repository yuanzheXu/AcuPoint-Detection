"""Figures for the acupoint BIS pre-study (readable English labels, matplotlib)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).resolve().parents[1] / "outputs"
FIG = Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# reference categorical palette (slots 1-4 in fixed order)
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
TXT, TXT2 = "#191919", "#666666"
GRID = "#e6e6e6"
MODELS = [("yolo11_pose", "YOLO11-pose", C1),
          ("yolov8_pose", "YOLOv8-pose", C2),
          ("swin_t", "Swin-T", C3),
          ("vitpose_s", "ViTPose-S", C4)]
MODEL_KEYS = {"yolo11_pose": "yolo11pose", "yolov8_pose": "yolov8pose",
              "swin_t": "swint", "vitpose_s": "vitposes"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT, "axes.titlecolor": TXT,
    "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "figure.facecolor": "white", "savefig.bbox": "tight",
})
BLUES = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


def fig1_localization():
    errs = np.load(OUT / "localization_error_vectors.npz")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2),
                                   gridspec_kw={"width_ratios": [1.15, 1]})
    for m, lab, c in MODELS:
        a = errs[MODEL_KEYS[m]]
        d = np.hypot(a[:, 0], a[:, 1]) * 200.0
        xs = np.linspace(0, 50, 400)
        ys = [(d <= x).mean() for x in xs]
        ax1.plot(xs, ys, color=c, lw=2, label=f"{lab} (median {np.median(d):.0f} mm)")
    ax1.axvline(5, color=TXT2, lw=0.8, ls=":")
    ax1.text(5.4, 0.05, "5 mm", color=TXT2, fontsize=8)
    ax1.axvline(10, color=TXT2, lw=0.8, ls=":")
    ax1.text(10.4, 0.05, "10 mm", color=TXT2, fontsize=8)
    ax1.set_xlim(0, 50); ax1.set_ylim(0, 1.02)
    ax1.set_xlabel("Localization error (mm), hand bbox diagonal = 200 mm")
    ax1.set_ylabel("Cumulative fraction of visible keypoints")
    ax1.set_title("a  Error CDF by model", loc="left", fontsize=10.5)
    ax1.legend(frameon=False, fontsize=8, loc="lower right", title="mean of 3 seeds pooled", title_fontsize=7.5)

    tols = [5, 10, 15]
    cols = [C1, C2, C3]
    x = np.arange(len(MODELS))
    w = 0.26
    for i, (t, c) in enumerate(zip(tols, cols)):
        vals = []
        for m, _, _ in MODELS:
            a = errs[MODEL_KEYS[m]]
            d = np.hypot(a[:, 0], a[:, 1]) * 200.0
            vals.append((d <= t).mean() * 100)
        bars = ax2.bar(x + (i - 1) * w, vals, w * 0.9, color=c, label=f"≤ {t} mm")
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center",
                     va="bottom", fontsize=7.5, color=TXT)
    ax2.set_xticks(x); ax2.set_xticklabels([l for _, l, _ in MODELS], fontsize=8.5)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Keypoints within tolerance (%)")
    ax2.set_title("b  Fraction within 5 / 10 / 15 mm", loc="left", fontsize=10.5)
    ax2.legend(frameon=False, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.0))
    fig.suptitle("Strict cross-session hand acupoint localization error (3 seeds pooled)",
                 x=0.01, ha="left", fontsize=12, color=TXT)
    fig.text(0.01, -0.02,
             "Source: D:/acupoint runs/*_strict/test_pred.npz.  Physical scale assumes an adult hand bbox diagonal of 200 mm "
             "(180-220 mm scales all mm values by ±10%).",
             fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.0, 1, 0.95))
    fig.savefig(FIG / "fig1_localization_error.png", dpi=170)
    plt.close(fig)


def fig2_depth():
    dp = pd.read_csv(OUT / "depth_profiles.csv")
    cfg_names = [("A_tetrapolar", "A  symmetric tetrapolar (C-V-V-C, 12 / 4 mm)"),
                 ("B_vcv_remote", "B  V-C-V + remote return (8 / 12 mm)"),
                 ("C_tight", "C  tight tetrapolar (C-V-V-C, 6 / 2 mm)")]
    freqs = [(1000.0, "1 kHz", C1), (10000.0, "10 kHz", C2), (100000.0, "100 kHz", C3)]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), sharey=True)
    for ax, (cn, title) in zip(axes, cfg_names):
        for f, lab, c in freqs:
            d = dp[(dp.config == cn) & (dp.f_hz == f) & (dp.z_mm >= 1.0) & (dp.z_mm <= 6.0)]
            ax.plot(d.z_mm, d.response_pct, color=c, lw=2, label=lab)
        ax.set_yscale("log")
        ax.set_xlabel("Inclusion centre depth (mm)")
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_xlim(1, 6)
        ax.set_ylim(0.01, 3)
    axes[0].set_ylabel("|ΔZ / Z₀|  (%)  for 2 mm sphere, +30 % σ")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Depth response at the probe reference point (simulated, layered skin model)",
                 x=0.01, ha="left", fontsize=12, color=TXT)
    fig.text(0.01, -0.03,
             "Sphere diameter 2 mm so centre depth >= 1 mm is physical.  Illustrative tissue parameters; "
             "within-layer boundaries a 2 mm sphere is only approximate.",
             fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / "fig2_depth_response.png", dpi=170)
    plt.close(fig)


def fig3_maps():
    maps = np.load(OUT / "probe_maps.npz")
    fig = plt.figure(figsize=(11.5, 7.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.38, wspace=0.2)
    for row, (cfg, lab, c) in enumerate([("A_tetrapolar", "A  tetrapolar C-V-V-C", C1),
                                         ("B_vcv_remote", "B  V-C-V + remote return", C2)]):
        key = f"{cfg}|f10000|z1p475"
        dx = maps[key + "_dx"] * 1e3
        dy = maps[key + "_dy"] * 1e3
        ret = maps[key + "_ret"]
        axm = fig.add_subplot(gs[0, row])
        im = axm.imshow(ret, origin="lower", extent=[dx.min(), dx.max(), dy.min(), dy.max()],
                        cmap=BLUES, vmin=0, vmax=1, aspect="equal")
        axm.contour(dx, dy, ret, levels=[0.5], colors=[C2], linewidths=1.6)
        axm.set_xlim(-15, 15); axm.set_ylim(-8, 8)
        axm.set_xlabel("x offset from probe centre (mm) — along electrode line")
        if row == 0:
            axm.set_ylabel("y offset (mm) — perpendicular")
        axm.set_title(f"{lab}   f = 10 kHz, depth 1.475 mm", loc="left", fontsize=9.5)
        axm.grid(False)
        # line cuts through the hotspot
        ipk = np.unravel_index(np.argmax(ret), ret.shape)
        axp = fig.add_subplot(gs[1, row])
        axp.plot(dx[0, :], ret[ipk[0], :], color=c, lw=2, label="cut along x (electrode axis)")
        axp.plot(dy[:, ipk[1]], ret[:, ipk[1]], color=c, lw=2, ls="--",
                 label="cut along y (perpendicular)")
        axp.axhline(0.5, color=TXT2, lw=0.9, ls=":")
        axp.text(-14.5, 0.52, "retention 0.5", color=TXT2, fontsize=8)
        axp.axvline(0, color="#bbbbbb", lw=0.8)
        axp.set_xlim(-15, 15); axp.set_ylim(0, 1.05)
        axp.set_xlabel("Offset from geometric probe centre (mm)")
        if row == 0:
            axp.set_ylabel("Retention (|M| / peak)")
        axp.set_title(f"Line cuts through hotspot (hotspot at x = {dx[ipk]:.1f} mm)",
                      loc="left", fontsize=9)
        axp.legend(frameon=False, fontsize=7.5, loc="upper right")
    cax = fig.add_axes([0.93, 0.56, 0.014, 0.32])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Retention (|M| / peak)", fontsize=8.5, color=TXT2)
    cb.ax.tick_params(labelsize=8, colors=TXT2)
    fig.suptitle("Tetrapolar sensitivity footprints: retention map, orange contour = 50 %",
                 x=0.01, ha="left", fontsize=12, color=TXT)
    fig.text(0.01, 0.015,
             "Simulated with 1 mm radius electrodes on the layered skin model; inclusion: 2 mm sphere, +30 % conductivity. "
             "The high-sensitivity region is fragmented into lobes near the electrodes, not a single disk at the centre.",
             fontsize=7.5, color=TXT2)
    fig.subplots_adjust(left=0.07, right=0.9, top=0.9, bottom=0.1)
    fig.savefig(FIG / "fig3_retention_maps.png", dpi=170)
    plt.close(fig)


def fig4_coupling():
    sm = pd.read_csv(OUT / "coupling_summary.csv")
    arr = pd.read_csv(OUT / "coupling_arrays.csv")
    samples = np.load(OUT / "coupling_samples.npz")
    sc = "A_tetrapolar|f10000|z1.475"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3),
                                   gridspec_kw={"width_ratios": [1, 1.12]})
    for m, lab, c in MODELS:
        k = f"{sc}|{m}"
        r = np.sort(samples[k])
        xs = np.linspace(0, 1, 300)
        ys = np.searchsorted(r, xs, side="right") / len(r)
        ax1.plot(xs, ys, color=c, lw=2, label=lab)
    ax1.axvline(0.5, color=TXT2, lw=0.9, ls=":")
    ax1.text(0.51, 0.08, "success\nthreshold 0.5", color=TXT2, fontsize=8)
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1.0)
    ax1.set_xlabel("Retention at the true acupoint (signal / peak signal)")
    ax1.set_ylabel("Cumulative fraction of trials")
    ax1.set_title("a  Single probe placed at vision prediction", loc="left", fontsize=10.5)
    ax1.legend(frameon=False, fontsize=8, loc="center right")

    arrays = ["3x3_4mm", "3x3_6mm", "5x5_3mm", "5x5_4mm"]
    labels = ["single", "3×3\n4 mm", "3×3\n6 mm", "5×5\n3 mm", "5×5\n4 mm"]
    x = np.arange(len(labels))
    w = 0.2
    sub = sm[(sm.scenario == sc)].set_index("model")
    suba = arr[(arr.scenario == sc)].set_index(["model", "array"])
    for i, (m, lab, c) in enumerate(MODELS):
        vals = [sub.loc[m, "frac_ge_0p5"] * 100]
        for a in arrays:
            vals.append(suba.loc[(m, a), "frac_ge_0p5"] * 100)
        bars = ax2.bar(x + (i - 1.5) * w, vals, w * 0.9, color=c, label=lab)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center",
                     va="bottom", fontsize=6.8, color=TXT)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, 65)
    ax2.set_ylabel("Trials reaching ≥ 50 % retention (%)")
    ax2.set_title("b  Single probe vs array search around the prediction", loc="left", fontsize=10.5)
    ax2.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper left")
    fig.suptitle("Vision localization error → retained impedance signal (config A, 10 kHz, dermis 1.475 mm)",
                 x=0.01, ha="left", fontsize=12, color=TXT)
    fig.text(0.01, -0.02,
             "24 probe orientations averaged; probe nominal point = sensitivity hotspot; 2 mm sphere, +30 % conductivity; "
             "hand bbox diagonal 200 mm assumed.",
             fontsize=7.5, color=TXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / "fig4_coupling.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig1_localization()
    fig2_depth()
    fig3_maps()
    fig4_coupling()
    print("figures written to", FIG)
