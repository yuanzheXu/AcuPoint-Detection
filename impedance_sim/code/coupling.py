"""Coupling analysis: vision localization error -> retained impedance signal.

Inputs:
  outputs/probe_maps.npz            retention maps from probe_sim.py
  outputs/localization_error_vectors.npz  strict-split error vectors from error_budget.py

Convention: the probe is placed at the vision-predicted point; the true acupoint
is displaced from the probe centre by the negative prediction error. Because the
probe orientation relative to the image axes is not fixed, metrics are averaged
over 24 uniformly spaced probe rotations.

Outputs:
  outputs/coupling_summary.csv    single-probe retention metrics per model & scenario
  outputs/coupling_arrays.csv     array-search success rates
  outputs/coupling_spec.csv       required isotropic Gaussian localization sigma
  outputs/coupling_summary.md     readable summary
  outputs/coupling_samples.npz    sampled retention values (for figures)
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

warnings.filterwarnings("ignore")

OUT = Path(__file__).resolve().parents[1] / "outputs"
HAND_DIAG_MM = 200.0
N_ROT = 24
KEY_MODELS = ["yolo11_pose", "yolov8_pose", "swin_t", "vitpose_s", "simple_baseline"]
ARRAYS = {
    "3x3_4mm": (3, 4.0),
    "3x3_6mm": (3, 6.0),
    "5x5_3mm": (5, 3.0),
    "5x5_4mm": (5, 4.0),
}


def parse_scenarios(npz):
    """Return dict scenario -> (interpolator relative to the sensitivity hotspot, hotspot offset mm).

    The probe's nominal measurement point is taken as its sensitivity hotspot
    (peak of |M|), NOT the geometric midpoint of the voltage electrodes; the
    hotspot offset relative to that midpoint is reported so the probe can be
    marked accordingly.  Query order is (dy, dx) in mm relative to the hotspot.
    """
    out = {}
    keys = [k[:-4] for k in npz.files if k.endswith("_ret")]
    for k in keys:
        name, fpart, zpart = k.split("|")
        f = float(fpart[1:])
        z = float(zpart[1:].replace("p", "."))
        dx = npz[k + "_dx"] * 1e3
        dy = npz[k + "_dy"] * 1e3
        ret = npz[k + "_ret"]
        g = dx[0, :]
        ipk = np.unravel_index(np.argmax(ret), ret.shape)
        hx, hy = dx[ipk], dy[ipk]            # hotspot offset from geometric centre
        # ret[row, col] corresponds to (dy=g[row], dx=g[col])
        base = RegularGridInterpolator((g, g), ret, bounds_error=False, fill_value=0.0)

        def interp(pts, base=base, hx=hx, hy=hy):
            p = np.asarray(pts, float)
            q = np.stack([p[:, 0] + hy, p[:, 1] + hx], axis=1)
            return base(q)

        out[(name, f, z)] = (interp, (float(hx), float(hy)))
    return out


def eval_map(interp, dx_mm, dy_mm):
    pts = np.stack([dy_mm.ravel(), dx_mm.ravel()], axis=1)
    return interp(pts).reshape(np.shape(dx_mm))


def rotate_vectors(dx, dy, n_rot=N_ROT):
    """Return arrays of shape (n_rot, n_samples) rotated vectors."""
    th = np.linspace(0, 2 * np.pi, n_rot, endpoint=False)
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    rx = c * dx[None, :] - s * dy[None, :]
    ry = s * dx[None, :] + c * dy[None, :]
    return rx, ry


def main():
    maps = np.load(OUT / "probe_maps.npz")
    scenarios = parse_scenarios(maps)
    errs = np.load(OUT / "localization_error_vectors.npz")
    err_key = {m: m.replace("_", "") for m in KEY_MODELS}

    summary_rows, array_rows, spec_rows = [], [], []
    samples = {}

    g_sigma = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15], float)
    rng = np.random.default_rng(0)
    ng = 20000
    gx, gy = rng.normal(size=ng), rng.normal(size=ng)

    for (cfg, f, z), (interp, hoff) in scenarios.items():
        sc = f"{cfg}|f{f:g}|z{z:.3f}"
        # --- single probe per model ---
        for model in KEY_MODELS:
            arr = errs[err_key[model]]
            ex = arr[:, 0] * HAND_DIAG_MM
            ey = arr[:, 1] * HAND_DIAG_MM
            # true acupoint offset relative to probe centre = -error
            ux, uy = rotate_vectors(-ex, -ey)
            ret = eval_map(interp, ux, uy).ravel()
            samples[f"{sc}|{model}"] = ret.astype(np.float32)
            summary_rows.append(dict(
                scenario=sc, config=cfg, f_hz=f, z_mm=z, model=model,
                mean_ret=float(ret.mean()), median_ret=float(np.median(ret)),
                p25_ret=float(np.percentile(ret, 25)),
                frac_ge_0p5=float((ret >= 0.5).mean()),
                frac_ge_0p25=float((ret >= 0.25).mean()),
                frac_ge_0p1=float((ret >= 0.1).mean())))

            # --- array search strategies ---
            for aname, (n, pitch) in ARRAYS.items():
                offs = (np.arange(n) - (n - 1) / 2.0) * pitch
                best = np.zeros_like(ux)
                for ox in offs:
                    for oy in offs:
                        r = eval_map(interp, ux - ox, uy - oy)
                        best = np.maximum(best, r)
                b = best.ravel()
                array_rows.append(dict(
                    scenario=sc, config=cfg, f_hz=f, z_mm=z, model=model,
                    array=aname, pitch_mm=pitch,
                    frac_ge_0p5=float((b >= 0.5).mean()),
                    frac_ge_0p25=float((b >= 0.25).mean())))

        # --- Gaussian localization spec (isotropic, rotation-invariant) ---
        p50 = {}
        for sig in g_sigma:
            ex, ey = gx * sig, gy * sig
            ret = eval_map(interp, -ex, -ey).ravel()
            p50[sig] = float((ret >= 0.5).mean())
        sig80 = _sigma_for(g_sigma, p50, 0.80)
        sig95 = _sigma_for(g_sigma, p50, 0.95)
        # array 5x5 4mm with Gaussian sigma too (at 2mm reference)
        spec_rows.append(dict(scenario=sc, config=cfg, f_hz=f, z_mm=z,
                              hotspot_dx_mm=hoff[0], hotspot_dy_mm=hoff[1],
                              sigma80_mm=sig80, sigma95_mm=sig95,
                              **{f"p50_sig{s:g}": p50[s] for s in g_sigma}))

    pd.DataFrame(summary_rows).to_csv(OUT / "coupling_summary.csv", index=False)
    pd.DataFrame(array_rows).to_csv(OUT / "coupling_arrays.csv", index=False)
    pd.DataFrame(spec_rows).to_csv(OUT / "coupling_spec.csv", index=False)
    np.savez_compressed(OUT / "coupling_samples.npz", **samples)

    # ---- readable summary --------------------------------------------------
    df = pd.DataFrame(summary_rows)
    arr_df = pd.DataFrame(array_rows)
    sp = pd.DataFrame(spec_rows)
    md = ["# 视觉定位误差 × 阻抗信号保留 耦合分析", "",
          "约定：探头的“标称测量点”取其灵敏度热点（|M| 峰值位置，已从探头几何中心标定偏移，见表 spec），"
          "把标称测量点对准视觉预测点；真穴位相对标称点的偏移 = 预测误差的反向（毫米）；探头朝向与图像坐标随机（24 个旋转平均）。",
          "retention = 该位置的真实响应 / 视野内最大响应。成功判据 = retention ≥ 0.5（拿到最好信号的一半以上）。",
          f"换算假设：手框对角线 {HAND_DIAG_MM:.0f} mm；参考包含物：直径 2 mm、电导率 +30% 的球体。", ""]
    for cfg in ["A_tetrapolar", "B_vcv_remote"]:
        for f in [1000.0, 10000.0, 100000.0]:
            z = 1.475
            sub = df[(df.config == cfg) & (df.f_hz == f) & (df.z_mm == z)]
            if len(sub) == 0:
                continue
            md += [f"## {cfg} · f={f:g} Hz · 深度 {z} mm（真皮层）", "",
                   "| 模型 | 中位 retaining | 均值 | ≥50% 比例 | ≥25% 比例 |", "|---|---|---|---|---|"]
            for _, r in sub.iterrows():
                md.append(f"| {r['model']} | {r['median_ret']:.3f} | {r['mean_ret']:.3f} | "
                          f"{r['frac_ge_0p5']:.1%} | {r['frac_ge_0p25']:.1%} |")
            md.append("")
    md += ["## 阵列搜索（5×5，间距 3 mm / 4 mm）在 A_tetrapolar, 10 kHz, 1.475 mm 下的成功率", "",
           "| 模型 | 单点 ≥50% | 3×3@4mm | 3×3@6mm | 5×5@3mm | 5×5@4mm |", "|---|---|---|---|---|---|"]
    sub_arr = arr_df[(arr_df.config == "A_tetrapolar") & (arr_df.f_hz == 10000.0) & (arr_df.z_mm == 1.475)]
    for model in KEY_MODELS:
        s0 = df[(df.config == "A_tetrapolar") & (df.f_hz == 10000.0) & (df.z_mm == 1.475) &
                (df.model == model)]["frac_ge_0p5"].iloc[0]
        vals = [s0]
        for an in ARRAYS:
            r = sub_arr[(sub_arr.model == model) & (sub_arr.array == an)]
            vals.append(float(r["frac_ge_0p5"].iloc[0]) if len(r) else np.nan)
        md.append(f"| {model} | " + " | ".join(f"{v:.1%}" for v in vals) + " |")
    md += ["", "## 各向同性高斯定位误差下达到成功判据（≥50% retention）概率 80% / 95% 所需的 σ", "",
           "| 场景 | σ80 (mm) | σ95 (mm) | 热点相对几何中心 |", "|---|---|---|---|"]
    for _, r in sp.iterrows():
        if r["f_hz"] == 10000.0:
            md.append(f"| {r['scenario']} | {r['sigma80_mm']:.2f} | {r['sigma95_mm']:.2f} | hotspot=({r['hotspot_dx_mm']:.1f},{r['hotspot_dy_mm']:.1f}) mm |")
    (OUT / "coupling_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(df[(df.f_hz == 10000.0) & (df.z_mm == 1.475)][
        ["scenario", "model", "median_ret", "mean_ret", "frac_ge_0p5", "frac_ge_0p25"]].to_string(index=False))
    print()
    print(sub_arr.pivot_table(index="model", columns="array", values="frac_ge_0p5").to_string())
    print()
    print(sp[sp.f_hz == 10000.0][["scenario", "sigma80_mm", "sigma95_mm"]].to_string(index=False))


def _sigma_for(g, p, target):
    vals = np.array([p[s] for s in g])
    if vals.max() < target:
        return float("nan")
    # p decreases with sigma; interpolate
    return float(np.interp(target, vals[::-1], g[::-1]))


if __name__ == "__main__":
    main()
