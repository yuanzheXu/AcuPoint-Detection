"""Four-electrode probe forward simulation on a layered skin model.

Outputs (outputs/):
  skin_spectra.csv            layer complex conductivity vs frequency
  transfer_impedance.csv      Z0 magnitude/phase for each probe config & frequency
  depth_profiles.csv          inclusion response vs depth at the probe centre
  depth_summary.csv           key depth-profile numbers
  lateral_profiles.csv        absolute response along x / y through probe centre
  probe_maps.npz              2D lateral retention maps (for coupling.py)
  probe_map_summary.csv       hotspot / footprint numbers per scenario
  sensitivity_sweep.csv       robustness of key numbers to stratum-corneum scaling

Reference inclusion: sphere, diameter 2 mm, conductivity +30 % vs background
(i.e. "30 % lower impedance"); response = |delta Z / Z0| in percent.
A 2 mm sphere only fits in the tissue for centre depth >= 1 mm; shallower
values of the depth profile are reported but flagged (valid_sphere).
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label

from bis_forward import (CONFIGS, LayeredSolver, sensitivity_M, transfer_impedance)
from skin_model import default_stack, layer_sigma_table

warnings.filterwarnings("ignore")

OUT = Path(__file__).resolve().parents[1] / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

FREQS = [1e3, 3e3, 1e4, 3e4, 1e5]
MAP_FREQS = [1e3, 1e4, 1e5]
SPHERE_D = 2.0e-3
SPHERE_V = np.pi / 6.0 * SPHERE_D ** 3
CONTRAST = 0.3                       # +30 % conductivity
R_GRID = np.arange(0.2e-3, 45e-3, 0.1e-3)
Z_TARGETS = [0.5125e-3, 1.475e-3]    # depth samples (from the lookup grid)
ELECTRODE_R = 1.0e-3                 # circular electrode radius (uniform current density)


def z_index_near(solver: LayeredSolver, z_target: float) -> int:
    return int(np.argmin(np.abs(solver.zc - z_target)))


def response_pct(M: np.ndarray) -> np.ndarray:
    """|delta Z / Z0| in percent for the reference inclusion."""
    return np.abs(-CONTRAST * SPHERE_V * M) * 100.0


def main():
    t_start = time.time()
    stack = default_stack()
    sol = LayeredSolver(stack)

    tab = pd.DataFrame(layer_sigma_table(stack, FREQS))
    tab.to_csv(OUT / "skin_spectra.csv", index=False)

    z0_rows, prof_rows, depth_sum, lat_rows, map_sum = [], [], [], [], []
    maps = {}
    z_idx = {zt: z_index_near(sol, zt) for zt in Z_TARGETS}
    print("target depths -> actual grid depths (mm):",
          {round(k * 1e3, 4): round(float(sol.zc[v] * 1e3), 4) for k, v in z_idx.items()})

    for f in FREQS:
        t0 = time.time()
        lut = sol.compute_lookup(f, R_GRID, electrode_radius=ELECTRODE_R)
        print(f"lookup f={f:g} Hz: {time.time() - t0:.1f}s")

        for name, cfg in CONFIGS.items():
            Z0, Z0_rec = transfer_impedance(cfg, lut, sol.zc[0])
            z0_rows.append(dict(config=name, f_hz=f, Z0_abs_ohm=float(abs(Z0)),
                                Z0_phase_deg=float(np.degrees(np.angle(Z0))),
                                recip_rel_diff=float(abs(Z0 - Z0_rec) / abs(Z0))))

            # depth profile at probe centre
            zz = sol.zc[sol.zc <= 8e-3]
            pts = np.stack([np.full_like(zz, cfg.center), np.zeros_like(zz), zz], axis=1)
            rp = response_pct(sensitivity_M(pts, cfg, lut, sol, f, Z0))
            for z, r in zip(zz, rp):
                prof_rows.append(dict(config=name, f_hz=f, z_mm=z * 1e3, response_pct=float(r),
                                      valid_sphere=bool(z >= SPHERE_D / 2)))
            valid = zz >= SPHERE_D / 2
            depth_sum.append(dict(config=name, f_hz=f,
                                  resp_1p0mm_pct=float(np.interp(1.0e-3, zz, rp)),
                                  resp_1p5mm_pct=float(np.interp(1.5e-3, zz, rp)),
                                  resp_3p0mm_pct=float(np.interp(3.0e-3, zz, rp)),
                                  resp_5p0mm_pct=float(np.interp(5.0e-3, zz, rp)),
                                  depth_for_half_of_1mm_response_mm=float(
                                      _depth_half(zz[valid], rp[valid]))))

        if f in MAP_FREQS:
            for name, cfg in CONFIGS.items():
                Z0, _ = transfer_impedance(cfg, lut, sol.zc[0])
                for z_t, zi in z_idx.items():
                    z_act = sol.zc[zi]
                    # 1D profiles
                    off = np.arange(-20e-3, 20e-3 + 1e-9, 0.25e-3)
                    prof_cache = {}
                    for axis in ("x", "y"):
                        xs = cfg.center + off if axis == "x" else np.full_like(off, cfg.center)
                        ys = np.zeros_like(off) if axis == "x" else off
                        pts = np.stack([xs, ys, np.full_like(off, z_act)], axis=1)
                        rp = response_pct(sensitivity_M(pts, cfg, lut, sol, f, Z0))
                        prof_cache[axis] = rp
                        rmax = rp.max()
                        for o, r in zip(off, rp):
                            lat_rows.append(dict(config=name, f_hz=f, z_mm=z_act * 1e3, axis=axis,
                                                 offset_mm=o * 1e3, response_pct=float(r),
                                                 retention=float(r / rmax)))
                    # 2D map (relative to probe centre), peak-normalised retention
                    if name in ("A_tetrapolar", "B_vcv_remote"):
                        g = np.arange(-24e-3, 24e-3 + 1e-9, 0.5e-3)
                        DX, DY = np.meshgrid(g, g, indexing="xy")
                        pts = np.stack([cfg.center + DX.ravel(), DY.ravel(),
                                        np.full(DX.size, z_act)], axis=1)
                        rmap = response_pct(sensitivity_M(pts, cfg, lut, sol, f, Z0)).reshape(DX.shape)
                        r_center = float(prof_cache["x"][np.argmin(np.abs(off))])
                        peak = float(rmap.max())
                        ret = rmap / peak
                        key = f"{name}|f{f:g}|z{z_act * 1e3:.3f}".replace(".", "p")
                        maps[key + "_dx"] = DX
                        maps[key + "_dy"] = DY
                        maps[key + "_ret"] = ret
                        maps[key + "_resp"] = rmap
                        # hotspot location & 50 % footprint
                        ipk = np.unravel_index(np.argmax(rmap), rmap.shape)
                        xi = np.argmin(np.abs(g - DX[ipk]))
                        yi = np.argmin(np.abs(g - DY[ipk]))
                        # DX varies along columns (axis 1), DY along rows (axis 0)
                        wx = _half_width(g, ret[yi, :], 0.5)
                        wy = _half_width(g, ret[:, xi], 0.5)
                        area50 = float((ret >= 0.5).sum() * (g[1] - g[0]) ** 2 * 1e6)  # mm^2
                        n_lobes = int(label(ret >= 0.5, structure=np.ones((3, 3)))[1])
                        map_sum.append(dict(config=name, f_hz=f, z_mm=z_act * 1e3,
                                            peak_resp_pct=peak,
                                            center_resp_pct=r_center,
                                            center_retention=r_center / peak,
                                            hotspot_dx_mm=DX[ipk] * 1e3,
                                            hotspot_dy_mm=DY[ipk] * 1e3,
                                            footprint50_halfwidth_x_mm=wx * 1e3,
                                            footprint50_halfwidth_y_mm=wy * 1e3,
                                            area50_mm2=area50, n50_lobes=n_lobes))

    pd.DataFrame(z0_rows).to_csv(OUT / "transfer_impedance.csv", index=False)
    pd.DataFrame(prof_rows).to_csv(OUT / "depth_profiles.csv", index=False)
    pd.DataFrame(depth_sum).to_csv(OUT / "depth_summary.csv", index=False)
    pd.DataFrame(lat_rows).to_csv(OUT / "lateral_profiles.csv", index=False)
    pd.DataFrame(map_sum).to_csv(OUT / "probe_map_summary.csv", index=False)
    np.savez_compressed(OUT / "probe_maps.npz", **maps)

    # robustness sweep: stratum-corneum scaling x electrode radius
    sweep = []
    combos = [(0.1, 1.0), (1.0, 1.0), (10.0, 1.0), (1.0, 0.5), (1.0, 1.5)]
    for sc, er in combos:
        st = default_stack(sc_scale=sc)
        s2 = LayeredSolver(st)
        for f in (1e3, 1e4, 1e5):
            lut2 = s2.compute_lookup(f, R_GRID, electrode_radius=er * 1e-3)
            cfg = CONFIGS["A_tetrapolar"]
            Z0, _ = transfer_impedance(cfg, lut2, s2.zc[0])
            zt = s2.zc[z_index_near(s2, 1.475e-3)]
            M0 = sensitivity_M(np.array([[cfg.center, 0.0, zt]]), cfg, lut2, s2, f, Z0)[0]
            g = np.arange(-24e-3, 24e-3 + 1e-9, 0.5e-3)
            DX, DY = np.meshgrid(g, g, indexing="xy")
            pts = np.stack([cfg.center + DX.ravel(), DY.ravel(), np.full(DX.size, zt)], axis=1)
            rm = np.abs(sensitivity_M(pts, cfg, lut2, s2, f, Z0)).reshape(DX.shape)
            sweep.append(dict(sc_scale=sc, electrode_radius_mm=er, f_hz=f,
                              Z0_abs_ohm=float(abs(Z0)),
                              Z0_phase_deg=float(np.degrees(np.angle(Z0))),
                              center_resp_pct=float(response_pct(M0)),
                              peak_resp_pct=float(response_pct(rm.max())),
                              area50_mm2=float((rm >= 0.5 * rm.max()).sum() * (g[1] - g[0]) ** 2 * 1e6)))
    pd.DataFrame(sweep).to_csv(OUT / "sensitivity_sweep.csv", index=False)

    print("\nDepth summary:")
    print(pd.DataFrame(depth_sum).to_string(index=False))
    print("\nMap summary:")
    print(pd.DataFrame(map_sum).to_string(index=False))
    print(f"\ndone in {time.time() - t_start:.1f}s")


def luts_lookup(lut):
    return lut


def _depth_half(zz, rp):
    """Deepest depth (mm) at which response is still >= half of its 1 mm value."""
    half = 0.5 * np.interp(1.0e-3, zz, rp)
    below = np.where(rp < half)[0]
    if len(below) == 0:
        return float(zz[-1] * 1e3)
    return float(zz[below[0]] * 1e3)


def _half_width(g, ret, level):
    """Half of the contiguous width around the maximum where ret >= level."""
    ipk = int(np.argmax(ret))
    i0 = ipk
    while i0 > 0 and ret[i0 - 1] >= level:
        i0 -= 1
    i1 = ipk
    while i1 < len(ret) - 1 and ret[i1 + 1] >= level:
        i1 += 1
    return 0.5 * (g[i1] - g[i0])


if __name__ == "__main__":
    main()
