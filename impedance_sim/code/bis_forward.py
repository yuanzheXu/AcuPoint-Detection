"""Layered half-space Green's function and tetrapolar sensitivity (Born/reciprocity).

Physics
-------
Surface point current source on a horizontally layered medium with complex
conductivities sigma*(omega). In the 2D Hankel domain the potential satisfies
    d/dz(sigma dPhi/dz) - sigma k^2 Phi = 0,   surface flux = I.
The solution is exact for piecewise-constant layers (stable downward propagation
with the reflection coefficient). The large-k asymptotic (homogeneous top layer)
is subtracted analytically; the analytic part is the half-space potential
    I / (2 pi sigma_top sqrt(r^2 + z^2)).
The remaining k-integral converges exponentially and is evaluated on a uniform
k grid with J0/J1 weights.

Sensitivity: for a conductivity perturbation delta_sigma in a small volume V at
position r, the first-order change of the transfer impedance Z is
    delta_Z = - integral_V delta_sigma (grad u . grad v) dV
where u and v are the unit-current potential fields of the current and voltage
electrode pairs (reciprocity / lead-field form). All quantities are complex.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import j0, j1

from skin_model import Layer, cole_cole_sigma

TWO_PI = 2.0 * np.pi


def build_depth_grid(z_max: float = 0.02):
    """Non-uniform lookup depths (metres): fine near the surface."""
    segs = [(0.0, 2e-4, 5e-6), (2e-4, 6e-4, 25e-6), (6e-4, 2e-3, 50e-6),
            (2e-3, 8e-3, 100e-6), (8e-3, z_max, 500e-6)]
    z = []
    for lo, hi, step in segs:
        n = int(round((hi - lo) / step))
        z.append(lo + (np.arange(n) + 0.5) * step)
    z = np.concatenate(z)
    z = z[z < z_max]
    return z


@dataclass
class ProbeConfig:
    name: str
    current: list          # [(x_m, sign), ...]; a single entry means return at infinity
    voltage: list          # [(x_m, +1), (x_m, -1)]
    center: float          # probe reference point, m
    label: str = ""


CONFIGS = {
    "A_tetrapolar": ProbeConfig(
        name="A_tetrapolar",
        current=[(-12e-3, +1.0), (12e-3, -1.0)],
        voltage=[(-4e-3, +1.0), (4e-3, -1.0)],
        center=0.0,
        label="symmetric tetrapolar C-V-V-C (x = -12, -4, +4, +12 mm)"),
    "B_vcv_remote": ProbeConfig(
        name="B_vcv_remote",
        current=[(0.0, +1.0)],                       # return electrode at infinity (wrist)
        voltage=[(-8e-3, +1.0), (12e-3, -1.0)],      # V-C-V spacings 8 / 12 mm
        center=2e-3,
        label="V-C-V with remote current return (V at -8/+12 mm, C at 0)"),
    "C_tight": ProbeConfig(
        name="C_tight",
        current=[(-6e-3, +1.0), (6e-3, -1.0)],
        voltage=[(-2e-3, +1.0), (2e-3, -1.0)],
        center=0.0,
        label="tight symmetric tetrapolar C-V-V-C (x = -6, -2, +2, +6 mm)"),
}


class LayeredSolver:
    def __init__(self, layers: list[Layer], dk: float = 20.0, nk: int = 10000,
                 z_depth=None):
        self.layers = layers
        self.zc = build_depth_grid() if z_depth is None else np.asarray(z_depth)
        # z-bounds of layers
        bounds = [0.0]
        for L in layers:
            if L.thickness is not None:
                bounds.append(bounds[-1] + L.thickness)
        self.layer_bounds = np.array(bounds)          # n_finite+1 entries
        self.dk = dk
        self.k = (np.arange(nk) + 0.5) * dk
        self._hankel_cache = {}

    # -- conductivities ------------------------------------------------------
    def layer_sigmas(self, f_hz):
        return np.array([cole_cole_sigma(f_hz, L) for L in self.layers])

    def layer_index_at(self, z):
        z = np.asarray(z, float)
        idx = np.searchsorted(self.layer_bounds, z, side="right") - 1
        return np.clip(idx, 0, len(self.layers) - 1)

    def sigma_at_z(self, f_hz, z):
        return self.layer_sigmas(f_hz)[self.layer_index_at(z)]

    # -- exact Fourier-domain solve at depths z_out --------------------------
    def solve_fourier(self, f_hz, z_out=None):
        """Return Phi(k, z) and dPhi/dz(k, z) for unit surface current."""
        z_out = self.zc if z_out is None else np.asarray(z_out, float)
        k = self.k
        K = len(k)
        sig = self.layer_sigmas(f_hz)
        nl = len(self.layers)
        # bottom-up input admittance at the top of each layer
        Y = sig[-1] * k
        Y_top = [None] * nl
        Y_top[-1] = Y
        for m in range(nl - 2, -1, -1):
            d = self.layers[m].thickness
            s = sig[m]
            th = np.tanh(k * d)
            Y = (Y + s * k * th) / (1.0 + (Y / (s * k)) * th)
            Y_top[m] = Y
        Phi_out = np.zeros((len(z_out), K), complex)
        D_out = np.zeros((len(z_out), K), complex)
        # state at the top of the current layer
        Phi_t = np.full(K, 1.0 / Y_top[0], complex)
        J_t = np.ones(K, complex)
        z_top = 0.0
        for m, L in enumerate(self.layers):
            z_bot = np.inf if L.thickness is None else z_top + L.thickness
            sel = np.where((z_out >= z_top - 1e-15) & (z_out < z_bot))[0]
            s_layer = sig[m]
            kk = k[None, :]
            # reflection ratio q = B/A at the top of the layer
            with np.errstate(all="ignore"):
                t = J_t / (s_layer * k * Phi_t)
                q = (1.0 - t) / (1.0 + t)
            # Phi_t underflowed (field negligible at this k): zero output, q=0
            q = np.where(np.isfinite(q) & (np.abs(1.0 + q) > 1e-15), q, 0.0)
            Phi_t = np.where(np.isfinite(Phi_t), Phi_t, 0.0)
            J_t = np.where(np.isfinite(J_t), J_t, 0.0)
            if len(sel):
                ss = (z_out[sel] - z_top)[:, None]      # (n,1)
                e1 = np.exp(-kk * ss)
                # q * exp(2 k s), bounded in magnitude by 1 in a passive stack
                qe2 = np.zeros((len(sel), K), complex)
                if np.ndim(q) == 0:
                    q_arr = np.full(K, q, complex)
                else:
                    q_arr = q
                nz = np.abs(q_arr) > 0
                if np.any(nz):
                    logq = np.log(q_arr[nz])
                    ex = logq[None, :] + 2.0 * ss * k[nz][None, :]
                    # passive stack: |q exp(2ks)| <= 1; clip numerical noise
                    ex = np.minimum(ex.real, 0.0) + 1j * ex.imag
                    qe2[:, nz] = np.exp(ex)
                denom = 1.0 + q_arr[None, :]
                Phi_out[sel] = Phi_t[None, :] * e1 * (1.0 + qe2) / denom
                J_out = s_layer * k[None, :] * Phi_t[None, :] * e1 * (1.0 - qe2) / denom
                D_out[sel] = -J_out / s_layer
            if L.thickness is None:
                break
            # propagate state to the bottom of the layer (s = d)
            d = L.thickness
            e1 = np.exp(-k * d)
            qe2 = np.zeros(K, complex)
            nz = np.abs(q) > 0
            if np.any(nz):
                ex = np.log(q[nz]) + 2.0 * k[nz] * d
                ex = np.minimum(ex.real, 0.0) + 1j * ex.imag
                qe2[nz] = np.exp(ex)
            denom = 1.0 + q
            Phi_b = Phi_t * e1 * (1.0 + qe2) / denom
            J_b = s_layer * k * Phi_t * e1 * (1.0 - qe2) / denom
            Phi_t, J_t = Phi_b, J_b
            z_top = z_bot
        return Phi_out.T, D_out.T          # (K, Nz)

    # -- Hankel inversion -> lookup(r, z) ------------------------------------
    def _hankel(self, r_grid):
        key = (len(r_grid), float(r_grid[0]), float(r_grid[-1]))
        if key not in self._hankel_cache:
            kr = np.outer(self.k, r_grid)
            self._hankel_cache[key] = (j0(kr), j1(kr))
        return self._hankel_cache[key]

    def compute_lookup(self, f_hz, r_grid, electrode_radius=None):
        """Complex source fields (unit current) on lookup grid (Nr, Nz).

        electrode_radius=None -> point electrode.  Otherwise a circular electrode
        of that radius with uniform current density: its Hankel filter is
        F(k) = 2 J1(k a)/(k a).  The filtered field evaluated at a point equals
        the disc-averaged point-source potential.
        """
        sig = self.layer_sigmas(f_hz)
        sigma0 = sig[0]
        Phi, D = self.solve_fourier(f_hz)
        k = self.k
        zc = self.zc
        ekz = np.exp(-np.outer(k, zc))
        Phi_an = ekz / (sigma0 * k[:, None])
        D_an = -ekz / sigma0
        dPhi = Phi - Phi_an
        dD = D - D_an
        if electrode_radius is None:
            Fk = np.ones_like(k)
        else:
            ka = k * electrode_radius
            Fk = 2.0 * j1(ka) / ka
        w = k * self.dk * Fk
        J0m, J1m = self._hankel(r_grid)
        J0T, J1T = J0m.T, J1m.T
        with np.errstate(all="ignore"):
            lut_phi = (J0T * w) @ dPhi / TWO_PI
            lut_dz = (J0T * w) @ dD / TWO_PI
            lut_dr = -((J1T * (w * k)) @ dPhi) / TWO_PI
            # filtered half-space asymptotic (numerical on the same k grid)
            wk0 = self.dk * Fk
            lut_phi = lut_phi + ((J0T * wk0) @ ekz) / (TWO_PI * sigma0)
            lut_dz = lut_dz - ((J0T * (wk0 * k)) @ ekz) / (TWO_PI * sigma0)
            lut_dr = lut_dr - ((J1T * (wk0 * k)) @ ekz) / (TWO_PI * sigma0)
        return dict(phi=lut_phi, dr=lut_dr, dz=lut_dz, zc=zc, r=r_grid, sigma_top=sigma0,
                    electrode_radius=electrode_radius)


# ----------------------------------------------------------------------------
# lookup interpolation and configuration fields
# ----------------------------------------------------------------------------
def interp_lut(lut: dict, r, z, key="phi"):
    """Bilinear interpolation of a lookup array (Nr, Nz) at radii r, depths z."""
    arr = lut[key]
    r_grid = lut["r"]
    zc = lut["zc"]
    r = np.clip(r, r_grid[0], r_grid[-1] - 1e-12)
    dr = r_grid[1] - r_grid[0]
    fr = (r - r_grid[0]) / dr
    ir = np.clip(np.floor(fr).astype(int), 0, len(r_grid) - 2)
    wr = fr - ir
    z = np.clip(z, zc[0], zc[-1] - 1e-15)
    iz = np.clip(np.searchsorted(zc, z) - 1, 0, len(zc) - 2)
    fz = np.clip((z - zc[iz]) / (zc[iz + 1] - zc[iz]), 0.0, 1.0)
    if np.ndim(r) == 0 and np.ndim(z) == 0:
        v00 = arr[ir, iz]; v01 = arr[ir, iz + 1]
        v10 = arr[ir + 1, iz]; v11 = arr[ir + 1, iz + 1]
        return (1 - wr) * ((1 - fz) * v00 + fz * v01) + wr * ((1 - fz) * v10 + fz * v11)
    r_arr, z_arr = np.broadcast_arrays(r, z)
    ir = np.broadcast_to(ir, r_arr.shape)
    wr = np.broadcast_to(wr, r_arr.shape)
    iz = np.broadcast_to(iz, r_arr.shape)
    fz = np.broadcast_to(fz, r_arr.shape)
    v00 = arr[ir, iz]; v01 = arr[ir, iz + 1]
    v10 = arr[ir + 1, iz]; v11 = arr[ir + 1, iz + 1]
    return (1 - wr) * ((1 - fz) * v00 + fz * v01) + wr * ((1 - fz) * v10 + fz * v11)


def eval_field(points: np.ndarray, pattern, lut: dict):
    """Potential and gradient of a source pattern at points (N,3) [x,y,z] metres."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    u = np.zeros(len(points), complex)
    gx = np.zeros(len(points), complex)
    gy = np.zeros(len(points), complex)
    gz = np.zeros(len(points), complex)
    for xe, s in pattern:
        dx = x - xe
        dy = y
        r = np.hypot(dx, dy)
        p = interp_lut(lut, r, z, "phi")
        pr = interp_lut(lut, r, z, "dr")
        pz = interp_lut(lut, r, z, "dz")
        u += s * p
        safe = np.where(r > 1e-9, r, 1.0)
        gx += s * pr * dx / safe
        gy += s * pr * dy / safe
        gz += s * pz
    return u, np.stack([gx, gy, gz], axis=-1)


def transfer_impedance(cfg: ProbeConfig, lut: dict, z_surf: float):
    """Z0 = V/I and its reciprocal computation (should agree)."""
    pts = np.array([[x, 0.0, z_surf] for x, _ in cfg.voltage])
    signs = np.array([s for _, s in cfg.voltage])
    u, _ = eval_field(pts, cfg.current, lut)
    Z0_u = np.sum(signs * u)
    pts2 = np.array([[x, 0.0, z_surf] for x, _ in cfg.current])
    v, _ = eval_field(pts2, cfg.voltage, lut)
    Z0_v = np.sum([s * vv for (_, s), vv in zip(cfg.current, v)])
    return Z0_u, Z0_v


def sensitivity_M(points: np.ndarray, cfg: ProbeConfig, lut: dict, solver: LayeredSolver,
                  f_hz: float, Z0: complex):
    """M(r) = sigma*(z) * grad(u).grad(v) / Z0  [1/m^3].

    delta_Z / Z0 = - sigma_contrast * V_inclusion * M  for a small inclusion,
    where sigma_contrast is the fractional conductivity increase (c > 0 means
    more conductive = lower impedance).
    """
    _, gu = eval_field(points, cfg.current, lut)
    _, gv = eval_field(points, cfg.voltage, lut)
    dot = np.sum(gu * gv, axis=-1)
    sig = solver.sigma_at_z(f_hz, points[:, 2])
    return sig * dot / Z0
