"""Multilayer skin dielectric model (Cole-Cole) for 1 kHz - 100 kHz.

Parameter values are illustrative magnitudes inspired by published skin/tissue
dielectric data (Gabriel et al. 1996, Phys. Med. Biol. 41:2231-2249; IT'IS
database). They are NOT fitted to a specific subject or measurement setup; the
simulation conclusions are about spatial sensitivity scaling, which is robust
to ±3x changes of the stratum-corneum dispersion (see sweep in probe_sim.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS0 = 8.8541878128e-12


@dataclass
class Layer:
    name: str
    thickness: float | None          # metres; None = half-space
    eps_inf: float
    terms: list = field(default_factory=list)  # list of (delta_eps, tau_s, alpha)
    sigma_i: float = 0.0             # ionic (DC) conductivity, S/m


def cole_cole_sigma(freq_hz, layer: Layer):
    """Complex conductivity sigma*(w) = sigma_i + j w eps0 eps_r*(w)."""
    w = 2.0 * np.pi * np.asarray(freq_hz, float)
    eps = layer.eps_inf + 0.0j if np.isscalar(w) else np.full_like(w, layer.eps_inf, dtype=complex)
    for de, tau, alpha in layer.terms:
        eps = eps + de / (1.0 + (1j * w * tau) ** (1.0 - alpha))
    return layer.sigma_i + 1j * w * EPS0 * eps


def default_stack(sc_scale: float = 1.0) -> list[Layer]:
    """Four-layer stack: stratum corneum / viable skin / fat / muscle.

    sc_scale multiplies the stratum-corneum polarisation strength (delta_eps of
    the SC term), used for the robustness sweep.
    """
    return [
        Layer("stratum corneum", 20e-6, eps_inf=30.0,
              terms=[(5.0e3 * sc_scale, 5.0e-5, 0.25)], sigma_i=1.0e-5),
        Layer("viable skin", 1.5e-3, eps_inf=4.0,
              terms=[(2.0e4, 1.0e-5, 0.2)], sigma_i=0.02),
        Layer("subcutaneous fat", 5.0e-3, eps_inf=5.0,
              terms=[(5.0e2, 1.0e-5, 0.2)], sigma_i=0.02),
        Layer("muscle", None, eps_inf=10.0,
              terms=[(2.0e5, 1.0e-5, 0.15)], sigma_i=0.2),
    ]


def layer_sigma_table(layers, freqs):
    rows = []
    for L in layers:
        for f in freqs:
            s = cole_cole_sigma(f, L)
            rows.append(dict(layer=L.name, f_hz=f, sigma_re=float(np.real(s)),
                             sigma_im=float(np.imag(s)), abs_sigma=float(abs(s)),
                             rho_abs=float(1.0 / abs(s))))
    return rows
