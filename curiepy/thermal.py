"""Geothermal gradient, surface heat flow and 1-D steady-state geotherm.

Units: depths in km, lambda in W m^-1 K^-1, H0 in micro-W m^-3, hr in km,
heat flow returned in mW m^-2, temperatures in deg C.
"""
from __future__ import annotations

import numpy as np


def gradient(Zb, Tc=580.0, T0=25.0):
    """Mean gradient (deg C/km) between the surface and the Curie depth."""
    return (Tc - T0) / Zb


def heat_flow(Zb, Tc=580.0, T0=25.0, lam=2.5, H0=0.0, hr=10.0):
    """Surface heat flow (mW/m^2) with exponentially decreasing radiogenic heat
    production H(z) = H0 exp(-z/hr) (Turcotte & Schubert 2002; Martos et al. 2017):

        qs = lam (Tc - T0)/Zb + H0 hr - H0 hr^2/Zb (1 - exp(-Zb/hr))

    With H0 = 0 this reduces to Fourier's law, qs = lam (Tc - T0)/Zb.
    """
    Zb_m, hr_m, H = Zb * 1e3, hr * 1e3, H0 * 1e-6
    q = lam * (Tc - T0) / Zb_m
    if H0 > 0:
        q += H * hr_m - H * hr_m ** 2 / Zb_m * (1 - np.exp(-Zb_m / hr_m))
    return q * 1e3


def geotherm(z_km, qs, T0=25.0, lam=2.5, H0=0.0, hr=10.0):
    """T(z) = T0 + qs z/lam + H0 hr (hr - z)/lam - H0 hr^2 exp(-z/hr)/lam"""
    z, hr_m, H, q = np.asarray(z_km) * 1e3, hr * 1e3, H0 * 1e-6, qs * 1e-3
    T = T0 + q * z / lam
    if H0 > 0:
        T += H * hr_m * (hr_m - z) / lam - H * hr_m ** 2 * np.exp(-z / hr_m) / lam
    return T


def propagate(Zb, dZb, Tc=580.0, T0=25.0, lam=2.5, H0=0.0, hr=10.0):
    """Gradient and heat flow with first-order uncertainties from dZb."""
    G = gradient(Zb, Tc, T0)
    q = heat_flow(Zb, Tc, T0, lam, H0, hr)
    h = 1e-4 * Zb
    dq = abs(heat_flow(Zb + h, Tc, T0, lam, H0, hr) - heat_flow(Zb - h, Tc, T0, lam, H0, hr)) / (2 * h) * dZb
    return G, G * dZb / Zb, q, dq
