"""Synthetic magnetic anomalies with known source depths, for testing.

The anomaly of a horizontal layer (top Zt, bottom Zb) with a random
magnetisation, vertical magnetisation and vertical field (reduced to pole),
is built in the Fourier domain (Blakely 1995):

    F(k) = 2 pi Cm M(k) exp(-k Zt) (1 - exp(-k (Zb - Zt)))

M(k) is white Gaussian noise scaled by k^(-(beta-1)/2), so beta = 1 gives a
random, uncorrelated magnetisation and beta > 1 a 2-D fractal one
(Pilkington & Todoeschuck 1993; Li et al. 2013).
"""
from __future__ import annotations

import numpy as np

from .io import Grid


def layer_anomaly(n=512, dx=1.0, Zt=1.0, Zb=20.0, beta=1.0, noise=0.0, seed=0, Mstd=1.0):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n, n)) * Mstd
    M = np.fft.fft2(m)
    k1 = 2 * np.pi * np.fft.fftfreq(n, dx)
    KX, KY = np.meshgrid(k1, k1)
    K = np.hypot(KX, KY)
    Ks = np.where(K == 0, k1[1], K)
    filt = 2 * np.pi * np.exp(-Ks * Zt) * (1 - np.exp(-Ks * (Zb - Zt))) * Ks ** (-(beta - 1) / 2)
    filt[K == 0] = 0.0
    z = np.real(np.fft.ifft2(M * filt))
    z *= 100.0 / z.std()                                   # scale to ~100 nT
    if noise > 0:
        z += rng.standard_normal(z.shape) * noise * z.std()
    return Grid(z, 0.0, 0.0, dx, dx, f"synthetic_Zt{Zt}_Zb{Zb}_beta{beta}")
