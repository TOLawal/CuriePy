"""Windowing and radially averaged amplitude spectrum (RAAS)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .io import Grid


@dataclass
class Window:
    name: str
    xc: float                 # centre x (km)
    yc: float                 # centre y (km)
    size: float               # side length (km)
    i0: int = 0               # first row in the grid
    j0: int = 0               # first column in the grid
    n: int = 0                # samples per side
    coverage: float = 1.0
    data: np.ndarray | None = field(default=None, repr=False)


def make_windows(g: Grid, size_km: float, step_km: float, min_coverage=1.0):
    """Square windows of ``size_km`` whose centres are ``step_km`` apart.

    Only windows lying completely inside the grid with at least ``min_coverage``
    of valid (non-NaN) samples are kept.  (50 % overlap: step = size / 2.)
    """
    if abs(g.dx - g.dy) > 1e-6 * g.dx:
        raise ValueError("The grid must have equal x and y spacing.")
    n = int(round(size_km / g.dx))
    n -= n % 2                                   # even number of samples
    s = max(1, int(round(step_km / g.dx)))
    wins = []
    count = 0
    for i0 in range(0, g.ny - n + 1, s):
        for j0 in range(0, g.nx - n + 1, s):
            sub = g.z[i0:i0 + n, j0:j0 + n]
            cov = np.isfinite(sub).mean()
            if cov < min_coverage:
                continue
            count += 1
            xc = g.x0 + g.dx * (j0 + (n - 1) / 2)
            yc = g.y0 + g.dy * (i0 + (n - 1) / 2)
            wins.append(Window(f"W{count:03d}", xc, yc, n * g.dx, i0, j0, n, cov, sub.copy()))
    return wins


def detrend_plane(z):
    """Remove the best-fitting first-order (planar) trend."""
    ny, nx = z.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    m = np.isfinite(z)
    A = np.c_[xx[m], yy[m], np.ones(m.sum())]
    c, *_ = np.linalg.lstsq(A, z[m], rcond=None)
    out = z - (c[0] * xx + c[1] * yy + c[2])
    out[~m] = 0.0
    return out


def taper2d(n, kind="none", alpha=0.1):
    if kind == "none":
        return np.ones((n, n))
    if kind == "hann":
        w = np.hanning(n)
    elif kind == "tukey":
        from scipy.signal.windows import tukey
        w = tukey(n, alpha)
    else:
        raise ValueError(kind)
    return np.outer(w, w)


@dataclass
class Spectrum:
    k: np.ndarray        # radial wavenumber (rad/km), bin centres, k > 0
    lnA: np.ndarray      # ln of radially averaged amplitude spectrum
    sd: np.ndarray       # standard deviation of ln|F| within each ring
    count: np.ndarray    # number of Fourier coefficients in each ring
    ci95: np.ndarray | None = None   # 95 % confidence half-width of lnA (MAGCPD style)


def raas_magcpd(z, dx, detrend=True, ci_max=1.0):
    """Radially averaged amplitude spectrum computed exactly as in MAGCPD v2
    (Carrillo-de la Cruz et al. 2020): the mean of ln|F| over integer rings of
    the (even-sized) FFT, amplitude 2|F|/(nx ny), 95 % confidence interval
    1.96 sd/sqrt(n), and rings with a confidence interval above ``ci_max``
    discarded.  Returned k is in rad/km (= 2 pi x MAGCPD's cycles/km)."""
    z = np.asarray(z, float)
    a = detrend_plane(z) if detrend else z - np.nanmean(z)
    ny, nx = a.shape
    N = max(nx, ny) + (max(nx, ny) % 2)
    F = np.fft.fftshift(np.fft.fft2(a, (N, N)))
    EA = 2 * np.abs(F) / (ny * nx)
    n = np.arange(-N // 2, N // 2)
    NX, NY = np.meshgrid(n, n)
    rho = np.rint(np.hypot(NX, NY)).astype(int)
    with np.errstate(divide="ignore"):
        L = np.log(EA)
    Pf, CF, cnt = [], [], []
    for r in range(0, N // 2 + 1):
        v = L[rho == r]
        v = v[np.isfinite(v)]
        Pf.append(v.mean() if v.size else np.nan)
        CF.append(1.96 * v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else np.nan)
        cnt.append(v.size)
    w = np.arange(0, N // 2 + 1) / (N * dx)          # cycles/km
    Pf, CF, cnt = np.array(Pf)[1:], np.array(CF)[1:], np.array(cnt)[1:]
    w = w[1:]
    keep = CF <= ci_max
    return Spectrum(2 * np.pi * w[keep], Pf[keep], np.zeros(keep.sum()), cnt[keep], CF[keep])


def mirror(z):
    """Even-symmetric extension to 2N x 2N, which removes the edge discontinuities
    that otherwise leak power into the lowest wavenumbers."""
    top = np.hstack([z, z[:, ::-1]])
    return np.vstack([top, top[::-1]])


def raas(z, dx, detrend=True, taper="none", alpha=0.1, extend="none"):
    """Radially averaged amplitude spectrum of a square window.

    Wavenumber is in rad/km (k = 2*pi / wavelength), so depths follow directly
    from the slopes of ln A versus k.  ``extend='mirror'`` reflects the window
    to 2N x 2N before the FFT (rings keep the width 2*pi/(N dx)).
    """
    z = np.asarray(z, float)
    if z.shape[0] != z.shape[1]:
        raise ValueError("Window must be square")
    n = z.shape[0]
    zz = detrend_plane(z) if detrend else np.nan_to_num(z - np.nanmean(z))
    zz = zz * taper2d(n, taper, alpha)
    if extend == "mirror":
        zz = mirror(zz)
    F = np.fft.fft2(zz) * dx * dx
    n0, n = n, zz.shape[0]
    amp = np.abs(F)
    kx = 2 * np.pi * np.fft.fftfreq(n, dx)
    KX, KY = np.meshgrid(kx, kx)
    K = np.hypot(KX, KY)
    dk = 2 * np.pi / (n0 * dx)                         # ring width set by the window size
    idx = np.rint(K / dk).astype(int)                  # ring number
    nr = n0 // 2
    k, lnA, sd, cnt = [], [], [], []
    with np.errstate(divide="ignore"):
        la = np.log(amp)
    for r in range(1, nr + 1):
        m = (idx == r) & np.isfinite(la)
        if m.sum() == 0:
            continue
        p = amp[m] ** 2
        k.append(K[m].mean())
        lnA.append(0.5 * np.log(p.mean()))             # sqrt of mean power
        sd.append(la[m].std())
        cnt.append(m.sum())
    return Spectrum(np.array(k), np.array(lnA), np.array(sd), np.array(cnt))
