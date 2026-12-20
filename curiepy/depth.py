"""Depth to the top, centroid and bottom of magnetic sources.

Implemented methods (k in rad/km throughout):

* Centroid method, random magnetisation (Okubo et al. 1985; Tanaka et al. 1999)
      ln A(k)       ~ C - k Zt          (high wavenumbers)
      ln[A(k)/k]    ~ D - k Z0          (low wavenumbers)
      Zb = 2 Z0 - Zt
* Modified centroid method for a fractal magnetisation (Li et al. 2013;
  Bansal et al. 2011): the spectrum is first corrected by + (beta-1)/2 ln k,
  then the same straight-line fits are made.  beta = 1 reduces to the
  random model.
* Forward model of the RAAS (Li et al. 2013, Eq. 11 of Carrillo-de la Cruz
  et al. 2020) and its RMS misfit R; optional least-squares fit of Zt, Zb.
* Uncertainty: from the regression standard error of each slope, or from
  sigma_r/(k2-k1) (Okubo & Matsunaga 1994); dZb = sqrt((2 dZ0)^2 + dZt^2).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


def fractal_correct(k, lnA, beta):
    return lnA + 0.5 * (beta - 1.0) * np.log(k)


def linfit(x, y):
    """Least-squares line with slope standard error and residual SD."""
    n = len(x)
    A = np.c_[x, np.ones(n)]
    (s, c), *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - (s * x + c)
    ss_res = float(res @ res)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    dof = max(n - 2, 1)
    sig = np.sqrt(ss_res / dof)
    se = sig / np.sqrt(((x - x.mean()) ** 2).sum())
    return s, c, r2, se, sig


@dataclass
class DepthResult:
    beta: float
    z0_kmin: float
    z0_kmax: float
    zt_kmin: float
    zt_kmax: float
    n_z0: int
    n_zt: int
    Z0: float
    Zt: float
    Zb: float
    dZ0: float
    dZt: float
    dZb: float
    R2_Z0: float
    R2_Zt: float
    slope_Z0: float
    icpt_Z0: float
    slope_Zt: float
    icpt_Zt: float

    def as_dict(self):
        return asdict(self)


def centroid_depths(k, lnA, z0_range, zt_range, beta=1.0, error="slope_se", altitude=0.0):
    """Fit the two straight lines and return a :class:`DepthResult`.

    ``z0_range`` / ``zt_range`` are (kmin, kmax) in rad/km (inclusive).
    ``error`` = 'slope_se' (regression standard error), 'okubo' (sigma/(k2-k1),
    sigma with n-2 degrees of freedom) or 'magcpd' (as 'okubo' but sigma with n,
    exactly as MAGCPD).  ``altitude`` (km) is the survey height above ground; it
    is subtracted from Zt, Z0 and Zb, as in MAGCPD, so depths are below ground.
    """
    lc = fractal_correct(k, lnA, beta)
    y0 = lc - np.log(k)
    a = (k >= z0_range[0]) & (k <= z0_range[1])
    b = (k >= zt_range[0]) & (k <= zt_range[1])
    if a.sum() < 3 or b.sum() < 3:
        raise ValueError("Each fitting range must contain at least 3 spectral points.")
    s0, c0, r0, se0, sg0 = linfit(k[a], y0[a])
    st, ct, rt, set_, sgt = linfit(k[b], lc[b])
    Z0, Zt = -s0, -st
    if error in ("okubo", "magcpd"):
        if error == "magcpd":                      # MAGCPD: sd = sqrt(sum(res^2)/n)
            sg0 *= np.sqrt(max(a.sum() - 2, 1) / a.sum())
            sgt *= np.sqrt(max(b.sum() - 2, 1) / b.sum())
        dZ0 = sg0 / (k[a].max() - k[a].min())
        dZt = sgt / (k[b].max() - k[b].min())
    else:
        dZ0, dZt = se0, set_
    Zb = 2 * Z0 - Zt
    dZb = float(np.hypot(2 * dZ0, dZt))
    Z0, Zt, Zb = Z0 - altitude, Zt - altitude, Zb - altitude
    return DepthResult(beta, float(k[a].min()), float(k[a].max()), float(k[b].min()), float(k[b].max()),
                       int(a.sum()), int(b.sum()), float(Z0), float(Zt), float(Zb), float(dZ0), float(dZt),
                       dZb, float(r0), float(rt), float(s0), float(c0), float(st), float(ct))


# ------------------------------------------------------------------ automatic picking
def _best_segment(k, y, lo, hi, nmin, r2_target):
    idx = np.where((k >= lo) & (k <= hi))[0]
    best = None
    for i in range(len(idx)):
        for j in range(i + nmin - 1, len(idx)):
            sl = idx[i:j + 1]
            s, c, r2, *_ = linfit(k[sl], y[sl])
            if s >= 0:
                continue
            n = len(sl)
            # prefer the longest segment that reaches the R^2 target, else the best R^2
            key = (r2 >= r2_target, n if r2 >= r2_target else 0, r2)
            if best is None or key > best[0]:
                best = (key, (k[sl[0]], k[sl[-1]]))
    return None if best is None else best[1]


def auto_pick(k, lnA, beta=1.0, z0_bounds=None, zt_bounds=None,
              nmin0=3, nmint=5, r2_target=0.95):
    """Choose fitting ranges automatically inside the given bounds (rad/km).

    Default bounds: the first five estimates for Z0, and from the ninth estimate
    to 2.5 rad/km for Zt.  Within each bound, the longest contiguous segment with R^2 >= r2_target and a
    negative slope is chosen (if none reaches the target, the highest R^2).
    The user should always inspect and, if needed, adjust the result.
    """
    if z0_bounds is None:                      # first five spectral estimates
        z0_bounds = (0.0, k[min(4, len(k) - 1)] * 1.001)
    if zt_bounds is None:                      # middle of the spectrum, away from the low-k peak
        zt_bounds = (k[min(8, len(k) - 1)], min(k.max(), 2.5))
    lc = fractal_correct(k, lnA, beta)
    z0 = _best_segment(k, lc - np.log(k), *z0_bounds, nmin0, r2_target)
    zt = _best_segment(k, lc, *zt_bounds, nmint, r2_target)
    if z0 is None or zt is None:
        raise ValueError("Automatic picking failed: widen the wavenumber bounds.")
    return z0, zt


# ------------------------------------------------------------------ forward model
def model_lnA(k, Zt, Zb, beta=1.0, E=0.0):
    """ln A(k) = E - k Zt - (beta-1)/2 ln k + ln(1 - exp(-k (Zb - Zt)))   (Li et al. 2013)"""
    return E - k * Zt - 0.5 * (beta - 1) * np.log(k) + np.log1p(-np.exp(-k * (Zb - Zt)))


def misfit(k, lnA, Zt, Zb, beta=1.0, krange=None):
    """RMS misfit R between observed and modelled ln A, with the constant E fitted."""
    m = np.ones_like(k, bool) if krange is None else (k >= krange[0]) & (k <= krange[1])
    base = model_lnA(k[m], Zt, Zb, beta, 0.0)
    E = np.mean(lnA[m] - base)
    r = lnA[m] - (base + E)
    return float(np.sqrt(np.mean(r ** 2))), float(E)


def misfit_magcpd(k, lnA, Zt, Zb, beta, zt_kmax, altitude=0.0):
    """MAGCPD misfit: the forward model (Eq. 11) with the constant fitted, compared
    with the observed ln A from the first estimate to the end of the Zt range;
    R = sqrt(sum(res^2)/n).  Zt, Zb are measured from the sensor (add altitude)."""
    m = k <= zt_kmax * (1 + 1e-9)
    base = model_lnA(k[m], Zt + altitude, Zb + altitude, beta, 0.0)
    G = np.exp(base); d = np.exp(lnA[m])
    E0 = np.log((G @ d) / (G @ G))                 # MAGCPD's linear starting value
    from scipy.optimize import least_squares
    sol = least_squares(lambda e: base + e[0] - lnA[m], [E0])
    return float(np.sqrt(np.mean(sol.fun ** 2))), float(sol.x[0])


def fit_model(k, lnA, beta=1.0, krange=None, Zt0=1.0, Zb0=20.0):
    """Least-squares fit of Zt, Zb (and E) of the forward model to the observed RAAS."""
    from scipy.optimize import least_squares
    m = np.ones_like(k, bool) if krange is None else (k >= krange[0]) & (k <= krange[1])
    kk, yy = k[m], lnA[m]

    def res(p):
        Zt, t, E = p
        return model_lnA(kk, Zt, Zt + t, beta, E) - yy
    E0 = np.mean(yy - model_lnA(kk, Zt0, Zb0, beta, 0))
    sol = least_squares(res, [max(Zt0, 0.01), max(Zb0 - Zt0, 0.5), E0],
                        bounds=([0, 0.1, -np.inf], [50, 200, np.inf]))
    Zt, t, E = sol.x
    R = float(np.sqrt(np.mean(sol.fun ** 2)))
    at_bound = bool(t > 199.0 or Zt > 49.9 or t < 0.11)
    return dict(Zt=float(Zt), Zb=float(Zt + t), E=float(E), R=R, at_bound=at_bound)


def beta_scan(k, lnA, z0_range, zt_range, betas=np.arange(1.0, 4.01, 0.5), krange=None):
    """Depths and forward-model misfit for a list of fractal exponents."""
    rows = []
    for b in betas:
        try:
            r = centroid_depths(k, lnA, z0_range, zt_range, b)
        except ValueError:
            continue
        if r.Zb <= r.Zt:
            R = np.nan
        else:
            R, _ = misfit(k, lnA, r.Zt, r.Zb, b, krange)
        rows.append(dict(beta=float(b), Zt=r.Zt, Z0=r.Z0, Zb=r.Zb, dZb=r.dZb, R=R))
    return rows


def quality_flags(Zt, Z0, Zb, R2_Z0=np.nan, R2_Zt=np.nan, r2_min=0.8):
    """Return a list of warnings for a window whose result is non-physical or poorly fitted.

    Zt <= 0 or Z0 <= 0 (depth above the observation level), Zb <= Zt (base above top), and straight-line
    fits with R^2 below r2_min.  An empty list means no warning.
    """
    f = []
    if not np.isfinite(Zt) or Zt <= 0:
        f.append("Zt<=0")
    if not np.isfinite(Z0) or Z0 <= 0:
        f.append("Z0<=0")
    if not (np.isfinite(Zb) and np.isfinite(Zt)) or Zb <= Zt:
        f.append("Zb<=Zt")
    if np.isfinite(R2_Z0) and R2_Z0 < r2_min:
        f.append(f"R2_Z0<{r2_min:g}")
    if np.isfinite(R2_Zt) and R2_Zt < r2_min:
        f.append(f"R2_Zt<{r2_min:g}")
    return f
