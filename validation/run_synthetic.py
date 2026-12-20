"""Synthetic validation of CuriePy.  Run:  python validation/run_synthetic.py
Creates validation/results/*.csv and *.png.  All numbers in the paper come from here."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import curiepy as cp

OUT = os.path.join(os.path.dirname(__file__), "results"); os.makedirs(OUT, exist_ok=True)
NREAL, NGRID, NOISE = 20, 1024, 0.02


def one(Zt, Zb, beta_true, L, beta_used=None, seed=0, extend="none", z0n=4, periodic=False):
    beta_used = beta_true if beta_used is None else beta_used
    g = cp.layer_anomaly(n=L if periodic else NGRID, dx=1.0, Zt=Zt, Zb=Zb, beta=beta_true, noise=NOISE, seed=seed)
    data = g.z if periodic else cp.make_windows(g, L, L)[0].data   # periodic = whole grid, no edge effects
    sp = cp.raas(data, g.dx, detrend=not periodic, extend=extend)  # a plane fit would break periodicity
    k = sp.k
    z0 = (k[0] * .999, k[z0n - 1] * 1.001)
    zt = (k[min(8, len(k) - 1)], min(2.5, k.max()))
    r = cp.centroid_depths(k, sp.lnA, z0, zt, beta_used)
    f = cp.fit_model(k, sp.lnA, beta_used, (0, 2.5), r.Zt, max(r.Zb, r.Zt + 1))
    return dict(Zt_c=r.Zt, Z0_c=r.Z0, Zb_c=r.Zb, dZb_c=r.dZb, Zt_m=f["Zt"], Zb_m=f["Zb"], R=f["R"], bound=f["at_bound"])


def case(label, Zt, Zb, beta, L, **kw):
    rows = [one(Zt, Zb, beta, L, seed=1000 + s, **kw) for s in range(NREAL)]
    d = pd.DataFrame(rows)
    out = dict(Case=label, beta_true=beta, beta_used=kw.get("beta_used", beta), L_km=L, Zt_true=Zt, Zb_true=Zb)
    for c in ["Zt_c", "Zb_c", "Zt_m", "Zb_m", "dZb_c"]:
        out[c + "_mean"], out[c + "_sd"] = d[c].mean(), d[c].std()
    out["Zb_c_median"] = d["Zb_c"].median(); out["Zb_m_median"] = d["Zb_m"].median()
    out["n_fit_at_bound"] = int(d["bound"].sum())
    return out, d


cases = [
    ("A: random, Zt=1, Zb=20", 1.0, 20.0, 1.0, 300, {}),
    ("B: random, Zt=2, Zb=22", 2.0, 22.0, 1.0, 300, {}),
    ("C: fractal b=3, Zt=0.305, Zb=10.305 (MAGCPD test)", 0.305, 10.305, 3.0, 200, {}),
    ("D: fractal b=3, Zt=1, Zb=20", 1.0, 20.0, 3.0, 300, {}),
    ("E: as D but random model used (b=1)", 1.0, 20.0, 3.0, 300, {"beta_used": 1.0}),
    ("F: as D, edge-free periodic window (control)", 1.0, 20.0, 3.0, 300, {"periodic": True}),
    ("G: as A, edge-free periodic window (control)", 1.0, 20.0, 1.0, 300, {"periodic": True}),
]
summ, raw = [], {}
for lab, Zt, Zb, b, L, kw in cases:
    s, d = case(lab, Zt, Zb, b, L, **kw); summ.append(s); raw[lab] = d
    print(lab, {k: round(v, 2) for k, v in s.items() if isinstance(v, float)})
S = pd.DataFrame(summ); S.round(3).to_csv(f"{OUT}/synthetic_summary.csv", index=False)

# window-size test (case A)
ws = []
for L in [100, 150, 200, 300, 400, 500]:
    s, _ = case(f"A, L={L}", 1.0, 20.0, 1.0, L); ws.append(s)
    print("L", L, round(s["Zb_c_mean"], 2), round(s["Zb_c_sd"], 2), round(s["Zb_m_mean"], 2), round(s["Zb_m_sd"], 2))
W = pd.DataFrame(ws); W.round(3).to_csv(f"{OUT}/window_size_test.csv", index=False)

# ---------- figures
# Fig: example synthetic grid + spectrum + fits (case A, realisation closest to the median centroid Zb)
dA = raw[cases[0][0]]
iex = int((dA.Zb_c - dA.Zb_c.median()).abs().idxmin())
print("example realisation", iex)
g = cp.layer_anomaly(n=NGRID, dx=1.0, Zt=1.0, Zb=20.0, beta=1.0, noise=NOISE, seed=1000 + iex)
w = cp.make_windows(g, 300, 300)[0]
sp = cp.raas(w.data, 1.0); k = sp.k
z0 = (k[0] * .999, k[3] * 1.001); zt = (k[8], 2.5)
r = cp.centroid_depths(k, sp.lnA, z0, zt, 1.0)
f = cp.fit_model(k, sp.lnA, 1.0, (0, 2.5), r.Zt, r.Zb)
fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
im = ax[0].imshow(w.data, origin="lower", extent=(0, 300, 0, 300), cmap="RdBu_r")
plt.colorbar(im, ax=ax[0], label="nT"); ax[0].set_xlabel("x (km)"); ax[0].set_ylabel("y (km)")
ax[0].set_title("(a) Synthetic anomaly, 300 x 300 km")
m = k <= 2.5
ax[1].plot(k[m], sp.lnA[m], "o", ms=3, mfc="none", color="0.5", label="RAAS")
b = (k >= r.zt_kmin) & (k <= r.zt_kmax)
ax[1].plot(k[b], r.icpt_Zt + r.slope_Zt * k[b], "r-", lw=2, label=f"fit, Zt = {r.Zt:.2f} km")
ax[1].plot(k[m], cp.model_lnA(k[m], f["Zt"], f["Zb"], 1.0, f["E"]), "k--", lw=1.2,
           label=f"model, Zt = {f['Zt']:.2f}, Zb = {f['Zb']:.1f} km")
ax[1].set_xlabel("k (rad/km)"); ax[1].set_ylabel("ln A(k)"); ax[1].legend(fontsize=8); ax[1].set_title("(b) Top depth")
m2 = k <= 0.4; a = (k >= r.z0_kmin) & (k <= r.z0_kmax)
ax[2].plot(k[m2], sp.lnA[m2] - np.log(k[m2]), "o", ms=4, mfc="none", color="0.5", label="ln(A/k)")
ax[2].plot(k[a], r.icpt_Z0 + r.slope_Z0 * k[a], "b-", lw=2, label=f"fit, Z0 = {r.Z0:.2f} km")
ax[2].set_xlabel("k (rad/km)"); ax[2].set_ylabel("ln(A/k)"); ax[2].legend(fontsize=8)
ax[2].set_title(f"(c) Centroid depth; Zb = 2Z0 - Zt = {r.Zb:.1f} km")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_synthetic_example.png", dpi=250); plt.close(fig)

# Fig: boxplots for each case
fig, ax = plt.subplots(figsize=(11, 4.5))
data, labels, pos, cols = [], [], [], []
for i, (lab, Zt, Zb, b, L, kw) in enumerate(cases):
    d = raw[lab]
    zm = d.Zb_m.values if not d.bound.all() else np.array([np.nan])
    if d.bound.all():
        ax.annotate("model fit failed:\nZb hit the\n200 km bound", (3 * i + 1, 26), ha="center", fontsize=8, color="#c0392b")
    data += [d.Zb_c.values, zm[np.isfinite(zm)] if np.isfinite(zm).any() else [np.nan]]; pos += [3 * i, 3 * i + 1]; cols += ["#2e86c1", "#c0392b"]
    ax.hlines(Zb, 3 * i - .5, 3 * i + 1.5, colors="k", linestyles=":")
bp = ax.boxplot(data, positions=pos, widths=.8, patch_artist=True, showfliers=True)
for p, c in zip(bp["boxes"], cols):
    p.set_facecolor(c); p.set_alpha(.6)
ax.set_xticks([3 * i + .5 for i in range(len(cases))]); ax.set_xticklabels([c[0].split(":")[0] + ("\n(edge-free)" if "periodic" in c[0] else "\n(wrong \u03b2)" if "random model used" in c[0] else "") for c in cases])
ax.set_ylabel("Estimated Zb (km)"); ax.set_xlabel("Synthetic case"); ax.set_ylim(-5, 80)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#2e86c1", alpha=.6, label="Centroid method"),
                   Patch(color="#c0392b", alpha=.6, label="Forward-model fit"),
                   plt.Line2D([], [], color="k", ls=":", label="True Zb")], loc="upper left")
ax.set_title(f"Recovered Curie depth, {NREAL} random realisations per case")
ax.grid(axis="y", alpha=.3); fig.tight_layout(); fig.savefig(f"{OUT}/fig_synthetic_boxplots.png", dpi=250); plt.close(fig)

# Fig: window size
fig, ax = plt.subplots(figsize=(6.5, 4.3))
ax.errorbar(W.L_km - 4, W.Zb_c_mean, W.Zb_c_sd, fmt="o-", capsize=3, label="Centroid method", color="#2e86c1")
ax.errorbar(W.L_km + 4, W.Zb_m_mean, W.Zb_m_sd, fmt="s-", capsize=3, label="Forward-model fit", color="#c0392b")
ax.axhline(20, color="k", ls=":", label="True Zb = 20 km")
ax.set_xlabel("Window size L (km)"); ax.set_ylabel("Estimated Zb (km), mean ± 1 SD"); ax.legend(); ax.grid(alpha=.3)
ax.set_title("Effect of window size (case A)"); fig.tight_layout(); fig.savefig(f"{OUT}/fig_window_size.png", dpi=250)
print("done")
