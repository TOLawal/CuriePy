"""Case study: 27 pre-computed radially averaged spectra (Excel, k in cycles/km, ln P).
Run: python examples/case_study.py   -> examples/results/"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import curiepy as cp

HERE = os.path.dirname(__file__); OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)
sp = cp.read_spectra_table(os.path.join(HERE, "data", "case_study_spectra.xlsx"), "cycles/km", "lnP")
TP = dict(Tc=580.0, T0=25.0, lam=2.5, H0=0.0, hr=10.0)
TWO_PI = 2 * np.pi
FIXED = ((0.0158 * TWO_PI, 0.104 * TWO_PI), (0.103 * TWO_PI, 0.302 * TWO_PI))   # same ranges as earlier analysis

rows = []
for i, (name, (k, lnA)) in enumerate(sp.items(), 1):
    for proto, (z0, zt) in [("fixed", FIXED), ("auto", cp.auto_pick(k, lnA, 1.0))]:
        r = cp.centroid_depths(k, lnA, z0, zt, 1.0)
        G, dG, q, dq = cp.propagate(r.Zb, r.dZb, **TP)
        f = cp.fit_model(k, lnA, 1.0, (0, 2.5), r.Zt, r.Zb)
        rows.append(dict(Block=i, Sheet=name, Protocol=proto, **r.as_dict(), Gradient=G, dGradient=dG,
                         HeatFlow=q, dHeatFlow=dq, Model_Zt=f["Zt"], Model_Zb=f["Zb"], Model_R=f["R"],
                         Model_at_bound=f["at_bound"]))
df = pd.DataFrame(rows)
df.round(4).to_csv(f"{OUT}/case_study_results.csv", index=False)
cols = ["Zt", "Z0", "Zb", "dZb", "R2_Z0", "R2_Zt", "Gradient", "HeatFlow", "Model_Zb", "Model_R"]
summ = df.groupby("Protocol")[cols].agg(["mean", "std", "min", "max"]).round(2)
summ.to_csv(f"{OUT}/case_study_summary.csv"); print(summ.T)
print("model fits at bound:", df.groupby("Protocol").Model_at_bound.sum().to_dict())
print("window size from k spacing (km):", round(TWO_PI / np.diff(sp["Sheet1"][0])[0], 1), "first k", sp["Sheet1"][0][0])
fx = df[df.Protocol == "fixed"].set_index("Block"); au = df[df.Protocol == "auto"].set_index("Block")
print("corr fixed vs auto Zb:", round(np.corrcoef(fx.Zb, au.Zb)[0, 1], 3), " mean abs diff", round((fx.Zb - au.Zb).abs().mean(), 2))

# figure: depths per block with error bars, both protocols
fig, ax = plt.subplots(figsize=(11, 4.5))
b = fx.index.values
ax.errorbar(b - .15, fx.Zb, fx.dZb, fmt="o", capsize=2, color="#c0392b", label="Zb, fixed ranges")
ax.errorbar(b + .15, au.Zb, au.dZb, fmt="s", capsize=2, color="#2e86c1", mfc="none", label="Zb, automatic ranges")
ax.plot(b, fx.Z0, "^", color="0.4", ms=4, label="Z0, fixed ranges")
ax.plot(b, fx.Zt, "v", color="0.7", ms=4, label="Zt, fixed ranges")
ax.set_xlabel("Block"); ax.set_ylabel("Depth (km)"); ax.set_xticks(b); ax.grid(alpha=.3); ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13))
ax.set_title("Case study: depths to magnetic sources (error bars: ±1σ from the regression)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_case_depths.png", dpi=250); plt.close(fig)

# figure: example spectrum (block 1, fixed ranges)
k, lnA = sp["Sheet1"]; r = cp.centroid_depths(k, lnA, *FIXED, 1.0)
fig, a = plt.subplots(1, 2, figsize=(11, 4.3)); m = k <= 3.2
a[0].plot(k[m], lnA[m], "o", ms=3, mfc="none", color="0.5", label="ln A")
s = (k >= r.zt_kmin) & (k <= r.zt_kmax)
a[0].plot(k[s], r.icpt_Zt + r.slope_Zt * k[s], "r-", lw=2, label=f"Zt = {r.Zt:.2f} ± {r.dZt:.2f} km")
a[0].set_xlabel("k (rad/km)"); a[0].set_ylabel("ln A(k)"); a[0].legend(); a[0].grid(alpha=.3); a[0].set_title("(a) Block 1: top depth")
m2 = k <= 1.0; y0 = lnA - np.log(k); s0 = (k >= r.z0_kmin) & (k <= r.z0_kmax)
a[1].plot(k[m2], y0[m2], "o", ms=4, mfc="none", color="0.5", label="ln(A/k)")
a[1].plot(k[s0], r.icpt_Z0 + r.slope_Z0 * k[s0], "b-", lw=2, label=f"Z0 = {r.Z0:.2f} ± {r.dZ0:.2f} km")
a[1].set_xlabel("k (rad/km)"); a[1].set_ylabel("ln(A/k)"); a[1].legend(); a[1].grid(alpha=.3)
a[1].set_title(f"(b) Block 1: centroid depth; Zb = {r.Zb:.2f} ± {r.dZb:.2f} km")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_case_block1.png", dpi=250)
