"""CuriePy graphical user interface (Tkinter + Matplotlib).

Run with:   python -m curiepy      or      curiepy-gui
"""
from __future__ import annotations

import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.widgets import SpanSelector

from . import __version__
from .io import read_grid, read_spectra_table, write_surfer_ascii, Grid
from .spectral import make_windows, raas, Spectrum, Window
from .depth import centroid_depths, auto_pick, fractal_correct, model_lnA, misfit, fit_model, beta_scan
from .thermal import propagate, geotherm

PAD = dict(padx=3, pady=2)


def _num(var, name):
    try:
        return float(var.get())
    except ValueError:
        raise ValueError(f"'{name}' must be a number")


class CuriePyApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"CuriePy {__version__} - Curie point depth and heat flow from magnetic data")
        self.geometry("1400x880")
        self.grid_data: Grid | None = None
        self.windows: list[Window] = []
        self.spectra: dict[str, Spectrum] = {}
        self.centres: dict[str, tuple[float, float]] = {}
        self.picks: dict[str, tuple] = {}
        self.results: dict[str, dict] = {}
        self.model_fits: dict[str, dict] = {}
        self._spans = []
        self._build()

    # ================================================================ layout
    def _build(self):
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        self.nb = nb
        self.t1, self.t2, self.t3, self.t4 = (ttk.Frame(nb) for _ in range(4))
        nb.add(self.t1, text="  1. Data & windows  ")
        nb.add(self.t2, text="  2. Spectrum & depths  ")
        nb.add(self.t3, text="  3. Thermal model  ")
        nb.add(self.t4, text="  4. Results & maps  ")
        self._tab1(); self._tab2(); self._tab3(); self._tab4()
        self.status = tk.StringVar(value="Load a magnetic grid or a table of spectra to begin.")
        ttk.Label(self, textvariable=self.status, relief="sunken", anchor="w").pack(fill="x", side="bottom")

    def _figure(self, parent, size):
        fig = Figure(figsize=size, dpi=100)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        NavigationToolbar2Tk(canvas, parent).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return fig, canvas

    # ---------------------------------------------------------------- tab 1
    def _tab1(self):
        left = ttk.Frame(self.t1, padding=6); left.pack(side="left", fill="y")
        right = ttk.Frame(self.t1); right.pack(side="right", fill="both", expand=True)

        g = ttk.LabelFrame(left, text="A. Magnetic anomaly grid", padding=6); g.pack(fill="x")
        ttk.Label(g, text="Surfer .grd, GeoTIFF, XYZ/CSV or .npy\n(reduced-to-pole or total-field anomaly)",
                  foreground="gray").grid(row=0, column=0, columnspan=2, sticky="w")
        self.unit = tk.StringVar(value="m")
        ttk.Label(g, text="Coordinate unit").grid(row=1, column=0, sticky="w")
        ttk.Combobox(g, textvariable=self.unit, values=["m", "km"], width=8, state="readonly").grid(row=1, column=1)
        self.npy_dx = tk.StringVar(value="1.0")
        ttk.Label(g, text="Spacing for .npy (km)").grid(row=2, column=0, sticky="w")
        ttk.Entry(g, textvariable=self.npy_dx, width=10).grid(row=2, column=1)
        ttk.Button(g, text="Load grid...", command=self.load_grid).grid(row=3, column=0, columnspan=2, sticky="ew", pady=3)

        w = ttk.LabelFrame(left, text="Windows and pre-processing", padding=6); w.pack(fill="x", pady=6)
        self.wsize, self.wstep, self.wcov = tk.StringVar(value="200"), tk.StringVar(value="100"), tk.StringVar(value="100")
        for r, (lab, v) in enumerate([("Window size L (km)", self.wsize), ("Centre spacing (km)", self.wstep),
                                      ("Min. data coverage (%)", self.wcov)]):
            ttk.Label(w, text=lab).grid(row=r, column=0, sticky="w")
            ttk.Entry(w, textvariable=v, width=10).grid(row=r, column=1)
        self.detrend = tk.BooleanVar(value=True)
        ttk.Checkbutton(w, text="Remove first-order trend", variable=self.detrend).grid(row=3, column=0, columnspan=2, sticky="w")
        self.taper, self.extend = tk.StringVar(value="none"), tk.StringVar(value="none")
        ttk.Label(w, text="Taper").grid(row=4, column=0, sticky="w")
        ttk.Combobox(w, textvariable=self.taper, values=["none", "hann", "tukey"], width=8, state="readonly").grid(row=4, column=1)
        ttk.Label(w, text="Edge extension").grid(row=5, column=0, sticky="w")
        ttk.Combobox(w, textvariable=self.extend, values=["none", "mirror"], width=8, state="readonly").grid(row=5, column=1)
        ttk.Button(w, text="Create windows and spectra", command=self.make_windows).grid(row=6, column=0, columnspan=2,
                                                                                       sticky="ew", pady=3)
        ttk.Label(w, text="Tip: L should be at least 5-10 times\nthe expected Curie depth.",
                  foreground="#1f5fa8").grid(row=7, column=0, columnspan=2, sticky="w")

        s = ttk.LabelFrame(left, text="B. ...or pre-computed spectra", padding=6); s.pack(fill="x")
        ttk.Label(s, text="Excel/CSV: one sheet per window,\ncol 1 = wavenumber, col 2 = spectrum",
                  foreground="gray").grid(row=0, column=0, columnspan=2, sticky="w")
        self.kunit, self.ykind = tk.StringVar(value="cycles/km"), tk.StringVar(value="lnP")
        ttk.Label(s, text="Wavenumber unit").grid(row=1, column=0, sticky="w")
        ttk.Combobox(s, textvariable=self.kunit, values=["cycles/km", "rad/km"], width=10, state="readonly").grid(row=1, column=1)
        ttk.Label(s, text="Column 2 holds").grid(row=2, column=0, sticky="w")
        ttk.Combobox(s, textvariable=self.ykind, values=["lnP", "lnA", "P", "A"], width=10, state="readonly").grid(row=2, column=1)
        ttk.Button(s, text="Load spectra...", command=self.load_spectra).grid(row=3, column=0, columnspan=2, sticky="ew", pady=3)
        ttk.Button(s, text="Load window centres (name, x, y)...", command=self.load_centres).grid(
            row=4, column=0, columnspan=2, sticky="ew")

        self.fig1, self.can1 = self._figure(right, (8, 7))
        self.can1.mpl_connect("button_press_event", self._map_click)

    # ---------------------------------------------------------------- tab 2
    def _tab2(self):
        left = ttk.Frame(self.t2, padding=6); left.pack(side="left", fill="y")
        right = ttk.Frame(self.t2); right.pack(side="right", fill="both", expand=True)

        ttk.Label(left, text="Window").pack(anchor="w")
        self.wcb = ttk.Combobox(left, state="readonly", width=24); self.wcb.pack(fill="x")
        self.wcb.bind("<<ComboboxSelected>>", lambda e: self.show_window())
        nav = ttk.Frame(left); nav.pack(fill="x", pady=2)
        ttk.Button(nav, text="< Prev", command=lambda: self.step(-1)).pack(side="left", expand=True, fill="x")
        ttk.Button(nav, text="Next >", command=lambda: self.step(1)).pack(side="left", expand=True, fill="x")

        m = ttk.LabelFrame(left, text="Magnetisation model", padding=6); m.pack(fill="x", pady=4)
        self.beta = tk.StringVar(value="1.0")
        ttk.Label(m, text="Fractal exponent beta").grid(row=0, column=0, sticky="w")
        ttk.Entry(m, textvariable=self.beta, width=8).grid(row=0, column=1)
        ttk.Label(m, text="beta = 1: centroid method (random)\nbeta > 1: modified centroid (fractal)",
                  foreground="gray").grid(row=1, column=0, columnspan=2, sticky="w")

        r = ttk.LabelFrame(left, text="Fitting ranges (k in rad/km)", padding=6); r.pack(fill="x")
        self.v = {n: tk.StringVar() for n in ("z0a", "z0b", "zta", "ztb")}
        for i, (lab, a, b) in enumerate([("Z0 (centroid)", "z0a", "z0b"), ("Zt (top)", "zta", "ztb")]):
            ttk.Label(r, text=lab).grid(row=i, column=0, sticky="w")
            ttk.Entry(r, textvariable=self.v[a], width=7).grid(row=i, column=1)
            ttk.Entry(r, textvariable=self.v[b], width=7).grid(row=i, column=2)
        ttk.Label(r, text="Drag across points on a graph\nto choose its range.", foreground="#1f5fa8").grid(
            row=2, column=0, columnspan=3, sticky="w")
        self.err = tk.StringVar(value="slope_se")
        ttk.Label(r, text="Uncertainty").grid(row=3, column=0, sticky="w")
        ttk.Combobox(r, textvariable=self.err, values=["slope_se", "okubo"], width=9, state="readonly").grid(
            row=3, column=1, columnspan=2)

        b = ttk.Frame(left); b.pack(fill="x", pady=4)
        for txt, cmd in [("Recalculate", self.show_window), ("Auto-pick this window", self.autopick_one),
                         ("Fit forward model", self.fit_one), ("Beta scan", self.beta_scan),
                         ("Auto-pick ALL windows", self.autopick_all),
                         ("Apply these ranges to ALL", self.apply_all)]:
            ttk.Button(b, text=txt, command=cmd).pack(fill="x", pady=1)
        self.kfit = tk.StringVar(value="2.5")
        f = ttk.Frame(left); f.pack(fill="x")
        ttk.Label(f, text="Model fit up to k =").pack(side="left")
        ttk.Entry(f, textvariable=self.kfit, width=6).pack(side="left")
        self.out2 = tk.Text(left, height=14, width=36, font=("Courier", 9)); self.out2.pack(fill="x", pady=4)

        self.fig2, self.can2 = self._figure(right, (10, 6))

    # ---------------------------------------------------------------- tab 3
    def _tab3(self):
        left = ttk.Frame(self.t3, padding=6); left.pack(side="left", fill="y")
        right = ttk.Frame(self.t3); right.pack(side="right", fill="both", expand=True)
        p = ttk.LabelFrame(left, text="Thermal parameters", padding=6); p.pack(fill="x")
        self.th = {}
        for i, (key, lab, val) in enumerate([("Tc", "Curie temperature Tc (°C)", "580"),
                                             ("T0", "Surface temperature T0 (°C)", "25"),
                                             ("lam", "Conductivity λ (W/m/K)", "2.5"),
                                             ("H0", "Surface heat production H0 (µW/m³)", "0"),
                                             ("hr", "Scaling depth hr (km)", "10")]):
            self.th[key] = tk.StringVar(value=val)
            ttk.Label(p, text=lab).grid(row=i, column=0, sticky="w")
            ttk.Entry(p, textvariable=self.th[key], width=8).grid(row=i, column=1)
        ttk.Label(p, text="H0 = 0 gives Fourier's law\nq = λ (Tc - T0) / Zb", foreground="gray").grid(
            row=5, column=0, columnspan=2, sticky="w")
        ttk.Button(left, text="Update all windows", command=self.update_all_thermal).pack(fill="x", pady=4)
        self.out3 = tk.Text(left, height=12, width=38, font=("Courier", 9)); self.out3.pack(fill="x")
        self.fig3, self.can3 = self._figure(right, (7, 6))

    # ---------------------------------------------------------------- tab 4
    def _tab4(self):
        top = ttk.Frame(self.t4, padding=4); top.pack(fill="x")
        self.mapvar = tk.StringVar(value="Zb")
        ttk.Label(top, text="Map").pack(side="left")
        ttk.Combobox(top, textvariable=self.mapvar, width=14, state="readonly",
                     values=["Zt", "Z0", "Zb", "dZb", "Gradient", "HeatFlow"]).pack(side="left", **PAD)
        self.interp = tk.StringVar(value="linear")
        ttk.Combobox(top, textvariable=self.interp, width=8, state="readonly",
                     values=["linear", "cubic", "nearest"]).pack(side="left", **PAD)
        ttk.Button(top, text="Draw map", command=self.draw_map).pack(side="left", **PAD)
        for txt, cmd in [("Export results (Excel/CSV)", self.export_table), ("Export spectra plots (PDF)", self.export_pdf),
                         ("Export map grid (Surfer)", self.export_grid), ("Save map (PNG/PDF/SVG)", self.save_map)]:
            ttk.Button(top, text=txt, command=cmd).pack(side="left", **PAD)
        pan = ttk.PanedWindow(self.t4, orient="vertical"); pan.pack(fill="both", expand=True)
        tf = ttk.Frame(pan); pan.add(tf, weight=1)
        cols = ["Window", "x", "y", "beta", "Zt", "Z0", "Zb", "dZb", "R2_Z0", "R2_Zt", "Gradient", "HeatFlow"]
        self.tree = ttk.Treeview(tf, columns=cols, show="headings", height=8)
        for c in cols:
            self.tree.heading(c, text=c); self.tree.column(c, width=95, anchor="center")
        sb = ttk.Scrollbar(tf, orient="vertical", command=self.tree.yview); self.tree.configure(yscroll=sb.set)
        self.tree.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        self.tree.bind("<Double-1>", self._tree_open)
        mf = ttk.Frame(pan); pan.add(mf, weight=3)
        self.fig4, self.can4 = self._figure(mf, (8, 5))

    # ================================================================ data
    def load_grid(self):
        p = filedialog.askopenfilename(filetypes=[("Grids", "*.grd *.tif *.tiff *.xyz *.csv *.txt *.dat *.npy *.npz"),
                                                  ("All", "*.*")])
        if not p:
            return
        try:
            self.grid_data = read_grid(p, self.unit.get(), float(self.npy_dx.get()))
        except Exception as e:
            messagebox.showerror("Could not read grid", str(e)); return
        g = self.grid_data
        self.status.set(f"{g.name}: {g.nx} x {g.ny} nodes, spacing {g.dx:.3f} km, "
                        f"extent {g.nx * g.dx:.0f} x {g.ny * g.dy:.0f} km")
        self.windows, self.spectra = [], {}
        self.draw_input_map()

    def make_windows(self):
        if self.grid_data is None:
            messagebox.showinfo("No grid", "Load a grid first."); return
        try:
            L, s, c = _num(self.wsize, "Window size"), _num(self.wstep, "Spacing"), _num(self.wcov, "Coverage") / 100
            wins = make_windows(self.grid_data, L, s, c)
        except Exception as e:
            messagebox.showerror("Windows", str(e)); return
        if not wins:
            messagebox.showwarning("Windows", "No window fits inside the grid with that size and coverage."); return
        self.windows = wins
        self.spectra = {w.name: raas(w.data, self.grid_data.dx, self.detrend.get(), self.taper.get(),
                                     extend=self.extend.get()) for w in wins}
        self.centres = {w.name: (w.xc, w.yc) for w in wins}
        self._reset_after_load()
        self.draw_input_map()
        self.status.set(f"{len(wins)} windows of {wins[0].size:.0f} km created; spectra computed.")

    def load_spectra(self):
        p = filedialog.askopenfilename(filetypes=[("Excel / CSV", "*.xlsx *.xls *.csv *.txt"), ("All", "*.*")])
        if not p:
            return
        try:
            sp = read_spectra_table(p, self.kunit.get(), self.ykind.get())
        except Exception as e:
            messagebox.showerror("Could not read spectra", str(e)); return
        self.grid_data, self.windows = None, []
        self.spectra = {n: Spectrum(k, l, np.zeros_like(k), np.ones_like(k)) for n, (k, l) in sp.items()}
        self.centres = {}
        self._reset_after_load()
        self.fig1.clf(); ax = self.fig1.add_subplot(111)
        ax.text(.5, .5, f"{len(sp)} spectra loaded from\n{os.path.basename(p)}\n\n"
                        "Load window centres to draw maps.", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off"); self.can1.draw()
        self.status.set(f"{len(sp)} pre-computed spectra loaded (wavenumber converted to rad/km).")

    def load_centres(self):
        p = filedialog.askopenfilename(filetypes=[("CSV / Excel", "*.csv *.txt *.xlsx"), ("All", "*.*")])
        if not p:
            return
        try:
            df = pd.read_excel(p) if p.lower().endswith("xlsx") else pd.read_csv(p, sep=None, engine="python")
            f = 1e-3 if self.unit.get() == "m" else 1.0
            self.centres = {str(r.iloc[0]): (float(r.iloc[1]) * f, float(r.iloc[2]) * f) for _, r in df.iterrows()}
        except Exception as e:
            messagebox.showerror("Centres", str(e)); return
        missing = [n for n in self.spectra if n not in self.centres]
        self.status.set(f"{len(self.centres)} centres loaded" + (f"; no centre for {len(missing)} spectra" if missing else ""))
        for n in self.results:
            self._row(n)

    def _reset_after_load(self):
        self.picks, self.results, self.model_fits = {}, {}, {}
        self.tree.delete(*self.tree.get_children())
        names = list(self.spectra)
        self.wcb["values"] = names
        if names:
            self.wcb.current(0)
            self.autopick_all(quiet=True)
            self.show_window()

    def draw_input_map(self):
        g = self.grid_data
        self.fig1.clf(); ax = self.fig1.add_subplot(111)
        im = ax.imshow(g.z, origin="lower", extent=g.extent, cmap="RdBu_r",
                       vmin=np.nanpercentile(g.z, 2), vmax=np.nanpercentile(g.z, 98))
        self.fig1.colorbar(im, ax=ax, label="nT", shrink=.8)
        sel = self.wcb.get()
        for w in self.windows:
            c = "#c0392b" if w.name == sel else "k"
            ax.add_patch(Rectangle((w.xc - w.size / 2, w.yc - w.size / 2), w.size, w.size, fill=False,
                                   ec=c, lw=2 if w.name == sel else .7))
            ax.plot(w.xc, w.yc, "o", ms=4, color=c)
            ax.text(w.xc, w.yc, " " + w.name, ha="left", va="bottom", fontsize=8, color=c,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=.7))
        ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)"); ax.set_title(g.name + "  (click a window)")
        ax.set_aspect("equal"); self.fig1.tight_layout(); self.can1.draw()

    def _map_click(self, ev):
        if ev.inaxes is None or not self.windows:
            return
        for w in self.windows:
            if abs(ev.xdata - w.xc) <= w.size / 4 and abs(ev.ydata - w.yc) <= w.size / 4:
                self.wcb.set(w.name); self.draw_input_map(); self.show_window()
                self.nb.select(self.t2); return

    # ================================================================ depths
    def _ranges(self):
        z0 = (_num(self.v["z0a"], "Z0 from"), _num(self.v["z0b"], "Z0 to"))
        zt = (_num(self.v["zta"], "Zt from"), _num(self.v["ztb"], "Zt to"))
        return z0, zt

    def _set_ranges(self, z0, zt):
        self.v["z0a"].set(f"{z0[0]:.4f}"); self.v["z0b"].set(f"{z0[1]:.4f}")
        self.v["zta"].set(f"{zt[0]:.4f}"); self.v["ztb"].set(f"{zt[1]:.4f}")

    def _thermal_params(self):
        return {k: _num(v, k) for k, v in self.th.items()}

    def compute(self, name, z0, zt):
        sp = self.spectra[name]
        beta = _num(self.beta, "beta")
        r = centroid_depths(sp.k, sp.lnA, z0, zt, beta, self.err.get())
        tp = self._thermal_params()
        G, dG, q, dq = propagate(r.Zb, r.dZb, **tp) if r.Zb > 0 else (np.nan,) * 4
        R, _ = misfit(sp.k, sp.lnA, r.Zt, r.Zb, beta, (0, _num(self.kfit, "k max"))) if r.Zb > r.Zt else (np.nan, 0)
        d = r.as_dict(); d.update(Gradient=G, dGradient=dG, HeatFlow=q, dHeatFlow=dq, Misfit_R=R)
        self.picks[name] = (z0, zt)
        self.results[name] = d
        self._row(name)
        return r

    def _row(self, name):
        d = self.results[name]
        x, y = self.centres.get(name, (np.nan, np.nan))
        vals = [name, f"{x:.1f}", f"{y:.1f}", f"{d['beta']:.2f}"] + [f"{d[c]:.2f}" for c in ("Zt", "Z0", "Zb", "dZb")] + \
               [f"{d['R2_Z0']:.3f}", f"{d['R2_Zt']:.3f}", f"{d['Gradient']:.1f}", f"{d['HeatFlow']:.1f}"]
        if self.tree.exists(name):
            self.tree.item(name, values=vals)
        else:
            self.tree.insert("", "end", iid=name, values=vals)

    def show_window(self):
        name = self.wcb.get()
        if not name:
            return
        if name in self.picks:
            self._set_ranges(*self.picks[name])
        try:
            z0, zt = self._ranges()
            r = self.compute(name, z0, zt)
        except Exception as e:
            messagebox.showerror("Error", str(e)); return
        self._plot_spectrum(name, r)
        self._plot_thermal(name)
        if self.windows:
            self.draw_input_map()

    def _plot_spectrum(self, name, r, fig=None):
        sp = self.spectra[name]
        k, beta = sp.k, r.beta
        lc = fractal_correct(k, sp.lnA, beta)
        kmax = max(r.zt_kmax * 1.3, min(k.max(), 3.0))
        own = fig is None
        fig = self.fig2 if own else fig
        fig.clf()
        a1, a2 = fig.subplots(1, 2)
        m = k <= kmax
        lab = "ln A + (β-1)/2 ln k" if beta != 1 else "ln A(k)"
        a1.plot(k[m], lc[m], "o", ms=3, mfc="none", color="0.5", label="Spectrum")
        b = (k >= r.zt_kmin) & (k <= r.zt_kmax)
        a1.plot(k[b], lc[b], "o", ms=4, color="#c0392b")
        a1.plot(k[b], r.icpt_Zt + r.slope_Zt * k[b], "-", color="#c0392b", lw=2,
                label=f"Zt = {r.Zt:.2f} ± {r.dZt:.2f} km (R² {r.R2_Zt:.2f})")
        if name in self.model_fits:
            f = self.model_fits[name]
            a1.plot(k[m], fractal_correct(k[m], model_lnA(k[m], f["Zt"], f["Zb"], beta, f["E"]), beta), "k--", lw=1,
                    label=f"model fit: Zt {f['Zt']:.2f}, Zb {f['Zb']:.1f} km")
        elif r.Zb > r.Zt:
            _, E = misfit(k, sp.lnA, r.Zt, r.Zb, beta, (0, kmax))
            a1.plot(k[m], fractal_correct(k[m], model_lnA(k[m], r.Zt, r.Zb, beta, E), beta), ":", color="k", lw=1,
                    label="model from centroid depths")
        a1.set_xlabel("Wavenumber k (rad/km)"); a1.set_ylabel(lab); a1.legend(fontsize=8); a1.grid(alpha=.3)
        a1.set_title("Depth to top (Zt)")
        m2 = k <= max(r.z0_kmax * 4, k[min(12, len(k) - 1)])
        y0 = lc - np.log(k)
        a2.plot(k[m2], y0[m2], "o", ms=4, mfc="none", color="0.5", label="Scaled spectrum")
        a = (k >= r.z0_kmin) & (k <= r.z0_kmax)
        a2.plot(k[a], y0[a], "o", ms=5, color="#1f5fa8")
        a2.plot(k[a], r.icpt_Z0 + r.slope_Z0 * k[a], "-", color="#1f5fa8", lw=2,
                label=f"Z0 = {r.Z0:.2f} ± {r.dZ0:.2f} km (R² {r.R2_Z0:.2f})")
        a2.set_xlabel("Wavenumber k (rad/km)"); a2.set_ylabel("ln(A/k)" if beta == 1 else "corrected ln(A/k)")
        a2.legend(fontsize=8); a2.grid(alpha=.3); a2.set_title("Centroid depth (Z0)")
        fig.suptitle(f"{name}:  Zb = 2Z0 - Zt = {r.Zb:.2f} ± {r.dZb:.2f} km   (β = {beta:g})")
        fig.tight_layout()
        if own:
            self._spans = [SpanSelector(a1, lambda x0, x1: self._span("zt", x0, x1), "horizontal", useblit=True,
                                        props=dict(alpha=.2, facecolor="#c0392b")),
                           SpanSelector(a2, lambda x0, x1: self._span("z0", x0, x1), "horizontal", useblit=True,
                                        props=dict(alpha=.2, facecolor="#1f5fa8"))]
            self.can2.draw()
            d = self.results[name]
            self.out2.delete("1.0", "end")
            self.out2.insert("end", f"Window {name}\n"
                                    f"Z0 range {r.z0_kmin:.3f}-{r.z0_kmax:.3f} ({r.n_z0} pts)\n"
                                    f"Zt range {r.zt_kmin:.3f}-{r.zt_kmax:.3f} ({r.n_zt} pts)\n"
                                    f"Zt  = {r.Zt:7.2f} ± {r.dZt:.2f} km\n"
                                    f"Z0  = {r.Z0:7.2f} ± {r.dZ0:.2f} km\n"
                                    f"Zb  = {r.Zb:7.2f} ± {r.dZb:.2f} km\n"
                                    f"dT/dz = {d['Gradient']:6.1f} ± {d['dGradient']:.1f} °C/km\n"
                                    f"q   = {d['HeatFlow']:6.1f} ± {d['dHeatFlow']:.1f} mW/m²\n"
                                    f"Model misfit R = {d['Misfit_R']:.3f}\n")
            if name in self.model_fits:
                f = self.model_fits[name]
                self.out2.insert("end", f"\nForward model fit:\n Zt {f['Zt']:.2f}, Zb {f['Zb']:.2f} km, R {f['R']:.3f}"
                                        + ("\n (hit a bound: unreliable)" if f.get("at_bound") else ""))

    def _span(self, which, a, b):
        if abs(b - a) < 1e-9:
            return
        if which == "z0":
            self.v["z0a"].set(f"{a:.4f}"); self.v["z0b"].set(f"{b:.4f}")
        else:
            self.v["zta"].set(f"{a:.4f}"); self.v["ztb"].set(f"{b:.4f}")
        name = self.wcb.get()
        self.picks.pop(name, None)
        self.model_fits.pop(name, None)
        self.after(10, self.show_window)

    def step(self, d):
        n = list(self.spectra)
        if n:
            self.wcb.current((self.wcb.current() + d) % len(n)); self.show_window()

    def autopick_one(self):
        name = self.wcb.get()
        if not name:
            return
        sp = self.spectra[name]
        try:
            z0, zt = auto_pick(sp.k, sp.lnA, _num(self.beta, "beta"))
        except Exception as e:
            messagebox.showerror("Auto-pick", str(e)); return
        self.picks[name] = (z0, zt); self.model_fits.pop(name, None); self.show_window()

    def autopick_all(self, quiet=False):
        bad = []
        beta = _num(self.beta, "beta")
        for name, sp in self.spectra.items():
            try:
                z0, zt = auto_pick(sp.k, sp.lnA, beta)
                self.compute(name, z0, zt)
            except Exception as e:
                bad.append(f"{name}: {e}")
        if self.wcb.get():
            self.show_window()
        if not quiet:
            messagebox.showinfo("Auto-pick", f"Processed {len(self.spectra) - len(bad)} windows.\n"
                                "Please inspect each window and adjust ranges where needed." +
                                ("\n\nFailed:\n" + "\n".join(bad) if bad else ""))

    def apply_all(self):
        try:
            z0, zt = self._ranges()
        except ValueError as e:
            messagebox.showerror("Error", str(e)); return
        bad = []
        for name in self.spectra:
            try:
                self.compute(name, z0, zt)
            except Exception as e:
                bad.append(f"{name}: {e}")
        self.show_window()
        if bad:
            messagebox.showwarning("Some windows failed", "\n".join(bad))

    def fit_one(self):
        name = self.wcb.get()
        if not name:
            return
        sp, d = self.spectra[name], self.results[name]
        try:
            f = fit_model(sp.k, sp.lnA, d["beta"], (0, _num(self.kfit, "k max")), d["Zt"], max(d["Zb"], d["Zt"] + 1))
        except Exception as e:
            messagebox.showerror("Model fit", str(e)); return
        self.model_fits[name] = f
        self.show_window()

    def beta_scan(self):
        name = self.wcb.get()
        if not name:
            return
        sp = self.spectra[name]
        z0, zt = self._ranges()
        rows = beta_scan(sp.k, sp.lnA, z0, zt, krange=(0, _num(self.kfit, "k max")))
        top = tk.Toplevel(self); top.title(f"Beta scan - {name}")
        t = ttk.Treeview(top, columns=list(rows[0]), show="headings", height=len(rows))
        for c in rows[0]:
            t.heading(c, text=c); t.column(c, width=90, anchor="center")
        for r in rows:
            t.insert("", "end", values=[f"{v:.3f}" for v in r.values()])
        t.pack(fill="both", expand=True)
        ttk.Label(top, text="Choose beta from geology or the lowest misfit R, then enter it in the 'beta' box.\n"
                            "High beta can over-correct the spectrum and give unrealistically shallow Zb.",
                  padding=6).pack()

    # ================================================================ thermal
    def _plot_thermal(self, name):
        d = self.results.get(name)
        if not d:
            return
        tp = self._thermal_params()
        self.fig3.clf(); ax = self.fig3.add_subplot(111)
        if d["Zb"] > 0:
            z = np.linspace(0, d["Zb"] * 1.2, 200)
            T = geotherm(z, d["HeatFlow"], tp["T0"], tp["lam"], tp["H0"], tp["hr"])
            ax.plot(T, z, "r-", lw=2, label="Geotherm")
            for s in (-1, 1):
                Zs = d["Zb"] + s * d["dZb"]
                if Zs > 0:
                    from .thermal import heat_flow
                    q = heat_flow(Zs, tp["Tc"], tp["T0"], tp["lam"], tp["H0"], tp["hr"])
                    ax.plot(geotherm(z, q, tp["T0"], tp["lam"], tp["H0"], tp["hr"]), z, "r:", lw=1)
            ax.axhline(d["Zb"], color="k", ls="--", lw=1, label=f"Curie depth {d['Zb']:.1f} km")
            ax.axvline(tp["Tc"], color="0.5", ls=":", lw=1, label=f"Tc = {tp['Tc']:.0f} °C")
            ax.set_ylim(z.max(), 0); ax.set_xlim(0, None)
        ax.set_xlabel("Temperature (°C)"); ax.set_ylabel("Depth (km)"); ax.legend(); ax.grid(alpha=.3)
        ax.set_title(f"{name}: q = {d['HeatFlow']:.1f} mW/m², dT/dz = {d['Gradient']:.1f} °C/km")
        self.fig3.tight_layout(); self.can3.draw()
        self.out3.delete("1.0", "end")
        self.out3.insert("end", f"Window {name}\nZb = {d['Zb']:.2f} ± {d['dZb']:.2f} km\n"
                                f"Gradient = {d['Gradient']:.2f} ± {d['dGradient']:.2f} °C/km\n"
                                f"Heat flow = {d['HeatFlow']:.2f} ± {d['dHeatFlow']:.2f} mW/m²\n"
                                "(dotted lines: geotherms for Zb ± dZb)")

    def update_all_thermal(self):
        for name, (z0, zt) in list(self.picks.items()):
            self.compute(name, z0, zt)
        self.show_window()

    # ================================================================ results
    def table(self):
        rows = []
        for name in self.spectra:
            if name in self.results:
                x, y = self.centres.get(name, (np.nan, np.nan))
                r = dict(Window=name, x_km=x, y_km=y, **self.results[name])
                if name in self.model_fits:
                    f = self.model_fits[name]
                    r.update(Model_Zt=f["Zt"], Model_Zb=f["Zb"], Model_R=f["R"], Model_at_bound=f["at_bound"])
                rows.append(r)
        return pd.DataFrame(rows)

    def _tree_open(self, _):
        sel = self.tree.selection()
        if sel:
            self.wcb.set(sel[0]); self.show_window(); self.nb.select(self.t2)

    def _gridded(self):
        df = self.table().dropna(subset=["x_km", "y_km"])
        var = self.mapvar.get()
        if len(df) < 3:
            raise ValueError("Maps need window centres for at least 3 windows.")
        from scipy.interpolate import griddata
        x, y, v = df.x_km.values, df.y_km.values, df[var].values
        n = 150
        xi = np.linspace(x.min(), x.max(), n); yi = np.linspace(y.min(), y.max(), n)
        X, Y = np.meshgrid(xi, yi)
        Z = griddata((x, y), v, (X, Y), method=self.interp.get())
        return df, var, xi, yi, Z

    def draw_map(self):
        try:
            df, var, xi, yi, Z = self._gridded()
        except Exception as e:
            messagebox.showerror("Map", str(e)); return
        units = dict(Zt="km", Z0="km", Zb="km", dZb="km", Gradient="°C/km", HeatFlow="mW/m²")[var]
        self.fig4.clf(); ax = self.fig4.add_subplot(111)
        cmap = "inferno_r" if var in ("Zt", "Z0", "Zb") else ("viridis" if var == "dZb" else "inferno")
        cs = ax.contourf(xi, yi, Z, 15, cmap=cmap)
        ax.contour(xi, yi, Z, 15, colors="k", linewidths=.3)
        self.fig4.colorbar(cs, ax=ax, label=f"{var} ({units})")
        ax.plot(df.x_km, df.y_km, "k+", ms=6)
        for _, r in df.iterrows():
            ax.annotate(r.Window, (r.x_km, r.y_km), fontsize=6, xytext=(2, 2), textcoords="offset points")
        ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)"); ax.set_aspect("equal")
        ax.set_title(f"{var} ({self.interp.get()} interpolation of window-centre values)")
        self.fig4.tight_layout(); self.can4.draw()

    def export_table(self):
        df = self.table()
        if df.empty:
            messagebox.showinfo("Nothing yet", "No results to export."); return
        p = filedialog.asksaveasfilename(defaultextension=".xlsx", initialfile="CuriePy_results.xlsx",
                                         filetypes=[("Excel", "*.xlsx"), ("CSV", "*.csv")])
        if not p:
            return
        if p.lower().endswith(".csv"):
            df.round(5).to_csv(p, index=False)
        else:
            with pd.ExcelWriter(p) as w:
                df.round(5).to_excel(w, sheet_name="Results", index=False)
                df[["Zt", "Z0", "Zb", "dZb", "Gradient", "HeatFlow"]].describe().round(3).to_excel(w, sheet_name="Statistics")
                pd.DataFrame({"Parameter": list(self.th) + ["beta", "uncertainty", "taper", "extension", "detrend"],
                              "Value": [v.get() for v in self.th.values()] +
                                       [self.beta.get(), self.err.get(), self.taper.get(), self.extend.get(),
                                        self.detrend.get()]}).to_excel(w, sheet_name="Settings", index=False)
        messagebox.showinfo("Saved", p)

    def export_pdf(self):
        if not self.results:
            return
        p = filedialog.asksaveasfilename(defaultextension=".pdf", initialfile="CuriePy_spectra.pdf")
        if not p:
            return
        beta = _num(self.beta, "beta")
        with PdfPages(p) as pdf:
            for name in self.spectra:
                if name not in self.picks:
                    continue
                sp = self.spectra[name]
                r = centroid_depths(sp.k, sp.lnA, *self.picks[name], self.results[name]["beta"], self.err.get())
                f = plt.figure(figsize=(11, 4.5))
                self._plot_spectrum(name, r, fig=f)
                pdf.savefig(f); plt.close(f)
        messagebox.showinfo("Saved", p)

    def export_grid(self):
        try:
            df, var, xi, yi, Z = self._gridded()
        except Exception as e:
            messagebox.showerror("Map", str(e)); return
        p = filedialog.asksaveasfilename(defaultextension=".grd", initialfile=f"CuriePy_{var}.grd")
        if p:
            write_surfer_ascii(p, Grid(Z, xi[0], yi[0], xi[1] - xi[0], yi[1] - yi[0]))
            messagebox.showinfo("Saved", f"{p}\n(Surfer ASCII grid, coordinates in km)")

    def save_map(self):
        p = filedialog.asksaveasfilename(defaultextension=".png", initialfile=f"CuriePy_{self.mapvar.get()}_map.png",
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if p:
            self.fig4.savefig(p, dpi=300); messagebox.showinfo("Saved", p)


def main():
    CuriePyApp().mainloop()


if __name__ == "__main__":
    main()
