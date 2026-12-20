# CuriePy

**Free, open-source software for estimating Curie point depth, geothermal gradient and surface heat flow from magnetic anomaly data.**

CuriePy is written entirely in Python and uses only free libraries (NumPy, SciPy, Matplotlib, pandas). It runs on Windows, macOS and Linux and needs no commercial licence. Everything it does can be run from the graphical interface or from scripts.

## What it does

| Step | Features |
|---|---|
| Input | Surfer grids (ASCII, Surfer 6 and Surfer 7 binary), GeoTIFF (optional `tifffile`), XYZ/CSV point grids, NumPy arrays, **or** pre-computed radially averaged spectra in Excel/CSV (k in cycles/km or rad/km; ln P, ln A, P or A) |
| Windowing | Square windows of any size and spacing (e.g. 50 % overlap); coverage check; map of window positions |
| Spectrum | First-order detrending, optional Hann/Tukey taper, optional mirror extension, 2-D FFT, radially averaged amplitude spectrum in rad/km |
| Depths | Centroid method (β = 1) and modified centroid method for fractal magnetisation (β > 1); interactive range picking by dragging on the graphs; automatic picking; forward modelling of the spectrum (Li et al. 2013) with RMS misfit; β scan |
| Uncertainty | Regression standard error of each slope, or σ/(k₂−k₁) (Okubo & Matsunaga 1994); ΔZb = √((2ΔZ0)² + ΔZt²); propagated to gradient and heat flow |
| Thermal | Gradient (Tc − T0)/Zb; heat flow with exponentially decreasing radiogenic heat production; 1-D steady-state geotherm with uncertainty band |
| Checks | Each window is flagged if Zt ≤ 0, Z0 ≤ 0 or Zb ≤ Zt, or if a fit has R² < 0.8; flagged windows are listed after batch processing, shown in red in the table, circled on the maps and described in the exported `Flags` column |
| Output | Results table (Excel/CSV, with settings sheet), PDF of all spectra plots, maps of Zt, Z0, Zb, ΔZb, gradient and heat flow, gridded maps as Surfer grids, figures as PNG/PDF/SVG |

## MAGCPD-compatible mode (version 1.1)

CuriePy implements the expressions of MAGCPD (Carrillo-de la Cruz et al. 2020, *Earth Sci Inform*):

* Spectrum: choose **MAGCPD** on tab 1 for the mean of ln|F| per ring, with rings whose 95 % confidence interval exceeds 1 dropped.
* Depths: ln A + ½(β−1) ln k against k gives Zt; ln(A/k) + ½(β−1) ln k gives Z0; Zb = 2Z0 − Zt (Li et al. 2013).
  With k in **cycles/km** (MAGCPD, Oasis montaj) the depth is −slope/2π; with k in **rad/km** it is −slope.
  CuriePy computes in rad/km and can display either unit.
* Fractal exponent conventions: β (modified centroid, MAGCPD), α = β − 1 (de-fractal, Salem et al. 2014),
  or the power-spectrum β of Bansal et al. (2011) and Lawal & Nwankwo (2017), also β − 1.
* Flight altitude (km) is subtracted from Zt, Z0 and Zb, as in MAGCPD.
* Uncertainty `magcpd`: σ/(k₂ − k₁) with σ = √(Σres²/n); ΔZb = √((2ΔZ0)² + ΔZt²).
* Misfit R (MAGCPD Eq. 14), heat flow (Eq. 17) and geotherm (Eq. 18).
* Reads Geosoft grids straight from Oasis montaj (compressed or uncompressed) as well as GeoTIFF and Surfer.

`python validation/reproduce_magcpd.py path/to/MAGCPD` reproduces MAGCPD's published example window and synthetic test
(Zt, Z0, Zb, uncertainties and heat flow identical to two decimals; see `validation/results/magcpd_reproduction.txt`).

## Which divisor? (a common source of error)

| Spectrum fitted | k in rad/km | k in cycles/km |
|---|---|---|
| Amplitude, ln A | depth = −slope | depth = −slope / 2π |
| Power, ln P | depth = −slope / 2 | depth = −slope / 4π |

## Installation

1. Install Python 3.9 or newer (free, from python.org). On Windows, tick "Add Python to PATH". Tkinter comes with the standard installer.
2. In a terminal, inside this folder:

```
pip install -e .
```

3. Start the program:

```
curiepy-gui
```
or `python -m curiepy`.

To make a stand-alone Windows program that runs without Python: `pip install pyinstaller` then `pyinstaller --onefile --windowed --name CuriePy curiepy/__main__.py`.

## Quick start (GUI)

1. **Data & windows**: load a grid, set the window size and centre spacing, then click *Create windows and spectra*. Alternatively, load pre-computed spectra (one Excel sheet per window) and, optionally, a CSV of window centres (name, x, y) so that maps can be drawn.
2. **Spectrum & depths**: every window is picked automatically first. Step through the windows and drag across the points on each graph to set the fitting ranges. Set β for fractal magnetisation, run *Fit forward model* or *Beta scan* to check the result.
3. **Thermal model**: enter Tc, T0, λ, H0 and hr. The geotherm and heat flow update for each window.
4. **Results & maps**: view the table, draw maps and export everything.

## Scripting

```python
import curiepy as cp
g = cp.read_grid("anomaly.grd", unit="m")
for w in cp.make_windows(g, size_km=200, step_km=100):
    s = cp.raas(w.data, g.dx)
    z0, zt = cp.auto_pick(s.k, s.lnA)
    r = cp.centroid_depths(s.k, s.lnA, z0, zt, beta=1.0)
    print(w.name, w.xc, w.yc, r.Zt, r.Z0, r.Zb, r.dZb, cp.heat_flow(r.Zb))
```

## Reproducing the paper

```
python validation/run_synthetic.py     # synthetic tests  -> validation/results/
python examples/case_study.py          # case study       -> examples/results/
python validation/reproduce_magcpd.py MAGCPD   # comparison with MAGCPD (git clone https://github.com/juanxo90/MAGCPD)
python -m pytest tests                 # unit tests
```

## Good practice

* Use windows at least 5–10 times larger than the expected Curie depth.
* Zt is well determined; Zb depends strongly on the low-wavenumber range used for Z0. Always inspect each window, report the wavenumber ranges used, and check the result with the forward model.
* A spectrum without a low-wavenumber peak usually means the window is too small to resolve the base of the magnetic layer.
* Choose β from independent information where possible; a high β over-corrects the spectrum and gives unrealistically shallow Zb.

## Licence

MIT (see `LICENSE`).
