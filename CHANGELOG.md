# Changelog

## 1.1.2 (December 2026)
- Quality flags: every window is checked for non-physical results (Zt ≤ 0, Z0 ≤ 0, Zb ≤ Zt) and weak straight-line fits (R² < 0.8). Flagged windows are listed in a warning after batch processing, shown in red in the results table, circled in red on the maps and described in a new `Flags` column of the exported results.
- New function `curiepy.depth.quality_flags` and a test for it (9 automated tests).

## 1.1.1 (December 2026)
- First complete public release on GitHub, with the full folder structure (`curiepy/`, `tests/`, `validation/`, `examples/`, `docs/`).
- Contains the MAGCPD-compatible mode, Geosoft grid reader, unit and fractal-exponent conversions, and the Benue Trough example described in the SoftwareX article.
- The GitHub release tagged v1.1.0 (Zenodo 10.5281/zenodo.25430160) was uploaded incompletely (files without folders, older code) and should not be used.

## 1.1.0
- MAGCPD-compatible spectrum, uncertainty, misfit and flight-height correction; Geosoft grid reader; exponent conventions.

## 1.0.0
- First version: centroid and modified centroid methods, forward model, thermal model, GUI.
