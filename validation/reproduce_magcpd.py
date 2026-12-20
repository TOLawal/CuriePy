"""Reproduce the published MAGCPD results (Carrillo-de la Cruz et al. 2020) with CuriePy.

Needs the MAGCPD example data:  git clone https://github.com/juanxo90/MAGCPD
Run:  python validation/reproduce_magcpd.py path/to/MAGCPD
Wavenumber ranges are given in cycles/km, as in MAGCPD; CuriePy works in rad/km."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import curiepy as cp
from curiepy.io import read_geosoft, read_geotiff
from curiepy.spectral import raas_magcpd
from curiepy.depth import centroid_depths, misfit_magcpd

root = sys.argv[1] if len(sys.argv) > 1 else "MAGCPD"
TWO_PI = 2 * np.pi
cases = [
    # name, grid, reader, beta, altitude, Z0 range, Zt range (cycles/km), thermal (T0, lambda, H0, hr), published values
    ("MAGCPD example window (example.grd, mc_example.png)", "data/grd/example.grd", read_geosoft, 2.9, 0.305,
     (0.0142, 0.0334), (0.0380, 0.0953), (20, 2.2, 2.5, 10),
     dict(Zt="1.57 ± 0.31", Z0="11.17 ± 0.78", Zb="20.77 ± 1.15*", R="0.1446", qs="73.8004")),
    ("MAGCPD synthetic test (synt_200.tif, Fig. 3 / Table 1)", "data/tif/synt_200.tif", read_geotiff, 3.0, 0.0,
     (0.0099, 0.0301), (0.0849, 0.1801), (20, 2.2, 2.5, 10),
     dict(Zt="0.31 ± 0.10", Z0="5.31 ± 0.86", Zb="10.30 ± 1.72", R="0.0921", qs="128.9785")),
]
for name, f, reader, beta, alt, z0c, ztc, (T0, lam, H0, hr), pub in cases:
    g = reader(os.path.join(root, f), "m")
    s = raas_magcpd(g.z, g.dx)
    eps = 0.0
    r = centroid_depths(s.k, s.lnA, (z0c[0] * TWO_PI * (1 - eps), z0c[1] * TWO_PI * (1 + eps)),
                        (ztc[0] * TWO_PI * (1 - eps), ztc[1] * TWO_PI * (1 + eps)), beta, "magcpd", alt)
    R, _ = misfit_magcpd(s.k, s.lnA, r.Zt, r.Zb, beta, r.zt_kmax, alt)
    q = cp.heat_flow(r.Zb, 580, T0, lam, H0, hr)
    print(name)
    print(f"  CuriePy : Zt {r.Zt:.2f} ± {r.dZt:.2f}  Z0 {r.Z0:.2f} ± {r.dZ0:.2f}  Zb {r.Zb:.2f} ± {r.dZb:.2f}  R {R:.4f}  qs {q:.4f}")
    print(f"  MAGCPD  : Zt {pub['Zt']}  Z0 {pub['Z0']}  Zb {pub['Zb']}  R {pub['R']}  qs {pub['qs']}")
print("* screenshot made with the earlier dZb formula sqrt(2 dZ0^2 + dZt^2), corrected in MAGCPD's code to "
      "sqrt((2 dZ0)^2 + dZt^2) (see the MAGCPD README); CuriePy uses the corrected formula.")
