"""Run with:  python -m pytest tests"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import curiepy as cp
from curiepy.io import Grid, write_surfer_ascii, read_surfer


def test_heat_flow_fourier():
    assert np.isclose(cp.heat_flow(22.0, 580, 20, 2.5), 2.5 * 560 / 22 * 1.0)


def test_geotherm_boundaries():
    q = cp.heat_flow(20.0, 580, 25, 2.5, H0=2.0, hr=10.0)
    T = cp.geotherm([0.0, 20.0], q, 25, 2.5, H0=2.0, hr=10.0)
    assert np.allclose(T, [25.0, 580.0])


def test_exact_lines_recover_depths():
    k = np.linspace(0.02, 2.0, 200)
    Zt, Z0 = 1.0, 10.0
    lnA = np.where(k < 0.3, 5 + np.log(k) - k * Z0, 3 - k * Zt)
    r = cp.centroid_depths(k, lnA, (0.02, 0.25), (0.5, 2.0))
    assert abs(r.Zt - Zt) < 1e-9 and abs(r.Z0 - Z0) < 1e-9 and abs(r.Zb - 19.0) < 1e-9


def test_synthetic_top_depth_and_model_fit():
    g = cp.layer_anomaly(n=512, Zt=1.0, Zb=20.0, seed=3)
    s = cp.raas(g.z[:300, :300], 1.0)
    z0, zt = cp.auto_pick(s.k, s.lnA)
    r = cp.centroid_depths(s.k, s.lnA, z0, zt)
    assert abs(r.Zt - 1.0) < 0.1
    f = cp.fit_model(s.k, s.lnA, 1.0, (0, 2.5), r.Zt, max(r.Zb, 5))
    assert abs(f["Zb"] - 20.0) < 8.0


def test_surfer_roundtrip(tmp_path):
    g = Grid(np.random.default_rng(0).normal(size=(20, 30)), 1000.0, 2000.0, 500.0, 500.0)
    p = tmp_path / "t.grd"; write_surfer_ascii(str(p), g)
    h = read_surfer(str(p), "m")
    assert h.nx == 30 and h.ny == 20 and np.isclose(h.dx, 0.5) and np.allclose(h.z, g.z, atol=1e-4)
