"""CuriePy: free, open-source Curie point depth and heat-flow analysis of magnetic data."""
__version__ = "1.1.1"

from .io import Grid, read_grid, read_spectra_table, write_surfer_ascii  # noqa: F401
from .spectral import make_windows, raas, Spectrum, Window  # noqa: F401
from .depth import centroid_depths, auto_pick, model_lnA, misfit, fit_model, beta_scan  # noqa: F401
from .thermal import gradient, heat_flow, geotherm, propagate  # noqa: F401
from .synthetic import layer_anomaly  # noqa: F401
