"""Input/output: magnetic anomaly grids and pre-computed spectra.

Supported grid formats (no commercial software needed):
  * Surfer ASCII grid (DSAA), Surfer 6 binary (DSBB), Surfer 7 binary (DSRB)
  * Uncompressed Geosoft grids (e.g. 'Geosoft short', as used by MAGCPD)
  * GeoTIFF (single band)  -- needs the optional package ``rasterio`` or ``tifffile``
  * Regular XYZ / CSV point tables (x, y, value), e.g. Oasis montaj / Surfer exports
  * NumPy ``.npy`` / ``.npz`` arrays (spacing given by the user)

Every reader returns a :class:`Grid` with coordinates in **kilometres**.
"""
from __future__ import annotations

import os
import struct
from dataclasses import dataclass

import numpy as np
import pandas as pd

SURFER_BLANK = 1.70141e38


@dataclass
class Grid:
    z: np.ndarray            # (ny, nx), row 0 = southern-most row, NaN = no data
    x0: float                # x of column 0 (km)
    y0: float                # y of row 0 (km)
    dx: float                # spacing in x (km)
    dy: float                # spacing in y (km)
    name: str = ""

    @property
    def nx(self):
        return self.z.shape[1]

    @property
    def ny(self):
        return self.z.shape[0]

    @property
    def x(self):
        return self.x0 + self.dx * np.arange(self.nx)

    @property
    def y(self):
        return self.y0 + self.dy * np.arange(self.ny)

    @property
    def extent(self):
        return (self.x0 - self.dx / 2, self.x0 + self.dx * (self.nx - .5),
                self.y0 - self.dy / 2, self.y0 + self.dy * (self.ny - .5))


def _scale(g: Grid, unit: str) -> Grid:
    f = {"km": 1.0, "m": 1e-3}[unit]
    return Grid(g.z, g.x0 * f, g.y0 * f, g.dx * f, g.dy * f, g.name)


# ------------------------------------------------------------- Surfer grids
def _read_surfer_ascii(path):
    with open(path) as fh:
        tok = fh.read().split()
    nx, ny = int(tok[1]), int(tok[2])
    xlo, xhi, ylo, yhi = map(float, tok[3:7])
    z = np.array(tok[9:9 + nx * ny], dtype=float).reshape(ny, nx)
    return z, xlo, ylo, (xhi - xlo) / (nx - 1), (yhi - ylo) / (ny - 1)


def _read_surfer6_bin(path):
    with open(path, "rb") as fh:
        fh.read(4)
        nx, ny = struct.unpack("<hh", fh.read(4))
        xlo, xhi, ylo, yhi, _, _ = struct.unpack("<6d", fh.read(48))
        z = np.frombuffer(fh.read(4 * nx * ny), dtype="<f4").astype(float).reshape(ny, nx)
    return z, xlo, ylo, (xhi - xlo) / (nx - 1), (yhi - ylo) / (ny - 1)


def _read_surfer7_bin(path):
    with open(path, "rb") as fh:
        data = fh.read()
    pos = 0
    z = None
    while pos < len(data):
        tag, size = struct.unpack_from("<4si", data, pos)
        pos += 8
        if tag == b"GRID":
            ny, nx, xlo, ylo, dx, dy, _, _, _, blank = struct.unpack_from("<ii8d", data, pos)
        elif tag == b"DATA":
            z = np.frombuffer(data, dtype="<f8", count=nx * ny, offset=pos).reshape(ny, nx).copy()
            z[z >= blank * 0.999] = np.nan
            return z, xlo, ylo, dx, dy
        pos += size if tag != b"DSRB" else size
    raise ValueError("No DATA section found in Surfer 7 grid")


def read_surfer(path, unit="m") -> Grid:
    with open(path, "rb") as fh:
        magic = fh.read(4)
    reader = {b"DSAA": _read_surfer_ascii, b"DSBB": _read_surfer6_bin, b"DSRB": _read_surfer7_bin}.get(magic)
    if reader is None:
        raise ValueError("Not a Surfer grid (DSAA / DSBB / DSRB)")
    z, x0, y0, dx, dy = reader(path)
    z = np.where(np.abs(z) >= SURFER_BLANK * 0.999, np.nan, z)
    return _scale(Grid(z, x0, y0, dx, dy, os.path.basename(path)), unit)


def write_surfer_ascii(path, g: Grid):
    """Write a Surfer ASCII (DSAA) grid (coordinates as stored in ``g``)."""
    z = np.where(np.isnan(g.z), SURFER_BLANK, g.z)
    with open(path, "w") as fh:
        fh.write(f"DSAA\n{g.nx} {g.ny}\n{g.x0} {g.x[-1]}\n{g.y0} {g.y[-1]}\n")
        fh.write(f"{np.nanmin(g.z)} {np.nanmax(g.z)}\n")
        for row in z:
            fh.write(" ".join(f"{v:.6g}" for v in row) + "\n")


# ------------------------------------------------------------- Geosoft grids
def read_geosoft(path, unit="m") -> Grid:
    """Geosoft binary grid (.grd) as written by Oasis montaj: uncompressed (e.g.
    'Geosoft short', as read by MAGCPD's getgrd2.m) or zlib-compressed (the Oasis
    default).  Colour (RGB) grids are not supported."""
    with open(path, "rb") as fh:
        h = fh.read(512)
        es, sf, ne, nv, kx = struct.unpack_from("<5i", h, 0)
        de, dv, x0, y0, rot, zbase, zmult = struct.unpack_from("<7d", h, 20)
        compressed = es > 1024
        if compressed:
            es = es % 1024
        code = {1: ("<i1" if sf else "<u1", None), 2: ("<i2", -32767), 4: ("<f4", -1e32), 8: ("<f8", -1e32)}
        if es not in code:
            raise ValueError(f"Unsupported Geosoft element size {es}")
        dt, dummy = code[es]
        if not compressed:
            raw = np.frombuffer(fh.read(abs(es) * ne * nv), dtype=dt).astype(float)
        else:
            # Compressed Geosoft grid: block table, then zlib-compressed blocks of vectors
            import zlib
            magic, comp_type, nblocks, vpb = struct.unpack("<4i", fh.read(16))
            offsets = struct.unpack(f"<{nblocks}q", fh.read(8 * nblocks))
            sizes = struct.unpack(f"<{nblocks}i", fh.read(4 * nblocks))
            parts = []
            for off, size in zip(offsets, sizes):
                fh.seek(off + 16)                       # each block starts with a 16-byte header
                parts.append(zlib.decompress(fh.read(size - 16)))
            raw = np.frombuffer(b"".join(parts), dtype=dt)[: ne * nv].astype(float)
            if comp_type not in (1, 2):
                raise ValueError(f"Unsupported Geosoft compression type {comp_type}")
    if es == 2:
        bad = raw == -32767
    else:
        bad = raw <= -1e31 if es >= 4 else np.zeros(raw.size, bool)
    z = raw / (zmult if zmult else 1.0) + zbase
    z[bad] = np.nan
    z = z.reshape(nv, ne)
    if kx != 1:                         # stored by columns
        z = z.T
        de, dv = dv, de
    return _scale(Grid(z, x0, y0, de, dv, os.path.basename(path)), unit)


def read_grid_any_grd(path, unit="m") -> Grid:
    with open(path, "rb") as fh:
        magic = fh.read(4)
    if magic in (b"DSAA", b"DSBB", b"DSRB"):
        return read_surfer(path, unit)
    return read_geosoft(path, unit)


# ------------------------------------------------------------- GeoTIFF
def read_geotiff(path, unit="m") -> Grid:
    try:
        import rasterio
        with rasterio.open(path) as src:
            z = src.read(1).astype(float)
            if src.nodata is not None:
                z[z == src.nodata] = np.nan
            t = src.transform
            dx, dy = t.a, -t.e
            x0 = t.c + dx / 2
            ytop = t.f - dy / 2
        z = z[::-1]                                   # make row 0 the southern row
        y0 = ytop - dy * (z.shape[0] - 1)
        return _scale(Grid(z, x0, y0, dx, dy, os.path.basename(path)), unit)
    except ImportError:
        pass
    try:
        import tifffile
    except ImportError as e:
        raise ImportError("Reading GeoTIFF needs 'rasterio' or 'tifffile' (pip install tifffile)") from e
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        z = page.asarray().astype(float)
        tags = page.tags
        scale = tags.get("ModelPixelScaleTag")
        tie = tags.get("ModelTiepointTag")
        nod = tags.get("GDAL_NODATA")
    if nod is not None:
        z[z == float(nod.value)] = np.nan
    if scale is None or tie is None:
        raise ValueError("GeoTIFF has no georeferencing tags")
    dx, dy = scale.value[0], scale.value[1]
    x0 = tie.value[3] + dx / 2
    ytop = tie.value[4] - dy / 2
    z = z[::-1]
    y0 = ytop - dy * (z.shape[0] - 1)
    return _scale(Grid(z, x0, y0, dx, dy, os.path.basename(path)), unit)


# ------------------------------------------------------------- XYZ / CSV
def read_xyz(path, unit="m", cols=(0, 1, 2)) -> Grid:
    """Regularly gridded x, y, z points (any order, blank rows allowed)."""
    sep = "," if path.lower().endswith(".csv") else r"\s+"
    df = pd.read_csv(path, sep=sep, header=None, comment="/", engine="python")
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    x, y, v = (df.iloc[:, c].values for c in cols)
    xs, ys = np.unique(np.round(x, 6)), np.unique(np.round(y, 6))
    dx, dy = np.median(np.diff(xs)), np.median(np.diff(ys))
    ix = np.rint((x - xs[0]) / dx).astype(int)
    iy = np.rint((y - ys[0]) / dy).astype(int)
    z = np.full((iy.max() + 1, ix.max() + 1), np.nan)
    z[iy, ix] = v
    return _scale(Grid(z, xs[0], ys[0], dx, dy, os.path.basename(path)), unit)


def read_npy(path, spacing_km=1.0) -> Grid:
    z = np.load(path)
    if isinstance(z, np.lib.npyio.NpzFile):
        z = z[z.files[0]]
    return Grid(np.asarray(z, float), 0.0, 0.0, spacing_km, spacing_km, os.path.basename(path))


def read_grid(path, unit="m", spacing_km=1.0) -> Grid:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".grd":
        return read_grid_any_grd(path, unit)
    if ext in (".tif", ".tiff"):
        return read_geotiff(path, unit)
    if ext in (".xyz", ".csv", ".txt", ".dat"):
        return read_xyz(path, unit)
    if ext in (".npy", ".npz"):
        return read_npy(path, spacing_km)
    raise ValueError(f"Unsupported grid format: {ext}")


# ------------------------------------------------------------- spectra tables
def read_spectra_table(path, k_unit="cycles/km", y_kind="lnP"):
    """Read pre-computed radially averaged spectra (one sheet or file per window).

    Each sheet: first column wavenumber, second column ln(power) [y_kind='lnP'],
    ln(amplitude) ['lnA'], power ['P'] or amplitude ['A'].
    Returns {name: (k_rad_per_km, lnA)} with k converted to rad/km and the
    spectrum converted to ln(amplitude).
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        sheets = pd.read_excel(path, sheet_name=None)
    else:
        sheets = {os.path.splitext(os.path.basename(path))[0]: pd.read_csv(path, sep=None, engine="python")}
    out = {}
    for name, df in sheets.items():
        d = df.iloc[:, :2].apply(pd.to_numeric, errors="coerce").dropna()
        k, y = d.iloc[:, 0].values.astype(float), d.iloc[:, 1].values.astype(float)
        k = k * (2 * np.pi if k_unit == "cycles/km" else 1.0)
        lnA = {"lnP": 0.5 * y, "lnA": y, "P": 0.5 * np.log(np.clip(y, 1e-300, None)),
               "A": np.log(np.clip(y, 1e-300, None))}[y_kind]
        m = k > 0
        out[str(name)] = (k[m], lnA[m])
    return out
