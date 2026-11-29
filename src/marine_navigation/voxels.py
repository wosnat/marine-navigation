"""Shared definitions for the voxel (cell x depth x month) water-type analysis.

Notebook ``10_make_voxel_types`` fits the clusters and writes ``TYPES_FILE``;
notebooks ``11``-``13`` only read it.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from marine_navigation.woa import PROJECT_ROOT

PROCESSED = PROJECT_ROOT / "data" / "processed"
CUBE_FILE = PROCESSED / "woa23_monthly_1deg.nc"          # scripts/build_woa_monthly_cube.py
TYPES_FILE = PROCESSED / "woa23_voxel_types.nc"           # labels; committed to git
SCORES_FILE = PROCESSED / "woa23_voxel_scores.nc"         # margins, reliability; not committed
TYPES_SUMMARY = PROCESSED / "woa23_voxel_types_summary.csv"
VARIANTS_SUMMARY = PROCESSED / "woa23_voxel_variants_summary.csv"

VARS_C = ["T", "S", "AOU", "NO3", "PO4", "SiO4"]   # set C: the main clustering
MAX_DEPTH = 800.0                                   # monthly nutrients stop at 800 m
LABEL = {"T": "Temperature", "S": "Salinity", "AOU": "AOU",
         "NO3": "Nitrate", "PO4": "Phosphate", "SiO4": "Silicate"}
DIMS = ("month", "depth", "lat", "lon")
# A voxel is borderline when its second-nearest type centre is less than ~11% farther than
# its own: margin = 1 - d(nearest)/d(second) < BORDERLINE_MARGIN. About 10% of the volume;
# about half of these voxels change type under small changes to the method.
BORDERLINE_MARGIN = 0.1


def layer_thickness(depth: np.ndarray) -> np.ndarray:
    """Thickness (m) of the layer around each standard level, from 0 to the deepest level."""
    edges = np.concatenate([[0], (depth[1:] + depth[:-1]) / 2, [depth[-1]]])
    return np.diff(edges)


def volume_weights(ds: xr.Dataset) -> xr.DataArray:
    """Relative voxel volume: cos(lat) x layer thickness, on (depth, lat)."""
    th = xr.DataArray(layer_thickness(ds.depth.values), dims="depth", coords={"depth": ds.depth})
    return np.cos(np.deg2rad(ds.lat)) * th


def area_weights(ds: xr.Dataset) -> xr.DataArray:
    return np.cos(np.deg2rad(ds.lat))


def load_cube() -> xr.Dataset:
    """The monthly 1° values, cut to the set C depth range."""
    return xr.open_dataset(CUBE_FILE).sel(depth=slice(0, MAX_DEPTH))


def load_types(scores: bool = True) -> xr.Dataset:
    """Water-type labels (1..K, NaN outside the ocean), plus margins and reliability scores.

    ``type`` is the assigned type, ``type2`` the second-nearest, ``borderline`` is 1 where
    margin < BORDERLINE_MARGIN; ``type_<variant>`` are the comparison fits.

    Labels come from the committed ``TYPES_FILE``; scores from ``SCORES_FILE``, which
    notebook 10 writes (needs the monthly cube, so it is not in git).
    """
    ds = xr.open_dataset(TYPES_FILE)
    if scores:
        sc = xr.open_dataset(SCORES_FILE)
        ds = xr.merge([ds, sc], combine_attrs="override")
    return ds


def voxel_matrix(ds: xr.Dataset, variables: list[str] = VARS_C):
    """Voxel table as used by notebook 10: complete voxels only, z-scored by volume weight.

    Returns ``X`` (n_voxels x n_vars, float32), ``idx`` (flat indices into the
    (month, depth, lat, lon) cube), ``w`` (volume weights), ``mu`` and ``sd``.
    """
    shape = tuple(ds.sizes[d] for d in DIMS)
    vals = [ds[v].transpose(*DIMS).values.ravel() for v in variables]
    idx = np.flatnonzero(np.all([np.isfinite(a) for a in vals], axis=0))
    _, z_i, y_i, _ = np.unravel_index(idx, shape)
    w = np.cos(np.deg2rad(ds.lat.values))[y_i] * layer_thickness(ds.depth.values)[z_i]
    X = np.stack([a[idx] for a in vals], axis=1).astype("float64")
    mu = np.average(X, axis=0, weights=w)
    sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w))
    return ((X - mu) / sd).astype("float32"), idx, w, mu, sd
