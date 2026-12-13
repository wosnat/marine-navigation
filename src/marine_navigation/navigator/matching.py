"""Hard-cutoff matching: the simplest ideal navigator.

A reading at one cell *matches* another cell when every cue differs by no more than its
tolerance (the navigator's sensing precision). The matched area of a cell is the total area
of all cells it matches, itself included: small = the cues nearly pinpoint the location.
"""

from __future__ import annotations

import numpy as np


def matched_area(values: np.ndarray, areas: np.ndarray, tol, chunk: int = 2000) -> np.ndarray:
    """Matched area for every cell.

    values: (n_cells, n_cues) cue values (a 1-D array is treated as one cue).
    areas:  (n_cells,) cell areas.
    tol:    one tolerance per cue, in the cue's units.

    Compares every cell with every other cell, a block of ``chunk`` rows at a time to keep
    memory bounded (~chunk × n_cells × n_cues bytes).
    """
    X = np.atleast_2d(np.asarray(values, dtype="float64").T).T     # (n, k)
    X = (X / np.asarray(tol, dtype="float64")).astype("float32")    # now a match is |Δ| <= 1 per cue
    a = np.asarray(areas, dtype="float64")
    out = np.empty(len(X))
    for s in range(0, len(X), chunk):
        block = X[s:s + chunk]
        hit = (np.abs(block[:, None, :] - X[None, :, :]) <= 1).all(axis=2)   # (chunk, n) True = match
        out[s:s + chunk] = hit @ a
    return out


EARTH_RADIUS_KM = 6371.0


def _unit_vectors(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def match_stats(values: np.ndarray, areas: np.ndarray, tol, lat: np.ndarray, lon: np.ndarray,
                far_km: float = 1000.0, chunk: int = 1000) -> dict[str, np.ndarray]:
    """Matched area plus where the matches are, for every cell.

    Returns per-cell arrays:

    * ``area``: matched area (same as ``matched_area``).
    * ``error_km``: area-weighted mean great-circle distance from the cell to its matches.
      This is the expected localisation error of a navigator that, knowing only that it is
      somewhere among its matches, guesses one of them at random (in proportion to area).
    * ``far_share``: share of the matched area farther than ``far_km`` away (look-alikes
      far from home, i.e. aliasing rather than local blur).
    * ``other_hemisphere_share``: share of the matched area across the equator.
    """
    X = np.atleast_2d(np.asarray(values, dtype="float64").T).T
    X = (X / np.asarray(tol, dtype="float64")).astype("float32")
    a = np.asarray(areas, dtype="float64")
    xyz = _unit_vectors(np.asarray(lat), np.asarray(lon))
    north = np.asarray(lat) > 0
    n = len(X)
    tot, dist, far, hemi = (np.zeros(n) for _ in range(4))
    for s in range(0, n, chunk):
        hit = (np.abs(X[s:s + chunk, None, :] - X[None, :, :]) <= 1).all(axis=2)
        rows, cols = np.nonzero(hit)                      # matched pairs: (cell s+row, cell col)
        d = EARTH_RADIUS_KM * np.arccos(np.clip((xyz[s + rows] * xyz[cols]).sum(1), -1, 1))
        w = a[cols]
        m = len(hit)
        tot[s:s + m] = np.bincount(rows, weights=w, minlength=m)
        dist[s:s + m] = np.bincount(rows, weights=w * d, minlength=m)
        far[s:s + m] = np.bincount(rows, weights=w * (d > far_km), minlength=m)
        hemi[s:s + m] = np.bincount(rows, weights=w * (north[s + rows] != north[cols]), minlength=m)
    return {"area": tot, "error_km": dist / tot, "far_share": far / tot, "other_hemisphere_share": hemi / tot}


def matches_of(values: np.ndarray, i: int, tol) -> np.ndarray:
    """Boolean mask of the cells that match cell ``i``."""
    X = np.atleast_2d(np.asarray(values, dtype="float64").T).T
    return (np.abs(X - X[i]) <= np.asarray(tol, dtype="float64")).all(axis=1)


def wquantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    """Weighted quantile of x (weights w, e.g. cell areas)."""
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(c, q)])
