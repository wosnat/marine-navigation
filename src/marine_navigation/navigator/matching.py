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


def matches_of(values: np.ndarray, i: int, tol) -> np.ndarray:
    """Boolean mask of the cells that match cell ``i``."""
    X = np.atleast_2d(np.asarray(values, dtype="float64").T).T
    return (np.abs(X - X[i]) <= np.asarray(tol, dtype="float64")).all(axis=1)


def wquantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    """Weighted quantile of x (weights w, e.g. cell areas)."""
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(c, q)])
