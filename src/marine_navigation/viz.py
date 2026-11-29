"""Shared figure style and map helpers for the exploration notebooks."""

from __future__ import annotations

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

TEXT, TEXT2, GRID, LAND, EMPTY = "#0b0b0b", "#52514e", "#d9d8d3", "#d4d3cf", "#e9e8e4"
# categorical slots, fixed order (validated palette); max 8 per chart
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("blue_red", ["#0e3d7e", "#257de0", "#efefef", "#ec4647", "#8f1d1e"])
PROJ, PC = ccrs.Robinson(central_longitude=-160), ccrs.PlateCarree()


def setup_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
        "axes.labelcolor": TEXT2, "axes.edgecolor": GRID, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    })


def map_axes(fig, *grid, title: str = ""):
    ax = fig.add_subplot(*grid, projection=PROJ)
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor=LAND, edgecolor="none", zorder=2)
    ax.set_title(title, loc="left")
    return ax


def show_map(ax, da, cmap, **kw):
    """Draw a (lat, lon) DataArray on a 1° global grid; NaN stays transparent.

    Uses imshow, not pcolormesh: cartopy's pcolormesh paints masked (NaN) cells with the
    top colormap colour on non-PlateCarree projections.
    """
    cmap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    da = da.sortby("lat")
    return ax.imshow(np.ma.masked_invalid(da.values), origin="lower", extent=(-180, 180, -90, 90),
                     transform=PC, interpolation="nearest", regrid_shape=(900, 1800),
                     cmap=cmap.with_extremes(bad="none"), **kw)
