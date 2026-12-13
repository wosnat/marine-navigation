"""Where-am-I statistics for every month and cue set, at the surface.

For each climatological month and each cue set (T, S, O2 and their combinations, central and
optimistic tolerances), compute per ocean cell, with the hard-cutoff ideal navigator of
``marine_navigation.navigator.matching.match_stats``:

- area                    matched area (km²): ocean that feels the same as this cell
- error_km                area-weighted mean distance to the matched cells (localisation error)
- far_share               share of the matched area more than 1000 km away
- other_hemisphere_share  share of the matched area across the equator

Cells are those with T, S and O2 all present in that month (so every cue set is compared on
the same cells). Months run in parallel, one process each.

Writes
- data/processed/where_am_i_monthly.nc           per-cell maps (set, month, lat, lon); gitignored
- data/processed/where_am_i_monthly_summary.csv  one row per (set, month); committed

    uv run python scripts/compute_where_am_i_monthly.py      # ~10-20 min on 12 cores
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr

from marine_navigation import voxels as vx
from marine_navigation.navigator.matching import match_stats, wquantile

DEPTH = 0.0
TOL = {"T": 0.1, "S": 0.5, "O2": 20.0}       # central
TOL_OPT = {"T": 0.1, "S": 0.1, "O2": 5.0}    # optimistic
SETS = {                                     # name: (cues, tolerances)
    "T": (["T"], TOL),
    "S": (["S"], TOL),
    "O2": (["O2"], TOL),
    "T + S": (["T", "S"], TOL),
    "T + O2": (["T", "O2"], TOL),
    "S + O2": (["S", "O2"], TOL),
    "T + S + O2": (["T", "S", "O2"], TOL),
    "T + S (optimistic)": (["T", "S"], TOL_OPT),
    "T + S + O2 (optimistic)": (["T", "S", "O2"], TOL_OPT),
}
STATS = ["area", "error_km", "far_share", "other_hemisphere_share"]
OUT_NC = vx.PROJECT_ROOT / "data" / "processed" / "where_am_i_monthly.nc"
OUT_CSV = vx.PROJECT_ROOT / "data" / "processed" / "where_am_i_monthly_summary.csv"
CELL_KM2 = (np.pi / 180 * 6371.0) ** 2


def one_month(month: int):
    cube = vx.load_cube()
    F = {v: cube[v].sel(month=month, depth=DEPTH).load() for v in ("T", "S", "O2")}
    lat, lon = F["T"].lat.values, F["T"].lon.values
    ocean = np.all([np.isfinite(F[v].values) for v in F], axis=0)
    li, lo = np.nonzero(ocean)
    a = (CELL_KM2 * np.cos(np.deg2rad(lat)))[li]
    x = {v: F[v].values[ocean] for v in F}

    maps = np.full((len(SETS), len(STATS), len(lat), len(lon)), np.nan, dtype="float32")
    rows = []
    for k, (name, (names, tol)) in enumerate(SETS.items()):
        values = np.column_stack([x[n] for n in names])
        r = match_stats(values, a, [tol[n] for n in names], lat[li], lon[lo])
        for j, s in enumerate(STATS):
            maps[k, j][ocean] = r[s]
        share = 100 * r["area"] / a.sum()
        rows.append({
            "set": name, "month": month, "n_cells": int(ocean.sum()), "ocean_km2": a.sum(),
            "median_pct": wquantile(share, a, 0.5),
            "p10_pct": wquantile(share, a, 0.1),
            "p90_pct": wquantile(share, a, 0.9),
            "mean_error_km": np.average(r["error_km"], weights=a),
            "median_error_km": wquantile(r["error_km"], a, 0.5),
            "mean_far_share": np.average(r["far_share"], weights=a),
            "mean_other_hemisphere_share": np.average(r["other_hemisphere_share"], weights=a),
            "share_unique_within_1000km": np.average(r["far_share"] == 0, weights=a),
        })
        print(f"month {month:2d}  {name:26s} median {rows[-1]['median_pct']:7.3f}%", flush=True)
    return month, maps, rows, lat, lon


def main():
    with ProcessPoolExecutor(max_workers=12) as pool:
        results = sorted(pool.map(one_month, range(1, 13)))
    lat, lon = results[0][3], results[0][4]
    data = np.stack([r[1] for r in results], axis=1)   # (set, month, stat, lat, lon)
    ds = xr.Dataset(
        {s: (("set", "month", "lat", "lon"), data[:, :, j]) for j, s in enumerate(STATS)},
        coords={"set": list(SETS), "month": np.arange(1, 13), "lat": lat, "lon": lon},
        attrs={"depth_m": DEPTH, "tolerances_central": str(TOL), "tolerances_optimistic": str(TOL_OPT),
               "source": "scripts/compute_where_am_i_monthly.py"},
    )
    ds["area"].attrs["units"] = "km2"
    ds["error_km"].attrs["units"] = "km"
    ds.to_netcdf(OUT_NC)
    pd.DataFrame([row for r in results for row in r[2]]).to_csv(OUT_CSV, index=False, float_format="%.6g")
    print(f"wrote {OUT_NC} and {OUT_CSV}")


if __name__ == "__main__":
    main()
