"""Combine the 84 WOA23 monthly 1° files into one compact cube for exploration.

Keeps only the objectively analysed mean (``*_an``) and the number of
observations (``*_dd``) for each variable, on dims (month, depth, lat, lon).
Depth is cut at 1500 m (the monthly limit for T, S, O2, AOU); nutrients stop at
800 m in the monthly files and are NaN below that.

    uv run python scripts/download_woa_monthly.py   # first
    uv run python scripts/build_woa_monthly_cube.py

Output: data/processed/woa23_monthly_1deg.nc
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from marine_navigation import woa

# short name -> (WOA folder, file/variable code)
VARS = {
    "T": ("temperature", "t"),
    "S": ("salinity", "s"),
    "O2": ("oxygen", "o"),
    "AOU": ("AOU", "A"),
    "NO3": ("nitrate", "n"),
    "PO4": ("phosphate", "p"),
    "SiO4": ("silicate", "i"),
}
MAX_DEPTH = 1500.0
OUT = woa.PROJECT_ROOT / "data" / "processed" / "woa23_monthly_1deg.nc"


def load_variable(folder: str, code: str) -> tuple[xr.DataArray, xr.DataArray]:
    an, dd = [], []
    for m in range(1, 13):
        ds = woa.open_woa(folder, period=f"{m:02d}").isel(time=0, drop=True)
        ds = ds.sel(depth=slice(0, MAX_DEPTH))
        an.append(ds[f"{code}_an"].astype("float32"))
        dd.append(ds[f"{code}_dd"].fillna(0).astype("int32"))
    month = xr.DataArray(np.arange(1, 13), dims="month", name="month")
    return xr.concat(an, month), xr.concat(dd, month)


def main() -> None:
    out = {}
    for short, (folder, code) in VARS.items():
        print(f"loading {short}", flush=True)
        an, dd = load_variable(folder, code)
        out[short] = an.reindex(depth=out["T"].depth if "T" in out else an.depth)
        out[f"{short}_nobs"] = dd.reindex_like(out[short]).fillna(0).astype("int32")
        out[short].attrs = {"units": woa.VARIABLES[folder][2], "long_name": woa.VARIABLES[folder][3],
                            "source": f"WOA23 {code}_an (objectively analysed mean)"}
        out[f"{short}_nobs"].attrs = {"long_name": f"number of observations ({code}_dd)"}
    ds = xr.Dataset(out)
    ds.attrs = {"title": "WOA23 monthly climatology, 1 degree, 0-1500 m",
                "spans": "T,S: decav (1955-2022); O2, AOU, nutrients: all (1965-2022)"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars}
    ds.to_netcdf(OUT, encoding=enc)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.0f} MB)")
    print(ds)


if __name__ == "__main__":
    main()
