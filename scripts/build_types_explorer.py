"""Write the data files behind the water-type explorer page (docs/types_explorer/).

Reads the committed type labels plus the monthly cube and writes, into
``docs/types_explorer/data/``:

* ``maps.b64.txt``: base64 text of a gzip stream (artifact pages serve no binary files).
  Uncompressed it is, per representative depth x month x lat x lon, a little-endian uint16 per cell:
  bits 0-3 = type (0 = land / no data), bits 4-7 = second-nearest type, bit 8 = borderline,
  bits 9-12 = reliability decile (floor(10 x reliability), capped at 9).
  Layout is (depth, month, lat, lon) with lat running north to south.
* ``sections.b64.txt``: the same cell code on every 10th longitude (-175.5, -165.5, ... 174.5)
  at all 43 depth levels, layout (longitude, month, depth, lat south -> north), for the
  vertical sections.
* ``explorer.js`` / ``maps.js`` / ``sections.js``: the same data as scripts, so the page also opens from disk.
* ``explorer.json``: names, families, per-type summary, volume-weighted property
  distributions, a volume-weighted T-S sample, and type area share by depth x month.

Run:  uv run python scripts/build_types_explorer.py
"""

from __future__ import annotations

import base64
import gzip
import json

import numpy as np
import pandas as pd

import xarray as xr

from marine_navigation.voxels import (DIMS, SCORES_FILE, TYPES_SUMMARY, VARS_C, layer_thickness,
                                      load_cube, load_types)
from marine_navigation.woa import PROJECT_ROOT

OUT = PROJECT_ROOT / "docs" / "types_explorer" / "data"
MAP_DEPTHS = [0, 50, 100, 150, 200, 300, 400, 500, 650, 800]
N_TS = 40_000
N_BINS = 80
SEED = 0
SECTION_LONS = np.arange(-175.5, 180, 10.0)
WELL_OBSERVED = 0.4        # reliability threshold used for "well observed" in the summary

NAMES = {
    1: "Tropical surface water",
    2: "Subtropical high-salinity surface",
    3: "Subtropical central water",
    4: "Tropical thermocline water",
    5: "Brackish seas",
    6: "Tropical OMZ intermediate",
    7: "Subpolar surface and mode water",
    8: "North Pacific Intermediate Water",
    9: "Subantarctic water and AAIW",
    10: "Antarctic surface and upper CDW",
}
FAMILIES = [
    {"name": "Tropical", "types": [1, 4, 6]},
    {"name": "Subtropical", "types": [2, 3]},
    {"name": "High latitude", "types": [7, 9, 10]},
    {"name": "Regional", "types": [5, 8]},
]
UNITS = {"T": "°C", "S": "", "AOU": "µmol/kg", "NO3": "µmol/kg", "PO4": "µmol/kg",
         "SiO4": "µmol/kg"}
LABELS = {"T": "Temperature", "S": "Salinity", "AOU": "AOU", "NO3": "Nitrate",
          "PO4": "Phosphate", "SiO4": "Silicate"}


def wquantile(x, w, q):
    o = np.argsort(x, kind="stable")
    c = np.cumsum(w[o]) / w.sum()
    return np.interp(q, c, x[o])


def pair_transitions(typ, t2, bl, depth, lat, centroids_z):
    """Boundary and seasonal-switch statistics between pairs of types.

    * ``border``: share of the 0-800 m volume (all months) that is borderline between a and b
      (assigned a with b second-nearest, or the reverse); symmetric 10 x 10.
    * ``switch``: share of month-to-month steps (Dec -> Jan included), by volume, in which a
      voxel changes between a and b; symmetric 10 x 10.
    * ``depthMonth``: for each pair with a border share above 0.05%, the share of the ocean
      area at each depth (43 levels) and month that is a-b borderline; key "a-b" with a < b.
    * ``centroidsZ``: type centres in the z-scored units used by k-means (10 x 6).
    * ``switchMonthly``: [step][a][b], share of the ocean volume that is type a in month
      ``step`` and type b in the next month (step 11 = Dec -> Jan); directional.
    * ``typeVolMonthly``: [month][a], share of the ocean volume in type a, so that
      switchMonthly / typeVolMonthly is the monthly rate a -> b.
    """
    K = 10
    vw = np.cos(np.deg2rad(lat))[None, None, :, None] * layer_thickness(depth)[None, :, None, None]
    ocean = typ > 0
    total = float((ocean * vw).sum())

    border = np.zeros((K + 1, K + 1))
    m = (bl > 0) & ocean
    np.add.at(border, (typ[m], t2[m]), np.broadcast_to(vw, typ.shape)[m])
    border = border[1:, 1:]
    border = (border + border.T) / total

    nxt = np.roll(typ, -1, axis=0)
    sw = np.zeros((K + 1, K + 1))
    m = ocean & (nxt > 0) & (nxt != typ)
    np.add.at(sw, (typ[m], nxt[m]), np.broadcast_to(vw, typ.shape)[m])
    sw = sw[1:, 1:]
    sw = (sw + sw.T) / total

    vw_full = np.broadcast_to(vw, typ.shape)
    month_vol = (ocean * vw).sum(axis=(1, 2, 3))                     # ocean volume per month
    swm = np.zeros((12, K + 1, K + 1))
    tvm = np.zeros((12, K + 1))
    for mo in range(12):
        sl = m[mo]
        np.add.at(swm[mo], (typ[mo][sl], nxt[mo][sl]), vw_full[mo][sl])
        swm[mo] /= month_vol[mo]
        tvm[mo] = np.bincount(typ[mo].ravel(), weights=vw_full[mo].ravel(), minlength=K + 1) / month_vol[mo]

    aw = np.cos(np.deg2rad(lat))[None, None, :, None]
    area = (ocean * aw).sum(axis=(2, 3))                             # month, depth
    code = np.where((bl > 0) & ocean, np.minimum(typ, t2).astype(np.int16) * 11 + np.maximum(typ, t2), 0)
    dm = {}
    for a in range(1, K + 1):
        for b in range(a + 1, K + 1):
            if border[a - 1, b - 1] < 5e-4:
                continue
            sh = ((code == a * 11 + b) * aw).sum(axis=(2, 3)) / area
            dm[f"{a}-{b}"] = np.round(sh.T, 5).tolist()               # depth, month
    return {"border": np.round(border, 6).tolist(), "switch": np.round(sw, 6).tolist(),
            "depthMonth": dm, "centroidsZ": np.round(centroids_z, 3).tolist(),
            "switchMonthly": np.round(swm[:, 1:, 1:], 7).tolist(),
            "typeVolMonthly": np.round(tvm[:, 1:], 6).tolist()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lab = load_types(scores=False)[["type", "type2", "borderline"]].transpose(*DIMS)
    cube = load_cube()[VARS_C].transpose(*DIMS)
    depth = lab.depth.values
    lat = lab.lat.values
    lon = lab.lon.values

    typ = np.nan_to_num(lab["type"].values, nan=0).astype(np.uint8)
    t2 = np.nan_to_num(lab["type2"].values, nan=0).astype(np.uint8)
    bl = np.nan_to_num(lab["borderline"].values, nan=0).astype(np.uint8)

    rel = xr.open_dataset(SCORES_FILE)["reliability"].transpose(*DIMS).values
    relq = np.minimum(np.floor(np.nan_to_num(rel, nan=0) * 10), 9).astype(np.uint8)
    del rel
    code = (typ.astype(np.uint16) | (t2.astype(np.uint16) << 4) | (bl.astype(np.uint16) << 8)
            | (relq.astype(np.uint16) << 9))

    def write_b64(name, var, arr):
        gz = gzip.compress(np.ascontiguousarray(arr).astype("<u2").tobytes(), compresslevel=9, mtime=0)
        b64 = base64.b64encode(gz).decode("ascii")
        (OUT / f"{name}.b64.txt").write_text(b64)
        # .js twin lets the pages work when opened straight from disk (file:// blocks fetch)
        (OUT / f"{name}.js").write_text(f'window.{var}="{b64}";\n')

    # --- maps: representative depths, north at the top
    zi = [int(np.argmin(np.abs(depth - d))) for d in MAP_DEPTHS]
    write_b64("maps", "EXPLORER_MAPS_B64", code[:, zi].transpose(1, 0, 2, 3)[:, :, ::-1, :])  # depth, month, lat N->S, lon
    # --- sections: every 10th longitude, all depths, lat south -> north
    li = [int(np.argmin(np.abs(lon - x))) for x in SECTION_LONS]
    write_b64("sections", "EXPLORER_SECT_B64", code[..., li].transpose(3, 0, 1, 2))      # lon, month, depth, lat
    (OUT / "maps.bin.gz").unlink(missing_ok=True)
    cz = np.asarray(lab.attrs["centroids_zscore"], dtype=float).reshape(10, len(VARS_C))
    trans = pair_transitions(typ, t2, bl, depth, lat, cz)
    relq_flat = relq.ravel()
    del t2, bl, code, lab                                          # keep peak memory low

    # --- voxel table with volume weights
    flat_t = typ.ravel()
    idx = np.flatnonzero(flat_t > 0)
    _, z_i, y_i, _ = np.unravel_index(idx, typ.shape)
    z_i = z_i.astype(np.int16)
    y_i = y_i.astype(np.int16)
    w = np.cos(np.deg2rad(lat))[y_i] * layer_thickness(depth)[z_i]
    t = flat_t[idx]
    rel_t = relq_flat[idx]
    del relq, relq_flat
    vals = {}
    for v in VARS_C:                                               # one variable in memory at a time
        vals[v] = cube[v].values.ravel()[idx].astype(np.float32)
    del cube

    # --- distributions: per type, volume-weighted density on a shared range per variable
    dists = {}
    for v in VARS_C:
        x = vals[v]
        ok = np.isfinite(x)
        lo, hi = wquantile(x[ok], w[ok], [0.002, 0.998])
        if v == "S":
            lo = max(lo, 32.0)
        edges = np.linspace(lo, hi, N_BINS + 1)
        centers = (edges[:-1] + edges[1:]) / 2
        kernel = np.array([1, 4, 6, 4, 1], float) / 16
        dens, outside = [], []
        for k in range(1, 11):
            m = ok & (t == k)
            h, _ = np.histogram(x[m], bins=edges, weights=w[m])
            h = np.convolve(h, kernel, mode="same")
            tot = w[m].sum()
            inside = ((x[m] >= lo) & (x[m] <= hi))
            outside.append(round(float(1 - w[m][inside].sum() / tot), 3))
            dens.append(np.round(h / tot / (edges[1] - edges[0]), 5).tolist())
        dists[v] = {"label": LABELS[v], "unit": UNITS[v], "x": np.round(centers, 3).tolist(),
                    "density": dens, "outside": outside}

    # --- position: depth (density per metre over the 43 levels) and latitude (2° bins)
    th = layer_thickness(depth)
    dz = []
    for k in range(1, 11):
        m = t == k
        vol = np.bincount(z_i[m], weights=w[m], minlength=len(depth))
        dz.append(np.round(vol / vol.sum() / th, 6).tolist())
    dists["depth"] = {"label": "Depth", "unit": "m", "x": depth.astype(float).tolist(),
                      "density": dz, "outside": [0.0] * 10}
    edges = np.arange(-90, 91, 2.0)
    kernel = np.array([1, 2, 1], float) / 4
    latv = lat[y_i]
    dl = []
    for k in range(1, 11):
        m = t == k
        h, _ = np.histogram(latv[m], bins=edges, weights=w[m])
        h = np.convolve(h, kernel, mode="same")
        dl.append(np.round(h / w[m].sum() / 2.0, 6).tolist())
    dists["lat"] = {"label": "Latitude", "unit": "°", "x": ((edges[:-1] + edges[1:]) / 2).tolist(),
                    "density": dl, "outside": [0.0] * 10}

    # --- T-S sample drawn in proportion to volume
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(idx), size=N_TS, replace=False, p=w / w.sum())
    ts = {"T": np.round(vals["T"][pick], 2).tolist(), "S": np.round(vals["S"][pick], 3).tolist(),
          "type": t[pick].astype(int).tolist()}

    # --- area share of each type by depth x month (all 43 levels)
    aw = np.cos(np.deg2rad(lat))[None, None, :, None]
    ocean = ((typ > 0) * aw).sum(axis=(2, 3))                        # month, depth
    share = np.stack([((typ == k) * aw).sum(axis=(2, 3)) / ocean for k in range(1, 11)])
    share = np.round(share.transpose(0, 2, 1), 4).tolist()          # type, depth, month

    # --- volume-weighted standard deviation per type and variable
    sd = {}
    for k in range(1, 11):
        m = t == k
        sd[k] = {}
        for v in VARS_C:
            ok = m & np.isfinite(vals[v])
            x, ww = vals[v][ok].astype(np.float64), w[ok]
            mu = np.average(x, weights=ww)
            sd[k][v] = round(float(np.sqrt(np.average((x - mu) ** 2, weights=ww))), 3)

    # --- summary per type
    summ = pd.read_csv(TYPES_SUMMARY).set_index("type")
    types = []
    for k in range(1, 11):
        r = summ.loc[k]
        types.append({
            "id": k, "name": NAMES[k],
            "family": next(f["name"] for f in FAMILIES if k in f["types"]),
            "volume": round(float(r["volume share"]), 4),
            "medianDepth": float(r["median depth (m)"]),
            "meanAbsLat": round(float(r["mean |lat|"]), 1),
            "means": {v: round(float(r[v]), 2) for v in VARS_C},
            "sd": sd[k],
            "borderline": round(float(r["borderline share"]), 3),
            "neighbour": int(r["main type2 (borderline)"]),
            "reliability": round(float(r["reliability"]), 2),
            "wellObserved": round(float(w[(t == k) & (rel_t >= WELL_OBSERVED * 10)].sum() / w[t == k].sum()), 3),
        })

    meta = {
        "source": "WOA23 monthly 1° climatology; k-means water types (K=10, seed 0)",
        "mapDepths": [float(depth[i]) for i in zi], "allDepths": depth.astype(float).tolist(),
        "lat": lat[::-1].astype(float).tolist(), "lon": lon.astype(float).tolist(),
        "families": FAMILIES, "types": types, "dists": dists, "ts": ts, "areaShare": share,
        "vars": VARS_C, "transitions": trans,
        "sectionLons": [float(lon[i]) for i in li], "wellObservedThreshold": WELL_OBSERVED,
        "wellObservedAll": round(float(w[rel_t >= WELL_OBSERVED * 10].sum() / w.sum()), 3),
    }
    meta_json = json.dumps(meta, separators=(",", ":"))
    (OUT / "explorer.json").write_text(meta_json)
    (OUT / "explorer.js").write_text(f"window.EXPLORER_META={meta_json};\n")
    for p in sorted(OUT.iterdir()):
        print(p.name, f"{p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
