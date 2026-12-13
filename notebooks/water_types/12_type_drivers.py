# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 12 · What determines the type: location, depth or month?
#
# Reads the types written by notebook 10.
#
# **Uncertainty coefficient** `U(type | F) = 1 − H(type | F) / H(type)`, volume-weighted:
# the share of the uncertainty about a voxel's type removed by knowing F.
# 0 = F says nothing about the type, 1 = F fully determines it.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from marine_navigation import voxels as vx
from marine_navigation.viz import SERIES, setup_style

setup_style()
FIG = vx.PROJECT_ROOT / "figures" / "water_types"
FIG.mkdir(parents=True, exist_ok=True)

types_ds = vx.load_types(scores=False)   # labels only; runs from the committed file
K = int(types_ds.attrs["K"])
t = types_ds["type"].transpose(*vx.DIMS).values
nm, nz, ny, nx = t.shape
ok = np.isfinite(t)
lab = t[ok].astype(np.int64) - 1
M, Z, Y, X = (np.broadcast_to(a, t.shape)[ok] for a in np.indices(t.shape, sparse=True))
thick = vx.layer_thickness(types_ds.depth.values)
w = np.cos(np.deg2rad(types_ds.lat.values))[Y] * thick[Z]
depth = types_ds.depth.values


def entropy(p):
    p = p[p > 0] / p.sum()
    return -(p * np.log(p)).sum()


def U(key, sel=slice(None)):
    """Uncertainty coefficient of type given the grouping `key`, on voxels `sel`."""
    k, l, ww = key[sel], lab[sel], w[sel]
    _, k = np.unique(k, return_inverse=True)
    nf = k.max() + 1
    joint = np.bincount(k * K + l, weights=ww, minlength=nf * K).reshape(nf, K)
    pf = joint.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        h_cond = -np.where(joint > 0, joint * np.log(joint / pf), 0).sum() / ww.sum()
    return 1 - h_cond / entropy(np.bincount(l, weights=ww, minlength=K))


cell = Y * nx + X
FACTORS = {
    "month": M, "depth": Z, "latitude (1° band)": Y, "location (1° cell)": cell,
    "depth + month": Z * nm + M, "latitude + depth": Y * nz + Z,
    "location + month": cell * nm + M, "location + depth": cell * nz + Z,
}

# %% [markdown]
# ## 1. Whole 0–800 m volume

# %%
u_all = pd.Series({f: U(k) for f, k in FACTORS.items()}, name="U(type | factor)")
u_all.round(3)

# %% [markdown]
# **Reading it:** "location + depth" close to 1 means the type at a given place and depth is
# nearly the same in every month. Location + depth + month identifies a single voxel (U = 1),
# so **1 − U(location + depth) is exactly what the month adds**.
#
# ## 2. By depth band
# Within each band: how much do location, depth and month each determine the type?

# %%
bands = [(0, 50), (50, 100), (100, 200), (200, 400), (400, 800)]
rows = []
for a, b in bands:
    sel = (depth[Z] >= a) & (depth[Z] < b if b < 800 else depth[Z] <= b)
    u_loc_dep = U(cell * nz + Z, sel)
    rows.append({"band": f"{a}-{b} m", "location": U(cell, sel), "month": U(M, sel),
                 "location + depth": u_loc_dep, "month adds": 1 - u_loc_dep})
by_band = pd.DataFrame(rows).set_index("band")
by_band.round(3)

# %%
fig, ax = plt.subplots(figsize=(7, 3.6))
x = np.arange(len(by_band))
ax.bar(x - 0.2, by_band["location + depth"], width=0.38, color=SERIES[0], label="location + depth")
ax.bar(x + 0.2, by_band["month adds"], width=0.38, color=SERIES[1], label="extra from month")
ax.set_xticks(x, by_band.index); ax.set_ylim(0, 1)
ax.set_ylabel("uncertainty coefficient")
ax.set_title("How much location and month determine the type, by depth band", loc="left")
ax.legend(frameon=False)
fig.savefig(FIG / "12_drivers_by_band.png"); plt.show()

# %% [markdown]
# ## 3. How often the type changes between neighbouring voxels
# Per step along each axis: share of neighbouring pairs whose type differs. Steps differ in
# size (1 month, one depth level of 5–50 m, 1° ≈ 111 km north, 1° east ≈ 111 km × cos lat).

# %%
def change_rate(a, axis, wrap):
    b = np.roll(a, -1, axis=axis)
    valid = np.isfinite(a) & np.isfinite(b)
    if not wrap:
        last = [slice(None)] * 4
        last[axis] = slice(-1, None)
        valid[tuple(last)] = False
    return (a[valid] != b[valid]).mean()


neighbours = pd.Series({
    "next month": change_rate(t, 0, True), "next depth level": change_rate(t, 1, False),
    "1° north": change_rate(t, 2, False), "1° east": change_rate(t, 3, True),
}, name="share of pairs with a different type")
neighbours.round(3)
