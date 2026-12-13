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
# # 11 · Explore the water types (set C)
#
# Reads the types written by notebook 10; nothing is refitted here.
#
# What each type is (property means, T–S and nutrient space), where it sits (maps, depth,
# sections), how it changes through the year, and how reliable it is.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from marine_navigation import voxels as vx
from marine_navigation.viz import EMPTY, SEQ, SERIES, map_axes, setup_style, show_map

setup_style()
FIG = vx.PROJECT_ROOT / "figures" / "water_types"
FIG.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(0)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.show()


types_ds = vx.load_types().load()
cube = vx.load_cube()[vx.VARS_C].load()
t = types_ds["type"]
K = int(types_ds.attrs["K"])
summary = pd.read_csv(vx.TYPES_SUMMARY, index_col="type")
wv = vx.volume_weights(types_ds)
wa = vx.area_weights(types_ds)
summary.round(2)

# %% [markdown]
# ## 1. Properties: temperature–salinity and nitrate–silicate space
# Grey: a volume-weighted sample of all voxels. Blue: voxels of that type.

# %%
flat = t.values.ravel()
okv = np.flatnonzero(np.isfinite(flat))
w_flat = np.broadcast_to(wv.transpose("depth", "lat").values[None, :, :, None], t.shape).ravel()[okv]
s = okv[RNG.choice(len(okv), 300_000, p=w_flat / w_flat.sum())]
sample = {v: cube[v].transpose(*vx.DIMS).values.ravel()[s] for v in vx.VARS_C}
sample_type = flat[s]


def facet_scatter(xv, yv, xlabel, ylabel, name, xlim=None):
    fig, axes = plt.subplots(2, (K + 1) // 2, figsize=(15, 6), sharex=True, sharey=True)
    for c, ax in enumerate(axes.flat):
        ax.scatter(sample[xv], sample[yv], s=0.3, color=EMPTY, rasterized=True)
        m = sample_type == c + 1
        ax.scatter(sample[xv][m], sample[yv][m], s=0.3, color=SERIES[0], rasterized=True)
        ax.set_title(f"Type {c + 1} ({summary.loc[c + 1, 'volume share']:.0%})", loc="left")
        if xlim:
            ax.set_xlim(*xlim)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    fig.suptitle(f"Water types in {name} space (share of 0–800 m volume)", x=0.01, ha="left", fontweight="bold")
    save(fig, f"11_types_{xv}_{yv}")


facet_scatter("S", "T", "salinity", "temperature (°C)", "temperature–salinity", xlim=(32, 38))
facet_scatter("NO3", "SiO4", "nitrate (µmol/kg)", "silicate (µmol/kg)", "nitrate–silicate")

# %% [markdown]
# ## 2. Where each type is

# %%
th = xr.DataArray(vx.layer_thickness(types_ds.depth.values), dims="depth", coords={"depth": types_ds.depth})
col_vol = (t.notnull() * th).sum("depth")
fig = plt.figure(figsize=(15, 6.5))
for c in range(K):
    frac = (((t == c + 1) * th).sum("depth") / col_vol).mean("month").where(col_vol.mean("month") > 0)
    ax = map_axes(fig, 3, 4, c + 1, title=f"Type {c + 1}")
    m = show_map(ax, frac, cmap=SEQ, vmin=0, vmax=1)
fig.colorbar(m, ax=fig.axes, shrink=0.6, label="fraction of the 0–800 m water column")
fig.suptitle("Where each water type is found (annual mean)", x=0.01, ha="left", fontweight="bold")
save(fig, "11_type_column_maps")

# %%
share = np.stack([((t == c + 1).where(t.notnull())).weighted(wa).mean(("month", "lat", "lon")).values for c in range(K)])
fig, ax = plt.subplots(figsize=(10, 3.8))
im = ax.pcolormesh(types_ds.depth, np.arange(1, K + 1), share, cmap=SEQ, vmin=0, shading="nearest")
ax.set_yticks(range(1, K + 1)); ax.invert_yaxis(); ax.grid(False)
ax.set_xlabel("depth (m)"); ax.set_ylabel("type")
ax.set_title("Share of each depth level's ocean area occupied by each type", loc="left")
fig.colorbar(im, ax=ax, label="area share")
save(fig, "11_type_by_depth")


# %%
def section(lon_value, name):
    sec = t.sel(lon=lon_value, method="nearest")
    fig, axes = plt.subplots(2, (K + 1) // 2, figsize=(15, 5.5), sharex=True, sharey=True)
    for c, ax in enumerate(axes.flat):
        months_in = (sec == c + 1).mean("month").where(sec.notnull().any("month"))
        ax.set_facecolor(EMPTY)
        ax.pcolormesh(sec.lat, sec.depth, months_in, cmap=SEQ.with_extremes(bad=EMPTY), vmin=0, vmax=1, shading="nearest")
        ax.set_ylim(800, 0); ax.grid(False)
        ax.set_title(f"Type {c + 1}", loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("latitude")
    for ax in axes[:, 0]:
        ax.set_ylabel("depth (m)")
    hemi = "W" if lon_value < 0 else "E"
    fig.suptitle(f"{name} section at {abs(lon_value):.1f}°{hemi}: share of the year in each type (grey = land)",
                 x=0.01, ha="left", fontweight="bold")
    save(fig, f"11_section_{name.lower()}")


section(-25.5, "Atlantic")
section(-165.5, "Pacific")
section(80.5, "Indian")

# %% [markdown]
# ## 3. Seasonal switching
# Number of different types a (cell, depth) passes through over the year; 1 = same type all year.

# %%
fig = plt.figure(figsize=(13, 6.5))
for i, z in enumerate([0, 50, 100, 200]):
    a = t.sel(depth=z).values
    has = np.isfinite(a).all(0)
    srt = np.sort(np.where(np.isfinite(a), a, -1), axis=0)
    n = (1 + (np.diff(srt, axis=0) != 0).sum(0)).astype(float)
    n[~has] = np.nan
    da = xr.DataArray(n, dims=("lat", "lon"), coords={"lat": t.lat, "lon": t.lon})
    ax = map_axes(fig, 2, 2, i + 1, title=f"{z} m")
    m = show_map(ax, da, cmap=SEQ, vmin=1, vmax=4)
fig.colorbar(m, ax=fig.axes, shrink=0.6, label="number of types over the year")
fig.suptitle("Seasonal switching between water types", x=0.01, ha="left", fontweight="bold")
save(fig, "11_switching_maps")

# %%
changes = (t != t.roll(month=1)).where(t.notnull() & t.roll(month=1).notnull())
prof = changes.weighted(wa).mean(("month", "lat", "lon"))
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(prof * 100, t.depth, color=SERIES[0])
ax.invert_yaxis(); ax.set_xlabel("month-to-month type changes (% of voxels)"); ax.set_ylabel("depth (m)")
ax.set_title("Seasonal switching by depth", loc="left")
save(fig, "11_switching_by_depth")
prof.to_series().loc[[0, 50, 100, 200, 300, 500, 800]].mul(100).round(1).rename("% changing")

# %%
# per type: share of its upper-100 m area by month, northern vs southern hemisphere
up = t.sel(depth=slice(0, 100))
fig, axes = plt.subplots(2, (K + 1) // 2, figsize=(15, 5.2), sharex=True)
for c, ax in enumerate(axes.flat):
    for j, (hemi, sel) in enumerate([("north", up.lat > 0), ("south", up.lat < 0)]):
        a = (up == c + 1).where(sel & up.notnull()).weighted(wa).sum(("depth", "lat", "lon"))
        ax.plot(up.month, a / a.max() if float(a.max()) > 0 else a, color=SERIES[j], label=hemi)
    ax.set_title(f"Type {c + 1}", loc="left"); ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
axes[0, -1].legend(frameon=False, fontsize=7)
fig.suptitle("Upper 100 m area of each type through the year (relative to its maximum)",
             x=0.01, ha="left", fontweight="bold")
save(fig, "11_type_seasonal_area")

# %% [markdown]
# ## 4. Reliability per type

# %%
rel_cols = ["reliability", "measured_frac", "margin"] + [f"score_{v}" for v in vx.VARS_C]
rows = {}
for c in range(K):
    m = t == c + 1
    w = wv.where(m)
    rows[c + 1] = {col: float((types_ds[col] * w).sum() / w.sum()) for col in rel_cols}
rel_table = pd.DataFrame(rows).T.rename_axis("type")
rel_table.round(2)

# %%
fig = plt.figure(figsize=(14, 6.5))
for i, (z, title) in enumerate([(0, "0 m"), (100, "100 m"), (300, "300 m"), (800, "800 m")]):
    ax = map_axes(fig, 2, 2, i + 1, title=title)
    m = show_map(ax, types_ds.reliability.sel(depth=z).mean("month"), cmap=SEQ, vmin=0, vmax=1)
fig.colorbar(m, ax=fig.axes, shrink=0.6, label="reliability (mean of six variables)")
fig.suptitle("Reliability, mean over months", x=0.01, ha="left", fontweight="bold")
save(fig, "11_reliability_maps")

# %% [markdown]
# ## 5. Borderline voxels (transition zones)
# `borderline` = margin < `vx.BORDERLINE_MARGIN`: the second-nearest type (`type2`) is almost as
# close as the assigned one. These are boundaries between neighbouring water types, not bad data.

# %%
bl = types_ds["borderline"]
t2 = types_ds["type2"]
wvol = wv.where(t.notnull())
print(f"borderline: {float((bl * wv).sum() / wvol.sum()):.1%} of the 0-800 m volume")
rows = {}
for c in range(K):
    m = t == c + 1
    w_c = wv.where(m)
    second = t2.where(m & (bl == 1)).values.ravel()
    wb = np.broadcast_to(wv.transpose("depth", "lat").values[None, :, :, None], t.shape).ravel()
    ok2 = np.isfinite(second)
    counts = np.bincount(second[ok2].astype(int), weights=wb[ok2], minlength=K + 1)[1:]
    rows[c + 1] = {"borderline share of type": float((bl * w_c).sum() / w_c.sum()),
                   "most common type2": int(counts.argmax() + 1) if counts.sum() else 0,
                   "share going to it": float(counts.max() / counts.sum()) if counts.sum() else np.nan}
pd.DataFrame(rows).T.rename_axis("type").round(2)

# %%
# which pairs of types share the borderline volume
tv, t2v, blv = t.values.ravel(), t2.values.ravel(), bl.values.ravel()
wb = np.broadcast_to(wv.transpose("depth", "lat").values[None, :, :, None], t.shape).ravel()
m = blv == 1
a, b = np.minimum(tv[m], t2v[m]).astype(int), np.maximum(tv[m], t2v[m]).astype(int)
pairs = (pd.DataFrame({"pair": [f"{x}-{y}" for x, y in zip(a, b)], "w": wb[m]})
         .groupby("pair").w.sum().sort_values(ascending=False))
(pairs / pairs.sum()).head(10).round(3).rename("share of borderline volume")

# %%
fig = plt.figure(figsize=(14, 6.5))
for i, z in enumerate([0, 100, 300, 600]):
    ax = map_axes(fig, 2, 2, i + 1, title=f"{z} m")
    m_ = show_map(ax, bl.sel(depth=z).mean("month").where(t.sel(depth=z).notnull().any("month")),
                  cmap=SEQ, vmin=0, vmax=1)
fig.colorbar(m_, ax=fig.axes, shrink=0.6, label="share of months the voxel is borderline")
fig.suptitle("Borderline voxels: transition zones between water types", x=0.01, ha="left", fontweight="bold")
save(fig, "11_borderline_maps")

# %%
prof = (bl * wa).where(t.notnull()).sum(("month", "lat", "lon")) / (wa * t.notnull()).sum(("month", "lat", "lon"))
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(prof * 100, t.depth, color=SERIES[0])
ax.invert_yaxis(); ax.set_xlabel("borderline voxels (% of area)"); ax.set_ylabel("depth (m)")
ax.set_title("Borderline share by depth", loc="left")
save(fig, "11_borderline_by_depth")
