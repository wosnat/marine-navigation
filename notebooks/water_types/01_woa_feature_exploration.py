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
# # WOA23 monthly climatology: feature exploration for clustering
#
# **Question:** can we group 1° ocean cells into regions from their seasonal water-column
# structure, and what do nutrients add?
#
# **Data:** WOA23 monthly 1° climatologies, 0–1500 m. Temperature and salinity are
# averages over 1955–2022 (`decav`); AOU, nitrate, phosphate and silicate over 1965–2022
# (`all`). There is no year dimension: each month is an average over all years.
#
# **Feature sets:**
# - **A:** T, S, AOU × 12 months × 57 depths (0–1500 m)
# - **B:** A + NO3, PO4, SiO4 × 12 months × 43 depths (0–800 m; monthly nutrients stop at 800 m)
#
# ## Initial findings (first run, 2026-11-29)
#
# 1. **Cells:** 41,088 ocean cells at 1°. 35,356 (cells ≥1500 m deep, Black Sea excluded) are
#    clustered; shelves and shallow seas are left out for now.
# 2. **Measured vs gap-filled:** share of ocean area with ≥1 observation in a given month:
#    T ≈ 93% (surface) to 88% (1500 m), S ≈ 87–90%, AOU ≈ 14–25%, nutrients only ≈ 4–12%.
#    Monthly nutrient fields are therefore >85% gap-filled.
# 3. **The month adds little.** Seasonal spread of T is 15% of the geographic contrast at the
#    surface, 6% at 100 m and ~3% below 300 m. Nutrients show a constant ~15% "seasonality" even
#    at 500–800 m, where real seasonality is close to zero. That is noise from sparse data, not signal.
# 4. **Few real dimensions.** 4 principal components (set A) / 5 (set B) explain 90% of 2,052 /
#    3,600 features. Loadings are almost flat across months, so the clusters are driven by the
#    **vertical profile**, not the seasonal cycle.
# 5. **Redundancy:** NO3–PO4 r ≈ 0.93 at all depths; AOU–PO4 r ≈ 0.89 and AOU–NO3 r ≈ 0.86 at
#    500–800 m. Silicate is the most independent nutrient.
# 6. **No natural k:** silhouette is flat (0.34–0.43) for k = 3–16. Regions grade into each
#    other, so k is a choice of resolution. k = 8 gives physically sensible regions: tropical
#    bands, subtropical gyres, the salty North/South Atlantic gyres + Mediterranean, the subarctic
#    North Pacific, the subantarctic + subpolar North Atlantic, and the polar Southern Ocean + Arctic.
# 7. **Nutrients change ~15% of the area:** adjusted Rand index A vs B = 0.60; 84% of the area
#    keeps its cluster. Differences are mostly shifted boundaries, plus the Arctic and the
#    northern Indian Ocean.
#
# **Next:** reduce features (annual profile + upper-ocean seasonal amplitude), use NO3 + SiO4 only
# (drop PO4), weight features by observation coverage, try a Gaussian mixture, add shelf cells
# with a shallower feature set, then run the decadal T/S version.
#
# Build the input first:
# ```
# uv run python scripts/download_woa_monthly.py
# uv run python scripts/build_woa_monthly_cube.py
# ```

# %%
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from marine_navigation.woa import PROJECT_ROOT as ROOT
CUBE = ROOT / "data" / "processed" / "woa23_monthly_1deg.nc"
FIG = ROOT / "figures" / "water_types"
FIG.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(0)

# ---- style -----------------------------------------------------------------
TEXT, TEXT2, GRID, LAND = "#0b0b0b", "#52514e", "#d9d8d3", "#d4d3cf"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("blue_red", ["#0e3d7e", "#257de0", "#efefef", "#ec4647", "#8f1d1e"])
mpl.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
    "axes.labelcolor": TEXT2, "axes.edgecolor": GRID, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
})
PROJ, PC = ccrs.Robinson(central_longitude=-160), ccrs.PlateCarree()


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.show()


def map_axes(fig, *grid, title=""):
    ax = fig.add_subplot(*grid, projection=PROJ)
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor=LAND, edgecolor="none", zorder=2)
    ax.set_title(title, loc="left")
    return ax


def show_map(ax, da, cmap, **kw):
    # imshow, not pcolormesh: cartopy's pcolormesh paints masked (NaN) cells with the top
    # colormap colour on non-PlateCarree projections. Here NaN (land, unused ocean) is transparent.
    cmap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    da = da.sortby("lat")
    return ax.imshow(np.ma.masked_invalid(da.values), origin="lower", extent=(-180, 180, -90, 90),
                     transform=PC, interpolation="nearest", regrid_shape=(900, 1800),
                     cmap=cmap.with_extremes(bad="none"), **kw)


# %%
ds = xr.open_dataset(CUBE).load()
VARS = ["T", "S", "AOU", "NO3", "PO4", "SiO4"]
LABEL = {"T": "Temperature", "S": "Salinity", "AOU": "AOU", "NO3": "Nitrate", "PO4": "Phosphate", "SiO4": "Silicate"}
w_lat = np.cos(np.deg2rad(ds.lat))
depth = ds.depth.values
print(ds)

# %% [markdown]
# ## 1. Inventory

# %%
rows = []
for v in VARS:
    da = ds[v]
    has_depth = da.notnull().any(("month", "lat", "lon"))
    rows.append({
        "variable": v, "units": da.attrs.get("units", ""),
        "levels": int(has_depth.sum()), "max depth (m)": float(da.depth[has_depth].max()),
        **{f"ocean cells @{z} m": int(da.sel(depth=z).notnull().all("month").sum()) for z in (0, 500, 800, 1500)},
        "min": float(da.min()), "median": float(da.median()), "max": float(da.max()),
    })
inventory = pd.DataFrame(rows).set_index("variable")
inventory

# %% [markdown]
# ## 2. Measured vs gap-filled
#
# Every ocean cell has a value (`_an`), but only some have observations (`_nobs > 0`).
# Below: the area-weighted share of ocean cells with at least one observation in a given
# month, by depth.

# %%
fig, ax = plt.subplots(figsize=(6.5, 4.2))
coverage = {}
for i, v in enumerate(VARS):
    has = (ds[f"{v}_nobs"] > 0).where(ds[v].notnull())
    frac = has.weighted(w_lat).mean(("lat", "lon", "month"))
    coverage[v] = frac.to_series()
    ax.plot(frac * 100, depth, color=SERIES[i], label=LABEL[v])
ax.invert_yaxis()
ax.set_xlabel("ocean area with ≥1 observation in that month (%)")
ax.set_ylabel("depth (m)")
ax.set_title("Measured share of the ocean, by depth (mean over months)", loc="left")
ax.legend(frameon=False, loc="lower right")
save(fig, "02_coverage_by_depth")
coverage = pd.DataFrame(coverage)
coverage.loc[[0, 100, 500, 800, 1500]].round(3)

# %%
fig = plt.figure(figsize=(11, 6))
for i, (v, z) in enumerate([("T", 100), ("AOU", 100), ("NO3", 100), ("SiO4", 500)]):
    months = (ds[f"{v}_nobs"].sel(depth=z) > 0).sum("month").where(ds[v].sel(depth=z).notnull().all("month"))
    ax = map_axes(fig, 2, 2, i + 1, title=f"{LABEL[v]}, {z} m")
    m = show_map(ax, months, cmap=SEQ, vmin=0, vmax=12)
fig.colorbar(m, ax=fig.axes, shrink=0.6, label="months with ≥1 observation (of 12)")
fig.suptitle("Months with at least one observation in the 1° cell", x=0.01, ha="left", fontweight="bold")
save(fig, "02_months_observed_maps")

# %% [markdown]
# ## 3. Where does the month matter?
#
# For each variable and depth: typical seasonal spread within a cell (std across the 12
# months, area-weighted mean over cells) divided by the spatial spread of the annual mean
# (area-weighted std across cells). Near 0 means the 12 monthly values are almost
# identical, so monthly features at that depth add little beyond the annual mean.

# %%
fig, ax = plt.subplots(figsize=(6.5, 4.2))
seasonality = {}
for i, v in enumerate(VARS):
    seas = ds[v].std("month").weighted(w_lat).mean(("lat", "lon"))
    spatial = ds[v].mean("month").weighted(w_lat).std(("lat", "lon"))
    ratio = seas / spatial
    seasonality[v] = ratio.to_series()
    ax.plot(ratio, depth, color=SERIES[i], label=LABEL[v])
ax.invert_yaxis()
ax.set_xlabel("seasonal std ÷ spatial std of annual mean")
ax.set_ylabel("depth (m)")
ax.set_title("Seasonal signal relative to geographic contrast", loc="left")
ax.legend(frameon=False, loc="lower right")
save(fig, "03_seasonality_by_depth")
seasonality = pd.DataFrame(seasonality)
seasonality.loc[[0, 50, 100, 200, 300, 500, 800, 1500]].round(3)

# %% [markdown]
# **Caveat:** in poorly sampled cells, the monthly values are partly gap-filled from
# neighbours and from the annual or seasonal field, which smooths the seasonal cycle. So
# some of this ratio reflects how the data were made, not just ocean physics, especially for
# nutrients and in the Southern Ocean.

# %% [markdown]
# ## 4. Redundancy between variables
#
# Pearson correlation over all (cell, month, depth) values in three depth bands, on a random
# sample of 300k complete rows (not area-weighted).

# %%
bands = [(0, 100), (100, 500), (500, 800)]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
corrs = {}
for ax, (a, b) in zip(axes, bands):
    arr = np.stack([ds[v].sel(depth=slice(a, b)).values.ravel() for v in VARS], axis=1)
    arr = arr[np.isfinite(arr).all(1)]
    arr = arr[RNG.choice(len(arr), min(300_000, len(arr)), replace=False)]
    c = np.corrcoef(arr, rowvar=False)
    corrs[f"{a}-{b} m"] = pd.DataFrame(c, index=VARS, columns=VARS)
    im = ax.imshow(c, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(6), VARS); ax.set_yticks(range(6), VARS); ax.grid(False)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{c[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(c[i, j]) > 0.6 else TEXT)
    ax.set_title(f"{a}–{b} m", loc="left")
fig.colorbar(im, ax=axes, shrink=0.8, label="Pearson r")
save(fig, "04_variable_correlations")

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
sub = ds.sel(depth=500)
for ax, (x, y) in zip(axes, [("PO4", "NO3"), ("AOU", "NO3"), ("NO3", "SiO4")]):
    xv, yv = sub[x].values.ravel(), sub[y].values.ravel()
    ok = np.isfinite(xv) & np.isfinite(yv)
    hb = ax.hexbin(xv[ok], yv[ok], gridsize=60, bins="log", cmap=SEQ, mincnt=1)
    ax.set_xlabel(f"{LABEL[x]} ({sub[x].attrs.get('units', '')})")
    ax.set_ylabel(f"{LABEL[y]} ({sub[y].attrs.get('units', '')})")
    ax.set_title(f"{y} vs {x} at 500 m", loc="left")
fig.colorbar(hb, ax=axes, shrink=0.8, label="cell-months (log)")
save(fig, "04_pair_scatter_500m")

# %% [markdown]
# ## 5. Feature matrices
#
# One row per 1° cell. Both sets use the **same cells**: cells with complete data for every
# feature in set B (water at least 1500 m deep). Shelves and shallow seas drop out in this
# first pass (they show as white on the maps). The **Black Sea** is also excluded: below
# ~150 m it has no oxygen, so its AOU is off the scale of the open ocean and it took a whole
# cluster (26 cells) in a first run.
#
# **Scaling:** each feature is centred. Each variable is scaled by one pooled std (so depths
# and months keep their natural relative sizes), then divided by √(number of features) so
# every variable carries the same total variance. Rows are weighted by cell area (cos lat)
# in PCA and k-means.

# %%
nlat, nlon = ds.sizes["lat"], ds.sizes["lon"]
lat2d, lon2d = np.meshgrid(ds.lat.values, ds.lon.values, indexing="ij")
SET_A = [("T", 1500), ("S", 1500), ("AOU", 1500)]
SET_B = SET_A + [("NO3", 800), ("PO4", 800), ("SiO4", 800)]


def block(v, zmax):
    da = ds[v].sel(depth=slice(0, zmax)).transpose("lat", "lon", "month", "depth")
    X = da.values.reshape(nlat * nlon, -1)
    cols = pd.MultiIndex.from_product([[v], da.month.values, da.depth.values], names=["var", "month", "depth"])
    return X, cols


blocks = {v: block(v, z) for v, z in SET_B}
valid = {name: np.all([np.isfinite(blocks[v][0]).all(1) for v, _ in spec], axis=0)
         for name, spec in {"A": SET_A, "B": SET_B}.items()}
black_sea = ((lat2d > 40) & (lat2d < 48) & (lon2d > 27) & (lon2d < 42)).ravel()
cells = valid["A"] & valid["B"] & ~black_sea
print(f"cells complete for A: {valid['A'].sum():,}   for B: {valid['B'].sum():,}   used (both): {cells.sum():,}")
print(f"ocean cells at surface: {int(ds.T.isel(depth=0).notnull().all('month').sum()):,}")
w = np.cos(np.deg2rad(lat2d.ravel()[cells]))


def scaled(spec):
    out, cols = [], []
    for v, _ in spec:
        X, c = blocks[v]
        X = X[cells].astype("float64")
        Xc = X - np.average(X, axis=0, weights=w)
        pooled_var = np.average(Xc**2, axis=0, weights=w).mean()
        out.append(Xc / np.sqrt(pooled_var * X.shape[1]))
        cols.append(c)
    return np.hstack(out), cols


XA, colsA = scaled(SET_A)
XB, colsB = scaled(SET_B)
print("set A:", XA.shape, "  set B:", XB.shape)


def to_map(values):
    out = np.full(nlat * nlon, np.nan)
    out[cells] = values
    return xr.DataArray(out.reshape(nlat, nlon), coords={"lat": ds.lat, "lon": ds.lon}, dims=("lat", "lon"))


# %% [markdown]
# ## 6. PCA

# %%
def weighted_pca(X, n=40):
    sw = np.sqrt(w / w.mean())[:, None]
    pca = PCA(n_components=n, random_state=0).fit(X * sw)
    return pca, X @ pca.components_.T


pcaA, scoresA = weighted_pca(XA)
pcaB, scoresB = weighted_pca(XB)

fig, ax = plt.subplots(figsize=(6, 3.6))
for i, (name, p) in enumerate([("A: T, S, AOU", pcaA), ("B: + nutrients", pcaB)]):
    ax.plot(np.arange(1, p.n_components_ + 1), np.cumsum(p.explained_variance_ratio_) * 100,
            color=SERIES[i], marker="o", markersize=3, label=name)
ax.axhline(90, color=TEXT2, lw=0.8, ls="--")
ax.set_xlabel("number of principal components"); ax.set_ylabel("cumulative variance explained (%)")
ax.set_title("PCA: how many dimensions the features really have", loc="left")
ax.legend(frameon=False, loc="lower right")
save(fig, "06_pca_explained_variance")
n90 = {k: int(np.searchsorted(np.cumsum(p.explained_variance_ratio_), 0.90) + 1) for k, p in [("A", pcaA), ("B", pcaB)]}
print("components for 90% variance:", n90)
pd.DataFrame({"A": pcaA.explained_variance_ratio_[:8], "B": pcaB.explained_variance_ratio_[:8]},
             index=[f"PC{i}" for i in range(1, 9)]).round(3)

# %% [markdown]
# ### What the first PCs mean
# Loadings shown as month × depth images for each variable (set B, so nutrients appear).
# Red and blue are opposite signs; the overall sign of a PC is arbitrary.

# %%
def loading_images(pca, cols, npc=3, name="B"):
    nvar = len(cols)
    fig, axes = plt.subplots(npc, nvar, figsize=(2.1 * nvar, 2.3 * npc), sharey=True, squeeze=False)
    for k in range(npc):
        comp = pca.components_[k]
        lim = np.abs(comp).max()
        start = 0
        for j, c in enumerate(cols):
            n = len(c)
            months, depths = c.levels[1], c.levels[2]
            img = comp[start:start + n].reshape(len(months), len(depths)).T
            start += n
            ax = axes[k, j]
            ax.pcolormesh(months, depths, img, cmap=DIV, vmin=-lim, vmax=lim, shading="nearest")
            ax.set_ylim(1500, 0); ax.grid(False)
            ax.set_xticks([1, 4, 7, 10], ["J", "A", "J", "O"])
            if k == 0:
                ax.set_title(c.levels[0][0], loc="left")
            if j == 0:
                ax.set_ylabel(f"PC{k + 1}  ({pca.explained_variance_ratio_[k]:.0%})\ndepth (m)")
    fig.suptitle(f"Set {name} PCA loadings (month × depth)", x=0.01, ha="left", fontweight="bold")
    save(fig, f"06_pca_loadings_{name}")


loading_images(pcaA, colsA, name="A")
loading_images(pcaB, colsB, name="B")

# %%
fig = plt.figure(figsize=(14, 6))
for r, (name, sc) in enumerate([("A", scoresA), ("B", scoresB)]):
    for k in range(3):
        da = to_map(sc[:, k])
        lim = np.nanpercentile(np.abs(da), 99)
        ax = map_axes(fig, 2, 3, r * 3 + k + 1, title=f"Set {name}: PC{k + 1}")
        show_map(ax, da, cmap=DIV, vmin=-lim, vmax=lim)
save(fig, "06_pca_score_maps")

# %% [markdown]
# ## 7. First clustering: k-means on the PCs
#
# k-means on the PCs that explain 90% of variance, weighted by cell area. This is a first
# look, not a tuned model.

# %%
K_RANGE = range(3, 17)
diag = []
for name, sc in [("A", scoresA), ("B", scoresB)]:
    Z = sc[:, :n90[name]]
    sample = RNG.choice(len(Z), 8000, replace=False)
    for k in K_RANGE:
        km = KMeans(k, n_init=10, random_state=0).fit(Z, sample_weight=w)
        diag.append({"set": name, "k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(Z[sample], km.labels_[sample])})
diag = pd.DataFrame(diag)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
for i, name in enumerate(["A", "B"]):
    d = diag[diag.set == name]
    axes[0].plot(d.k, d.inertia / d.inertia.iloc[0], color=SERIES[i], marker="o", markersize=4, label=f"set {name}")
    axes[1].plot(d.k, d.silhouette, color=SERIES[i], marker="o", markersize=4, label=f"set {name}")
axes[0].set_title("Within-cluster spread (relative to k=3)", loc="left"); axes[0].set_xlabel("k")
axes[1].set_title("Silhouette (higher = better separated)", loc="left"); axes[1].set_xlabel("k")
for ax in axes:
    ax.legend(frameon=False)
save(fig, "07_kmeans_k_diagnostics")
diag.pivot(index="k", columns="set", values="silhouette").round(3)

# %%
K = 8  # first look; see diagnostics above
fits = {name: KMeans(K, n_init=20, random_state=0).fit(sc[:, :n90[name]], sample_weight=w)
        for name, sc in [("A", scoresA), ("B", scoresB)]}

# order set A clusters warm -> cold (annual mean surface T); match B clusters to A
sst = ds.T.isel(depth=0).mean("month").values.ravel()[cells]
labA = fits["A"].labels_
orderA = np.argsort([-np.average(sst[labA == c], weights=w[labA == c]) for c in range(K)])
labA = np.argsort(orderA)[labA]
labB_raw = fits["B"].labels_
cont = pd.crosstab(labA, labB_raw).reindex(index=range(K), columns=range(K), fill_value=0).values
_, colB = linear_sum_assignment(-cont)
mapB = {b: a for a, b in enumerate(colB)}
labB = np.array([mapB[b] for b in labB_raw])

ari = adjusted_rand_score(labA, labB)
agree = np.average(labA == labB, weights=w)
print(f"adjusted Rand index A vs B: {ari:.3f}   area share with the same (matched) cluster: {agree:.1%}")

# %%
def cluster_facets(lab, name):
    fig = plt.figure(figsize=(14, 6))
    for c in range(K):
        ax = map_axes(fig, 2, 4, c + 1, title=f"Cluster {c + 1}  ({np.average(lab == c, weights=w):.0%} of area)")
        show_map(ax, to_map(np.where(lab == c, 1.0, 0.0)), cmap=ListedColormap(["#e9e8e4", SERIES[0]]), vmin=0, vmax=1)
    fig.suptitle(f"Set {name}: k-means, k={K} (one panel per cluster)", x=0.01, ha="left", fontweight="bold")
    save(fig, f"07_clusters_set{name}")


cluster_facets(labA, "A")

# %% [markdown]
# ### Do nutrients change the regions?
# For each cluster: blue = in this cluster in both A and B, orange = A only, aqua = B only.

# %%
fig = plt.figure(figsize=(14, 6))
cmap3 = ListedColormap(["#e9e8e4", SERIES[0], SERIES[1], SERIES[2]])
for c in range(K):
    code = np.select([(labA == c) & (labB == c), labA == c, labB == c], [1, 2, 3], 0).astype(float)
    ax = map_axes(fig, 2, 4, c + 1, title=f"Cluster {c + 1}")
    show_map(ax, to_map(code), cmap=cmap3, vmin=-0.5, vmax=3.5)
handles = [mpl.patches.Patch(color=SERIES[i], label=l) for i, l in enumerate(["both", "A only", "B only"])]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
fig.suptitle(f"Set A vs set B clusters (ARI = {ari:.2f})", x=0.01, ha="left", fontweight="bold")
save(fig, "07_clusters_A_vs_B")

# %%
fig, ax = plt.subplots(figsize=(4.8, 4.2))
cont_w = pd.crosstab(labA, labB, values=w, aggfunc="sum").reindex(index=range(K), columns=range(K)).fillna(0)
frac = cont_w.div(cont_w.sum(axis=1), axis=0).values
ax.imshow(frac, cmap=SEQ, vmin=0, vmax=1); ax.grid(False)
ax.set_xticks(range(K), range(1, K + 1)); ax.set_yticks(range(K), range(1, K + 1))
ax.set_xlabel("set B cluster"); ax.set_ylabel("set A cluster")
for i in range(K):
    for j in range(K):
        if frac[i, j] >= 0.05:
            ax.text(j, i, f"{frac[i, j]:.0%}", ha="center", va="center", fontsize=7, color="white" if frac[i, j] > 0.5 else TEXT)
ax.set_title("Where set A clusters go in set B (row %)", loc="left")
save(fig, "07_contingency_A_B")

# %% [markdown]
# ### What the clusters are: mean profiles and seasonal cycle (set A clusters)

# %%
lab_map = to_map(labA)
fig, axes = plt.subplots(1, 5, figsize=(15, 4.2), sharey=True)
for ax, v in zip(axes, ["T", "S", "AOU", "NO3", "SiO4"]):
    annual = ds[v].mean("month")
    for c in range(K):
        prof = annual.where(lab_map == c).weighted(w_lat).mean(("lat", "lon"))
        ax.plot(prof, depth, color=SERIES[c], label=f"{c + 1}")
    ax.set_title(f"{LABEL[v]} ({ds[v].attrs.get('units', '')})", loc="left")
axes[0].invert_yaxis(); axes[0].set_ylabel("depth (m)")
axes[-1].legend(title="cluster", frameon=False, loc="lower right", fontsize=7)
fig.suptitle("Annual mean profiles per cluster (set A)", x=0.01, ha="left", fontweight="bold")
save(fig, "07_cluster_profiles")

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (v, z) in zip(axes, [("T", 0), ("S", 0), ("NO3", 0)]):
    for c in range(K):
        cyc = ds[v].sel(depth=z).where(lab_map == c).weighted(w_lat).mean(("lat", "lon"))
        ax.plot(ds.month, cyc, color=SERIES[c], label=f"{c + 1}")
    ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
    ax.set_title(f"Surface {LABEL[v]} through the year", loc="left")
axes[-1].legend(title="cluster", frameon=False, fontsize=7, ncol=2)
save(fig, "07_cluster_seasonal_cycles")

# %%
summary = pd.DataFrame({
    "area share": [np.average(labA == c, weights=w) for c in range(K)],
    "cells": [int((labA == c).sum()) for c in range(K)],
    "mean lat": [np.average(lat2d.ravel()[cells][labA == c], weights=w[labA == c]) for c in range(K)],
    "SST (°C)": [np.average(sst[labA == c], weights=w[labA == c]) for c in range(K)],
    "same cluster in B": [np.average(labB[labA == c] == c, weights=w[labA == c]) for c in range(K)],
}, index=pd.Index(range(1, K + 1), name="cluster"))
summary.round(2)

# %%
out = xr.Dataset({"cluster_A": to_map(labA + 1.0), "cluster_B": to_map(labB + 1.0),
                  **{f"PC{k + 1}_A": to_map(scoresA[:, k]) for k in range(3)}})
out.attrs = {"note": f"k-means k={K} on PCs (90% variance), WOA23 monthly 1°, cells >=1500 m deep"}
out.to_netcdf(ROOT / "data" / "processed" / f"woa23_clusters_k{K}.nc")
