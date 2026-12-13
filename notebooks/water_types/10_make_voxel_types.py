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
# # 10 · Make water types (set C)
#
# **This is the only notebook that fits clusters.** It writes, for notebooks 11–13:
# - `data/processed/woa23_voxel_types.nc`: type labels, main + variants (committed to git)
# - `data/processed/woa23_voxel_scores.nc`: margins and reliability scores (not committed)
# - `data/processed/woa23_voxel_{types,variants}_summary.csv` (committed)
#
# **Unit:** one voxel = one 1° cell × one standard depth level × one climatological month,
# 0–800 m. Every ocean voxel with all six values is used (shelves, marginal seas included).
#
# **Set C (main):** temperature, salinity, AOU, nitrate, phosphate, silicate.
#
# **Variants**, fitted on the same voxels, to judge what each choice and variable is worth:
#
# | Variant | What changes |
# |---|---|
# | `no_T`, `no_S`, `no_AOU`, `no_NO3`, `no_PO4`, `no_SiO4` | one variable left out |
# | `no_NO3_PO4` | nitrate and phosphate both left out (they are ~93% correlated) |
# | `TS` | temperature + salinity only |
# | `TS_AOU` | temperature, salinity, AOU (no nutrients) |
# | `per_level` | every depth level weighted equally instead of by volume |
# | `reliable_fit` | centroids fitted only on voxels with reliability ≥ 0.5, then all voxels assigned |
#
# Variant labels are matched to the main types (same number = most-overlapping type).
#
# **Borderline voxels:** each voxel also gets `type2` (second-nearest type) and
# `borderline` = 1 where margin = 1 − d(nearest)/d(second) < `vx.BORDERLINE_MARGIN` (0.1).
# They are transition zones between neighbouring types, not bad data, so they are kept and flagged.
#
# Reproducible: all sampling and k-means initialisation use `SEED`, and k-means runs on one
# thread, so a rerun gives bit-identical files.
# Runtime: ~10 min, ~8 GB RAM.

# %%
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

from marine_navigation import voxels as vx
from marine_navigation.viz import SERIES, setup_style

setup_style()
SEED = 0           # every random step (sampling, k-means init) derives from this
# Multithreaded sums change floating-point rounding between runs, which flips a few dozen
# voxels that sit exactly between two centroids. One thread makes reruns bit-identical.
_threads = threadpool_limits(limits=1)
K = 10             # number of water types
N_FIT = 1_000_000  # voxels sampled (∝ weight) to fit centroids
N_REF = 10         # observations in the 3x3 neighbourhood that count as fully reliable
REL_MIN = 0.5      # threshold for the reliable_fit variant
FIG = vx.PROJECT_ROOT / "figures" / "water_types"
FIG.mkdir(parents=True, exist_ok=True)

# %%
ds = vx.load_cube().load()
depth, lat = ds.depth.values, ds.lat.values
shape = tuple(ds.sizes[d] for d in vx.DIMS)
vals = {v: ds[v].transpose(*vx.DIMS).values.ravel() for v in vx.VARS_C}
ok = np.all([np.isfinite(vals[v]) for v in vx.VARS_C], axis=0)
idx = np.flatnonzero(ok)
m_i, z_i, y_i, x_i = np.unravel_index(idx, shape)
thick = vx.layer_thickness(depth)
area = np.cos(np.deg2rad(lat))
w_vol = area[y_i] * thick[z_i]
w_lev = area[y_i].astype("float64")
print(f"voxels: {len(idx):,}  in {len(np.unique(y_i * shape[3] + x_i)):,} cells, {shape[1]} depth levels (0-800 m), 12 months")

# %% [markdown]
# ## Reliability from observation counts
#
# Per variable: `n` = observations in the 3×3-cell neighbourhood, same month and depth.
# Score = `min(1, log(1+n) / log(1+N_REF))`, so 1 means ≥10 observations nearby.
# Stored per variable (`score_<var>`) and as the mean over the six (`reliability`).
# `measured_frac` = share of the six variables with ≥1 observation in the cell itself.

# %%
scores, measured = {}, {}
for v in vx.VARS_C:
    n = ds[f"{v}_nobs"].transpose(*vx.DIMS).values.astype("float32")
    nn = uniform_filter(n, size=(1, 1, 3, 1), mode="constant") * 3
    nn = uniform_filter(nn, size=(1, 1, 1, 3), mode="wrap") * 3   # longitude wraps
    scores[v] = np.minimum(1, np.log1p(nn.ravel()[idx]) / np.log1p(N_REF)).astype("float32")
    measured[v] = n.ravel()[idx] > 0
rel = np.mean([scores[v] for v in vx.VARS_C], axis=0)
mfrac = np.mean([measured[v] for v in vx.VARS_C], axis=0)
pd.DataFrame({
    "mean score": {v: np.average(scores[v], weights=w_vol) for v in vx.VARS_C},
    "volume measured in cell": {v: np.average(measured[v], weights=w_vol) for v in vx.VARS_C},
}).round(3)

# %%
print(f"mean reliability (volume-weighted): {np.average(rel, weights=w_vol):.3f}; "
      f"volume with reliability >= {REL_MIN}: {np.average(rel >= REL_MIN, weights=w_vol):.1%}")

# %% [markdown]
# ## Scaling and choice of k
#
# Each variable is z-scored (volume-weighted mean and std). Fitting on a sample drawn with
# probability ∝ weight is equivalent to weighted k-means.

# %%
X = np.stack([vals[v][idx] for v in vx.VARS_C], axis=1).astype("float64")
mu = np.average(X, axis=0, weights=w_vol)
sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w_vol))
X = ((X - mu) / sd).astype("float32")
scaling = pd.DataFrame({"mean": mu, "std": sd}, index=vx.VARS_C)
scaling.round(3)


# %%
def weighted_sample(w, n, seed=SEED):
    """Indices drawn with probability ∝ w; the same seed gives the same sample."""
    return np.random.default_rng(seed).choice(len(w), n, replace=True, p=w / w.sum())


diag = []
s = weighted_sample(w_vol, 300_000)
for k in range(4, 21, 2):
    km = KMeans(k, n_init=3, random_state=SEED).fit(X[s])
    diag.append({"k": k, "inertia": km.inertia_ / len(s),
                 "silhouette": silhouette_score(X[s[:20_000]], km.labels_[:20_000])})
diag = pd.DataFrame(diag).set_index("k")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
axes[0].plot(diag.index, diag.inertia, color=SERIES[0], marker="o", markersize=4)
axes[0].set_title("Within-type spread per voxel", loc="left"); axes[0].set_xlabel("k")
axes[1].plot(diag.index, diag.silhouette, color=SERIES[0], marker="o", markersize=4)
axes[1].set_title("Silhouette (higher = better separated)", loc="left"); axes[1].set_xlabel("k")
fig.savefig(FIG / "10_k_diagnostics.png"); plt.show()
diag.round(3)

# %% [markdown]
# ## Fit the main types and the variants

# %%
def fit_predict(cols, w, fit_mask=None):
    Xc = X[:, cols]
    pool = np.flatnonzero(fit_mask) if fit_mask is not None else np.arange(len(Xc))
    # same seed for every variant: fits on the same voxels unless fit_mask narrows the pool
    s = pool[weighted_sample(w[pool], N_FIT)]
    km = KMeans(K, n_init=4, random_state=SEED).fit(Xc[s])
    lab = np.empty(len(Xc), dtype="int8")
    lab2 = np.empty(len(Xc), dtype="int8")
    margin = np.empty(len(Xc), dtype="float32")
    step = 2_000_000
    for a in range(0, len(Xc), step):
        d = km.transform(Xc[a:a + step])
        order = np.argsort(d, axis=1, kind="stable")[:, :2]  # stable: ties resolve like argmin
        two = np.take_along_axis(d, order, axis=1)
        lab[a:a + step], lab2[a:a + step] = order[:, 0], order[:, 1]
        # 1 = on its own centroid, 0 = exactly between two centroids
        margin[a:a + step] = 1 - two[:, 0] / np.maximum(two[:, 1], 1e-9)
    return km, lab, lab2, margin


def match_to(ref, lab):
    """Relabel `lab` so each type gets the number of the main type it overlaps most."""
    cont = pd.crosstab(ref, lab).reindex(index=range(K), columns=range(K), fill_value=0).values
    _, col = linear_sum_assignment(-cont)
    mapping = np.empty(K, dtype="int8")
    mapping[col] = np.arange(K)
    return mapping[lab]


all_cols = list(range(len(vx.VARS_C)))
col = {v: i for i, v in enumerate(vx.VARS_C)}
km_main, lab, lab2, margin = fit_predict(all_cols, w_vol)
# number types warm -> cold by centroid temperature
rank = np.argsort(np.argsort(-km_main.cluster_centers_[:, col["T"]])).astype("int8")
lab, lab2 = rank[lab], rank[lab2]
borderline = margin < vx.BORDERLINE_MARGIN
print(f"borderline (margin < {vx.BORDERLINE_MARGIN}): {np.average(borderline, weights=w_vol):.1%} of volume, "
      f"{borderline.sum():,} voxels")

VARIANTS = {
    **{f"no_{v}": ([c for c in all_cols if c != col[v]], w_vol, None) for v in vx.VARS_C},
    "no_NO3_PO4": ([col["T"], col["S"], col["AOU"], col["SiO4"]], w_vol, None),
    "TS": ([col["T"], col["S"]], w_vol, None),
    "TS_AOU": ([col["T"], col["S"], col["AOU"]], w_vol, None),
    "per_level": (all_cols, w_lev, None),
    "reliable_fit": (all_cols, w_vol, rel >= REL_MIN),
}
variant_labels, rows = {}, []
for name, (cols, w, mask) in VARIANTS.items():
    _, lv, _, _ = fit_predict(cols, w, mask)
    lv = match_to(lab, lv)
    variant_labels[name] = lv
    rows.append({"variant": name, "variables": ", ".join(vx.VARS_C[c] for c in cols),
                 "ARI vs main": adjusted_rand_score(lab, lv),
                 "volume with same type": np.average(lab == lv, weights=w_vol)})
    print(f"{name:13s} ARI {rows[-1]['ARI vs main']:.3f}", flush=True)
variants = pd.DataFrame(rows).set_index("variant")
variants.round(3)

# %% [markdown]
# ## Type summary (original units)

# %%
rows = []
for c in range(K):
    m = lab == c
    w = w_vol[m]
    r = {"volume share": w.sum() / w_vol.sum()}
    for v in vx.VARS_C:
        r[v] = np.average(vals[v][idx][m], weights=w)
    r["median depth (m)"] = float(np.median(depth[z_i[m]]))
    r["mean lat"] = np.average(lat[y_i[m]], weights=w)
    r["mean |lat|"] = np.average(np.abs(lat[y_i[m]]), weights=w)
    r["reliability"] = np.average(rel[m], weights=w)
    r["margin"] = np.average(margin[m], weights=w)
    r["borderline share"] = np.average(borderline[m], weights=w)
    r["main type2 (borderline)"] = int(np.bincount(lab2[m & borderline], weights=w_vol[m & borderline],
                                                   minlength=K).argmax() + 1) if (m & borderline).any() else 0
    rows.append(r)
types = pd.DataFrame(rows, index=pd.Index(range(1, K + 1), name="type"))
types.round(2)

# %% [markdown]
# ## Save

# %%
def cube(values):
    out = np.full(np.prod(shape), np.nan, dtype="float32")
    out[idx] = values
    return (vx.DIMS, out.reshape(shape))


LABEL_ENC = {"dtype": "int8", "_FillValue": -1, "zlib": True, "complevel": 4}
SCORE_ENC = {"dtype": "uint8", "scale_factor": 0.01, "_FillValue": 255, "zlib": True, "complevel": 4}
data, enc = {}, {}
data["type"] = cube(lab + 1); enc["type"] = LABEL_ENC
data["type2"] = cube(lab2 + 1); enc["type2"] = LABEL_ENC
data["borderline"] = cube(borderline.astype("int8")); enc["borderline"] = LABEL_ENC
data["margin"] = cube(margin); enc["margin"] = SCORE_ENC
data["reliability"] = cube(rel); enc["reliability"] = SCORE_ENC
data["measured_frac"] = cube(mfrac); enc["measured_frac"] = SCORE_ENC
for v in vx.VARS_C:
    data[f"score_{v}"] = cube(scores[v]); enc[f"score_{v}"] = SCORE_ENC
for name, lv in variant_labels.items():
    data[f"type_{name}"] = cube(lv + 1); enc[f"type_{name}"] = LABEL_ENC

coords = {d: ds[d] for d in vx.DIMS}
label_vars = [v for v in data if v.startswith("type") or v == "borderline"]
labels = xr.Dataset({v: data[v] for v in label_vars}, coords=coords)
scores_ds = xr.Dataset({v: data[v] for v in data if v not in label_vars}, coords=coords)
labels["type"].attrs = {"long_name": "water type (set C: T, S, AOU, NO3, PO4, SiO4), 1 = warmest"}
labels["type2"].attrs = {"long_name": "second-nearest water type"}
labels["borderline"].attrs = {"long_name": f"1 where margin < {vx.BORDERLINE_MARGIN} (transition between type and type2)"}
scores_ds["margin"].attrs = {"long_name": "assignment margin: 1 - d(nearest)/d(second nearest)"}
scores_ds["reliability"].attrs = {"long_name": f"mean over variables of min(1, log1p(n_3x3)/log1p({N_REF}))"}
scores_ds["measured_frac"].attrs = {"long_name": "share of the six variables with >=1 observation in the cell"}
labels.attrs = scores_ds.attrs = {
    "K": K, "seed": SEED, "borderline_margin": vx.BORDERLINE_MARGIN, "n_fit": N_FIT, "n_ref": N_REF, "variables": ", ".join(vx.VARS_C),
    "depth_range": "0-800 m", "method": "k-means on volume-weighted z-scores, fitted on a 1M weighted sample",
    "scaling_mean": mu.tolist(), "scaling_std": sd.tolist(),
    "centroids_zscore": km_main.cluster_centers_[np.argsort(rank)].ravel().tolist()}
labels.to_netcdf(vx.TYPES_FILE, encoding={v: enc[v] for v in label_vars})
scores_ds.to_netcdf(vx.SCORES_FILE, encoding={v: enc[v] for v in scores_ds.data_vars})
types.round(4).to_csv(vx.TYPES_SUMMARY)
variants.round(4).to_csv(vx.VARIANTS_SUMMARY)
for f in (vx.TYPES_FILE, vx.SCORES_FILE, vx.TYPES_SUMMARY, vx.VARIANTS_SUMMARY):
    print(f"wrote {f.name} ({f.stat().st_size / 1e6:.1f} MB)")
