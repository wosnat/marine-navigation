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
# # 14 · How many types? Stability across k
#
# Silhouette is flat for k = 4–20, so it can't pick k. Here: for each k, fit k-means
# `R` times, each on a different seeded weighted sample of voxels with a different
# initialisation, and check whether the fits agree. A k whose types come back the same
# every time is supported by the data; one that reshuffles is not.
#
# - **Agreement between repeats:** pairwise adjusted Rand index (ARI) of the `R` fits, all
#   evaluated on the same fixed set of voxels (sampled ∝ volume).
# - **Per-type stability at the chosen K:** for each main type (notebook 10), the best-match
#   Jaccard overlap with the type in each repeat. Low = that type is not robust.
#
# Same voxels, variables and scaling as notebook 10. Seeded and single-threaded per fit,
# so the notebook is reproducible. Runtime: ~10 min with 8 processes.

# %%
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from marine_navigation import voxels as vx
from marine_navigation.viz import SERIES, TEXT2, setup_style

setup_style()
FIG = vx.PROJECT_ROOT / "figures" / "water_types"
SEED = 0
K_RANGE = range(4, 21)
R = 10                # repeats per k
N_FIT = 1_000_000     # as in notebook 10
N_EVAL = 200_000
N_JOBS = 8

# %%
types = vx.load_types(scores=False)
K_MAIN = int(types.attrs["K"])
X, idx, w, mu, sd = vx.voxel_matrix(vx.load_cube().load())
assert np.allclose(mu, types.attrs["scaling_mean"]) and np.allclose(sd, types.attrs["scaling_std"]), \
    "scaling differs from notebook 10"
print(f"{len(X):,} voxels; scaling matches notebook 10")


def weighted_sample(n, seed):
    return np.random.default_rng(seed).choice(len(w), n, replace=True, p=w / w.sum())


ev = weighted_sample(N_EVAL, seed=SEED + 999_999)
X_eval = X[ev]
main_eval = types["type"].transpose(*vx.DIMS).values.ravel()[idx[ev]].astype(int) - 1

# %%
def fit_one(k, r):
    seed = SEED + 1000 * k + r
    Xs = X[weighted_sample(N_FIT, seed)]
    return k, r, Xs, seed


def run(k, r, Xs, seed):
    with threadpool_limits(limits=1):
        km = KMeans(k, n_init=4, random_state=seed).fit(Xs)
        return k, r, km.predict(X_eval).astype("int8"), km.inertia_ / len(Xs)


jobs = (delayed(run)(*fit_one(k, r)) for k in K_RANGE for r in range(R))
results = Parallel(n_jobs=N_JOBS, verbose=0)(jobs)
labels = {(k, r): lab for k, r, lab, _ in results}
inertia = {(k, r): iner for k, r, _, iner in results}

# %% [markdown]
# ## Agreement between repeats, by k

# %%
rows = []
for k in K_RANGE:
    aris = [adjusted_rand_score(labels[k, a], labels[k, b]) for a, b in itertools.combinations(range(R), 2)]
    rows.append({"k": k, "mean ARI": np.mean(aris), "min ARI": np.min(aris),
                 "share of pairs ARI > 0.9": np.mean(np.array(aris) > 0.9),
                 "inertia": np.mean([inertia[k, r] for r in range(R)])})
stab = pd.DataFrame(rows).set_index("k")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
ax = axes[0]
ax.fill_between(stab.index, stab["min ARI"], stab["mean ARI"], color=SERIES[0], alpha=0.2, lw=0)
ax.plot(stab.index, stab["mean ARI"], color=SERIES[0], marker="o", markersize=4, label="mean")
ax.plot(stab.index, stab["min ARI"], color=SERIES[0], lw=1, ls="--", label="worst pair")
ax.axvline(K_MAIN, color=TEXT2, lw=0.8)
ax.set_ylim(0, 1.02); ax.set_xlabel("k"); ax.set_ylabel("ARI between repeats")
ax.set_title(f"Stability of the types ({R} repeats per k)", loc="left")
ax.legend(frameon=False, loc="lower left")
ax = axes[1]
ax.plot(stab.index, stab["inertia"], color=SERIES[0], marker="o", markersize=4)
ax.axvline(K_MAIN, color=TEXT2, lw=0.8)
ax.set_xlabel("k"); ax.set_ylabel("within-type spread per voxel")
ax.set_title("Within-type spread", loc="left")
fig.savefig(FIG / "14_k_stability.png"); plt.show()
stab.round(3)

# %% [markdown]
# ## Per-type stability at the chosen K
# For each main type: Jaccard overlap with its best-matching type in each repeat
# (1 = identical set of voxels). And how well each repeat agrees with the main labels.

# %%
def jaccard_matrix(a, b, k):
    inter = pd.crosstab(a, b).reindex(index=range(k), columns=range(k), fill_value=0).values
    size_a, size_b = inter.sum(1, keepdims=True), inter.sum(0, keepdims=True)
    return inter / (size_a + size_b - inter)


jac = []
for r in range(R):
    J = jaccard_matrix(main_eval, labels[K_MAIN, r], K_MAIN)
    row, col = linear_sum_assignment(-J)
    jac.append(J[row, col])
jac = np.array(jac)
per_type = pd.DataFrame({"mean Jaccard": jac.mean(0), "min Jaccard": jac.min(0)},
                        index=pd.Index(range(1, K_MAIN + 1), name="type"))
print("ARI of repeats vs main labels:",
      np.round([adjusted_rand_score(main_eval, labels[K_MAIN, r]) for r in range(R)], 3))
per_type.round(3)
