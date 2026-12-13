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
# # 13 · What does each variable (and choice) contribute?
#
# Reads the main types and variant labels written by notebook 10. All variants were fitted
# on the same voxels with the same seed, so differences come from the variables / choices.
#
# - **Leave one out** (`no_<var>`): how much the types change when one variable is dropped.
#   Large change = the variable carries information the others don't.
# - **Reduced sets** (`no_NO3_PO4`, `TS_AOU`, `TS`): what N+P together, all nutrients, and AOU add.
# - **Choices** (`per_level`, `reliable_fit`): sensitivity to weighting and to gap-filled data.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from marine_navigation import voxels as vx
from marine_navigation.viz import SEQ, SERIES, TEXT2, map_axes, setup_style, show_map

setup_style()


def name_lc(v):
    """Variable name for running text: 'temperature', but acronyms stay as they are."""
    return v if v == "AOU" else vx.LABEL[v].lower()


FIG = vx.PROJECT_ROOT / "figures" / "water_types"
FIG.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.show()


types_ds = vx.load_types().load()
K = int(types_ds.attrs["K"])
variants = pd.read_csv(vx.VARIANTS_SUMMARY, index_col="variant")
wv = vx.volume_weights(types_ds)
t = types_ds["type"]
variants.round(3)

# %%
order = [f"no_{v}" for v in vx.VARS_C] + ["no_NO3_PO4", "TS_AOU", "TS", "per_level", "reliable_fit"]
d = variants.loc[order]
fig, ax = plt.subplots(figsize=(8, 4))
y = np.arange(len(d))
ax.barh(y, d["volume with same type"] * 100, color=SERIES[0], height=0.6)
for yi, v in zip(y, d["volume with same type"]):
    ax.text(v * 100 + 1, yi, f"{v:.0%}", va="center", color=TEXT2, fontsize=8)
ax.set_yticks(y, d.index); ax.invert_yaxis(); ax.set_xlim(0, 105)
ax.axhline(6.5, color=TEXT2, lw=0.6); ax.axhline(8.5, color=TEXT2, lw=0.6)
ax.set_xlabel("volume with the same type as the main clustering (%)")
ax.set_title("How much each variant changes the water types", loc="left")
save(fig, "13_variant_agreement")

# %% [markdown]
# ## Where the types change when a variable is dropped (by depth)

# %%
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for i, v in enumerate(vx.VARS_C):
    same = (types_ds[f"type_no_{v}"] == t).where(t.notnull())
    prof = (same * wv).sum(("month", "lat", "lon")) / (wv * t.notnull()).sum(("month", "lat", "lon"))
    ax.plot(prof * 100, t.depth, color=SERIES[i], label=f"without {name_lc(v)}")
ax.invert_yaxis(); ax.set_xlim(0, 100)
ax.set_xlabel("volume with the same type (%)"); ax.set_ylabel("depth (m)")
ax.set_title("Agreement with the main types, by depth", loc="left")
ax.legend(frameon=False, loc="lower left", fontsize=7)
save(fig, "13_leave_one_out_by_depth")

# %% [markdown]
# ## Where the types change when a variable is dropped (maps)
# Share of each cell's 0–800 m column (by volume, averaged over months) whose type changes.

# %%
th = vx.volume_weights(types_ds) / np.cos(np.deg2rad(types_ds.lat))  # layer thickness on (depth, lat)
fig = plt.figure(figsize=(15, 6.5))
for i, v in enumerate(vx.VARS_C):
    diff = (types_ds[f"type_no_{v}"] != t).where(t.notnull())
    frac = (diff * th).sum("depth") / (t.notnull() * th).sum("depth")
    ax = map_axes(fig, 2, 3, i + 1, title=f"Without {name_lc(v)}")
    m = show_map(ax, frac.mean("month").where(t.notnull().any(("month", "depth"))), cmap=SEQ, vmin=0, vmax=1)
fig.colorbar(m, ax=fig.axes, shrink=0.6, label="share of the column that changes type")
fig.suptitle("Where each variable matters", x=0.01, ha="left", fontweight="bold")
save(fig, "13_leave_one_out_maps")

# %% [markdown]
# ## Which types depend on which variable
# Row = main type; value = share of its volume that keeps its type when the variable is dropped.

# %%
rows = {}
for name in order:
    same = (types_ds[f"type_{name}"] == t)
    rows[name] = [float((same * wv).where(t == c + 1).sum() / wv.where(t == c + 1).sum()) for c in range(K)]
by_type = pd.DataFrame(rows, index=pd.Index(range(1, K + 1), name="type"))
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.imshow(by_type.values, cmap=SEQ, vmin=0, vmax=1, aspect="auto"); ax.grid(False)
ax.set_xticks(range(len(order)), order, rotation=45, ha="right"); ax.set_yticks(range(K), by_type.index)
ax.set_ylabel("main type")
for i in range(K):
    for j in range(len(order)):
        val = by_type.values[i, j]
        ax.text(j, i, f"{val:.0%}", ha="center", va="center", fontsize=7, color="white" if val > 0.6 else "black")
ax.set_title("Share of each type's volume that keeps its type under each variant", loc="left")
save(fig, "13_variant_by_type")
by_type.round(2)

# %% [markdown]
# ## Do nutrients matter where they are actually measured?
# If dropping a nutrient changes types mostly where that nutrient is gap-filled, its
# contribution there comes from interpolation, not observations.

# %%
bins = [0, 0.1, 0.3, 0.6, 1.01]
rows = []
for v in ["AOU", "NO3", "PO4", "SiO4"]:
    score = types_ds[f"score_{v}"]
    changed = (types_ds[f"type_no_{v}"] != t).where(t.notnull())
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (score >= lo) & (score < hi)
        wsum = float(wv.where(m & t.notnull()).sum())
        rows.append({"variable": v, "reliability band": f"{lo:.1f}-{min(hi, 1):.1f}",
                     "volume share": wsum / float(wv.where(t.notnull()).sum()),
                     "type changes when dropped": float((changed * wv).where(m).sum()) / wsum if wsum else np.nan})
rel_bands = pd.DataFrame(rows)
rel_bands.pivot(index="reliability band", columns="variable", values=["volume share", "type changes when dropped"]).round(3)

# %% [markdown]
# ## Are borderline voxels the ones that change?
# Margin = 1 − d(nearest)/d(second nearest). If small margins predict type changes under the
# variants, the `borderline` flag marks the uncertain assignments, and when a voxel changes
# type it should usually move to its `type2`.

# %%
tv = t.values.ravel()
okv = np.isfinite(tv)
wb = np.broadcast_to(wv.transpose("depth", "lat").values[None, :, :, None], t.shape).ravel()[okv]
margin = types_ds["margin"].values.ravel()[okv]
t2 = types_ds["type2"].values.ravel()[okv]
tv = tv[okv]
mbins = [0, 0.05, vx.BORDERLINE_MARGIN, 0.2, 0.3, 0.5, 1.01]
mb = np.digitize(margin, mbins) - 1
rows = []
for i in range(len(mbins) - 1):
    m = mb == i
    r = {"margin": f"{mbins[i]:.2f}-{min(mbins[i + 1], 1):.2f}", "volume share": wb[m].sum() / wb.sum()}
    for name in ["reliable_fit", "per_level", "no_NO3", "no_NO3_PO4", "no_SiO4"]:
        r[f"changes: {name}"] = np.average(types_ds[f"type_{name}"].values.ravel()[okv][m] != tv[m], weights=wb[m])
    rows.append(r)
pd.DataFrame(rows).set_index("margin").round(3)

# %%
flag = types_ds["borderline"].values.ravel()[okv] == 1
rows = {}
for name in order:
    lv = types_ds[f"type_{name}"].values.ravel()[okv]
    ch = lv != tv
    rows[name] = {"changes (borderline)": np.average(ch[flag], weights=wb[flag]),
                  "changes (not borderline)": np.average(ch[~flag], weights=wb[~flag]),
                  "changed voxels that go to type2": np.average(lv[ch] == t2[ch], weights=wb[ch]) if ch.any() else np.nan}
pd.DataFrame(rows).T.round(3)
