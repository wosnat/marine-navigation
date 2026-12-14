# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 25 · Where am I? All 12 months
#
# Notebooks 20–24 used January only. Here the same ideal navigator (surface, hard
# tolerances: central ±0.1 °C, ±0.5 psu, ±20 µmol/kg; optimistic ±0.1 °C, ±0.1 psu,
# ±5 µmol/kg) runs on every climatological month. **Does the answer depend on the season?**
#
# The heavy computation is in `scripts/compute_where_am_i_monthly.py` (run it first). This
# notebook only reads its outputs.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

from marine_navigation import voxels as vx
from marine_navigation.navigator.matching import wquantile
from marine_navigation.viz import SEQ, SERIES, map_axes, setup_style, show_map

setup_style()
FIG = vx.PROJECT_ROOT / "figures" / "navigation" / "p1_static_fields"
PROC = vx.PROJECT_ROOT / "data" / "processed"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

summary = pd.read_csv(PROC / "where_am_i_monthly_summary.csv")
ds = xr.open_dataset(PROC / "where_am_i_monthly.nc")
CELL_KM2 = (np.pi / 180 * 6371.0) ** 2
cell_area = (CELL_KM2 * np.cos(np.deg2rad(ds.lat))).broadcast_like(ds.lon).transpose("lat", "lon")

STYLE = {"T": (SERIES[0], "-"), "S": (SERIES[3], "-"), "O2": (SERIES[5], "-"),
         "T + O2": (SERIES[4], "-"), "S + O2": (SERIES[6], "-"),
         "T + S": (SERIES[1], "-"), "T + S + O2": (SERIES[2], "-"),
         "T + S (optimistic)": (SERIES[1], ":"), "T + S + O2 (optimistic)": (SERIES[2], ":")}

# %% [markdown]
# ## Median matched area, month by month
#
# One line per cue set: the median share of the ocean that feels the same as where the fish
# is. Lower = better localisation.

# %%
fig, ax = plt.subplots(figsize=(8, 4.8))
for name, (c, ls) in STYLE.items():
    d = summary[summary.set == name]
    ax.plot(d.month, d.median_pct, color=c, ls=ls, marker="o", ms=3, label=name)
ax.set_yscale("log")
ax.set_xticks(range(1, 13), MONTHS)
ax.set_ylabel("Median matched area (% of the ocean, log)")
ax.set_title("How ambiguous is a reading, by month? (surface; dotted = optimistic)", loc="left")
ax.legend(frameon=False, fontsize=8, ncol=1, loc="center left", bbox_to_anchor=(1, 0.5))
fig.tight_layout()
fig.savefig(FIG / "25_median_by_month.png")
plt.show()

print(summary.pivot(index="set", columns="month", values="median_pct")
      .loc[list(STYLE)].round(3).to_string())

# %% [markdown]
# ## Northern vs southern hemisphere
#
# Seasons are opposite in the two hemispheres. Median matched area for T + S, computed
# separately for fish in the north and in the south.

# %%
fig, ax = plt.subplots(figsize=(8.5, 4.2))
CUE_COLOURS = [("T", SERIES[0]), ("T + S", SERIES[1]), ("T + S + O2", SERIES[2])]
HEMIS = [("north", ds.lat > 0, "-"), ("south", ds.lat < 0, "--")]
for name, c in CUE_COLOURS:
    for hemi, sel, ls in HEMIS:
        med = []
        for mo in range(1, 13):
            area = ds["area"].sel(set=name, month=mo).where(sel)
            ok = np.isfinite(area.values)
            w = cell_area.values[ok]
            ocean_km2 = cell_area.where(np.isfinite(ds["area"].sel(set=name, month=mo))).sum().item()
            med.append(100 * wquantile(area.values[ok], w, 0.5) / ocean_km2)
        ax.plot(range(1, 13), med, color=c, ls=ls, marker="o", ms=3)
ax.set_yscale("log")
ax.set_yticks([0.2, 0.3, 0.5, 1, 1.5], labels=["0.2%", "0.3%", "0.5%", "1%", "1.5%"])
ax.minorticks_off()
ax.set_xticks(range(1, 13), MONTHS)
ax.set_ylabel("Median matched area (% of the ocean, log)")
ax.set_title("Does the season matter? Fish in the north vs the south", loc="left")
# Two legends: colour = which cues, line style = which hemisphere
cue_legend = ax.legend([Line2D([], [], color=c, lw=2.5) for _, c in CUE_COLOURS],
                       [name for name, _ in CUE_COLOURS], title="Cues", frameon=False,
                       loc="upper left", bbox_to_anchor=(1.01, 1))
ax.add_artist(cue_legend)
ax.legend([Line2D([], [], color="0.3", lw=2, ls=ls) for _, _, ls in HEMIS],
          ["Fish in the north", "Fish in the south"], title="Where the fish is", frameon=False,
          handlelength=3, loc="upper left", bbox_to_anchor=(1.01, 0.55))
fig.tight_layout()
fig.savefig(FIG / "25_north_vs_south.png")
plt.show()

# %% [markdown]
# ## Maps through the year: T + S + O2
#
# Share of the ocean that feels the same, in four months.

# %%
fig = plt.figure(figsize=(12, 7.5))
norm = LogNorm(vmin=0.01, vmax=3)
for i, mo in enumerate([1, 4, 7, 10]):
    area = ds["area"].sel(set="T + S + O2", month=mo)
    ocean_km2 = cell_area.where(np.isfinite(area)).sum().item()
    ax = map_axes(fig, 2, 2, i + 1, title=MONTHS[mo - 1])
    im = show_map(ax, 100 * area / ocean_km2, SEQ, norm=norm)
cb = fig.colorbar(im, ax=fig.axes, orientation="horizontal", shrink=0.5, pad=0.03, extend="both")
cb.set_ticks([0.01, 0.03, 0.1, 0.3, 1, 3], labels=["0.01", "0.03", "0.1", "0.3", "1", "3"])
cb.set_label("T + S + O2: share of the ocean that feels the same (%, log). Darker = more ambiguous")
fig.savefig(FIG / "25_maps_through_year.png")
plt.show()

# %% [markdown]
# ## Which places are always easy or always hard?
#
# For each cell, the worst (largest) matched area across the 12 months, T + S + O2. A place
# that is unambiguous in every month is a reliable landmark.

# %%
share = 100 * ds["area"].sel(set="T + S + O2") / cell_area.where(np.isfinite(ds["area"].sel(set="T + S + O2"))).sum(("lat", "lon"))
fig = plt.figure(figsize=(12, 4.2))
for i, (stat, label) in enumerate([(share.median("month"), "Median over months"),
                                   (share.max("month"), "Worst month")]):
    ax = map_axes(fig, 1, 2, i + 1, title=label)
    im = show_map(ax, stat, SEQ, norm=norm)
cb = fig.colorbar(im, ax=fig.axes, orientation="horizontal", shrink=0.5, pad=0.04, extend="both")
cb.set_ticks([0.01, 0.03, 0.1, 0.3, 1, 3], labels=["0.01", "0.03", "0.1", "0.3", "1", "3"])
cb.set_label("T + S + O2: share of the ocean that feels the same (%, log)")
fig.savefig(FIG / "25_median_and_worst_month.png")
plt.show()
