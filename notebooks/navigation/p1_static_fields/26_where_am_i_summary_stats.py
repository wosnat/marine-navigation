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
# # 26 · Where am I? Summary statistics
#
# One table for everything so far: each cue set, averaged over the 12 months (surface).
# Reads the outputs of `scripts/compute_where_am_i_monthly.py`.
#
# What the columns mean, for a fish at a random ocean location (area-weighted):
#
# - **median %**: median share of the ocean that feels the same (10th–90th percentile range
#   in brackets). Lower = better.
# - **bits**: log2(ocean / matched area) at the median, i.e. how many halvings of the ocean
#   the cues provide. Each extra bit halves the search area.
# - **radius km**: radius of a circle with the median matched area, if the matches were
#   all in one blob around the fish. A best case.
# - **error km**: mean distance from the fish to the places that feel the same, i.e. how
#   far off a guess would be on average. The realistic case.
# - **far %**: share of the matched area more than 1000 km away.
# - **other hemisphere %**: share of the matched area across the equator.
# - **unique %**: share of the ocean where every match is within 1000 km (no far look-alike).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from marine_navigation import voxels as vx
from marine_navigation.viz import SERIES, setup_style

setup_style()
FIG = vx.PROJECT_ROOT / "figures" / "navigation" / "p1_static_fields"
PROC = vx.PROJECT_ROOT / "data" / "processed"
ORDER = ["T", "S", "O2", "T + O2", "S + O2", "T + S", "T + S + O2",
         "T + S (optimistic)", "T + S + O2 (optimistic)"]

s = pd.read_csv(PROC / "where_am_i_monthly_summary.csv")
s["median_km2"] = s.median_pct / 100 * s.ocean_km2
s["bits"] = np.log2(100 / s.median_pct)
s["radius_km"] = np.sqrt(s.median_km2 / np.pi)

# %% [markdown]
# ## The summary table (mean over the 12 months)

# %%
year = s.groupby("set").mean(numeric_only=True).loc[ORDER]
table = pd.DataFrame({
    "median %": year.median_pct.map("{:.3f}".format)
                + " (" + year.p10_pct.map("{:.3f}".format) + "–" + year.p90_pct.map("{:.2f}".format) + ")",
    "bits": year.bits.round(1),
    "radius km": year.radius_km.round(-1).astype(int),
    "error km": year.mean_error_km.round(-1).astype(int),
    "far %": (100 * year.mean_far_share).round(1),
    "other hemisphere %": (100 * year.mean_other_hemisphere_share).round(1),
    "unique %": (100 * year.share_unique_within_1000km).round(1),
})
print(table.to_string())

# %% [markdown]
# ## How much does the season matter?
#
# Range of the median matched % across the 12 months.

# %%
by_month = s.pivot(index="set", columns="month", values="median_pct").loc[ORDER]
season = pd.DataFrame({"best month": by_month.idxmin(axis=1), "lowest %": by_month.min(axis=1).round(3),
                       "worst month": by_month.idxmax(axis=1), "highest %": by_month.max(axis=1).round(3),
                       "worst / best": (by_month.max(axis=1) / by_month.min(axis=1)).round(2)})
print(season.to_string())

# %% [markdown]
# ## What does each added cue buy?
#
# Factor by which the median matched area shrinks when a cue is added (mean over months,
# and range across months).

# %%
steps = [("T", "T + S", "S added to T"),
         ("T", "T + O2", "O2 added to T"),
         ("T + S", "T + S + O2", "O2 added to T + S"),
         ("T + S (optimistic)", "T + S + O2 (optimistic)", "O2 added to T + S (optimistic)"),
         ("T + S", "T + S (optimistic)", "S tolerance 0.5 → 0.1")]
rows = []
for before, after, label in steps:
    f = by_month.loc[before] / by_month.loc[after]
    rows.append({"step": label, "mean factor": f.mean().round(2), "min": f.min().round(2), "max": f.max().round(2)})
print(pd.DataFrame(rows).to_string(index=False))

# %% [markdown]
# ## Two views of the same answer
#
# Left: how much ocean feels the same (lower = better). Right: how far away the look-alikes
# are on average. Bars = mean over months, whiskers = range over months.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
y = np.arange(len(ORDER))[::-1]
g = s.groupby("set")
for ax, col, xlabel, log in [(axes[0], "median_pct", "Median matched area (% of the ocean, log)", True),
                             (axes[1], "mean_error_km", "Mean distance to look-alikes (km)", False)]:
    mean, lo, hi = (g[col].agg(f).loc[ORDER].values for f in ("mean", "min", "max"))
    ax.barh(y, mean, color=SERIES[0], xerr=[mean - lo, hi - mean], error_kw={"lw": 0.8})
    ax.set_xlabel(xlabel)
    if log:
        ax.set_xscale("log")
axes[0].set_yticks(y, ORDER)
fig.suptitle("Where am I? All cue sets, surface, 12 months", x=0.02, ha="left", fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "26_summary_bars.png")
plt.show()
