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
# # 20 · Where am I? Surface temperature alone
#
# First, simplest version of the "where am I" question from the research proposal.
#
# A fish at the surface senses the water temperature. **How much of the ocean has the same
# temperature, within the fish's sensing precision?** A small area means temperature nearly
# pinpoints the location; a large area means the fish could be almost anywhere.
#
# This is the ideal navigator in its simplest form: it holds the full map (the WOA
# monthly climatology), and a reading *matches* every cell within ±`TOL` of it. Later
# versions replace the hard cutoff with probabilities and add more cues.
#
# Settings: surface (0 m), one month, 1° grid, `TOL` = 0.1 °C (the classic fish
# temperature-discrimination threshold). All areas are true areas (km², cos(lat)-weighted).

# %%
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from marine_navigation import voxels as vx
from marine_navigation.viz import SEQ, SERIES, TEXT, map_axes, setup_style, show_map, PC

setup_style()
FIG = vx.PROJECT_ROOT / "figures" / "navigation" / "p1_static_fields"
FIG.mkdir(parents=True, exist_ok=True)

MONTH = 1        # January
DEPTH = 0.0      # surface
TOL = 0.1        # °C: readings within ±TOL are indistinguishable
MONTH_NAME = "January"

T = vx.load_cube()["T"].sel(month=MONTH, depth=DEPTH).load()   # (lat, lon)
CELL_KM2 = (np.pi / 180 * 6371.0) ** 2                          # 1°×1° at the equator
cell_area = (CELL_KM2 * np.cos(np.deg2rad(T.lat))).broadcast_like(T)

ocean = np.isfinite(T.values)
t = T.values[ocean]
a = cell_area.values[ocean]
total = a.sum()
print(f"{ocean.sum():,} ocean cells, {total / 1e6:.0f} million km²")

# %% [markdown]
# ## Matched area for every cell
#
# Sort the cells by temperature and accumulate their area; the area within ±TOL of each
# cell's temperature is then a difference of two cumulative sums.


# %%
def matched_area(values, areas, tol):
    """For each value, the total area of cells whose value is within ±tol of it."""
    order = np.argsort(values)
    v, cum = values[order], np.concatenate([[0.0], np.cumsum(areas[order])])
    hi = np.searchsorted(v, values + tol, side="right")
    lo = np.searchsorted(v, values - tol, side="left")
    return cum[hi] - cum[lo]


m = matched_area(t, a, TOL)
M = T.copy(data=np.full(T.shape, np.nan))
M.values[ocean] = m


def wquantile(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return x[o][np.searchsorted(c, q)]


med = wquantile(m, a, 0.5)
print(f"Median matched area: {med / 1e6:.1f} million km² = {100 * med / total:.1f}% of the ocean")
for q in (0.1, 0.9):
    v = wquantile(m, a, q)
    print(f"  {int(q * 100)}th percentile: {v / 1e6:.2f} million km² ({100 * v / total:.2f}%)")

# %%
fig = plt.figure(figsize=(9, 5))
ax = map_axes(fig, 1, 1, 1,
              title=f"How much of the ocean has the same surface temperature as here? (±{TOL} °C, {MONTH_NAME})")
im = show_map(ax, M, SEQ, norm=LogNorm(vmin=1e5, vmax=3e7))
cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.6, pad=0.04)
cb.set_label("Area with the same temperature (km², log scale). Darker = more ambiguous")
fig.savefig(FIG / "20_matched_area_map.png")
plt.show()

# %% [markdown]
# ## What the matches look like from four places
#
# For a few example locations, every cell a fish there could not tell apart from home.

# %%
EXAMPLES = {
    "Sargasso Sea": (28.5, -64.5),
    "Gulf of Alaska": (52.5, -145.5),
    "Off Peru": (-15.5, -78.5),
    "Western Pacific warm pool": (0.5, 150.5),
}

fig = plt.figure(figsize=(10, 6))
for i, (name, (lat, lon)) in enumerate(EXAMPLES.items()):
    t0 = float(T.sel(lat=lat, lon=lon, method="nearest"))
    match = T.where(np.abs(T - t0) <= TOL)
    frac = float(cell_area.where(np.isfinite(match)).sum() / total)
    ax = map_axes(fig, 2, 2, i + 1, title=f"{name}: {t0:.1f} °C, matches {100 * frac:.2f}% of the ocean")
    show_map(ax, xr_ones := match.notnull().where(np.isfinite(T)).where(lambda x: x > 0),
             SEQ.with_extremes(), vmin=0, vmax=1)
    ax.plot(lon, lat, marker="*", ms=12, color=SERIES[1], mec="white", mew=0.8, transform=PC, zorder=5)
fig.suptitle(f"Cells indistinguishable from the starred location by surface temperature (±{TOL} °C, {MONTH_NAME})",
             x=0.02, ha="left", fontsize=10, fontweight="bold", color=TEXT)
fig.savefig(FIG / "20_example_matches.png")
plt.show()

# %% [markdown]
# ## Reading the result
#
# Surface temperature varies mainly with latitude, so the matched cells form bands that
# wrap around the globe: temperature tells a fish roughly how far north or south it is,
# but much less about east–west position. Where the bands are narrow (strong north–south
# gradients, fronts, upwelling) the cue is sharper.
#
# Next steps: add salinity and oxygen (do they break up the bands?), sweep `TOL`, other
# months and depths, and replace the hard cutoff with the probabilistic ideal observer.
