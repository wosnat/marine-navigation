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

# %% [markdown]
# ## Distribution of matched area
#
# Left: how much of the ocean (by area) has each matched area. Right: the same as a
# cumulative curve, i.e. the share of the ocean where temperature narrows the location
# down to at most a given area. Both are area-weighted, so each cell counts by its true size.

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
bins = np.logspace(np.log10(m.min()), np.log10(m.max()), 50)
ax1.hist(m, bins=bins, weights=100 * a / total, color=SERIES[0])
ax1.set_xscale("log")
ax1.set_xlabel("Matched area (km², log scale)")
ax1.set_ylabel("Share of the ocean (%)")
ax1.set_title("How ambiguous is a temperature reading?", loc="left")

o = np.argsort(m)
ax2.plot(m[o], 100 * np.cumsum(a[o]) / total, color=SERIES[0])
ax2.set_xscale("log")
ax2.set_xlabel("Matched area (km², log scale)")
ax2.set_ylabel("Share of the ocean with at most this area (%)")
ax2.set_ylim(0, 100)
ax2.set_title("Cumulative", loc="left")

for ax in (ax1, ax2):
    ax.axvline(med, color=SERIES[1], lw=1.2, ls="--")
    top = ax.secondary_xaxis("top", functions=(lambda x: 100 * x / total, lambda p: p * total / 100))
    top.set_xlabel("% of the ocean")
ax1.annotate(f"median {med / 1e6:.1f} M km²\n({100 * med / total:.1f}% of ocean)", (med, 0.98),
             xycoords=("data", "axes fraction"), xytext=(6, 0), textcoords="offset points",
             va="top", fontsize=8, color=SERIES[1])
fig.tight_layout()
fig.savefig(FIG / "20_matched_area_distribution.png")
plt.show()

# %% [markdown]
# ## Distribution of temperatures
#
# How much ocean area has each surface temperature. The bins are 0.2 °C wide, the same width
# as the ±0.1 °C tolerance, so a bar's height is roughly the matched area of a cell at that
# temperature: tall bars are common temperatures (poor cues), short bars rare ones (better cues).

# %%
fig, ax = plt.subplots(figsize=(10, 3.6))
tbins = np.arange(np.floor(t.min()), np.ceil(t.max()) + 0.2, 2 * TOL)
ax.hist(t, bins=tbins, weights=a / 1e6, color=SERIES[0])
ax.set_xlabel("Surface temperature (°C)")
ax.set_ylabel("Ocean area per 0.2 °C bin (million km²)")
ax.set_title(f"How much ocean has each surface temperature ({MONTH_NAME})", loc="left")
sec = ax.secondary_yaxis("right", functions=(lambda y: 100 * y * 1e6 / total, lambda p: p * total / 1e8))
sec.set_ylabel("% of the ocean")
fig.tight_layout()
fig.savefig(FIG / "20_temperature_distribution.png")
plt.show()

# %%
fig = plt.figure(figsize=(9, 5))
ax = map_axes(fig, 1, 1, 1,
              title=f"How much of the ocean has the same surface temperature as here? (±{TOL} °C, {MONTH_NAME})")
im = show_map(ax, 100 * M / total, SEQ, norm=LogNorm(vmin=0.1, vmax=3))
cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.6, pad=0.04, extend="both")
cb.set_ticks([0.1, 0.2, 0.5, 1, 2, 3], labels=["0.1", "0.2", "0.5", "1", "2", "3"])
cb.set_label("Share of the ocean with the same temperature (%, log scale). Darker = more ambiguous")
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
    match = np.abs(T - t0) <= TOL                       # True where the temperature matches; False on land
    frac = float(cell_area.where(match).sum() / total)  # matched area as a share of the ocean
    ax = map_axes(fig, 2, 2, i + 1, title=f"{name}: {t0:.1f} °C, matches {100 * frac:.2f}% of the ocean")
    show_map(ax, match.where(match).astype(float), SEQ, vmin=0, vmax=1)   # colour matched cells only
    ax.plot(lon, lat, marker="*", ms=12, color=SERIES[1], mec="white", mew=0.8, transform=PC, zorder=5)
fig.suptitle(f"Cells indistinguishable from the starred location by surface temperature (±{TOL} °C, {MONTH_NAME})",
             x=0.02, ha="left", fontsize=10, fontweight="bold", color=TEXT)
fig.savefig(FIG / "20_example_matches.png")
plt.show()

# %% [markdown]
# ## Temperature map with the matched bands
#
# Top: January surface temperature, with isotherms every 2 °C. Below: the same map for each
# example place, with the cells that match its temperature (±0.1 °C) in black. Each band is a
# thin strip hugging one isotherm, which is why the matches wrap around the globe.

# %%
from cartopy.util import add_cyclic_point
from matplotlib.colors import ListedColormap
import matplotlib.patheffects as pe

T_CMAP = "RdYlBu_r"
TMIN, TMAX = -2, 30
tc, lonc = add_cyclic_point(T.values, coord=T.lon.values)   # close the gap at 180°


def temp_map(ax, isotherms=True):
    im = show_map(ax, T, T_CMAP, vmin=TMIN, vmax=TMAX)
    if isotherms:
        cs = ax.contour(lonc, T.lat, tc, levels=np.arange(0, 30, 2), colors="k",
                        linewidths=0.4, alpha=0.6, transform=PC, zorder=3)
        ax.clabel(cs, levels=np.arange(0, 30, 4), fmt="%d°", fontsize=6, inline=True)
    return im


fig = plt.figure(figsize=(10, 11))
gs = fig.add_gridspec(3, 2, height_ratios=[1.6, 1, 1])
ax = map_axes(fig, gs[0, :], title=f"Surface temperature, {MONTH_NAME} (isotherms every 2 °C)")
im = temp_map(ax)
cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.5, pad=0.03, extend="both")
cb.set_label("°C")

black = ListedColormap(["black"])
for i, (name, (lat, lon)) in enumerate(EXAMPLES.items()):
    t0 = float(T.sel(lat=lat, lon=lon, method="nearest"))
    match = np.abs(T - t0) <= TOL
    frac = float(cell_area.where(match).sum() / total)
    ax = map_axes(fig, gs[1 + i // 2, i % 2], title=f"{name}: {t0:.1f} °C band ({100 * frac:.2f}% of ocean)")
    temp_map(ax, isotherms=False)
    show_map(ax, match.where(match).astype(float), black, vmin=0, vmax=1).set_zorder(3)
    ax.plot(lon, lat, marker="*", ms=13, color="white", mec="black", mew=0.8, transform=PC, zorder=5,
            path_effects=[pe.withStroke(linewidth=2, foreground="black")])
fig.tight_layout()
fig.savefig(FIG / "20_temperature_map_bands.png")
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
