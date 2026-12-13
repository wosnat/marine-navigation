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
# # 21 · Where am I? Surface salinity alone
#
# Same question as notebook 20, with salinity instead of temperature: **how much of the ocean
# has the same surface salinity as here, within the fish's sensing precision?**
#
# Fish salinity thresholds are unknown (see the proposal's literature section), so two
# tolerances: ±0.5 psu (central guess) and ±0.1 psu (optimistic). Same month, depth and grid
# as notebook 20, and the same cells (those with both temperature and salinity), so the
# numbers are directly comparable. All areas are true areas (km², cos(lat)-weighted).

# %%
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from marine_navigation import voxels as vx
from marine_navigation.navigator.matching import matched_area, matches_of, wquantile
from marine_navigation.viz import PC, SEQ, SERIES, map_axes, setup_style, show_map

setup_style()
FIG = vx.PROJECT_ROOT / "figures" / "navigation" / "p1_static_fields"
FIG.mkdir(parents=True, exist_ok=True)

MONTH, MONTH_NAME, DEPTH = 1, "January", 0.0
TOL_S = 0.5        # psu, central guess
TOL_S_OPT = 0.1    # psu, optimistic
TOL_T = 0.1        # °C, only for the temperature reference line

cube = vx.load_cube()
T = cube["T"].sel(month=MONTH, depth=DEPTH).load()
S = cube["S"].sel(month=MONTH, depth=DEPTH).load()
CELL_KM2 = (np.pi / 180 * 6371.0) ** 2
cell_area = (CELL_KM2 * np.cos(np.deg2rad(S.lat))).broadcast_like(S)

ocean = np.isfinite(T.values) & np.isfinite(S.values)     # same cells as notebooks 20 and 22
t, s, a = T.values[ocean], S.values[ocean], cell_area.values[ocean]
total = a.sum()
lat_idx, lon_idx = np.nonzero(ocean)
cell_lat, cell_lon = S.lat.values[lat_idx], S.lon.values[lon_idx]   # centre of each ocean cell
print(f"{ocean.sum():,} ocean cells, {total / 1e6:.0f} million km²")


def to_map(v):
    """Put per-cell values back on the (lat, lon) grid."""
    out = S.copy(data=np.full(S.shape, np.nan))
    out.values[ocean] = v
    return out


# %% [markdown]
# ## Surface salinity
#
# Salinity is high in the evaporative subtropics (especially the Atlantic and Mediterranean),
# low near rivers, in the rainy tropics and at high latitudes, and it differs between ocean
# basins much more than temperature does.

# %%
from cartopy.util import add_cyclic_point

sc, lonc = add_cyclic_point(S.values, coord=S.lon.values)   # close the gap at 180° for contours
fig = plt.figure(figsize=(9, 5))
ax = map_axes(fig, 1, 1, 1, title=f"Surface salinity, {MONTH_NAME} (isohalines every 0.5 psu)")
im = show_map(ax, S, "viridis", vmin=32, vmax=38)
cs = ax.contour(lonc, S.lat, sc, levels=np.arange(32, 38.1, 0.5), colors="k", linewidths=0.4,
                alpha=0.6, transform=PC, zorder=3)
ax.clabel(cs, levels=np.arange(33, 38, 1), fmt="%g", fontsize=6, inline=True)
cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.5, pad=0.04, extend="both")
cb.set_label("Salinity (psu)")
fig.savefig(FIG / "21_salinity_map.png")
plt.show()

# %% [markdown]
# ## Distribution of salinities
#
# How much ocean area has each surface salinity, in 0.2 psu bins (the width of the
# optimistic ±0.1 psu tolerance). Tall bars are common salinities, i.e. poor cues.

# %%
fig, ax = plt.subplots(figsize=(10, 3.6))
sbins = np.arange(30, 41 + 0.2, 2 * TOL_S_OPT)
ax.hist(np.clip(s, 30, 41), bins=sbins, weights=100 * a / total, color=SERIES[0])
ax.set_xlabel("Surface salinity (psu); values outside 30–41 are piled into the end bins")
ax.set_ylabel("Share of the ocean per 0.2 psu bin (%)")
ax.set_title(f"How much ocean has each surface salinity ({MONTH_NAME})", loc="left")
fig.tight_layout()
fig.savefig(FIG / "21_salinity_distribution.png")
plt.show()

# %% [markdown]
# ## Matched area for every cell

# %%
m_S = matched_area(s, a, TOL_S)
m_S_opt = matched_area(s, a, TOL_S_OPT)
m_T = matched_area(t, a, TOL_T)      # reference: notebook 20's result on the same cells

print(f"{'cue':28s} {'median':>8s} {'10th pct':>9s} {'90th pct':>9s}   (% of the ocean)")
for name, m in [(f"S (±{TOL_S} psu)", m_S), (f"S (±{TOL_S_OPT} psu, optimistic)", m_S_opt),
                (f"T (±{TOL_T} °C), reference", m_T)]:
    q = [100 * wquantile(m, a, p) / total for p in (0.5, 0.1, 0.9)]
    print(f"{name:28s} {q[0]:7.2f}% {q[1]:8.2f}% {q[2]:8.2f}%")

# %%
fig = plt.figure(figsize=(10, 8.5))
norm = LogNorm(vmin=0.3, vmax=40)
for i, (m, tol) in enumerate([(m_S, TOL_S), (m_S_opt, TOL_S_OPT)]):
    ax = map_axes(fig, 2, 1, i + 1, title=f"How much of the ocean has the same surface salinity as here? (±{tol} psu)")
    im = show_map(ax, to_map(100 * m / total), SEQ, norm=norm)
cb = fig.colorbar(im, ax=fig.axes, orientation="horizontal", shrink=0.5, pad=0.03, extend="both")
cb.set_ticks([0.3, 1, 3, 10, 30], labels=["0.3", "1", "3", "10", "30"])
cb.set_label(f"Share of the ocean with the same salinity (%, log scale), {MONTH_NAME}. Darker = more ambiguous")
fig.savefig(FIG / "21_matched_area_maps.png")
plt.show()

# %% [markdown]
# ## Distribution of matched area
#
# Cumulative: the share of the ocean where salinity narrows the location down to at most a
# given share of the ocean. Temperature (notebook 20) in grey for reference: further left =
# a better cue.

# %%
fig, ax = plt.subplots(figsize=(7, 4))
for m, label, c in [(m_S, f"S (±{TOL_S} psu)", SERIES[1]),
                    (m_S_opt, f"S (±{TOL_S_OPT} psu, optimistic)", SERIES[2]),
                    (m_T, f"T (±{TOL_T} °C), reference", "#9a9a9a")]:
    o = np.argsort(m)
    ax.plot(100 * m[o] / total, 100 * np.cumsum(a[o]) / total, color=c, label=label)
ax.set_xscale("log")
ax.set_xlabel("Matched area (% of the ocean, log scale)")
ax.set_ylabel("Share of the ocean with at most this (%)")
ax.set_ylim(0, 100)
ax.set_title(f"Salinity alone vs temperature alone ({MONTH_NAME}, surface)", loc="left")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "21_cumulative.png")
plt.show()

# %% [markdown]
# ## The four example places
#
# Grey: cells matching at ±0.5 psu. Black: cells still matching at the optimistic ±0.1 psu.

# %%
EXAMPLES = {
    "Sargasso Sea": (28.5, -64.5),
    "Gulf of Alaska": (52.5, -145.5),
    "Off Peru": (-15.5, -78.5),
    "Western Pacific warm pool": (0.5, 150.5),
}

fig = plt.figure(figsize=(10, 6))
for k, (name, (lat, lon)) in enumerate(EXAMPLES.items()):
    i = int(np.argmin((cell_lat - lat) ** 2 + (cell_lon - lon) ** 2))   # nearest ocean cell
    hit, hit_opt = matches_of(s, i, TOL_S), matches_of(s, i, TOL_S_OPT)
    p, p_opt = 100 * a[hit].sum() / total, 100 * a[hit_opt].sum() / total
    ax = map_axes(fig, 2, 2, k + 1, title=f"{name} ({s[i]:.1f} psu): {p:.1f}% / {p_opt:.1f}%")
    ax.scatter(cell_lon[hit & ~hit_opt], cell_lat[hit & ~hit_opt], s=2, color="#a8a8a8", lw=0, transform=PC, zorder=3)
    ax.scatter(cell_lon[hit_opt], cell_lat[hit_opt], s=2, color="black", lw=0, transform=PC, zorder=4)
    ax.plot(lon, lat, marker="*", ms=12, color=SERIES[1], mec="white", mew=0.8, transform=PC, zorder=5)
fig.suptitle(f"Cells with the same surface salinity: ±{TOL_S} psu (grey) and ±{TOL_S_OPT} psu (black), {MONTH_NAME}",
             x=0.02, ha="left", fontsize=10, fontweight="bold")
fig.savefig(FIG / "21_example_matches.png")
plt.show()

# %% [markdown]
# ## Reading the result
#
# Most of the open ocean has salinity between about 34 and 35.5 psu, so salinity alone is a
# weak "where am I" cue: a reading matches a large share of the ocean, even at the optimistic
# tolerance. Unusually fresh or salty water (river plumes, the subtropical Atlantic, marginal
# seas) is the exception. Notebook 22 asks what salinity adds on top of temperature.
