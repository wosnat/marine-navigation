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
# # 23 · Where am I? Surface dissolved oxygen alone
#
# Same question as notebooks 20 (temperature) and 21 (salinity), with dissolved oxygen:
# **how much of the ocean has the same surface oxygen as here, within the fish's sensing
# precision?**
#
# Oxygen is the WOA23 objectively analysed dissolved oxygen (`o_an`, µmol/kg), added to the
# monthly cube as `O2`. Fish detect hypoxia, but their ability to resolve small oxygen
# differences is unknown (proposal, literature section), so two tolerances: ±20 µmol/kg
# (central guess) and ±5 µmol/kg (optimistic). Same month, depth, grid and cells as
# notebooks 20–22.
#
# Expectation: at the surface, oxygen sits close to saturation, and saturation depends
# mostly on temperature (cold water holds more gas). So surface oxygen may largely repeat
# what temperature already says.

# %%
import matplotlib.pyplot as plt
import numpy as np
from cartopy.util import add_cyclic_point
from matplotlib.colors import LogNorm

from marine_navigation import voxels as vx
from marine_navigation.navigator.matching import matched_area, matches_of, wquantile
from marine_navigation.viz import PC, SEQ, SERIES, map_axes, setup_style, show_map

setup_style()
FIG = vx.PROJECT_ROOT / "figures" / "navigation" / "p1_static_fields"
FIG.mkdir(parents=True, exist_ok=True)

MONTH, MONTH_NAME, DEPTH = 1, "January", 0.0
TOL_O = 20.0       # µmol/kg, central guess
TOL_O_OPT = 5.0    # µmol/kg, optimistic
TOL_T = 0.1        # °C, only for the temperature reference

cube = vx.load_cube()
T = cube["T"].sel(month=MONTH, depth=DEPTH).load()
S = cube["S"].sel(month=MONTH, depth=DEPTH).load()
O = cube["O2"].sel(month=MONTH, depth=DEPTH).load()
CELL_KM2 = (np.pi / 180 * 6371.0) ** 2
cell_area = (CELL_KM2 * np.cos(np.deg2rad(O.lat))).broadcast_like(O)

ocean = np.isfinite(T.values) & np.isfinite(S.values) & np.isfinite(O.values)
t, o, a = T.values[ocean], O.values[ocean], cell_area.values[ocean]
total = a.sum()
lat_idx, lon_idx = np.nonzero(ocean)
cell_lat, cell_lon = O.lat.values[lat_idx], O.lon.values[lon_idx]
print(f"{ocean.sum():,} ocean cells with T, S and O2, {total / 1e6:.0f} million km²")


def to_map(v):
    out = O.copy(data=np.full(O.shape, np.nan))
    out.values[ocean] = v
    return out


# %% [markdown]
# ## Surface oxygen
#
# High in cold polar water, low in the warm tropics and in upwelling zones where
# oxygen-poor deep water reaches the surface.

# %%
oc, lonc = add_cyclic_point(O.values, coord=O.lon.values)
fig = plt.figure(figsize=(9, 5))
ax = map_axes(fig, 1, 1, 1, title=f"Surface dissolved oxygen, {MONTH_NAME} (contours every 20 µmol/kg)")
im = show_map(ax, O, "viridis", vmin=180, vmax=380)
cs = ax.contour(lonc, O.lat, oc, levels=np.arange(180, 381, 20), colors="k", linewidths=0.4,
                alpha=0.6, transform=PC, zorder=3)
ax.clabel(cs, levels=np.arange(200, 381, 40), fmt="%d", fontsize=6, inline=True)
cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.5, pad=0.04, extend="both")
cb.set_label("Dissolved oxygen (µmol/kg)")
fig.savefig(FIG / "23_oxygen_map.png")
plt.show()

# %% [markdown]
# ## How closely does surface oxygen follow temperature?

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
ax1.hist(o, bins=np.arange(130, 470, 2 * TOL_O_OPT), weights=100 * a / total, color=SERIES[0])
ax1.set_xlabel("Surface oxygen (µmol/kg)")
ax1.set_ylabel("Share of the ocean per 10 µmol/kg bin (%)")
ax1.set_title(f"How much ocean has each oxygen value ({MONTH_NAME})", loc="left")
ax2.scatter(t, o, s=1, color=SERIES[0], alpha=0.25, lw=0)
ax2.set_xlabel("Surface temperature (°C)")
ax2.set_ylabel("Surface oxygen (µmol/kg)")
r = np.corrcoef(t, o)[0, 1]
ax2.set_title(f"Oxygen vs temperature, one dot per cell (r = {r:.2f})", loc="left")
fig.tight_layout()
fig.savefig(FIG / "23_oxygen_distribution_vs_T.png")
plt.show()

# %% [markdown]
# ## Matched area for every cell

# %%
m_O = matched_area(o, a, TOL_O)
m_O_opt = matched_area(o, a, TOL_O_OPT)
m_T = matched_area(t, a, TOL_T)

print(f"{'cue':30s} {'median':>8s} {'10th pct':>9s} {'90th pct':>9s}   (% of the ocean)")
for name, m in [(f"O2 (±{TOL_O:g} µmol/kg)", m_O), (f"O2 (±{TOL_O_OPT:g} µmol/kg, optimistic)", m_O_opt),
                (f"T (±{TOL_T} °C), reference", m_T)]:
    q = [100 * wquantile(m, a, p) / total for p in (0.5, 0.1, 0.9)]
    print(f"{name:30s} {q[0]:7.2f}% {q[1]:8.2f}% {q[2]:8.2f}%")

# %%
fig = plt.figure(figsize=(10, 8.5))
norm = LogNorm(vmin=0.1, vmax=30)
for i, (m, tol) in enumerate([(m_O, TOL_O), (m_O_opt, TOL_O_OPT)]):
    ax = map_axes(fig, 2, 1, i + 1, title=f"How much of the ocean has the same surface oxygen as here? (±{tol:g} µmol/kg)")
    im = show_map(ax, to_map(100 * m / total), SEQ, norm=norm)
cb = fig.colorbar(im, ax=fig.axes, orientation="horizontal", shrink=0.5, pad=0.03, extend="both")
cb.set_ticks([0.1, 0.3, 1, 3, 10, 30], labels=["0.1", "0.3", "1", "3", "10", "30"])
cb.set_label(f"Share of the ocean with the same oxygen (%, log scale), {MONTH_NAME}. Darker = more ambiguous")
fig.savefig(FIG / "23_matched_area_maps.png")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(7, 4))
for m, label, c in [(m_O, f"O2 (±{TOL_O:g} µmol/kg)", SERIES[1]),
                    (m_O_opt, f"O2 (±{TOL_O_OPT:g} µmol/kg, optimistic)", SERIES[2]),
                    (m_T, f"T (±{TOL_T} °C), reference", "#9a9a9a")]:
    oo = np.argsort(m)
    ax.plot(100 * m[oo] / total, 100 * np.cumsum(a[oo]) / total, color=c, label=label)
ax.set_xscale("log")
ax.set_xlabel("Matched area (% of the ocean, log scale)")
ax.set_ylabel("Share of the ocean with at most this (%)")
ax.set_ylim(0, 100)
ax.set_title(f"Oxygen alone vs temperature alone ({MONTH_NAME}, surface)", loc="left")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "23_cumulative.png")
plt.show()

# %% [markdown]
# ## The four example places
#
# Grey: cells matching at ±20 µmol/kg. Black: cells still matching at ±5 µmol/kg.

# %%
EXAMPLES = {
    "Sargasso Sea": (28.5, -64.5),
    "Gulf of Alaska": (52.5, -145.5),
    "Off Peru": (-15.5, -78.5),
    "Western Pacific warm pool": (0.5, 150.5),
}
fig = plt.figure(figsize=(10, 6))
for k, (name, (lat, lon)) in enumerate(EXAMPLES.items()):
    i = int(np.argmin((cell_lat - lat) ** 2 + (cell_lon - lon) ** 2))
    hit, hit_opt = matches_of(o, i, TOL_O), matches_of(o, i, TOL_O_OPT)
    p, p_opt = 100 * a[hit].sum() / total, 100 * a[hit_opt].sum() / total
    ax = map_axes(fig, 2, 2, k + 1, title=f"{name} ({o[i]:.0f} µmol/kg): {p:.1f}% / {p_opt:.1f}%")
    ax.scatter(cell_lon[hit & ~hit_opt], cell_lat[hit & ~hit_opt], s=2, color="#a8a8a8", lw=0, transform=PC, zorder=3)
    ax.scatter(cell_lon[hit_opt], cell_lat[hit_opt], s=2, color="black", lw=0, transform=PC, zorder=4)
    ax.plot(lon, lat, marker="*", ms=12, color=SERIES[1], mec="white", mew=0.8, transform=PC, zorder=5)
fig.suptitle(f"Cells with the same surface oxygen: ±{TOL_O:g} (grey) and ±{TOL_O_OPT:g} µmol/kg (black), {MONTH_NAME}",
             x=0.02, ha="left", fontsize=10, fontweight="bold")
fig.savefig(FIG / "23_example_matches.png")
plt.show()

# %% [markdown]
# ## Reading the result
#
# Surface oxygen is set mostly by temperature through gas solubility (see the scatter), so
# its matches form the same east–west bands as temperature's and it carries little new
# information at the surface. Exceptions are upwelling zones (off Peru, off West Africa),
# where oxygen-poor deep water surfaces. Notebook 24 asks what oxygen adds to T + S.
# Oxygen should matter more at depth, where it reflects water age rather than temperature.
