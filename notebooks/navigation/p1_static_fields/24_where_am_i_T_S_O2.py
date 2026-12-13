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
# # 24 · Where am I? Temperature + salinity + oxygen
#
# Notebook 22: temperature + salinity narrow a fish's location to a median of ~0.3% of the
# ocean. Notebook 23: surface oxygen alone mostly repeats temperature. **Does oxygen add
# anything once temperature and salinity are known?**
#
# A reading matches a cell only if all cues agree within their tolerances. Central:
# ±0.1 °C, ±0.5 psu, ±20 µmol/kg. Optimistic: ±0.1 °C, ±0.1 psu, ±5 µmol/kg.
# Same month, depth, grid and cells as notebooks 20–23.

# %%
import matplotlib.pyplot as plt
import numpy as np
from cartopy.util import add_cyclic_point
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

from marine_navigation import voxels as vx
from marine_navigation.navigator.matching import matched_area, matches_of, wquantile
from marine_navigation.viz import PC, SEQ, SERIES, map_axes, setup_style, show_map

setup_style()
FIG = vx.PROJECT_ROOT / "figures" / "navigation" / "p1_static_fields"
FIG.mkdir(parents=True, exist_ok=True)

MONTH, MONTH_NAME, DEPTH = 1, "January", 0.0
TOL = {"T": 0.1, "S": 0.5, "O2": 20.0}          # central
TOL_OPT = {"T": 0.1, "S": 0.1, "O2": 5.0}       # optimistic

cube = vx.load_cube()
F = {v: cube[v].sel(month=MONTH, depth=DEPTH).load() for v in ("T", "S", "O2")}
CELL_KM2 = (np.pi / 180 * 6371.0) ** 2
cell_area = (CELL_KM2 * np.cos(np.deg2rad(F["T"].lat))).broadcast_like(F["T"])

ocean = np.all([np.isfinite(F[v].values) for v in F], axis=0)
x = {v: F[v].values[ocean] for v in F}           # per-cell values of each cue
a = cell_area.values[ocean]
total = a.sum()
lat_idx, lon_idx = np.nonzero(ocean)
cell_lat, cell_lon = F["T"].lat.values[lat_idx], F["T"].lon.values[lon_idx]
print(f"{ocean.sum():,} ocean cells with T, S and O2, {total / 1e6:.0f} million km²")


def to_map(v):
    out = F["T"].copy(data=np.full(F["T"].shape, np.nan))
    out.values[ocean] = v
    return out


def cues(names, tol=TOL):
    """Stack the chosen cues into (n_cells, n_cues) values and their tolerances."""
    return np.column_stack([x[n] for n in names]), [tol[n] for n in names]


# %% [markdown]
# ## Matched area for each cue combination

# %%
SETS = {
    "T": ["T"],
    "T + S": ["T", "S"],
    "T + O2": ["T", "O2"],
    "S + O2": ["S", "O2"],
    "T + S + O2": ["T", "S", "O2"],
}
def area_for(names, tol=TOL):
    """Matched area of every cell, using the cues in `names`."""
    values, tols = cues(names, tol)
    return matched_area(values, a, tols)


def hits_for(names, i, tol=TOL):
    """Which cells match cell i, using the cues in `names`."""
    values, tols = cues(names, tol)
    return matches_of(values, i, tols)


m = {name: area_for(c) for name, c in SETS.items()}
m["T + S (optimistic)"] = area_for(["T", "S"], TOL_OPT)
m["T + S + O2 (optimistic)"] = area_for(["T", "S", "O2"], TOL_OPT)

print(f"{'cues':26s} {'median':>8s} {'10th pct':>9s} {'90th pct':>9s}   (% of the ocean)")
for name, mm in m.items():
    q = [100 * wquantile(mm, a, p) / total for p in (0.5, 0.1, 0.9)]
    print(f"{name:26s} {q[0]:7.3f}% {q[1]:8.3f}% {q[2]:8.3f}%")
print(f"\nAdding O2 to T + S: median matched area "
      f"{wquantile(m['T + S'], a, 0.5) / wquantile(m['T + S + O2'], a, 0.5):.2f}× smaller (central), "
      f"{wquantile(m['T + S (optimistic)'], a, 0.5) / wquantile(m['T + S + O2 (optimistic)'], a, 0.5):.2f}× (optimistic)")

# %%
fig = plt.figure(figsize=(10, 8.5))
norm = LogNorm(vmin=0.01, vmax=3)
for i, name in enumerate(["T + S", "T + S + O2"]):
    ax = map_axes(fig, 2, 1, i + 1, title=f"{name} (central tolerances)")
    im = show_map(ax, to_map(100 * m[name] / total), SEQ, norm=norm)
cb = fig.colorbar(im, ax=fig.axes, orientation="horizontal", shrink=0.5, pad=0.03, extend="both")
cb.set_ticks([0.01, 0.03, 0.1, 0.3, 1, 3], labels=["0.01", "0.03", "0.1", "0.3", "1", "3"])
cb.set_label(f"Share of the ocean that feels the same (%, log scale), {MONTH_NAME}. Darker = more ambiguous")
fig.savefig(FIG / "24_matched_area_maps_TS_vs_TSO.png")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.2))
styles = {"T": (SERIES[0], "-"), "T + O2": (SERIES[4], "-"), "S + O2": (SERIES[3], "-"),
          "T + S": (SERIES[1], "-"), "T + S + O2": (SERIES[2], "-"),
          "T + S (optimistic)": (SERIES[1], ":"), "T + S + O2 (optimistic)": (SERIES[2], ":")}
for name, (c, ls) in styles.items():
    oo = np.argsort(m[name])
    ax.plot(100 * m[name][oo] / total, 100 * np.cumsum(a[oo]) / total, color=c, ls=ls, label=name)
ax.set_xscale("log")
ax.set_xlabel("Matched area (% of the ocean, log scale)")
ax.set_ylabel("Share of the ocean with at most this (%)")
ax.set_ylim(0, 100)
ax.set_title(f"What does oxygen add? ({MONTH_NAME}, surface; dotted = optimistic)", loc="left")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "24_cumulative.png")
plt.show()

# %% [markdown]
# ## Isotherms and oxygen contours
#
# If oxygen contours run parallel to isotherms, oxygen repeats temperature; where they cross,
# it adds information.

# %%
tc, lonc = add_cyclic_point(F["T"].values, coord=F["T"].lon.values)
oc, _ = add_cyclic_point(F["O2"].values, coord=F["O2"].lon.values)
fig = plt.figure(figsize=(10, 5.5))
ax = map_axes(fig, 1, 1, 1, title=f"Isotherms (orange, every 2 °C) and oxygen contours (green, every 20 µmol/kg), {MONTH_NAME}")
ct = ax.contour(lonc, F["T"].lat, tc, levels=np.arange(0, 30, 2), colors=SERIES[1], linewidths=0.7, transform=PC, zorder=3)
ax.clabel(ct, levels=np.arange(0, 30, 4), fmt="%d°", fontsize=6, inline=True)
co = ax.contour(lonc, F["O2"].lat, oc, levels=np.arange(180, 381, 20), colors=SERIES[2], linewidths=0.7, transform=PC, zorder=3)
ax.clabel(co, levels=np.arange(200, 381, 40), fmt="%d", fontsize=6, inline=True)
fig.savefig(FIG / "24_isotherms_oxygen_contours.png")
plt.show()

# %% [markdown]
# ## The four example places
#
# Grey: cells matching by T + S. Black: cells still matching once oxygen is added.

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
    hit_TS = hits_for(["T", "S"], i)
    hit_TSO = hits_for(["T", "S", "O2"], i)
    pTS, pTSO = 100 * a[hit_TS].sum() / total, 100 * a[hit_TSO].sum() / total
    ax = map_axes(fig, 2, 2, k + 1,
                  title=f"{name} ({x['O2'][i]:.0f} µmol/kg): {pTS:.2f}% → {pTSO:.2f}%")
    ax.scatter(cell_lon[hit_TS & ~hit_TSO], cell_lat[hit_TS & ~hit_TSO], s=3, color="#a8a8a8", lw=0, transform=PC, zorder=3)
    ax.scatter(cell_lon[hit_TSO], cell_lat[hit_TSO], s=4, color="black", lw=0, transform=PC, zorder=4)
    ax.plot(lon, lat, marker="*", ms=12, color=SERIES[1], mec="white", mew=0.8, transform=PC, zorder=5)
fig.legend(handles=[Line2D([], [], ls="", marker="o", color="#a8a8a8", label="T + S only"),
                    Line2D([], [], ls="", marker="o", color="black", label="T + S + O2")],
           loc="lower center", ncol=2, frameon=False)
fig.suptitle(f"Matches by T + S (grey) and T + S + O2 (black), central tolerances, {MONTH_NAME}",
             x=0.02, ha="left", fontsize=10, fontweight="bold")
fig.savefig(FIG / "24_example_matches.png")
plt.show()

# %% [markdown]
# ## Reading the result
#
# See the printed medians and the contour map: at the surface, oxygen contours largely
# follow isotherms (solubility), so oxygen adds only a modest refinement to T + S, mostly in
# upwelling regions. Notebook 25 repeats all cue combinations for all 12 months.
