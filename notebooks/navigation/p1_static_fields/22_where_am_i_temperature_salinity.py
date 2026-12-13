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
# # 22 · Where am I? Temperature + salinity
#
# Notebook 20 found that surface temperature alone narrows a fish's location to a median of
# ~0.8% of the ocean, with matches in bands mirrored in both hemispheres. Notebook 21 found
# that salinity alone is a much weaker cue. **Does combining the two break the bands up?**
#
# A reading now matches a cell only if **both** cues agree: temperature within ±`TOL_T` and
# salinity within ±`TOL_S`. Fish salinity thresholds are unknown (see the proposal's
# literature section), so `TOL_S` = 0.5 psu is the central guess, with 0.1 psu as an
# optimistic check. Same month, depth and grid as notebook 20; all areas are true areas.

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
TOL_T = 0.1      # °C
TOL_S = 0.5      # psu (central guess); 0.1 tested below

cube = vx.load_cube()
T = cube["T"].sel(month=MONTH, depth=DEPTH).load()
S = cube["S"].sel(month=MONTH, depth=DEPTH).load()
CELL_KM2 = (np.pi / 180 * 6371.0) ** 2
cell_area = (CELL_KM2 * np.cos(np.deg2rad(T.lat))).broadcast_like(T)

ocean = np.isfinite(T.values) & np.isfinite(S.values)     # cells with both cues
t, s, a = T.values[ocean], S.values[ocean], cell_area.values[ocean]
total = a.sum()
print(f"{ocean.sum():,} ocean cells with both T and S, {total / 1e6:.0f} million km²")


def to_map(v):
    """Put per-cell values back on the (lat, lon) grid."""
    out = T.copy(data=np.full(T.shape, np.nan))
    out.values[ocean] = v
    return out


# %% [markdown]
# ## Matched area: temperature alone vs temperature + salinity
#
# Every cell is compared with every other cell (`matched_area` in
# `marine_navigation.navigator.matching`). Takes a few seconds per case.

# %%
m_T = matched_area(t, a, TOL_T)
m_S = matched_area(s, a, TOL_S)                 # salinity alone: its standalone value
m_S_opt = matched_area(s, a, 0.1)
m_TS = matched_area(np.column_stack([t, s]), a, [TOL_T, TOL_S])
m_TS_opt = matched_area(np.column_stack([t, s]), a, [TOL_T, 0.1])

print(f"{'cues':32s} {'median':>8s} {'10th pct':>9s} {'90th pct':>9s}   (% of the ocean)")
for name, m in [(f"T (±{TOL_T} °C)", m_T), (f"S (±{TOL_S} psu)", m_S), ("S (±0.1 psu, optimistic)", m_S_opt),
                (f"T + S (±{TOL_S} psu)", m_TS), ("T + S (±0.1 psu, optimistic)", m_TS_opt)]:
    q = [100 * wquantile(m, a, p) / total for p in (0.5, 0.1, 0.9)]
    print(f"{name:32s} {q[0]:7.2f}% {q[1]:8.2f}% {q[2]:8.2f}%")
print(f"\nMedian improvement with salinity (±{TOL_S} psu): matched area "
      f"{wquantile(m_T, a, 0.5) / wquantile(m_TS, a, 0.5):.1f}× smaller")

# %%
fig = plt.figure(figsize=(10, 8.5))
norm = LogNorm(vmin=0.01, vmax=3)
for i, (m, title) in enumerate([(m_T, f"Temperature alone (±{TOL_T} °C)"),
                                (m_TS, f"Temperature + salinity (±{TOL_T} °C, ±{TOL_S} psu)")]):
    ax = map_axes(fig, 2, 1, i + 1, title=title)
    im = show_map(ax, to_map(100 * m / total), SEQ, norm=norm)
cb = fig.colorbar(im, ax=fig.axes, orientation="horizontal", shrink=0.5, pad=0.03, extend="both")
cb.set_ticks([0.01, 0.03, 0.1, 0.3, 1, 3], labels=["0.01", "0.03", "0.1", "0.3", "1", "3"])
cb.set_label(f"Share of the ocean that feels the same (%, log scale), {MONTH_NAME}. Darker = more ambiguous")
fig.savefig(FIG / "22_matched_area_maps_T_vs_TS.png")
plt.show()

# %% [markdown]
# ## Distributions
#
# Dotted: salinity alone (from notebook 21) for reference. Cumulative curves: the share of the ocean where the cues narrow the location down to at
# most a given share of the ocean. A curve further left = a better cue set.

# %%
fig, ax = plt.subplots(figsize=(7, 4))
for m, label, c, ls in [(m_T, f"T (±{TOL_T} °C)", SERIES[0], "-"),
                        (m_S, f"S alone (±{TOL_S} psu)", SERIES[1], ":"),
                        (m_S_opt, "S alone (±0.1 psu)", SERIES[2], ":"),
                        (m_TS, f"T + S (±{TOL_S} psu)", SERIES[1], "-"),
                        (m_TS_opt, "T + S (±0.1 psu)", SERIES[2], "-")]:
    o = np.argsort(m)
    ax.plot(100 * m[o] / total, 100 * np.cumsum(a[o]) / total, color=c, ls=ls, label=label)
ax.set_xscale("log")
ax.set_xlabel("Matched area (% of the ocean, log scale)")
ax.set_ylabel("Share of the ocean with at most this (%)")
ax.set_ylim(0, 100)
ax.set_title(f"How much does salinity add? ({MONTH_NAME}, surface)", loc="left")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "22_cumulative_T_S_TS.png")
plt.show()

# %% [markdown]
# ## The four example places
#
# Grey: cells matching by temperature alone (notebook 20's bands). Black: cells that still
# match once salinity is added. Does the mirror band in the other hemisphere disappear?

# %%
EXAMPLES = {
    "Sargasso Sea": (28.5, -64.5),
    "Gulf of Alaska": (52.5, -145.5),
    "Off Peru": (-15.5, -78.5),
    "Western Pacific warm pool": (0.5, 150.5),
}
lat_idx, lon_idx = np.nonzero(ocean)
cell_lat, cell_lon = T.lat.values[lat_idx], T.lon.values[lon_idx]   # centre of each ocean cell
X_T, X_TS = t, np.column_stack([t, s])

fig = plt.figure(figsize=(10, 6))
for k, (name, (lat, lon)) in enumerate(EXAMPLES.items()):
    i = int(np.argmin((cell_lat - lat) ** 2 + (cell_lon - lon) ** 2))   # nearest ocean cell
    hit_T, hit_TS = matches_of(X_T, i, TOL_T), matches_of(X_TS, i, [TOL_T, TOL_S])
    pT, pTS = 100 * a[hit_T].sum() / total, 100 * a[hit_TS].sum() / total
    ax = map_axes(fig, 2, 2, k + 1,
                  title=f"{name} ({t[i]:.1f} °C, {s[i]:.1f} psu): {pT:.2f}% → {pTS:.2f}%")
    # dots at matched cell centres: 1° cells are too thin to see at this size
    ax.scatter(cell_lon[hit_T & ~hit_TS], cell_lat[hit_T & ~hit_TS], s=2, color="#a8a8a8", lw=0, transform=PC, zorder=3)
    ax.scatter(cell_lon[hit_TS], cell_lat[hit_TS], s=4, color="black", lw=0, transform=PC, zorder=4)
    ax.plot(lon, lat, marker="*", ms=12, color=SERIES[1], mec="white", mew=0.8, transform=PC, zorder=5)
fig.suptitle("Matches by temperature alone (grey) and by temperature + salinity (black)",
             x=0.02, ha="left", fontsize=10, fontweight="bold")
fig.savefig(FIG / "22_example_matches_T_vs_TS.png")
plt.show()

# %% [markdown]
# ## Isotherms and isohalines together
#
# Top: isotherms (orange, every 2 °C) and isohalines (blue, every 0.5 psu). Where the two sets
# of lines cross at wide angles, a (T, S) pair pins the location down; where they run
# parallel, salinity adds little to temperature. Below: for each example place, its
# temperature band (orange, ±0.1 °C), its salinity band (blue, ±0.5 psu), and where both
# match (black), which is the notebook's T + S answer.

# %%
from cartopy.util import add_cyclic_point
from matplotlib.lines import Line2D

tc, lonc = add_cyclic_point(T.values, coord=T.lon.values)   # close the gap at 180° for contours
sc, _ = add_cyclic_point(S.values, coord=S.lon.values)
C_T, C_S = SERIES[1], SERIES[0]

fig = plt.figure(figsize=(10, 11))
gs = fig.add_gridspec(3, 2, height_ratios=[1.6, 1, 1])
ax = map_axes(fig, gs[0, :], title=f"Isotherms (orange, every 2 °C) and isohalines (blue, every 0.5 psu), {MONTH_NAME}")
ct = ax.contour(lonc, T.lat, tc, levels=np.arange(0, 30, 2), colors=C_T, linewidths=0.7, transform=PC, zorder=3)
ax.clabel(ct, levels=np.arange(0, 30, 4), fmt="%d°", fontsize=6, inline=True)
cs = ax.contour(lonc, S.lat, sc, levels=np.arange(32, 38.1, 0.5), colors=C_S, linewidths=0.7, transform=PC, zorder=3)
ax.clabel(cs, levels=np.arange(33, 38, 1), fmt="%g", fontsize=6, inline=True)

for k, (name, (lat, lon)) in enumerate(EXAMPLES.items()):
    i = int(np.argmin((cell_lat - lat) ** 2 + (cell_lon - lon) ** 2))   # nearest ocean cell
    hit_T, hit_S = matches_of(t, i, TOL_T), matches_of(s, i, TOL_S)
    both = hit_T & hit_S
    ax = map_axes(fig, gs[1 + k // 2, k % 2],
                  title=f"{name} ({t[i]:.1f} °C, {s[i]:.1f} psu): both {100 * a[both].sum() / total:.2f}%")
    ax.scatter(cell_lon[hit_S & ~both], cell_lat[hit_S & ~both], s=2, color=C_S, alpha=0.35, lw=0, transform=PC, zorder=3)
    ax.scatter(cell_lon[hit_T & ~both], cell_lat[hit_T & ~both], s=3, color=C_T, lw=0, transform=PC, zorder=4)
    ax.scatter(cell_lon[both], cell_lat[both], s=5, color="black", lw=0, transform=PC, zorder=5)
    ax.plot(lon, lat, marker="*", ms=12, color="white", mec="black", mew=0.8, transform=PC, zorder=6)
fig.legend(handles=[Line2D([], [], ls="", marker="o", color=C_T, label=f"same temperature (±{TOL_T} °C)"),
                    Line2D([], [], ls="", marker="o", color=C_S, alpha=0.5, label=f"same salinity (±{TOL_S} psu)"),
                    Line2D([], [], ls="", marker="o", color="black", label="both")],
           loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "22_isotherms_isohalines_bands.png")
plt.show()

# %% [markdown]
# ## Reading the result
#
# See the printed medians and the example maps: how much smaller the matched area gets, and
# whether salinity separates the hemispheres and the ocean basins that temperature alone
# confuses. Next: add oxygen, and repeat for other months and depths.
