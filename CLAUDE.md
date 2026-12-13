# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Exploratory research: which environmental fields in the NOAA World Ocean Atlas 2023 (WOA23) could act as navigational cues for marine organisms. Current focus is clustering ocean "voxels" (1° cell × standard depth level 0–800 m × climatological month) into water types. There is no test suite and no linter configured — work is driven by notebooks and scripts.

## Commands

Uses [uv](https://docs.astral.sh/uv/) (Python ≥ 3.12, environment in `.venv`).

```bash
uv sync                                            # install deps (incl. dev group: jupyterlab, jupytext)
uv add <package>                                   # add a dependency

# Data pipeline (in order)
uv run python scripts/download_woa_monthly.py      # 84 monthly WOA files, ~2.9 GB -> data/raw/woa23/
uv run python scripts/build_woa_monthly_cube.py    # -> data/processed/woa23_monthly_1deg.nc (T, S, O2, AOU, nutrients)
uv run python scripts/compute_where_am_i_monthly.py  # navigation 25/26 inputs, ~15 min on 12 cores

# Run/execute a notebook (from its folder)
cd notebooks/water_types && uv run jupytext --to ipynb --execute 10_make_voxel_types.py

# Rebuild the interactive explorer's data files
uv run python scripts/build_types_explorer.py      # -> docs/types_explorer/data/
uv run python scripts/make_woa_overview_figures.py # figures for docs/worldoceanatlas/
```

## Notebooks (jupytext-paired)

Two studies, one folder each:

- `notebooks/water_types/` — the finished water-type clustering (01, 10–14), figures in `figures/water_types/`.
- `notebooks/navigation/<paper>/` — the navigation study laid out in `docs/proposal/navigating-the-ocean.md` (what information the ocean offers a navigator: where am I / where to go / am I there yet). One subfolder per planned paper, starting with `p1_static_fields/` (notebooks numbered from 20), figures in `figures/navigation/<paper>/`. p1 so far: 20 T, 21 S, 22 T+S, 23 O2, 24 T+S+O2 (all January, surface), 25 all 12 months, 26 summary stats; 25/26 read `data/processed/where_am_i_monthly{.nc,_summary.csv}` from `scripts/compute_where_am_i_monthly.py`.

- Notebooks are paired `py:percent` + `ipynb`. **Edit the `.py` file**; the `.ipynb` holds executed outputs and is regenerated with `jupytext --to ipynb --execute <name>.py`. Commit both.
- `10_make_voxel_types` is the **only** notebook that fits clusters (k-means, `K = 10`, `SEED = 0`, single-threaded so reruns are bit-identical; ~10 min, ~8 GB RAM). It writes:
  - `data/processed/woa23_voxel_types.nc` — main labels plus variant fits (`type_<variant>`, e.g. `no_T`, `TS`, `per_level`, `reliable_fit`), variant labels matched to main type numbers. **Committed.**
  - `data/processed/woa23_voxel_scores.nc` — margins / reliability. **Not committed** (needs the cube).
  - `data/processed/woa23_voxel_{types,variants}_summary.csv` — **committed.**
- `11`–`14` only read those outputs (11 explore types, 12 drivers: location vs depth vs month, 13 per-variable value / leave-one-out, 14 k-stability). They still need the monthly cube for property values, and `load_types(scores=True)` needs the scores file.
- `01_woa_feature_exploration` is an older first look that clusters whole water columns instead of voxels.
- Figures are saved to `figures/<study>/` (navigation: `figures/navigation/<paper>/`), prefixed with the notebook number. Notebooks find paths via `PROJECT_ROOT`, never the working directory.

## Code architecture

`src/marine_navigation/` is the shared library imported by scripts and notebooks:

- `woa.py` — WOA23 file naming/URLs, `download()` and `open_woa(variable, period, span, grid)` with caching in `data/raw/woa23/`. Defines `PROJECT_ROOT`, which all other paths derive from.
- `voxels.py` — single source of truth for the voxel analysis: file paths (`CUBE_FILE`, `TYPES_FILE`, `SCORES_FILE`, summary CSVs), the clustering variable set `VARS_C = [T, S, AOU, NO3, PO4, SiO4]` ("set C"), `MAX_DEPTH = 800` (monthly nutrients stop there), `DIMS = (month, depth, lat, lon)`, `BORDERLINE_MARGIN`, volume/area weighting (cos(lat) × layer thickness), loaders `load_cube()` / `load_types()`, and `voxel_matrix()` (complete voxels, volume-weighted z-scores). Change constants here rather than in individual notebooks.
- `cues/` (navigation study) — one loader per cue source (WOA, geomagnetic, bathymetry, tides, reanalyses) returning mapped fields. Placeholder for now.
- `navigator/` (navigation study) — the ideal observer and the three task scores. So far `matching.py`: hard-tolerance matching (`matched_area`, `match_stats` with localisation error / far share / other-hemisphere share, `matches_of`, area-weighted `wquantile`).
- `viz.py` — shared matplotlib style (`setup_style()`), fixed categorical palette `SERIES`, colormaps `SEQ`/`DIV`, and cartopy map helpers (Robinson projection centred on −160°).

Key concepts: every statistic is **volume-weighted**; each voxel has a **reliability** score derived from WOA observation counts; **borderline** voxels (margin = 1 − d(nearest)/d(second) < 0.1) are transition zones that are flagged (with `type2`, the second-nearest type), not dropped.

## Data & git

- `data/raw/<source>/` (woa23, magnetic, bathymetry, tides, reanalysis) and `data/processed/` are gitignored, as are `*.nc` files, except the explicitly whitelisted `woa23_voxel_types.nc` and `*_summary.csv` (see `.gitignore`).

## Docs (static HTML)

`docs/` is the GitHub Pages site root (served from `main` → `/docs`), so everything a page loads must live inside `docs/` (e.g. images in `docs/assets/`, not `../figures/`). Pages need a real `<!doctype html>` and viewport meta.

- `docs/index.html` — landing page linking to the sections below; each section's nav links back to it.
- `docs/status-reports/` — PDFs of progress presentations, named `YYYY-MM-DD-<topic>.pdf`; add each as a row (newest first) in the landing page's "Status reports" list.
- `docs/worldoceanatlas/` — overview of the atlas (contents, usage, figure gallery).
- `docs/types_explorer/` — interactive water-type explorer (`index.html`, `transitions.html`), opened directly from disk. Its data files are generated by `scripts/build_types_explorer.py`: binary map/section data is packed as uint16 cell codes (type, second type, borderline bit, reliability decile), gzipped and base64-encoded into `.b64.txt`, and also duplicated as `.js` files so the page works over `file://`. The encoding is documented in the script's docstring — keep the page's decoder in sync if it changes.
