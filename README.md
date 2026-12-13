# marine_navigation

Exploring the environmental cues that marine organisms may use for navigation.

## First task: World Ocean Atlas

Analyze the [World Ocean Atlas](https://www.ncei.noaa.gov/products/world-ocean-atlas) (NOAA NCEI) climatologies (temperature, salinity, oxygen, nutrients, etc.) to see how these fields vary in space and with depth, and whether any of them could act as navigational cues.

An overview of the atlas (contents, how to use it, figures) is in
[docs/worldoceanatlas/](docs/worldoceanatlas/index.html). Download and open files with:

```python
from marine_navigation import woa
ds = woa.open_woa("temperature", period="00")   # cached in data/raw/woa23/
```

### Water types (pixel × depth × month clustering)

Each 1° cell × depth level (0–800 m) × climatological month is clustered into water types
from temperature, salinity, AOU, nitrate, phosphate and silicate (set C), with a reliability
score per voxel from the WOA observation counts.

```bash
uv run python scripts/download_woa_monthly.py      # 84 monthly files, ~2.9 GB
uv run python scripts/build_woa_monthly_cube.py    # -> data/processed/woa23_monthly_1deg.nc
cd notebooks
uv run jupytext --to ipynb --execute 10_make_voxel_types.py   # fits types (seeded) -> data/processed/woa23_voxel_types.nc
uv run jupytext --to ipynb --execute 11_explore_types.py      # what/where the types are
uv run jupytext --to ipynb --execute 12_type_drivers.py       # location vs depth vs month
uv run jupytext --to ipynb --execute 13_variable_value.py     # what each variable contributes
```

Interactive explorer (one page per type: properties vs the other types, T–S diagram, monthly
maps by depth): open `docs/types_explorer/index.html` in a browser. Its data files are rebuilt
from the saved labels with `uv run python scripts/build_types_explorer.py`.

Notebook 10 is the only one that fits clusters; 11–13 read the saved file. The type labels
file and the summary CSVs are committed, so 11–13 can run without refitting (they still
need the monthly cube for property values). Notebooks are paired: edit the `.py`, the
`.ipynb` holds the executed outputs. `01_woa_feature_exploration` is an earlier first look
that clusters whole water columns (pixels) instead of voxels.

## Layout

```
data/raw/        downloaded source data (not tracked by git)
data/processed/  derived datasets (not tracked, except water-type labels and summary CSVs)
notebooks/       Jupyter notebooks: water_types/ (done), navigation/<paper>/ (in progress)
src/marine_navigation/  reusable analysis code
figures/         output plots, same split as notebooks/
scripts/         runnable scripts (e.g. figure generation)
docs/            HTML documentation
```

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                  # creates .venv and installs dependencies
uv run jupyter lab       # start JupyterLab
uv add <package>         # add a new dependency
```
