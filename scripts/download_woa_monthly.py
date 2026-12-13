"""Download the WOA23 monthly 1° climatologies used for the clustering exploration.

Temperature and salinity use the ``decav`` span (1955-2022); oxygen, AOU and
nutrients use ``all`` (1965-2022). 7 variables x 12 months = 84 files, ~2.9 GB.

    uv run python scripts/download_woa_monthly.py
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

from marine_navigation import woa

VARIABLES = ["temperature", "salinity", "oxygen", "AOU", "nitrate", "phosphate", "silicate"]
MONTHS = [f"{m:02d}" for m in range(1, 13)]


def main() -> None:
    jobs = [(v, m) for v in VARIABLES for m in MONTHS]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(woa.download, v, m): (v, m) for v, m in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            v, m = futures[fut]
            try:
                path = fut.result()
                print(f"[{i}/{len(jobs)}] ok   {path.name}", flush=True)
            except Exception as exc:  # report and continue; rerun to retry
                print(f"[{i}/{len(jobs)}] FAIL {v} {m}: {exc}", flush=True)


if __name__ == "__main__":
    main()
