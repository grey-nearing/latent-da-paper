#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Rebuild ``streamflow.zarr`` from national agencies via RivRetrieve.

Because the terms of use of several national hydrometric agencies permit
scientific use but prohibit redistribution, raw daily streamflow observations
for the 4,499 evaluation gauges are not redistributed in the Zenodo archive.
This script rebuilds the ``streamflow.zarr`` store expected by
``googlehydrology`` (``targets_data_path``):

* Reads gauge identifiers, countries, and catchment areas ``A`` (km^2) from
  ``data_provenance/basin_data_sources.csv`` (or ``attributes.zarr``).
* Invokes ``scripts/download_streamflow_rivretrieve.R`` (using the
  ``RivRetrieve`` R package; Riggs et al., 2026) for all 4,244 gauges served
  by RivRetrieve (USA, Canada, Australia, UK, South Africa, Sweden, Germany,
  Brazil, Ireland).
* Optionally ingests user-obtained volumetric discharge CSVs
  (``<basin>.csv`` with columns ``date,discharge_m3s``) for the remaining
  255 gauges whose agencies are not served by RivRetrieve (Israel, New
  Zealand, Estonia, Czechia, Finland, Iceland, Belgium, Jamaica, Liberia;
  see ``data_provenance/basin_data_sources.csv`` for exact sources).
* Converts volumetric discharge ``Q`` (m^3 s^-1) to specific discharge
  ``q = 86.4 * Q / A`` (mm d^-1) and writes consolidated Zarr v2
  ``streamflow.zarr`` with variable ``streamflow`` (float32, dims
  ``(date, basin)``, missing days as ``NaN``, chunks ``(date: all, basin: 250)``).

Usage
-----
Dry-run summary (verifies provenance table without calling R/network)::

    python scripts/download_streamflow_rivretrieve.py --dry-run

Download 2018-09-01 through 2022-12-31 (covers the 90-day assimilation window
before 1 January 2019 through the end of the 2019-2022 evaluation window)::

    python scripts/download_streamflow_rivretrieve.py \\
        --provenance-csv data_provenance/basin_data_sources.csv \\
        --out-zarr ./streamflow.zarr \\
        --start-date 2018-09-01 \\
        --end-date 2022-12-31
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

LOGGER = logging.getLogger(__name__)
CONVERSION_FACTOR = 86.4  # (86400 s/d * 1000 mm/m) / (1e6 m^2/km^2)


def _get_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--provenance-csv',
        type=Path,
        default=repo_root / 'data_provenance' / 'basin_data_sources.csv',
        help='Per-basin provenance manifest (default: data_provenance/basin_data_sources.csv).',
    )
    parser.add_argument(
        '--out-zarr',
        type=Path,
        default=Path('streamflow.zarr'),
        help='Output Zarr v2 store path expected by googlehydrology.',
    )
    parser.add_argument(
        '--cache-dir',
        type=Path,
        default=Path('rivretrieve_cache'),
        help='Directory for downloaded per-basin CSVs (date, discharge_m3s).',
    )
    parser.add_argument(
        '--agency-csv-dir',
        type=Path,
        default=None,
        help='Optional directory containing <basin>.csv files obtained directly from non-RivRetrieve agencies.',
    )
    parser.add_argument(
        '--start-date',
        default='2018-09-01',
        help='First calendar date YYYY-MM-DD (default: 2018-09-01 for 90-day pre-2019 window; use 1950-01-01 for full historical return periods).',
    )
    parser.add_argument(
        '--end-date',
        default='2022-12-31',
        help='Last calendar date YYYY-MM-DD (default: 2022-12-31).',
    )
    parser.add_argument(
        '--include-zero-variance',
        action='store_true',
        help='Include all 4,502 post-exclusion basins rather than only the 4,499 final evaluation basins.',
    )
    parser.add_argument(
        '--skip-download',
        action='store_true',
        help='Skip invoking Rscript/RivRetrieve and assemble streamflow.zarr purely from cached/agency CSVs.',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Print per-country retrieval plan and exit without downloading or writing.',
    )
    return parser.parse_args()


def _run_rivretrieve_by_country(
    df: pd.DataFrame,
    r_script: Path,
    cache_dir: Path,
    start_date: str,
    end_date: str,
) -> None:
    if shutil.which('Rscript') is None:
        raise RuntimeError(
            'Rscript not found on PATH. Install R and the RivRetrieve package '
            '(install.packages("RivRetrieve")) or pass --skip-download with pre-fetched CSVs.'
        )
    supported = df[df['rivretrieve_supported'].astype(bool)]
    for fn_name, grp in supported.groupby('rivretrieve_function', sort=True):
        tmp_csv = cache_dir / f'_stations_{fn_name}.csv'
        grp[['basin', 'agency_station_id']].to_csv(tmp_csv, index=False)
        LOGGER.info(
            'Downloading %d gauges via RivRetrieve::%s() (%s to %s)...',
            len(grp),
            fn_name,
            start_date,
            end_date,
        )
        subprocess.run(
            [
                'Rscript',
                str(r_script),
                str(fn_name),
                str(tmp_csv),
                start_date,
                end_date,
                str(cache_dir),
            ],
            check=True,
        )


def _assemble_streamflow_zarr(
    df: pd.DataFrame,
    cache_dir: Path,
    agency_csv_dir: Path | None,
    start_date: str,
    end_date: str,
    out_zarr: Path,
) -> None:
    dates = pd.date_range(start_date, end_date, freq='D')
    basins = df['basin'].astype(str).tolist()
    q_mat = np.full((len(dates), len(basins)), np.nan, dtype=np.float32)

    n_found = 0
    for j, row in enumerate(df.itertuples(index=False)):
        basin = str(row.basin)
        area = float(row.area_km2)
        csv_path = cache_dir / f'{basin}.csv'
        if not csv_path.exists() and agency_csv_dir is not None:
            alt = agency_csv_dir / f'{basin}.csv'
            if alt.exists():
                csv_path = alt
        if not csv_path.exists():
            continue
        obs_df = pd.read_csv(csv_path)
        obs_df['date'] = pd.to_datetime(obs_df['date'])
        series = (
            obs_df.drop_duplicates('date')
            .set_index('date')['discharge_m3s']
            .astype(float)
            .reindex(dates)
        )
        # Convert volumetric Q (m^3 s^-1) to specific discharge q (mm d^-1)
        q_spec = (CONVERSION_FACTOR * series.to_numpy() / area).astype(np.float32)
        q_mat[:, j] = q_spec
        n_found += 1

    ds = xr.Dataset(
        {'streamflow': (('date', 'basin'), q_mat)},
        coords={'date': dates, 'basin': np.asarray(basins, dtype='<U32')},
    )
    ds['streamflow'].attrs.update(
        units='mm/d',
        long_name='Observed specific discharge',
        conversion='q [mm/d] = 86.4 * Q [m^3/s] / area [km^2]',
    )
    if out_zarr.exists():
        shutil.rmtree(out_zarr)
    ds.chunk({'date': -1, 'basin': 250}).to_zarr(
        out_zarr, mode='w', consolidated=True, zarr_format=2
    )
    LOGGER.info(
        'Wrote %s (%d/%d gauges populated, %d days, float32 mm/d).',
        out_zarr,
        n_found,
        len(basins),
        len(dates),
    )


def _main() -> None:
    args = _get_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

    df = pd.read_csv(args.provenance_csv)
    if not args.include_zero_variance:
        df = df[df['in_final_4499'].astype(bool)].reset_index(drop=True)

    rr_df = df[df['rivretrieve_supported'].astype(bool)]
    direct_df = df[~df['rivretrieve_supported'].astype(bool)]
    LOGGER.info(
        'Loaded %d gauges from %s: %d RivRetrieve-supported, %d direct agency/GRDC/Caravan extension.',
        len(df),
        args.provenance_csv,
        len(rr_df),
        len(direct_df),
    )

    if args.dry_run:
        summary = (
            df.groupby(
                ['rivretrieve_supported', 'rivretrieve_function', 'country', 'hydrometric_agency'],
                dropna=False,
            )
            .size()
            .reset_index(name='n_gauges')
            .sort_values(['rivretrieve_supported', 'n_gauges'], ascending=[False, False])
        )
        LOGGER.info('Dry-run retrieval breakdown:\n%s', summary.to_string(index=False))
        return

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_download:
        r_script = Path(__file__).resolve().parent / 'download_streamflow_rivretrieve.R'
        _run_rivretrieve_by_country(
            df, r_script, args.cache_dir, args.start_date, args.end_date
        )

    if len(direct_df) > 0 and args.agency_csv_dir is None:
        LOGGER.warning(
            '%d gauges are not served by RivRetrieve (see %s). Supply --agency-csv-dir '
            'containing <basin>.csv files to populate them; missing gauges remain NaN.',
            len(direct_df),
            args.provenance_csv,
        )

    _assemble_streamflow_zarr(
        df,
        args.cache_dir,
        args.agency_csv_dir,
        args.start_date,
        args.end_date,
        args.out_zarr,
    )


if __name__ == '__main__':
    _main()
