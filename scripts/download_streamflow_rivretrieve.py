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

"""Rebuild ``streamflow.zarr`` from national agencies via RivRetrieve & UK NRFA API.

Because the terms of use of several national hydrometric agencies permit
scientific use but prohibit redistribution, raw daily streamflow observations
for the 4,499 evaluation gauges are not redistributed in the Zenodo archive.
This script rebuilds the ``streamflow.zarr`` store expected by
``googlehydrology`` (``targets_data_path``):

* Reads gauge identifiers, countries, retrieval methods, and catchment areas
  ``A`` (km^2) from ``data_provenance/basin_data_sources.csv``.
* Automated public retrieval covers **4,173 / 4,499 gauges (92.8%)**:
  - **3,899 gauges (86.7%)** across 7 countries (USA, Canada, Australia,
    South Africa, Sweden, Brazil, Ireland) via
    ``scripts/download_streamflow_rivretrieve.R`` using CRAN ``RivRetrieve``
    (Riggs et al., 2026; ``doi:10.32614/CRAN.package.RivRetrieve``).
  - **274 gauges (6.1%)** across the United Kingdom (``CAMELS-GB``) directly
    via the public UK National River Flow Archive (NRFA) JSON API
    (``https://nrfaapps.ceh.ac.uk/nrfa/ws/time-series``; Open Government
    Licence v3.0).
* Optionally ingests user-obtained volumetric discharge CSVs
  (``<basin>.csv`` with columns ``date,discharge_m3s``) via ``--agency-csv-dir``
  for the remaining **326 gauges (7.2%)** whose historical daily discharge is
  obtained directly from national agencies, GRDC, or Caravan community
  extensions (Germany [71; note ``RivRetrieve::germany()`` serves only 30-day
  rolling PEGELONLINE stage], Israel [67; Caravan-IL], New Zealand [52],
  Estonia [37], Czechia [28], Finland [25], Iceland [22; LamaH-Ice],
  Belgium [18], Jamaica [3], Liberia [3]).
* Converts volumetric discharge ``Q`` (m^3 s^-1) to specific discharge
  ``q = 86.4 * Q / A`` (mm d^-1) and writes consolidated Zarr v2
  ``streamflow.zarr`` with variable ``streamflow`` (float32, dims
  ``(date, basin)``, missing days as ``NaN``, chunks ``(date: all, basin: 250)``).

Usage
-----
Dry-run summary (verifies provenance table without calling R or network)::

    python scripts/download_streamflow_rivretrieve.py --dry-run

Download 2018-09-01 through 2023-01-10 (covers the 90-day pre-2019 assimilation
window through the 7-day forecast horizon for 31 December 2022 issue dates)::

    python scripts/download_streamflow_rivretrieve.py \\
        --provenance-csv data_provenance/basin_data_sources.csv \\
        --out-zarr ./streamflow.zarr \\
        --start-date 2018-09-01 \\
        --end-date 2023-01-10

Download a single UK gauge directly from the UK NRFA public API::

    python scripts/download_streamflow_rivretrieve.py \\
        --basins camelsgb_39027 \\
        --out-zarr ./streamflow_uk_sample.zarr
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

LOGGER = logging.getLogger(__name__)
CONVERSION_FACTOR = 86.4  # (86400 s/d * 1000 mm/m) / (1e6 m^2/km^2)
UK_NRFA_ENDPOINT = 'https://nrfaapps.ceh.ac.uk/nrfa/ws/time-series'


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
        help='Optional directory containing <basin>.csv files obtained directly from non-automated agencies.',
    )
    parser.add_argument(
        '--start-date',
        default='2018-09-01',
        help='First calendar date YYYY-MM-DD (default: 2018-09-01; use 1950-01-01 for full historical return periods).',
    )
    parser.add_argument(
        '--end-date',
        default='2023-01-10',
        help='Last calendar date YYYY-MM-DD (default: 2023-01-10, covering t+7 forecasts issued on 2022-12-31).',
    )
    parser.add_argument(
        '--basins',
        nargs='+',
        default=None,
        help='Optional subset of Caravan basin IDs (space- or comma-separated) to download and assemble.',
    )
    parser.add_argument(
        '--methods',
        nargs='+',
        choices=('rivretrieve', 'nrfa_api', 'direct_agency', 'all'),
        default=['all'],
        help='Restrict retrieval to specific method(s) (default: all).',
    )
    parser.add_argument(
        '--include-zero-variance',
        action='store_true',
        help='Include all 4,502 post-exclusion basins rather than only the 4,499 final evaluation basins.',
    )
    parser.add_argument(
        '--skip-download',
        action='store_true',
        help='Skip invoking Rscript/RivRetrieve and UK NRFA API; assemble streamflow.zarr purely from cached/agency CSVs.',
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
    supported = df[df['retrieval_method'] == 'rivretrieve']
    if supported.empty:
        return
    if shutil.which('Rscript') is None:
        raise RuntimeError(
            'Rscript not found on PATH. Install R and the RivRetrieve package '
            '(install.packages("RivRetrieve")), pass --methods nrfa_api for UK-only '
            'downloads, or pass --skip-download with pre-fetched CSVs.'
        )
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


def _fetch_nrfa_station(
    station_id: str,
    start_date: str,
    end_date: str,
    *,
    retries: int = 3,
    timeout: float = 30.0,
) -> pd.DataFrame | None:
    """Fetch gauged daily flow (m^3 s^-1) for one UK NRFA station."""
    query = urllib.parse.urlencode(
        {
            'format': 'json-object',
            'data-type': 'gdf',
            'station': station_id,
        }
    )
    url = f'{UK_NRFA_ENDPOINT}?{query}'
    req = urllib.request.Request(
        url, headers={'User-Agent': 'da-paper-reproducibility/1.1'}
    )
    payload = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode('utf-8'))
            break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if attempt + 1 == retries:
                LOGGER.warning('UK NRFA station %s failed: %s', station_id, exc)
                return None
            time.sleep(1.5 * (attempt + 1))

    if not payload or 'data-stream' not in payload:
        return None
    stream = payload['data-stream']
    if not stream or len(stream) < 2:
        return None
    rows = []
    for i in range(0, len(stream) - 1, 2):
        dt = str(stream[i])
        val = stream[i + 1]
        if start_date <= dt <= end_date and val is not None:
            try:
                rows.append((dt, float(val)))
            except (TypeError, ValueError):
                continue
    if not rows:
        return None
    return pd.DataFrame(rows, columns=['date', 'discharge_m3s'])


def _run_uk_nrfa_download(
    df: pd.DataFrame,
    cache_dir: Path,
    start_date: str,
    end_date: str,
) -> None:
    uk_df = df[df['retrieval_method'] == 'nrfa_api']
    if uk_df.empty:
        return
    LOGGER.info(
        'Downloading %d UK gauges via public UK NRFA JSON API (%s to %s)...',
        len(uk_df),
        start_date,
        end_date,
    )
    n_ok = 0
    n_fail = 0
    for row in uk_df.itertuples(index=False):
        basin = str(row.basin)
        station_id = str(row.agency_station_id)
        out_file = cache_dir / f'{basin}.csv'
        if out_file.exists() and out_file.stat().st_size > 0:
            n_ok += 1
            continue
        obs_df = _fetch_nrfa_station(station_id, start_date, end_date)
        if obs_df is not None and not obs_df.empty:
            obs_df.to_csv(out_file, index=False)
            n_ok += 1
        else:
            n_fail += 1
        time.sleep(0.05)
    LOGGER.info('[uk_nrfa_api] Completed: %d succeeded, %d failed/empty', n_ok, n_fail)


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
    ds.chunk({'date': -1, 'basin': min(250, max(1, len(basins)))}).to_zarr(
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

    if 'retrieval_method' not in df.columns:
        df['retrieval_method'] = np.where(
            df['rivretrieve_supported'].astype(bool), 'rivretrieve', 'direct_agency'
        )

    if args.basins:
        wanted = []
        for item in args.basins:
            wanted.extend(tok.strip() for tok in item.split(',') if tok.strip())
        want_set = set(wanted)
        df = df[df['basin'].astype(str).isin(want_set)].reset_index(drop=True)
        if df.empty:
            raise ValueError(f'None of the requested --basins were found: {sorted(want_set)}')

    if 'all' not in args.methods:
        df = df[df['retrieval_method'].isin(args.methods)].reset_index(drop=True)

    n_rr = int((df['retrieval_method'] == 'rivretrieve').sum())
    n_nrfa = int((df['retrieval_method'] == 'nrfa_api').sum())
    n_direct = int((df['retrieval_method'] == 'direct_agency').sum())
    LOGGER.info(
        'Loaded %d gauges from %s: %d RivRetrieve-supported, %d UK NRFA API '
        '(%d automated total), %d direct agency/GRDC/Caravan extension.',
        len(df),
        args.provenance_csv,
        n_rr,
        n_nrfa,
        n_rr + n_nrfa,
        n_direct,
    )

    if args.dry_run:
        summary = (
            df.groupby(
                ['retrieval_method', 'rivretrieve_function', 'country', 'hydrometric_agency'],
                dropna=False,
            )
            .size()
            .reset_index(name='n_gauges')
            .sort_values(['retrieval_method', 'n_gauges'], ascending=[False, False])
        )
        LOGGER.info('Dry-run retrieval breakdown:\n%s', summary.to_string(index=False))
        return

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_download:
        r_script = Path(__file__).resolve().parent / 'download_streamflow_rivretrieve.R'
        _run_rivretrieve_by_country(
            df, r_script, args.cache_dir, args.start_date, args.end_date
        )
        _run_uk_nrfa_download(df, args.cache_dir, args.start_date, args.end_date)

    if n_direct > 0 and args.agency_csv_dir is None:
        LOGGER.warning(
            '%d gauges require direct agency/GRDC/Caravan files (see %s). Supply '
            '--agency-csv-dir containing <basin>.csv files to populate them; '
            'missing gauges remain NaN.',
            n_direct,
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
