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

"""Rebuild precomputed sufficient statistics and AR(p) benchmarks from predictions.

Clean, portable provenance script (zero hardcoded local paths) that recomputes
the released sufficient-statistics parquets and lag-1 observed streamflow
autocorrelation directly from:

1. The Zenodo daily model prediction bundles (``predictions_*.zarr.zip``),
   which contain simulated specific discharge (``y_hat``) across all 4,499
   gauges over 2019-2022 for Open Hydro Net without assimilation (leads 0-7),
   all 112 variational DA settings (leads 0-7), and all 16 AR(p) benchmarks.
2. A user-rebuilt ``streamflow.zarr`` store containing observed daily specific
   discharge (mm d^-1) on dimensions ``(date, basin)`` (see
   ``scripts/download_streamflow_rivretrieve.py``).

Usage
-----
::

    python scripts/provenance/rebuild_archive_from_predictions.py \\
        --predictions-dir /path/to/zenodo_predictions \\
        --streamflow-zarr /path/to/streamflow.zarr \\
        --output-dir /path/to/rebuilt_precomputed
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import zarr

from da_paper import config, names

LOGGER = logging.getLogger(__name__)

ARP_ORDERS = (1, 2, 3, 7, 30)
DA_BUNDLE_FILES = (
    'predictions_da_S.zarr.zip',
    'predictions_da_HS_w7.zarr.zip',
    'predictions_da_HS_w14.zarr.zip',
    'predictions_da_HS_w30.zarr.zip',
    'predictions_da_HS_w90.zarr.zip',
    'predictions_da_T_w7.zarr.zip',
    'predictions_da_T_w14.zarr.zip',
    'predictions_da_T_w30.zarr.zip',
    'predictions_da_T_w90.zarr.zip',
)


def _open_zarr_any(path: Path) -> xr.Dataset:
    if path.suffix == '.zip':
        return xr.open_zarr(zarr.storage.ZipStore(str(path), mode='r'), consolidated=True)
    return xr.open_zarr(path, consolidated=True)


def _aligned_obs_leads(
    streamflow_zarr: Path, basins: np.ndarray, issue_dates: pd.DatetimeIndex
) -> tuple[np.ndarray, np.ndarray]:
    """Return observed discharge ``obs0 (B, T)`` and ``obs_leads (B, T, 7)``."""
    with xr.open_zarr(streamflow_zarr, consolidated=True) as ds:
        q = ds['streamflow']
        if q.dims == ('date', 'basin'):
            q = q.transpose('basin', 'date')
        # Need dates up to max(issue_dates) + 7 days
        end_need = issue_dates[-1] + pd.Timedelta(days=7)
        q_sub = q.sel(basin=basins, date=slice(issue_dates[0], end_need)).load()
        q_dates = pd.DatetimeIndex(q_sub['date'].to_index())
        vals = q_sub.to_numpy().astype(np.float64)

    date_idx = {d: i for i, d in enumerate(q_dates)}
    b_cnt, t_cnt = len(basins), len(issue_dates)
    obs0 = np.full((b_cnt, t_cnt), np.nan, dtype=np.float64)
    obs_leads = np.full((b_cnt, t_cnt, 7), np.nan, dtype=np.float64)
    for ti, d in enumerate(issue_dates):
        if d in date_idx:
            obs0[:, ti] = vals[:, date_idx[d]]
        for l_idx in range(7):
            dv = d + pd.Timedelta(days=l_idx + 1)
            if dv in date_idx:
                obs_leads[:, ti, l_idx] = vals[:, date_idx[dv]]
    return obs0, obs_leads


def _yearly_sums_from_arrays(
    basins: np.ndarray,
    years: np.ndarray,
    obs_leads: np.ndarray,
    sim_leads: np.ndarray,
    config_id: str,
) -> pd.DataFrame:
    b_cnt = len(basins)
    leads = np.array(config.LEADS, dtype=np.int64)
    valid = np.isfinite(obs_leads) & np.isfinite(sim_leads)
    o = np.where(valid, obs_leads, 0.0)
    s = np.where(valid, sim_leads, 0.0)
    frames = []
    for yr in config.YEARS:
        m = years == yr
        frames.append(
            pd.DataFrame(
                {
                    'basin': np.repeat(basins, 7),
                    'config': config_id,
                    'year': np.int64(yr),
                    'lead': np.tile(leads, b_cnt),
                    'n': valid[:, m].sum(axis=1).ravel().astype('int32'),
                    'so': o[:, m].sum(axis=1).ravel(),
                    'soo': (o[:, m] ** 2).sum(axis=1).ravel(),
                    'ss': s[:, m].sum(axis=1).ravel(),
                    'sss': (s[:, m] ** 2).sum(axis=1).ravel(),
                    'sos': (o[:, m] * s[:, m]).sum(axis=1).ravel(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--predictions-dir',
        type=Path,
        required=True,
        help='Directory holding the Zenodo predictions_*.zarr.zip bundles.',
    )
    parser.add_argument(
        '--streamflow-zarr',
        type=Path,
        required=True,
        help='User-rebuilt streamflow.zarr (dims: date x basin, mm/d).',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        required=True,
        help='Destination directory for rebuilt precomputed/*.parquet files.',
    )
    return parser.parse_args()


def _main() -> None:
    args = _get_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Baseline predictions -> yearly_sums_baseline.parquet + rho_Q(1)
    head_path = args.predictions_dir / 'predictions_baseline_and_headline.zarr.zip'
    with _open_zarr_any(head_path) as ds_h:
        basins = ds_h['basin'].to_numpy().astype(str)
        issue_dates = pd.DatetimeIndex(ds_h['date'].to_index())
        years = issue_dates.year.to_numpy()
        base_17 = ds_h['baseline'].sel(lead_0_7=list(config.LEADS)).to_numpy().astype(np.float64)

    LOGGER.info(
        'Aligning observed streamflow from %s for %d basins x %d dates...',
        args.streamflow_zarr,
        len(basins),
        len(issue_dates),
    )
    obs0, obs_leads = _aligned_obs_leads(args.streamflow_zarr, basins, issue_dates)

    df_base = _yearly_sums_from_arrays(basins, years, obs_leads, base_17, config.BASELINE)
    df_base.to_parquet(args.output_dir / 'yearly_sums_baseline.parquet', index=False)
    LOGGER.info('Wrote yearly_sums_baseline.parquet (%d rows)', len(df_base))

    # Lag-1 observed streamflow autocorrelation rho_Q(1) over 2019-2022
    rho_rows = []
    for bi, b in enumerate(basins):
        o = obs0[bi]
        v = np.isfinite(o[:-1]) & np.isfinite(o[1:])
        r1 = float(np.corrcoef(o[:-1][v], o[1:][v])[0, 1]) if v.sum() >= 30 else float('nan')
        rho_rows.append({'basin': b, 'config': 'Observed', 'lead': 1, 'Flow Autocorr Lag-1': r1})
    pd.DataFrame(rho_rows).to_parquet(
        args.output_dir / 'flow_and_error_autocorrelation.parquet', index=False
    )
    LOGGER.info('Wrote flow_and_error_autocorrelation.parquet (%d rows)', len(rho_rows))

    # 2. All 112 DA settings -> yearly_sums_data_assimilation.parquet
    da_frames = []
    for fname in DA_BUNDLE_FILES:
        bpath = args.predictions_dir / fname
        if not bpath.exists():
            LOGGER.warning('Skipping missing DA bundle %s', bpath)
            continue
        with _open_zarr_any(bpath) as ds_da:
            for cid in sorted(ds_da.data_vars):
                if not names.is_da(cid):
                    continue
                sim_17 = ds_da[cid].sel(lead_0_7=list(config.LEADS)).to_numpy().astype(np.float64)
                da_frames.append(_yearly_sums_from_arrays(basins, years, obs_leads, sim_17, cid))
                LOGGER.info('  Scored DA config %s', cid)
    if da_frames:
        df_da = pd.concat(da_frames, ignore_index=True)
        df_da.to_parquet(args.output_dir / 'yearly_sums_data_assimilation.parquet', index=False)
        LOGGER.info('Wrote yearly_sums_data_assimilation.parquet (%d rows)', len(df_da))

    # 3. All 16 AR(p) post-processing configs -> yearly_sums_post_processing_arp.parquet
    arp_path = args.predictions_dir / 'predictions_post_processing_arp.zarr.zip'
    if arp_path.exists():
        arp_frames = []
        with _open_zarr_any(arp_path) as ds_arp:
            for vname in sorted(ds_arp.data_vars):
                mname = str(ds_arp[vname].attrs.get('method', vname))
                sim_17 = ds_arp[vname].to_numpy().astype(np.float64)
                arp_frames.append(_yearly_sums_from_arrays(basins, years, obs_leads, sim_17, mname))
                LOGGER.info('  Scored PP config %s', mname)
        df_arp = pd.concat(arp_frames, ignore_index=True)
        df_arp.to_parquet(
            args.output_dir / 'yearly_sums_post_processing_arp.parquet', index=False
        )
        LOGGER.info('Wrote yearly_sums_post_processing_arp.parquet (%d rows)', len(df_arp))


if __name__ == '__main__':
    _main()
