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

"""Build ``case_studies/`` (Table 8 & Figure 8 inputs) from Zenodo predictions.

Clean, portable provenance script (zero hardcoded local paths) that rebuilds:

* ``case_study_forecasts.parquet``: daily 2019-2022 forecasts at leads 1 and 7
  for all 4 case-study gauges across all 8 methods (``Baseline``, ``Global DA``,
  ``Gauged vs. Ungauged DA``, ``Per-basin DA``, ``Oracle DA``, ``Global PP``,
  ``Per-basin PP``, ``Oracle PP``), paired with observed discharge aligned via
  the Caravan-MultiMet 00:00 UTC convention (``lead L`` aligns to agency
  calendar date ``issue_date + (L - 1) days``; ``valid_date`` stores the
  nominal ``issue_date + lead`` plotting coordinate matching ``da_paper``);
* ``case_study_basins.csv``: gauge metadata, Köppen–Geiger symbol, 2019-2022
  lag-1 autocorrelation ``rho_q1``, in-sample ``Oracle DA`` configuration ID,
  and Bulletin 17C return-period thresholds (2-, 5-, 10-, and 25-year);
* ``case_study_forcing.parquet`` (when ``--caravan-nc-dir`` is provided): daily
  2019-2022 ERA5-Land precipitation (``mm d^-1``) and mean 2 m air temperature
  (``deg C``).

Usage
-----
::

    python scripts/provenance/build_case_studies.py \\
        --predictions-dir /path/to/zenodo_predictions \\
        --streamflow-zarr /path/to/streamflow.zarr \\
        --data-dir /path/to/evaluation_metrics \\
        --output-dir /path/to/rebuilt_case_studies
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import zarr

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from da_paper import config, loyo

LOGGER = logging.getLogger(__name__)

CASE_STUDIES = (
    ('GRDC_4149950', 'Peace River at Arcadia, USA', 2022),
    ('GRDC_6341500', 'Tollense at Klempenow, Germany', 2020),
    ('camelsgb_39027', 'River Pang at Pangbourne, UK', 2020),
    ('camelsbr_84949000', 'Rio Turvo at Turvo, Brazil', 2020),
)

CS_MODELS = (
    ('Baseline', 'baseline'),
    ('Global DA', 'Global_DA'),
    ('Gauged vs. Ungauged DA', 'Gauged_vs_Ungauged_DA'),
    ('Per-basin DA', 'Per_basin_DA'),
    ('Oracle DA', 'Oracle_DA'),
    ('Global PP', 'Global_PP'),
    ('Per-basin PP', 'Per_basin_PP'),
    ('Oracle PP', 'Oracle_PP'),
)


def _open_zarr_any(path: Path) -> xr.Dataset:
    if path.suffix == '.zip':
        return xr.open_zarr(zarr.storage.ZipStore(str(path), mode='r'), consolidated=True)
    return xr.open_zarr(path, consolidated=True)


def _aligned_obs_for_case_basins(
    streamflow_zarr: Path, basins: list[str], issue_dates: pd.DatetimeIndex
) -> tuple[np.ndarray, np.ndarray]:
    start_need = issue_dates[0] - pd.Timedelta(days=1)
    end_need = issue_dates[-1] + pd.Timedelta(days=6)
    with xr.open_zarr(streamflow_zarr, consolidated=True) as ds:
        q = ds['streamflow']
        if q.dims == ('date', 'basin'):
            q = q.transpose('basin', 'date')
        q_sub = q.sel(basin=basins, date=slice(start_need, end_need)).load()
        q_dates = pd.DatetimeIndex(q_sub['date'].to_index())
        vals = q_sub.to_numpy().astype(np.float64)

    date_idx = {d: i for i, d in enumerate(q_dates)}
    b_cnt, t_cnt = len(basins), len(issue_dates)
    obs0 = np.full((b_cnt, t_cnt), np.nan, dtype=np.float64)
    obs_leads = np.full((b_cnt, t_cnt, 7), np.nan, dtype=np.float64)
    for ti, d in enumerate(issue_dates):
        d0 = d - pd.Timedelta(days=1)
        if d0 in date_idx:
            obs0[:, ti] = vals[:, date_idx[d0]]
        for l_idx in range(7):
            dv = d + pd.Timedelta(days=l_idx)
            if dv in date_idx:
                obs_leads[:, ti, l_idx] = vals[:, date_idx[dv]]
    return obs0, obs_leads


def _oracle_da_configs(data_dir: Path, basins: list[str], loyo_dir: Path | None) -> dict[str, str]:
    if loyo_dir is not None and (loyo_dir / 'choices.parquet').exists():
        ch = pd.read_parquet(loyo_dir / 'choices.parquet')
        sub = ch[(ch[config.SCHEME] == config.ORACLE_DA) & ch[config.BASIN].isin(basins)]
        if len(sub) == len(basins):
            return dict(zip(sub[config.BASIN].astype(str), sub[config.CONFIG].astype(str)))

    base_p = data_dir / 'precomputed' / 'yearly_sums_baseline.parquet'
    da_p = data_dir / 'precomputed' / 'yearly_sums_data_assimilation.parquet'
    if base_p.exists() and da_p.exists():
        df_b = pd.read_parquet(base_p)
        df_d = pd.read_parquet(da_p)
        sub_sums = pd.concat(
            [df_b[df_b['basin'].isin(basins)], df_d[df_d['basin'].isin(basins)]],
            ignore_index=True,
        )
        sk = loyo.skill_table(sub_sums)
        sc = loyo.selection_score(sk)
        out = {}
        for b in basins:
            sb = sc[sc[config.BASIN] == b].sort_values('score', ascending=False)
            out[b] = str(sb.iloc[0][config.CONFIG])
        return out
    return {b: '' for b in basins}


def _load_koppen_symbols(data_dir: Path) -> dict[str, str]:
    kg_dir = data_dir / 'koppen_geiger'
    csv_path = kg_dir / 'basin_koppen_1991_2020_0p00833333.csv'
    leg_path = kg_dir / 'legend.txt'
    if not (csv_path.exists() and leg_path.exists()):
        return {}
    kdf = pd.read_csv(csv_path).rename(columns={'Basin ID': 'basin'})
    code_map = kdf.set_index('basin')['kg_code'].astype(int).to_dict()
    sym_map = {}
    for line in leg_path.read_text().splitlines():
        parts = line.strip().split()
        if parts and parts[0].endswith(':') and parts[0][:-1].isdigit():
            sym_map[int(parts[0][:-1])] = parts[1]
    return {str(b): sym_map.get(code, '') for b, code in code_map.items()}


def _get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--predictions-dir',
        type=Path,
        required=True,
        help='Directory containing predictions_baseline_and_headline.zarr.zip.',
    )
    parser.add_argument(
        '--streamflow-zarr',
        type=Path,
        required=True,
        help='User-rebuilt streamflow.zarr covering 2018-12-31..2023-01-06.',
    )
    parser.add_argument(
        '--data-dir',
        type=Path,
        required=True,
        help='Evaluation metrics directory (metadata, koppen_geiger, return_period_thresholds).',
    )
    parser.add_argument(
        '--loyo-dir',
        type=Path,
        default=None,
        help='Optional outputs/loyo directory containing choices.parquet for Oracle DA labels.',
    )
    parser.add_argument(
        '--caravan-nc-dir',
        type=Path,
        default=None,
        help='Optional Caravan NetCDF directory (timeseries/netcdf/<source>/<basin>.nc) to rebuild case_study_forcing.parquet.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        required=True,
        help='Destination directory for case_study_*.{parquet,csv}.',
    )
    return parser.parse_args()


def _main() -> None:
    args = _get_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    case_basins = [c[0] for c in CASE_STUDIES]
    head_path = args.predictions_dir / 'predictions_baseline_and_headline.zarr.zip'
    with _open_zarr_any(head_path) as ds_h:
        eval_dates = pd.DatetimeIndex(ds_h['date'].to_index())
        preds_cs: dict[str, np.ndarray] = {}
        for display_name, var_name in CS_MODELS:
            if var_name == 'baseline':
                arr = (
                    ds_h[var_name]
                    .sel(basin=case_basins, lead_0_7=list(config.LEADS))
                    .to_numpy()
                    .astype(np.float32)
                )
            else:
                arr = ds_h[var_name].sel(basin=case_basins).to_numpy().astype(np.float32)
            preds_cs[display_name] = arr

    obs0, obs_leads = _aligned_obs_for_case_basins(
        args.streamflow_zarr, case_basins, eval_dates
    )

    meta = pd.read_csv(args.data_dir / 'evaluation_basins_metadata.csv').set_index('basin')
    kg_sym = _load_koppen_symbols(args.data_dir)
    oracle_cfgs = _oracle_da_configs(args.data_dir, case_basins, args.loyo_dir)

    thr_path = args.data_dir / 'precomputed' / 'return_period_thresholds.parquet'
    rp_df = pd.read_parquet(thr_path).set_index('basin') if thr_path.exists() else None

    basin_rows = []
    fcst_frames = []
    forc_frames = []

    for bi, (b_id, display_name, focal_yr) in enumerate(CASE_STUDIES):
        o = obs0[bi]
        v = np.isfinite(o[:-1]) & np.isfinite(o[1:])
        rho_q1 = float(np.corrcoef(o[:-1][v], o[1:][v])[0, 1]) if v.sum() >= 30 else float('nan')

        row = {
            'basin': b_id,
            'name': display_name,
            'year_shown': focal_yr,
            'is_gauged': bool(meta.loc[b_id, 'is_gauged']),
            'area_km2': float(meta.loc[b_id, 'area_km2']),
            'koppen_symbol': kg_sym.get(b_id, ''),
            'rho_q1': rho_q1,
            'oracle_da': oracle_cfgs.get(b_id, ''),
        }
        if rp_df is not None and b_id in rp_df.index:
            rp_r = rp_df.loc[b_id]
            row['n_complete_years'] = int(rp_r['n_complete_years'])
            for rp in (2, 5, 10, 25):
                row[f'rp_{rp}'] = float(rp_r[f'gema_rp_{rp}'])
        else:
            row['n_complete_years'] = -1
            for rp in (2, 5, 10, 25):
                row[f'rp_{rp}'] = float('nan')
        basin_rows.append(row)

        for lead in (1, 7):
            l_idx = lead - 1
            valid_dates = eval_dates + pd.Timedelta(days=lead)
            q_obs = obs_leads[bi, :, l_idx].astype(np.float32)
            for display_name_m, _ in CS_MODELS:
                fcst_frames.append(
                    pd.DataFrame(
                        {
                            'basin': b_id,
                            'config': display_name_m,
                            'lead': lead,
                            'issue_date': eval_dates,
                            'valid_date': valid_dates,
                            'q_obs': q_obs,
                            'q_sim': preds_cs[display_name_m][bi, :, l_idx].astype(np.float32),
                        }
                    )
                )

        if args.caravan_nc_dir is not None:
            src = b_id.split('_', maxsplit=1)[0].lower()
            candidates = (
                args.caravan_nc_dir / 'timeseries' / 'netcdf' / src / f'{b_id}.nc',
                args.caravan_nc_dir / f'{b_id}.nc',
            )
            nc_path = next((p for p in candidates if p.exists()), None)
            if nc_path is not None:
                with xr.open_dataset(nc_path) as ds_nc:
                    sub_nc = ds_nc[['total_precipitation_sum', 'temperature_2m_mean']].sel(
                        date=slice(f'{config.YEARS[0]}-01-01', f'{config.YEARS[-1]}-12-31')
                    )
                    forc_frames.append(
                        pd.DataFrame(
                            {
                                'basin': b_id,
                                'date': pd.DatetimeIndex(sub_nc['date'].to_index()),
                                'precipitation_mm_d': sub_nc['total_precipitation_sum']
                                .to_numpy()
                                .astype(np.float32),
                                'temperature_2m_mean_c': sub_nc['temperature_2m_mean']
                                .to_numpy()
                                .astype(np.float32),
                            }
                        )
                    )
            else:
                LOGGER.warning('Forcing NetCDF not found for %s under %s', b_id, args.caravan_nc_dir)

    pd.DataFrame(basin_rows).to_csv(args.output_dir / 'case_study_basins.csv', index=False)
    pd.concat(fcst_frames, ignore_index=True).to_parquet(
        args.output_dir / 'case_study_forecasts.parquet', index=False
    )
    LOGGER.info('Wrote case_study_basins.csv and case_study_forecasts.parquet (%d rows)', sum(len(f) for f in fcst_frames))

    if forc_frames:
        pd.concat(forc_frames, ignore_index=True).to_parquet(
            args.output_dir / 'case_study_forcing.parquet', index=False
        )
        LOGGER.info('Wrote case_study_forcing.parquet (%d rows)', sum(len(f) for f in forc_frames))


if __name__ == '__main__':
    _main()
