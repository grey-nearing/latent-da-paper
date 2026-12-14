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

"""Build ``case_studies/`` (inputs of Fig. 5) from the raw forecast stores.

Provenance script - not needed to reproduce the paper from the released
data. For the four case-study basins it writes to
``<data_dir>/case_studies/``:

* ``case_study_forecasts.parquet`` - ``basin``, ``config``, ``lead``,
  ``issue_date``, ``valid_date``, ``q_obs``, ``q_sim`` (mm d⁻¹) for the
  baseline, **Global DA** (the configuration selected in the LOYO fold of
  each issue year), **Oracle DA** (the basin's in-sample best
  configuration) and **Global PP** (κ = 0.75, derived from the baseline
  with the AR(1) rule);
* ``case_study_forcing.parquet`` - ``basin``, ``date``, Caravan ERA5-Land
  ``precipitation_mm_d`` and ``temperature_2m_mean_c``;
* ``case_study_basins.csv`` - basin, name, year shown, Oracle DA
  configuration.

Needs the stitched LOYO results (``scripts/build_loyo_skill.py``), the raw
stores (``--store-dir``, one or more roots searched in order) and the
Caravan NetCDF time series (``--caravan-dir``).

usage: python scripts/build_case_studies.py --store-dir S [S2 ...]
           --caravan-dir C
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from da_paper import config, io, metrics, names, stores

LOGGER = logging.getLogger(__name__)

PP_KAPPA = 0.75
PERIOD = (f'{config.YEARS[0]}-01-01', f'{config.YEARS[-1]}-12-31')


def _long_frame(
    basin: str, scheme: str, series: stores.BasinSeries, sim: np.ndarray
) -> pd.DataFrame:
    frames = [
        pd.DataFrame(
            {
                config.BASIN: basin,
                config.CONFIG: scheme,
                config.LEAD: lead,
                'issue_date': series.issue_dates,
                'valid_date': series.issue_dates + pd.Timedelta(days=lead),
                'q_obs': series.obs[:, lead],
                'q_sim': sim[:, lead],
            }
        )
        for lead in config.LEADS
    ]
    return pd.concat(frames, ignore_index=True)


def _stitched_global_da(
    store_dirs: list[Path], shard: str, basin: str, folds: pd.Series
) -> np.ndarray:
    """Global DA forecasts: the fold configuration of each issue year."""
    out = None
    for year, cid in folds.items():
        series = stores.read_basin(store_dirs, cid, shard, basin)
        if out is None:
            out = np.full_like(series.sim, np.nan)
        in_year = series.issue_dates.year == year
        out[in_year] = series.sim[in_year]
    return out


def _forcing(caravan_dir: Path, basin: str) -> pd.DataFrame:
    source = basin.split('_', maxsplit=1)[0].lower()
    path = caravan_dir / 'timeseries' / 'netcdf' / source / f'{basin}.nc'
    with xr.open_dataset(path) as ds:
        sub = ds[['total_precipitation_sum', 'temperature_2m_mean']].sel(
            date=slice(*PERIOD)
        )
        return pd.DataFrame(
            {
                config.BASIN: basin,
                'date': sub['date'].to_index(),
                'precipitation_mm_d': sub['total_precipitation_sum'].to_numpy(),
                'temperature_2m_mean_c': sub['temperature_2m_mean'].to_numpy(),
            }
        )


def _get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--store-dir',
        required=True,
        type=Path,
        nargs='+',
        help='root folder(s) of the raw stores, searched in order',
    )
    parser.add_argument('--caravan-dir', required=True, type=Path)
    parser.add_argument('--data-dir', help='released data (DA_DATA_DIR)')
    parser.add_argument('--output-dir', help='outputs root (DA_OUTPUT_DIR)')
    return parser.parse_args()


def _main() -> None:
    args = _get_args()
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s %(name)s: %(message)s'
    )
    paths = config.Paths.from_env(args.data_dir, args.output_dir)
    protocol = io.load_protocol(paths)
    folds = protocol.folds[
        protocol.folds['scheme'] == config.GLOBAL_DA
    ].set_index('held_out_year')['global_choice']
    oracle = protocol.choices[
        protocol.choices['scheme'] == config.ORACLE_DA
    ].set_index(config.BASIN)[config.CONFIG]
    basins = [case[0] for case in config.CASE_STUDIES]
    shards = stores.locate_basins(args.store_dir, basins)

    forecasts, forcing, meta = [], [], []
    for basin, name, year in config.CASE_STUDIES:
        shard = shards[basin]
        LOGGER.info('%s (%s): Oracle DA = %s', basin, shard, oracle[basin])
        base = stores.read_basin(args.store_dir, config.BASELINE, shard, basin)
        series = {
            config.BASELINE: base.sim,
            config.GLOBAL_DA: _stitched_global_da(
                args.store_dir, shard, basin, folds
            ),
            config.ORACLE_DA: stores.read_basin(
                args.store_dir, oracle[basin], shard, basin
            ).sim,
            config.GLOBAL_PP: metrics.ar1_post_process(
                base.sim, base.obs, PP_KAPPA
            ),
        }
        for scheme, sim in series.items():
            forecasts.append(_long_frame(basin, scheme, base, sim))
        forcing.append(_forcing(args.caravan_dir, basin))
        meta.append(
            {
                config.BASIN: basin,
                'name': name,
                'year_shown': year,
                'oracle_da': oracle[basin],
                'oracle_da_label': names.parse_da(oracle[basin]).label(),
                'global_pp': names.pp_config(PP_KAPPA),
            }
        )
    out = paths.case_studies
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(forecasts, ignore_index=True).to_parquet(
        out / 'case_study_forecasts.parquet', index=False
    )
    pd.concat(forcing, ignore_index=True).to_parquet(
        out / 'case_study_forcing.parquet', index=False
    )
    pd.DataFrame(meta).to_csv(out / 'case_study_basins.csv', index=False)
    LOGGER.info('Wrote case studies to %s', out)


if __name__ == '__main__':
    _main()
