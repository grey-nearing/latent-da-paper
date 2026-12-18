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

"""Loaders and writers for the released archive and derived LOYO results."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from da_paper import config

LOGGER = logging.getLogger(__name__)

_LEGACY_COLUMNS = {
    'Basin ID': config.BASIN,
    'Config ID': config.CONFIG,
    'Year': config.YEAR,
    'Lead Time (Days)': config.LEAD,
}


def _tidy(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=_LEGACY_COLUMNS)
    for column in (config.BASIN, config.CONFIG):
        if column in df.columns:
            df[column] = df[column].astype(str)
    return df


def load_evaluation_metadata(paths: config.Paths) -> pd.DataFrame:
    """Read unique post-AU evaluation gauge metadata (4,502 pre-variance)."""
    df = pd.read_csv(paths.evaluation_metadata)
    df[config.BASIN] = df[config.BASIN].astype(str)
    df['is_gauged'] = df['is_gauged'].astype(bool)
    return df


def load_training_non_eval(paths: config.Paths) -> pd.DataFrame:
    """Read active 1982-2023 training gauges not in the evaluation set."""
    df = pd.read_csv(paths.training_non_eval)
    df[config.BASIN] = df[config.BASIN].astype(str)
    return df


def load_data_timeline(paths: config.Paths) -> pd.DataFrame:
    """Read verified data-availability timeline metadata for Figure 3."""
    return pd.read_csv(paths.data_timeline).fillna('')


def load_yearly_sums(
    paths: config.Paths,
    kinds: tuple[str, ...] = ('baseline', 'data_assimilation'),
) -> pd.DataFrame:
    """Read per-basin, setting, year, and lead sufficient statistics."""
    frames = []
    for kind in kinds:
        path = paths.precomputed / f'yearly_sums_{kind}.parquet'
        LOGGER.info('Reading %s', path)
        frames.append(_tidy(pd.read_parquet(path)))
    out = pd.concat(frames, ignore_index=True)
    return out[out[config.YEAR].isin(config.YEARS)].reset_index(drop=True)


def load_attributes(
    paths: config.Paths, variables: tuple[str, ...]
) -> pd.DataFrame:
    """Read static catchment attributes from ``attributes.zarr``."""
    ds = xr.open_zarr(paths.attributes_zarr, consolidated=True)
    df = ds[list(variables)].to_dataframe()
    df.index = df.index.astype(str).rename(config.BASIN)
    return df


def load_flow_persistence(paths: config.Paths) -> pd.Series:
    """Read lag-1 autocorrelation of observed daily flow, rho_Q(1)."""
    path = paths.precomputed / 'flow_and_error_autocorrelation.parquet'
    ac = _tidy(pd.read_parquet(path))
    obs = ac[(ac[config.CONFIG] == 'Observed') & (ac[config.LEAD] == 1)]
    out = obs.groupby(config.BASIN)['Flow Autocorr Lag-1'].first()
    return out.astype(float).rename('rho_q1')


def load_koppen_classes(paths: config.Paths) -> pd.Series:
    """Read Köppen-Geiger class code (1-30, Beck et al. 2023) by basin."""
    path = paths.koppen_dir / 'basin_koppen_1991_2020_0p00833333.csv'
    df = _tidy(pd.read_csv(path))
    return df.set_index(config.BASIN)['kg_code'].astype(int)


def load_koppen_legend(paths: config.Paths) -> pd.DataFrame:
    """Read Köppen-Geiger legend: code, symbol, description, rgb."""
    rows = []
    pattern = re.compile(
        r'^\s*(\d+):\s+(\w+)\s+(.*?)\s+\[(\d+) (\d+) (\d+)\]\s*$'
    )
    for line in (paths.koppen_dir / 'legend.txt').read_text().splitlines():
        match = pattern.match(line)
        if match:
            code, symbol, desc, r, g, b = match.groups()
            rows.append(
                {
                    'code': int(code),
                    'symbol': symbol,
                    'description': desc,
                    'rgb': (int(r) / 255, int(g) / 255, int(b) / 255),
                }
            )
    return pd.DataFrame(rows).set_index('code')


def koppen_raster_path(paths: config.Paths) -> Path:
    return paths.koppen_dir / '1991_2020' / 'koppen_geiger_0p1.tif'


def load_case_studies(
    paths: config.Paths,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read 2019-2022 case-study metadata, daily forecasts, and forcing."""
    basins = _tidy(pd.read_csv(paths.case_studies / 'case_study_basins.csv'))
    forecasts = _tidy(
        pd.read_parquet(paths.case_studies / 'case_study_forecasts.parquet')
    )
    forecasts[config.CONFIG] = forecasts[config.CONFIG].replace(
        {'Global DA (gauged/ungauged)': config.GLOBAL_DA_SPLIT}
    )
    forcing = _tidy(
        pd.read_parquet(paths.case_studies / 'case_study_forcing.parquet')
    )
    return basins.set_index(config.BASIN), forecasts, forcing


def load_flood_rp_stats(paths: config.Paths) -> dict[str, np.ndarray]:
    """Read precomputed per-basin return-period counts and FHV."""
    with np.load(paths.flood_rp_stats, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    if 'models' in out:
        out['models'] = np.array(
            [
                config.GLOBAL_DA_SPLIT
                if str(m) == 'Global DA (gauged/ungauged)'
                else str(m)
                for m in out['models']
            ]
        )
    return out


def load_basemap(paths: config.Paths):
    """Read Natural Earth country boundaries."""
    import geopandas  # noqa: PLC0415

    return geopandas.read_file(paths.basemap)


_PROTOCOL_FILES = {
    'sums': 'method_yearly_sums.parquet',
    'skill': 'method_skill.parquet',
    'arp_skill': 'arp_skill.parquet',
    'in_sample_skill': 'in_sample_skill.parquet',
    'folds': 'fold_choices.csv',
    'choices': 'per_basin_choices.parquet',
    'in_sample': 'in_sample_choices.csv',
    'metadata': 'evaluation_basins_4499.csv',
    'basins': 'loyo_basins.txt',
}


def save_protocol(paths: config.Paths, protocol) -> None:
    """Write stitched 4-fold LOYO outputs to ``<output_dir>/loyo/``."""
    out = paths.loyo
    out.mkdir(parents=True, exist_ok=True)
    protocol.sums.to_parquet(out / _PROTOCOL_FILES['sums'], index=False)
    protocol.skill.to_parquet(out / _PROTOCOL_FILES['skill'], index=False)
    protocol.arp_skill.to_parquet(
        out / _PROTOCOL_FILES['arp_skill'], index=False
    )
    protocol.in_sample_skill.to_parquet(
        out / _PROTOCOL_FILES['in_sample_skill'], index=False
    )
    protocol.folds.to_csv(out / _PROTOCOL_FILES['folds'], index=False)
    protocol.choices.to_parquet(out / _PROTOCOL_FILES['choices'], index=False)
    protocol.in_sample.to_csv(out / _PROTOCOL_FILES['in_sample'], index=False)
    protocol.metadata.to_csv(out / _PROTOCOL_FILES['metadata'], index=False)
    (out / _PROTOCOL_FILES['basins']).write_text(
        '\n'.join(protocol.basins) + '\n'
    )
    LOGGER.info('Wrote 4-fold LOYO results (%d gauges) to %s', len(protocol.basins), out)


def load_protocol(paths: config.Paths):
    """Read stitched LOYO results written by :func:`save_protocol`."""
    from da_paper import loyo  # noqa: PLC0415

    folder = paths.loyo
    if not (folder / _PROTOCOL_FILES['skill']).exists():
        raise FileNotFoundError(
            f'{folder} has no LOYO results; run scripts/build_loyo_skill.py'
        )
    basins = (folder / _PROTOCOL_FILES['basins']).read_text().split()
    meta = pd.read_csv(folder / _PROTOCOL_FILES['metadata'])
    meta[config.BASIN] = meta[config.BASIN].astype(str)
    meta['is_gauged'] = meta['is_gauged'].astype(bool)
    return loyo.Protocol(
        basins=basins,
        metadata=meta,
        sums=pd.read_parquet(folder / _PROTOCOL_FILES['sums']),
        skill=pd.read_parquet(folder / _PROTOCOL_FILES['skill']),
        arp_skill=pd.read_parquet(folder / _PROTOCOL_FILES['arp_skill']),
        in_sample_skill=pd.read_parquet(
            folder / _PROTOCOL_FILES['in_sample_skill']
        ),
        folds=pd.read_csv(folder / _PROTOCOL_FILES['folds']),
        choices=pd.read_parquet(folder / _PROTOCOL_FILES['choices']),
        in_sample=pd.read_csv(folder / _PROTOCOL_FILES['in_sample']),
    )
