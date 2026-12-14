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

"""Access to the raw forecast stores of the evaluation run (provenance).

The evaluation wrote one zarr store per configuration and shard::

    <store_dir>/<raw config>/shard_XX/test/model_epoch*/test_results*.zarr

with arrays ``basin``, ``date`` (forecast issue date, "days since ..."),
``time_step`` (0-7 days ahead), ``streamflow_obs[basin, 1, date, step]``
and ``streamflow_sim[basin, 1, date, step, sample]``; sample 0 is the
series the metrics are computed from. Shards with a higher number are
re-runs that supersede the earlier shard for the basins they contain. The
stores of one run may be spread over several root folders; every function
takes the list of roots and uses the first folder that has the store.

Only the provenance scripts (``build_yearly_sums.py``,
``build_case_studies.py``) use this module; everything else reads the
released parquet files.
"""

import dataclasses
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from da_paper import config, names

LOGGER = logging.getLogger(__name__)
_STORE_GLOB = 'shard_*/test/model_epoch*/test_results*.zarr'


@dataclasses.dataclass(frozen=True)
class BasinSeries:
    """Forecasts of one basin and configuration.

    Parameters
    ----------
    issue_dates : pd.DatetimeIndex
        Forecast issue dates.
    obs : np.ndarray
        Observations ``(days, steps)`` for time steps 0-7.
    sim : np.ndarray
        Simulations ``(days, steps)``.
    """

    issue_dates: pd.DatetimeIndex
    obs: np.ndarray
    sim: np.ndarray


def open_store(path: Path) -> zarr.Group:
    """Open a store read-only (consolidated metadata if available)."""
    try:
        return zarr.open_consolidated(str(path), mode='r')
    except (KeyError, ValueError, FileNotFoundError):
        return zarr.open_group(str(path), mode='r')


def issue_dates(group: zarr.Group) -> pd.DatetimeIndex:
    """Decode the ``date`` array (``days since <origin>``)."""
    units = dict(group['date'].attrs).get('units', 'days since 1970-01-01')
    origin = pd.Timestamp(units.split('since', 1)[1].strip())
    return pd.DatetimeIndex(
        origin + pd.to_timedelta(group['date'][:].astype('int64'), unit='D')
    )


def shard_stores(store_dirs: list[Path], config_id: str) -> dict[str, Path]:
    """Store of one released configuration per shard (first root wins)."""
    found: dict[str, Path] = {}
    for root in store_dirs:
        folder = root / names.raw_id(config_id)
        for path in folder.glob(_STORE_GLOB):
            found.setdefault(path.parts[-4], path)
    return dict(sorted(found.items()))


def locate_basins(store_dirs: list[Path], basins: list[str]) -> dict[str, str]:
    """Shard name (``shard_XX``) holding each basin, using the baseline stores.

    If a basin occurs in several shards the highest shard number wins
    (re-runs supersede earlier shards).
    """
    found = {}
    for path in shard_stores(store_dirs, config.BASELINE).values():
        present = set(map(str, open_store(path)['basin'][:]))
        for basin in basins:
            if basin in present:
                found[basin] = path.parts[-4]
    missing = set(basins) - set(found)
    if missing:
        raise FileNotFoundError(f'no baseline store contains {sorted(missing)}')
    return found


def read_basin(
    store_dirs: list[Path], config_id: str, shard: str, basin: str
) -> BasinSeries:
    """Read one basin's observations and forecasts from one store."""
    path = shard_stores(store_dirs, config_id).get(shard)
    if path is None:
        raise FileNotFoundError(f'no store for {config_id} in {shard}')
    group = open_store(path)
    index = list(map(str, group['basin'][:])).index(basin)
    return BasinSeries(
        issue_dates=issue_dates(group),
        obs=np.asarray(group['streamflow_obs'][index, 0, :, :], dtype=float),
        sim=np.asarray(group['streamflow_sim'][index, 0, :, :, 0], dtype=float),
    )


def yearly_sums_of_store(
    path: Path,
    config_id: str,
    obs_by_basin: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Per-year sufficient statistics of every basin and lead in one store.

    Parameters
    ----------
    path : Path
        Store path.
    config_id : str
        Released identifier written into the ``config`` column.
    obs_by_basin : dict, optional
        Observations to use instead of the store's own (the baseline
        store's observations, so that every configuration is scored on the
        same observed series).

    Returns
    -------
    pd.DataFrame
        Tidy frame with the columns of the released sums files.
    """
    group = open_store(path)
    basins = np.array(list(map(str, group['basin'][:])))
    years = issue_dates(group).year.to_numpy()
    sim = np.asarray(group['streamflow_sim'][:, 0, :, 1:8, 0], dtype=float)
    if obs_by_basin is None:
        obs = np.asarray(group['streamflow_obs'][:, 0, :, 1:8], dtype=float)
    else:
        keep = np.array([b in obs_by_basin for b in basins], dtype=bool)
        basins, sim = basins[keep], sim[keep]
        obs = np.stack([obs_by_basin[b][:, 1:8] for b in basins])
    valid = np.isfinite(sim) & np.isfinite(obs)
    o = np.where(valid, obs, 0.0)
    s = np.where(valid, sim, 0.0)
    leads = np.array(config.LEADS)
    frames = []
    for year in config.YEARS:
        m = years == year
        frames.append(
            pd.DataFrame(
                {
                    config.BASIN: np.repeat(basins, len(leads)),
                    config.CONFIG: config_id,
                    config.YEAR: year,
                    config.LEAD: np.tile(leads, len(basins)),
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
