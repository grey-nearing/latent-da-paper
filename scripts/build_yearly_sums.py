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

"""Build the per-year sufficient statistics from the raw forecast stores.

Provenance script - not needed to reproduce the paper from the released
data. For every configuration (baseline, 112 DA, 20 PP) and every shard it
reads the forecast store, keeps the evaluation basins, adds up ``n, so,
soo, ss, sss, sos`` per basin, calendar year of the issue date and lead
time, and writes ``precomputed/yearly_sums_{baseline,data_assimilation,
post_processing}.parquet`` (zstd, byte-stream-split floats).

Observations are always taken from the baseline store of the same shard,
so every configuration is scored on the same observed series. Where a
basin occurs in more than one shard, the highest shard number (the re-run)
is kept.

usage: python scripts/build_yearly_sums.py --store-dir S [S2 ...]
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from da_paper import config, io, names, stores

LOGGER = logging.getLogger(__name__)

KINDS = {
    'baseline': [config.BASELINE],
    'data_assimilation': names.all_da_configs(),
    'post_processing': names.all_pp_configs(),
}


def _baseline_observations(
    store_dirs: list[Path], cohort: set[str]
) -> dict[str, dict[str, np.ndarray]]:
    """Observations per shard and basin (restricted to the cohort)."""
    out = {}
    for shard, path in stores.shard_stores(store_dirs, config.BASELINE).items():
        group = stores.open_store(path)
        basins = list(map(str, group['basin'][:]))
        obs = np.asarray(group['streamflow_obs'][:, 0, :, :], dtype=float)
        out[shard] = {b: obs[i] for i, b in enumerate(basins) if b in cohort}
    return out


def _sums_of_config(
    store_dirs: list[Path],
    config_id: str,
    observations: dict[str, dict[str, np.ndarray]],
) -> pd.DataFrame:
    frames = []
    for shard, path in stores.shard_stores(store_dirs, config_id).items():
        frames.append(
            stores.yearly_sums_of_store(path, config_id, observations[shard])
        )
    sums = pd.concat(frames, ignore_index=True)
    # Re-runs (later shards) supersede earlier shards for the same basin.
    keys = [config.BASIN, config.CONFIG, config.YEAR, config.LEAD]
    return sums.drop_duplicates(keys, keep='last').reset_index(drop=True)


def _write(sums: pd.DataFrame, path: Path) -> None:
    sums = sums.sort_values(
        [config.CONFIG, config.BASIN, config.YEAR, config.LEAD]
    )
    table = pa.Table.from_pandas(sums, preserve_index=False)
    pq.write_table(
        table,
        path,
        compression='zstd',
        compression_level=9,
        use_dictionary=[config.BASIN, config.CONFIG],
        use_byte_stream_split=[c for c in config.SUM_COLUMNS if c != 'n'],
    )
    LOGGER.info('Wrote %s (%d rows)', path, len(sums))


def _get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--store-dir',
        required=True,
        type=Path,
        nargs='+',
        help='root folder(s) of the raw stores, searched in order',
    )
    parser.add_argument('--data-dir', help='released data (DA_DATA_DIR)')
    parser.add_argument(
        '--kind', nargs='+', choices=list(KINDS), default=list(KINDS)
    )
    return parser.parse_args()


def _main() -> None:
    args = _get_args()
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s %(name)s: %(message)s'
    )
    paths = config.Paths.from_env(args.data_dir)
    cohort = set(io.load_evaluation_basins(paths))
    observations = _baseline_observations(args.store_dir, cohort)
    paths.precomputed.mkdir(parents=True, exist_ok=True)
    for kind in args.kind:
        frames = []
        for cid in KINDS[kind]:
            LOGGER.info('%s', cid)
            frames.append(_sums_of_config(args.store_dir, cid, observations))
        sums = pd.concat(frames, ignore_index=True)
        sums = sums[sums[config.BASIN].isin(cohort)]
        _write(sums, paths.precomputed / f'yearly_sums_{kind}.parquet')


if __name__ == '__main__':
    _main()
