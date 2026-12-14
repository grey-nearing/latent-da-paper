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

"""Data-assimilation identifier round-trips."""

from __future__ import annotations

import pytest

from da_paper import config, names


def test_all_da_configs_count_and_round_trip() -> None:
    ids = names.all_da_configs()
    assert len(ids) == 112
    for cid in ids:
        parsed = names.parse_da(cid)
        assert parsed is not None
        assert parsed.id == cid
        assert names.release_id(cid) == cid


def test_window_pools_partition_the_da_pool() -> None:
    pools = [set(names.window_pool(w)) for w in config.WINDOWS]
    assert all(len(p) == 28 for p in pools)
    assert set().union(*pools) == set(names.all_da_configs())


@pytest.mark.parametrize(
    ('raw', 'released'),
    [
        ('S58_HS_w90_lrd0.01_r1_bgn0.25', 'HS_w90_lr0.01_r1'),
        ('S58_S_w7_lrs0.0001_bgn0.25', 'S_w7_lr0.0001'),
        ('S58_T_w14_lrd0.1_r0.3_bgn0.25', 'T_w14_lr0.1_r0.3'),
        ('E_baseline_0da', 'baseline'),
        ('baseline', 'baseline'),
    ],
)
def test_release_id(raw: str, released: str) -> None:
    assert names.release_id(raw) == released
    if raw not in ('Baseline', 'baseline'):
        assert names.raw_id(released) == raw


def test_release_id_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match='unexpected'):
        names.release_id('shard_03_FAILED_DEBUG')
