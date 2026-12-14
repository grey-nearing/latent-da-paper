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

"""Selection, algorithmic variance filtering, and KGE/Wilcoxon tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from da_paper import config, loyo, metrics

BASINS = ('b1', 'b2', 'b3')
NOISE = {
    'good': {'b1': 0.2, 'b2': 0.2, 'b3': 0.8},
    'other': {'b1': 0.6, 'b2': 0.6, 'b3': 0.2},
}
DAYS = 60


def _toy_sums() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for basin in BASINS:
        for year in config.YEARS:
            for lead in config.LEADS:
                obs = np.exp(rng.normal(size=DAYS))
                base = obs + rng.normal(scale=1.0, size=DAYS)
                sims = {config.BASELINE: base}
                for cid, scales in NOISE.items():
                    sims[cid] = obs + rng.normal(scale=scales[basin], size=DAYS)
                for cid, sim in sims.items():
                    rows.append(
                        {
                            config.BASIN: basin,
                            config.CONFIG: cid,
                            config.YEAR: year,
                            config.LEAD: lead,
                            **metrics.sums_from_series(obs, sim),
                        }
                    )
    return pd.DataFrame(rows)


@pytest.fixture(scope='module')
def sums() -> pd.DataFrame:
    return _toy_sums()


def test_skill_and_selection(sums: pd.DataFrame) -> None:
    skill = loyo.skill_table(sums)
    assert len(skill) == len(BASINS) * 2 * len(config.LEADS)
    score = loyo.selection_score(skill)
    sel = loyo.select(score, ['good', 'other'])
    assert sel.global_choice == 'good'
    assert sel.per_basin.to_dict() == {'b1': 'good', 'b2': 'good', 'b3': 'other'}


def test_loyo_basins_drops_short_and_zero_variance(sums: pd.DataFrame) -> None:
    da_cfgs = ['good', 'other']
    assert loyo.loyo_basins(sums, da_cfgs) == list(BASINS)

    # Drop basin with < MIN_DAYS_PER_YEAR in one year
    short = sums.copy()
    mask_n = (
        (short[config.BASIN] == 'b2')
        & (short[config.YEAR] == config.YEARS[1])
        & (short[config.LEAD] == 1)
        & (short[config.CONFIG] == 'other')
    )
    short.loc[mask_n, 'n'] = config.MIN_DAYS_PER_YEAR - 1
    assert loyo.loyo_basins(short, da_cfgs) == ['b1', 'b3']

    # Drop basin with zero observed variance in one 3-year calibration fold
    flat = sums.copy()
    mask_z = (flat[config.BASIN] == 'b3') & (flat[config.YEAR] != config.YEARS[-1])
    flat.loc[mask_z, 'so'] = 0.0
    flat.loc[mask_z, 'soo'] = 0.0
    flat.loc[mask_z, 'sos'] = 0.0
    assert loyo.loyo_basins(flat, da_cfgs) == ['b1', 'b2']


def test_kge_and_wilcoxon(sums: pd.DataFrame) -> None:
    kge = loyo.kge_table(sums)
    assert kge['kge_prime_red'].notna().all()
    assert kge['kge_prime_red'].median() > 0

    sk = loyo.skill_table(sums)
    w = loyo.paired_wilcoxon_table(
        sk, {'All': set(BASINS)}, (('good', 'Baseline'), ('good', 'other')), leads=(1, 7)
    )
    assert len(w) == 4
    assert w['p_value'].notna().all()
