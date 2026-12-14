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

"""Metric identities: sums reproduce the direct series computations."""

import numpy as np
import pandas as pd
import pytest

from da_paper import config, metrics


@pytest.fixture
def series() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    obs = np.exp(rng.normal(size=400))
    sim = 0.8 * obs + rng.normal(scale=0.3, size=400) + 0.1
    obs[[5, 50, 300]] = np.nan
    sim[[7, 50]] = np.nan
    return obs, sim


def test_nse_from_sums_matches_direct(series):
    obs, sim = series
    sums = pd.DataFrame([metrics.sums_from_series(obs, sim)])
    assert metrics.nse_from_sums(sums)[0] == pytest.approx(
        metrics.nse(obs, sim)
    )


def test_sums_are_additive(series):
    obs, sim = series
    half = len(obs) // 2
    parts = pd.DataFrame(
        [
            metrics.sums_from_series(obs[:half], sim[:half]),
            metrics.sums_from_series(obs[half:], sim[half:]),
        ]
    )
    total = parts.sum().to_frame().T
    assert metrics.nse_from_sums(total)[0] == pytest.approx(
        metrics.nse(obs, sim)
    )


def test_nse_undefined_for_small_or_constant_series():
    short = pd.DataFrame([metrics.sums_from_series(np.ones(5), np.ones(5))])
    assert np.isnan(metrics.nse_from_sums(short)[0])
    constant = pd.DataFrame(
        [metrics.sums_from_series(np.ones(50), np.arange(50.0))]
    )
    assert np.isnan(metrics.nse_from_sums(constant)[0])
    assert short['n'][0] < config.MIN_VALID_DAYS


def test_skill_score_identities():
    assert metrics.skill_score(0.5, 0.5) == pytest.approx(0.0)
    assert metrics.skill_score(1.0, 0.5) == pytest.approx(1.0)
    assert metrics.skill_score(0.0, 0.5) == pytest.approx(-1.0)
    assert np.isnan(metrics.skill_score(0.5, 1.0))


def test_error_reduction():
    assert metrics.error_reduction(1.0, 0.5) == pytest.approx(1.0)
    assert metrics.error_reduction(0.75, 0.5) == pytest.approx(0.5)
    assert metrics.error_reduction(1.5, 0.5) == pytest.approx(0.0)
    assert np.isnan(metrics.error_reduction(0.9, 1.0))


def test_kge_components_match_direct(series):
    obs, sim = series
    valid = np.isfinite(obs) & np.isfinite(sim)
    o, s = obs[valid], sim[valid]
    r = np.corrcoef(o, s)[0, 1]
    alpha = s.std() / o.std()
    beta = s.mean() / o.mean()
    gamma = (s.std() / s.mean()) / (o.std() / o.mean())
    sums = pd.DataFrame([metrics.sums_from_series(obs, sim)])
    comps = metrics.kge_components_from_sums(sums).iloc[0]
    assert comps['r'] == pytest.approx(r)
    assert comps['alpha'] == pytest.approx(alpha)
    assert comps['beta'] == pytest.approx(beta)
    assert comps['gamma'] == pytest.approx(gamma)
    expected = 1 - np.sqrt((r - 1) ** 2 + (gamma - 1) ** 2 + (beta - 1) ** 2)
    assert comps['kge_prime'] == pytest.approx(expected)


def test_perfect_forecast_has_perfect_scores():
    obs = np.arange(1.0, 51.0)
    sums = pd.DataFrame([metrics.sums_from_series(obs, obs)])
    assert metrics.nse_from_sums(sums)[0] == pytest.approx(1.0)
    comps = metrics.kge_components_from_sums(sums).iloc[0]
    assert comps[
        ['r', 'alpha', 'beta', 'gamma', 'kge_prime']
    ].to_numpy() == pytest.approx(1.0)
