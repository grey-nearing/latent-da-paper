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

"""Skill metrics computed from sufficient statistics.

Every metric of the paper is a function of six per-series sums over the
valid (finite obs and sim) days: ``n``, ``so = Σ obs``, ``soo = Σ obs²``,
``ss = Σ sim``, ``sss = Σ sim²`` and ``sos = Σ obs·sim``. Because sums are
additive, the metric over any set of years (a leave-one-year-out stitch,
the full period) follows by adding the per-year sums first.

Definitions
-----------
* ``NSE = 1 - SSE / SST`` with ``SSE = Σ(sim - obs)²`` and
  ``SST = Σ(obs - mean(obs))²``; undefined (NaN) when ``n`` is below
  :data:`da_paper.config.MIN_VALID_DAYS` or ``SST`` is not positive.
* Skill score ``SS = 1 - (1 - NSE) / (1 - NSE_ref)``: the fractional
  reduction of the error ``1 - NSE`` relative to the reference.
* Modified Kling-Gupta efficiency (Kling et al., 2012)
  ``KGE' = 1 - sqrt((r - 1)² + (γ - 1)² + (β - 1)²)`` with Pearson ``r``,
  bias ratio ``β = mean(sim) / mean(obs)`` and variability ratio
  ``γ = CV(sim) / CV(obs) = α / β`` where ``α = σ_sim / σ_obs``.
* Error reduction of a component ``x`` with optimum 1:
  ``1 - |x - 1| / |x_ref - 1|``.
"""

import numpy as np
import pandas as pd

from da_paper import config

#: Denominators smaller than this are treated as zero.
_EPS = 1e-9


def sums_from_series(obs: np.ndarray, sim: np.ndarray) -> dict[str, float]:
    """Compute the sufficient statistics of one (obs, sim) pair of series.

    Parameters
    ----------
    obs, sim : np.ndarray
        Same-length arrays; pairs with a non-finite value are dropped.

    Returns
    -------
    dict[str, float]
        Keys :data:`da_paper.config.SUM_COLUMNS`.
    """
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    valid = np.isfinite(obs) & np.isfinite(sim)
    o, s = obs[valid], sim[valid]
    return {
        'n': int(valid.sum()),
        'so': float(o.sum()),
        'soo': float((o * o).sum()),
        'ss': float(s.sum()),
        'sss': float((s * s).sum()),
        'sos': float((o * s).sum()),
    }


def ar1_post_process(
    sim: np.ndarray, obs: np.ndarray, kappa: float
) -> np.ndarray:
    """Apply the AR(1) error post-processing benchmark to baseline forecasts.

    For a forecast issued on day ``T`` with nowcast error
    ``e_T = q_obs(T) - q_base(T, t+0)`` (zero if the observation is
    missing), the corrected forecast at lead ``L >= 1`` is
    ``max(0, q_base(T, L) + kappa**L * e_T)``.

    Parameters
    ----------
    sim : np.ndarray
        Baseline forecasts ``(days, 8)`` for time steps 0-7.
    obs : np.ndarray
        Observations ``(days, 8)`` aligned with ``sim``.
    kappa : float
        Persistence coefficient.

    Returns
    -------
    np.ndarray
        Corrected forecasts, same shape; time step 0 unchanged.
    """
    error = np.nan_to_num(obs[:, 0] - sim[:, 0], nan=0.0)
    out = np.array(sim, dtype=float, copy=True)
    for lead in range(1, sim.shape[1]):
        corrected = sim[:, lead] + kappa**lead * error
        out[:, lead] = np.where(
            np.isnan(corrected), sim[:, lead], np.maximum(0.0, corrected)
        )
    return out


def nse(obs: np.ndarray, sim: np.ndarray) -> float:
    """Compute the Nash-Sutcliffe efficiency of one pair of series directly."""
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    valid = np.isfinite(obs) & np.isfinite(sim)
    o, s = obs[valid], sim[valid]
    sst = float(((o - o.mean()) ** 2).sum()) if len(o) else 0.0
    if len(o) < config.MIN_VALID_DAYS or sst <= 0:
        return float('nan')
    return 1.0 - float(((s - o) ** 2).sum()) / sst


def nse_from_sums(sums: pd.DataFrame) -> np.ndarray:
    """Compute the NSE for every row of a frame of sums."""
    n, so, soo, _, sss, sos = (
        sums[c].to_numpy(dtype=float) for c in config.SUM_COLUMNS
    )
    with np.errstate(all='ignore'):
        sst = soo - so * so / np.maximum(n, 1)
        sse = soo + sss - 2 * sos
        ok = (n >= config.MIN_VALID_DAYS) & (sst > 0)
        return np.where(ok, 1 - sse / sst, np.nan)


def skill_score(value: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Compute the skill score ``1 - (1 - value) / (1 - reference)``."""
    value = np.asarray(value, dtype=float)
    reference = np.asarray(reference, dtype=float)
    den = 1 - reference
    with np.errstate(all='ignore'):
        return np.where(np.abs(den) > _EPS, 1 - (1 - value) / den, np.nan)


def error_reduction(value: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Compute the reduction of ``|x - 1|`` relative to the reference."""
    err = np.abs(np.asarray(value, dtype=float) - 1)
    err_ref = np.abs(np.asarray(reference, dtype=float) - 1)
    with np.errstate(all='ignore'):
        return np.where(err_ref > _EPS, 1 - err / err_ref, np.nan)


def kge_components_from_sums(sums: pd.DataFrame) -> pd.DataFrame:
    """Compute KGE' and its components for every row of a sums frame.

    Parameters
    ----------
    sums : pd.DataFrame
        Any frame with the columns :data:`config.SUM_COLUMNS`.

    Returns
    -------
    pd.DataFrame
        Columns ``r``, ``alpha``, ``beta``, ``gamma``, ``kge_prime`` (NaN
        where ``n`` is too small or a variance or mean is zero), indexed
        like ``sums``.
    """
    n, so, soo, ss, sss, sos = (
        sums[c].to_numpy(dtype=float) for c in config.SUM_COLUMNS
    )
    with np.errstate(all='ignore'):
        n_safe = np.maximum(n, 1)
        mean_o, mean_s = so / n_safe, ss / n_safe
        var_o = soo / n_safe - mean_o**2
        var_s = sss / n_safe - mean_s**2
        cov = sos / n_safe - mean_o * mean_s
        ok = (n >= config.MIN_VALID_DAYS) & (var_o > 0) & (var_s > 0)
        ok &= (np.abs(mean_o) > _EPS) & (np.abs(mean_s) > _EPS)
        r = cov / np.sqrt(np.maximum(var_o, 0) * np.maximum(var_s, 0))
        alpha = np.sqrt(np.maximum(var_s, 0) / np.maximum(var_o, _EPS))
        beta = mean_s / mean_o
        gamma = alpha / beta
        kge_prime = 1 - np.sqrt(
            (r - 1) ** 2 + (gamma - 1) ** 2 + (beta - 1) ** 2
        )
    out = pd.DataFrame(
        {
            'r': r,
            'alpha': alpha,
            'beta': beta,
            'gamma': gamma,
            'kge_prime': kge_prime,
        },
        index=sums.index,
    )
    return out.where(pd.Series(ok, index=sums.index), np.nan, axis=0)
