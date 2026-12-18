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

"""Hyperparameter selection, 4-fold LOYO protocol, and continuous statistics.

Implements the strictly post-2018 (2019-2022) 4-fold leave-one-year-out
evaluation protocol:

* Algorithmically filters to gauges with >= 30 valid days per year AND
  finite non-zero observed streamflow variance across the full 2019-2022
  window and every 3-year LOYO calibration fold (yielding N = 4,499
  gauges: 3,094 gauged, 1,405 ungauged).
* Selects and stitches ``Global DA``, ``Global DA (gauged/ungauged)``,
  ``Per-basin DA``, ``Oracle DA``, window-length subsets
  ``w in {7, 14, 30, 90}`` (overall and gauged/ungauged), and
  AR(30) / AR(p) post-processing benchmarks.
* Computes cross-basin summaries, KGE' component decompositions, marginal
  112-setting sensitivities, and paired Wilcoxon signed-rank tests.
"""

from __future__ import annotations

import dataclasses
import logging

import numpy as np
import pandas as pd
from scipy import stats

from da_paper import config, metrics, names

LOGGER = logging.getLogger(__name__)

SCORE = 'score'
_KEYS = [config.BASIN, config.CONFIG, config.LEAD]


def skill_table(sums: pd.DataFrame) -> pd.DataFrame:
    """Compute NSE and SSNSE per basin, setting, and lead time."""
    total = sums.groupby(_KEYS, as_index=False, observed=True, sort=True)[
        list(config.SUM_COLUMNS)
    ].sum()
    total[config.NSE] = metrics.nse_from_sums(total)
    is_base = total[config.CONFIG] == config.BASELINE
    base = total.loc[is_base, [config.BASIN, config.LEAD, config.NSE]]
    base = base.rename(columns={config.NSE: config.NSE_BASE})
    out = total.loc[~is_base, [*_KEYS, config.NSE]].merge(
        base, on=[config.BASIN, config.LEAD], how='left'
    )
    out[config.SKILL] = metrics.skill_score(
        out[config.NSE], out[config.NSE_BASE]
    )
    return out


def selection_score(skill: pd.DataFrame) -> pd.DataFrame:
    """Average SSNSE over leads 4-7 per basin and setting."""
    sel = skill[skill[config.LEAD].isin(config.SELECTION_LEADS)]
    agg = sel.groupby([config.BASIN, config.CONFIG], observed=True)[
        config.SKILL
    ].agg(['mean', 'count'])
    agg = agg[agg['count'] == len(config.SELECTION_LEADS)]
    return agg['mean'].rename(SCORE).reset_index()


@dataclasses.dataclass(frozen=True)
class Selection:
    """Outcome of selecting from one pool on a set of calibration years."""

    global_choice: str
    per_basin: pd.Series
    ranking: pd.Series


def select(score: pd.DataFrame, pool: list[str]) -> Selection:
    """Apply global (max median) and per-basin (argmax) rules to one pool."""
    sc = score[score[config.CONFIG].isin(pool)]
    n_configs = sc.groupby(config.BASIN, observed=True)[config.CONFIG].nunique()
    complete = n_configs.index[n_configs == len(pool)]
    ranking = (
        sc[sc[config.BASIN].isin(complete)]
        .groupby(config.CONFIG, observed=True)[SCORE]
        .median()
        .sort_values(ascending=False, kind='stable')
    )
    best_rows = sc.loc[sc.groupby(config.BASIN, observed=True)[SCORE].idxmax()]
    per_basin = best_rows.set_index(config.BASIN)[config.CONFIG]
    return Selection(str(ranking.index[0]), per_basin, ranking)


def loyo_basins(sums: pd.DataFrame, da_configs: list[str]) -> list[str]:
    """Algorithmically derive the exact gauge set with defined scores everywhere.

    Requires:
    1. >= ``MIN_DAYS_PER_YEAR`` valid days at t+1 in every evaluation year
       for baseline and all 112 DA settings;
    2. Finite non-zero observed variance (defined 4-7d selection score for
       all 112 DA settings) over the full 4-year period AND every 3-year
       LOYO calibration fold.
    """
    required_cfgs = [config.BASELINE, *da_configs]
    lead1 = sums[
        (sums[config.LEAD] == 1)
        & (sums['n'] >= config.MIN_DAYS_PER_YEAR)
        & sums[config.CONFIG].isin(required_cfgs)
    ]
    counts = lead1.groupby(config.BASIN, observed=True).size()
    avail = set(
        counts.index[counts == len(config.YEARS) * len(required_cfgs)].astype(
            str
        )
    )

    sub = sums[sums[config.BASIN].isin(avail)]
    full_sc = selection_score(skill_table(sub))
    n_full = full_sc.groupby(config.BASIN, observed=True)[config.CONFIG].nunique()
    ok = set(n_full.index[n_full == len(da_configs)].astype(str))

    for year in config.YEARS:
        tr_sc = selection_score(skill_table(sub[sub[config.YEAR] != year]))
        nf = tr_sc.groupby(config.BASIN, observed=True)[config.CONFIG].nunique()
        ok &= set(nf.index[nf == len(da_configs)].astype(str))

    dropped = sorted(avail - ok)
    LOGGER.info(
        'Derived %d gauges with defined scores across all folds (dropped %d: %s)',
        len(ok),
        len(dropped),
        dropped,
    )
    return sorted(ok)


def relabel(
    sums: pd.DataFrame, choice: str | pd.Series, name: str
) -> pd.DataFrame:
    """Select rows following ``choice`` and rename ``config`` to ``name``."""
    if isinstance(choice, str):
        picked = sums[sums[config.CONFIG] == choice]
    else:
        wanted = (
            choice.rename('_choice').rename_axis(config.BASIN).reset_index()
        )
        merged = sums.merge(wanted, on=config.BASIN, how='inner')
        picked = merged[merged[config.CONFIG] == merged['_choice']].drop(
            columns='_choice'
        )
    picked = picked.copy()
    picked[config.CONFIG] = name
    return picked


def fold_scores(sums: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Compute 3-year calibration selection scores for every held-out year."""
    scores = {}
    for year in config.YEARS:
        LOGGER.info('Scoring 3-year calibration fold (held-out year %d)', year)
        train = sums[sums[config.YEAR] != year]
        scores[year] = selection_score(skill_table(train))
    return scores


def _choices_frame(
    per_basin: pd.Series, method: str, year: int | None
) -> pd.DataFrame:
    out = (
        per_basin.rename(config.CONFIG).rename_axis(config.BASIN).reset_index()
    )
    out.insert(0, 'method', method)
    out.insert(1, config.YEAR, pd.array([year] * len(out), dtype='Int64'))
    return out


@dataclasses.dataclass(frozen=True)
class Protocol:
    """All derived outputs of the 4-fold LOYO protocol on N = 4,499 gauges."""

    basins: list[str]
    metadata: pd.DataFrame
    sums: pd.DataFrame
    skill: pd.DataFrame
    arp_skill: pd.DataFrame
    in_sample_skill: pd.DataFrame
    folds: pd.DataFrame
    choices: pd.DataFrame
    in_sample: pd.DataFrame


def run_protocol(
    da_sums: pd.DataFrame,
    arp_sums: pd.DataFrame,
    metadata: pd.DataFrame,
) -> Protocol:
    """Run the complete 4-fold LOYO protocol on N = 4,499 gauges (2019-2022)."""
    da_pool = names.all_da_configs()
    basins = loyo_basins(da_sums, da_pool)
    meta = (
        metadata[metadata[config.BASIN].isin(basins)]
        .sort_values(config.BASIN)
        .reset_index(drop=True)
    )
    gauged_set = set(meta.loc[meta['is_gauged'], config.BASIN])
    ungauged_set = set(meta.loc[~meta['is_gauged'], config.BASIN])
    LOGGER.info(
        'Final gauge split: total=%d, gauged=%d, ungauged=%d',
        len(basins),
        len(gauged_set),
        len(ungauged_set),
    )

    sums = da_sums[da_sums[config.BASIN].isin(basins)].copy()
    scores = fold_scores(sums)
    LOGGER.info('Scoring full 2019-2022 period (Oracle DA & Pareto sweep)')
    in_sample_skill = skill_table(sums)
    full_score = selection_score(in_sample_skill)

    stitched_parts = [sums[sums[config.CONFIG] == config.BASELINE]]
    fold_rows = []
    choice_parts = []
    in_sample_rows = []

    def _record_fold(method: str, yr: int, sel: Selection) -> None:
        fold_rows.append(
            {
                'method': method,
                'held_out_year': yr,
                'global_choice': sel.global_choice,
                'train_median_score_pct': 100.0 * float(sel.ranking.iloc[0]),
                'runner_up': str(sel.ranking.index[1]),
                'runner_up_median_score_pct': 100.0 * float(sel.ranking.iloc[1]),
            }
        )

    def _record_in_sample(method: str, sel: Selection) -> None:
        in_sample_rows.append(
            {
                'method': method,
                'global_choice': sel.global_choice,
                'median_score_pct': 100.0 * float(sel.ranking.iloc[0]),
                'runner_up': str(sel.ranking.index[1]),
                'runner_up_median_score_pct': 100.0 * float(sel.ranking.iloc[1]),
            }
        )

    for yr in config.YEARS:
        held = sums[sums[config.YEAR] == yr]
        sc = scores[yr]
        sc_g = sc[sc[config.BASIN].isin(gauged_set)]
        sc_u = sc[sc[config.BASIN].isin(ungauged_set)]
        held_g = held[held[config.BASIN].isin(gauged_set)]
        held_u = held[held[config.BASIN].isin(ungauged_set)]

        # 1. Global DA + Per-basin DA across all 4,499 gauges
        sel_all = select(sc, da_pool)
        stitched_parts.append(relabel(held, sel_all.global_choice, config.GLOBAL_DA))
        stitched_parts.append(relabel(held, sel_all.per_basin, config.PER_BASIN_DA))
        _record_fold(config.GLOBAL_DA, yr, sel_all)
        choice_parts.append(_choices_frame(sel_all.per_basin, config.PER_BASIN_DA, yr))

        # 2. Global DA (gauged/ungauged)
        sel_g = select(sc_g, da_pool)
        sel_u = select(sc_u, da_pool)
        stitched_parts.append(
            relabel(held_g, sel_g.global_choice, config.GLOBAL_DA_SPLIT)
        )
        stitched_parts.append(
            relabel(held_u, sel_u.global_choice, config.GLOBAL_DA_SPLIT)
        )
        _record_fold('Global DA (gauged)', yr, sel_g)
        _record_fold('Global DA (ungauged)', yr, sel_u)

        # 3. Window-length subsets (overall and gauged/ungauged)
        for w in config.WINDOWS:
            w_pool = names.window_pool(w)
            sel_w = select(sc, w_pool)
            stitched_parts.append(
                relabel(held, sel_w.global_choice, config.window_method(w))
            )
            _record_fold(config.window_method(w), yr, sel_w)

            sel_wg = select(sc_g, w_pool)
            sel_wu = select(sc_u, w_pool)
            stitched_parts.append(
                relabel(
                    held_g, sel_wg.global_choice, config.window_method(w, split=True)
                )
            )
            stitched_parts.append(
                relabel(
                    held_u, sel_wu.global_choice, config.window_method(w, split=True)
                )
            )
            _record_fold(f'Global DA (gauged) w{w}', yr, sel_wg)
            _record_fold(f'Global DA (ungauged) w{w}', yr, sel_wu)

    # Oracle DA & full-period global choices (for Pareto stars)
    sel_ins_all = select(full_score, da_pool)
    sel_ins_g = select(full_score[full_score[config.BASIN].isin(gauged_set)], da_pool)
    sel_ins_u = select(full_score[full_score[config.BASIN].isin(ungauged_set)], da_pool)
    stitched_parts.append(relabel(sums, sel_ins_all.per_basin, config.ORACLE_DA))
    stitched_parts.append(
        relabel(sums, sel_ins_all.global_choice, config.IN_SAMPLE_GLOBAL_DA)
    )
    choice_parts.append(_choices_frame(sel_ins_all.per_basin, config.ORACLE_DA, None))
    _record_in_sample(config.GLOBAL_DA, sel_ins_all)
    _record_in_sample('Global DA (gauged)', sel_ins_g)
    _record_in_sample('Global DA (ungauged)', sel_ins_u)
    for w in config.WINDOWS:
        _record_in_sample(
            config.window_method(w), select(full_score, names.window_pool(w))
        )

    # Merge AR(30) post-processing into main method_sums + keep full AR(p) skill
    arp_sub = arp_sums[arp_sums[config.BASIN].isin(basins)].copy()
    for raw_name, method_name in config.AR30_TO_METHOD.items():
        part = arp_sub[arp_sub[config.CONFIG] == raw_name].copy()
        part[config.CONFIG] = method_name
        stitched_parts.append(part)

    method_sums = pd.concat(stitched_parts, ignore_index=True)
    method_skill = skill_table(method_sums)

    arp_with_base = pd.concat(
        [sums[sums[config.CONFIG] == config.BASELINE], arp_sub],
        ignore_index=True,
    )
    arp_skill = skill_table(arp_with_base)

    return Protocol(
        basins=basins,
        metadata=meta,
        sums=method_sums,
        skill=method_skill,
        arp_skill=arp_skill,
        in_sample_skill=in_sample_skill,
        folds=pd.DataFrame(fold_rows),
        choices=pd.concat(choice_parts, ignore_index=True),
        in_sample=pd.DataFrame(in_sample_rows),
    )


def summarise(
    skill: pd.DataFrame, basin_subset: set[str] | None = None
) -> pd.DataFrame:
    """Summarise SSNSE and NSE across basins per method and lead time."""
    sub = skill if basin_subset is None else skill[skill[config.BASIN].isin(basin_subset)]
    rows = []
    for (cid, lead), group in sub.groupby(
        [config.CONFIG, config.LEAD], observed=True, sort=False
    ):
        ss_pct = 100.0 * group[config.SKILL].dropna()
        q25 = float(ss_pct.quantile(0.25))
        q75 = float(ss_pct.quantile(0.75))
        rows.append(
            {
                config.CONFIG: cid,
                config.LEAD: int(lead),
                'n': int(len(ss_pct)),
                'median': float(ss_pct.median()),
                'q25': q25,
                'q75': q75,
                'iqr': q75 - q25,
                'p10': float(ss_pct.quantile(0.10)),
                'p90': float(ss_pct.quantile(0.90)),
                'pct_improved': float(100.0 * (ss_pct > 0).mean()),
                'pct_harmed': float(
                    100.0 * (ss_pct < config.HARM_THRESHOLD_PCT).mean()
                ),
                'median_nse': float(group[config.NSE].median()),
                'median_nse_base': float(group[config.NSE_BASE].median()),
                'iqr_nse_base': float(
                    group[config.NSE_BASE].quantile(0.75)
                    - group[config.NSE_BASE].quantile(0.25)
                ),
                'p10_nse_base': float(group[config.NSE_BASE].quantile(0.10)),
            }
        )
    return pd.DataFrame(rows)


def mean_over_leads(
    skill: pd.DataFrame, leads: tuple[int, ...]
) -> pd.DataFrame:
    sel = skill[skill[config.LEAD].isin(leads)]
    agg = sel.groupby([config.BASIN, config.CONFIG], observed=True)[
        config.SKILL
    ].agg(['mean', 'count'])
    agg = agg[agg['count'] == len(leads)]
    return agg['mean'].rename(config.SKILL).reset_index()


def risk_return_table(
    skill: pd.DataFrame, leads: tuple[int, ...]
) -> pd.DataFrame:
    per_basin = mean_over_leads(skill, leads)
    per_basin[config.SKILL] *= 100.0
    grouped = per_basin.groupby(config.CONFIG, observed=True)[config.SKILL]
    return pd.DataFrame(
        {'median': grouped.median(), 'p10': grouped.quantile(0.10)}
    )


def pareto_mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    better_or_equal = (x[None, :] >= x[:, None]) & (y[None, :] >= y[:, None])
    strictly_better = (x[None, :] > x[:, None]) | (y[None, :] > y[:, None])
    return ~(better_or_equal & strictly_better).any(axis=1)


def kge_table(sums: pd.DataFrame) -> pd.DataFrame:
    """Compute KGE' and component error reductions from sufficient statistics."""
    total = sums.groupby(_KEYS, as_index=False, observed=True, sort=True)[
        list(config.SUM_COLUMNS)
    ].sum()
    comps = metrics.kge_components_from_sums(total)
    total = pd.concat([total[_KEYS], comps], axis=1)
    is_base = total[config.CONFIG] == config.BASELINE
    base = total.loc[is_base].drop(columns=config.CONFIG)
    base = base.rename(columns={c: f'{c}_base' for c in comps.columns})
    out = total.loc[~is_base].merge(
        base, on=[config.BASIN, config.LEAD], how='left'
    )
    for name in ('r', 'gamma', 'beta'):
        out[f'{name}_red'] = metrics.error_reduction(
            out[name], out[f'{name}_base']
        )
    out['kge_prime_red'] = metrics.skill_score(
        out['kge_prime'], out['kge_prime_base']
    )
    return out


def paired_wilcoxon_table(
    skill: pd.DataFrame,
    subsets: dict[str, set[str]],
    comparisons: tuple[tuple[str, str], ...],
    leads: tuple[int, ...] = (1, 3, 7),
) -> pd.DataFrame:
    """Two-sided paired Wilcoxon signed-rank tests on per-basin SSNSE (%)."""
    rows = []
    for subset_name, bset in subsets.items():
        sub = skill[skill[config.BASIN].isin(bset)]
        for lead in leads:
            sl = sub[sub[config.LEAD] == lead]
            piv = sl.pivot(
                index=config.BASIN, columns=config.CONFIG, values=config.SKILL
            ) * 100.0
            for m_a, m_b in comparisons:
                if m_b == 'Baseline':
                    a = piv[m_a].dropna()
                    b = pd.Series(0.0, index=a.index)
                else:
                    pair = piv[[m_a, m_b]].dropna()
                    a, b = pair[m_a], pair[m_b]
                diff = (a - b).to_numpy(dtype=float)
                res = stats.wilcoxon(
                    diff, zero_method='wilcox', alternative='two-sided'
                )
                disp_b = 'Model without assimilation' if m_b == 'Baseline' else m_b
                rows.append(
                    {
                        'subset': subset_name,
                        'lead': int(lead),
                        'comparison': f'{m_a} vs. {disp_b}',
                        'method_a': m_a,
                        'method_b': disp_b,
                        'n': int(len(diff)),
                        'median_a_pct': float(np.median(a)),
                        'median_b_pct': float(np.median(b)),
                        'median_paired_diff_pp': float(np.median(diff)),
                        'pct_a_better': float(100.0 * np.mean(diff > 0)),
                        'wilcoxon_W': float(res.statistic),
                        'p_value': float(res.pvalue),
                    }
                )
    return pd.DataFrame(rows)
