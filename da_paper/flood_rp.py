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

"""Flood return-period verification and paired bootstrap tests (Appendix D).

Computes all Appendix D tables (D1-D6) and Figure D1 statistics directly
from the compact Zenodo-released per-basin counts and FHV array
(``precomputed/flood_rp_basin_stats.npz``), with zero hardcoded numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from da_paper import config


def summarize_4(counts: np.ndarray) -> dict[str, float]:
    """Compute aggregate Recall, Precision, FAR, F1, CSI, and frequency bias."""
    s = counts.sum(axis=0).astype(np.float64)
    rec = s[0] / s[1] if s[1] > 0 else np.nan
    prec = s[2] / s[3] if s[3] > 0 else np.nan
    f1 = 2.0 * rec * prec / (rec + prec) if (rec + prec) > 0 else np.nan
    csi = (
        1.0 / (1.0 / rec + 1.0 / prec - 1.0)
        if (rec > 0 and prec > 0)
        else np.nan
    )
    fb = s[3] / s[1] if s[1] > 0 else np.nan
    return {
        'n_obs': int(s[1]),
        'n_pred': int(s[3]),
        'recall': float(rec),
        'precision': float(prec),
        'far': float(1.0 - prec) if np.isfinite(prec) else np.nan,
        'f1': float(f1),
        'csi': float(csi),
        'freq_bias': float(fb),
    }


def summarize_phase_4(tp_fn_fp_tn: np.ndarray) -> dict[str, float]:
    """Compute exact-day POD, Precision, FAR, and CSI from (TP, FN, FP, TN)."""
    s = tp_fn_fp_tn.sum(axis=0).astype(np.float64)
    tp, fn, fp = s[0], s[1], s[2]
    pod = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    csi = tp / (tp + fn + fp) if (tp + fn + fp) > 0 else np.nan
    return {
        'pod': float(pod),
        'precision': float(prec),
        'far': float(1.0 - prec) if np.isfinite(prec) else np.nan,
        'csi': float(csi),
    }


def paired_bootstrap_f1(
    counts_a: np.ndarray,
    counts_b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, float]:
    """Paired basin-cluster bootstrap for F1, Recall, and Precision differences."""
    act = (counts_a.sum(axis=1) > 0) | (counts_b.sum(axis=1) > 0)
    a = counts_a[act].astype(np.float64)
    b = counts_b[act].astype(np.float64)
    n = len(a)
    sa = summarize_4(a)
    sb = summarize_4(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = np.empty(n_boot, dtype=np.float64)
    for i0 in range(0, n_boot, 250):
        i1 = min(n_boot, i0 + 250)
        ta = a[idx[i0:i1]].sum(axis=1)
        tb = b[idx[i0:i1]].sum(axis=1)
        ra = ta[:, 0] / np.maximum(ta[:, 1], 1e-12)
        pa = ta[:, 2] / np.maximum(ta[:, 3], 1e-12)
        fa = 2.0 * ra * pa / np.maximum(ra + pa, 1e-12)
        rb = tb[:, 0] / np.maximum(tb[:, 1], 1e-12)
        pb = tb[:, 2] / np.maximum(tb[:, 3], 1e-12)
        fb = 2.0 * rb * pb / np.maximum(rb + pb, 1e-12)
        diffs[i0:i1] = fa - fb
    lo, hi = (
        float(np.nanpercentile(diffs, 2.5)),
        float(np.nanpercentile(diffs, 97.5)),
    )
    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    return {
        'n': int(n),
        'd_recall': float(sa['recall'] - sb['recall']),
        'd_precision': float(sa['precision'] - sb['precision']),
        'd_f1': float(sa['f1'] - sb['f1']),
        'ci_low': lo,
        'ci_high': hi,
        'p_two': float(min(1.0, 2.0 * min(p_le, p_ge))),
    }


def bootstrap_f1_ci(
    counts: np.ndarray, *, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float]:
    """95% basin-cluster bootstrap confidence interval for F1."""
    act = counts[counts.sum(axis=1) > 0].astype(np.float64)
    n = len(act)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    f1s = np.empty(n_boot, dtype=np.float64)
    for i0 in range(0, n_boot, 250):
        i1 = min(n_boot, i0 + 250)
        tot = act[idx[i0:i1]].sum(axis=1)
        r = tot[:, 0] / np.maximum(tot[:, 1], 1e-12)
        p = tot[:, 2] / np.maximum(tot[:, 3], 1e-12)
        f1s[i0:i1] = 2.0 * r * p / np.maximum(r + p, 1e-12)
    return float(np.nanpercentile(f1s, 2.5)), float(np.nanpercentile(f1s, 97.5))


def compute_all_tables(rp_stats: dict[str, np.ndarray]) -> dict[str, object]:
    """Compute Tables D1-D6 and Appendix D metadata from ``flood_rp_basin_stats.npz``."""
    models = [str(m) for m in rp_stats['models']]
    m_idx = {m: i for i, m in enumerate(models)}
    rps = [float(r) for r in rp_stats['rps']]
    windows = [int(w) for w in rp_stats['windows']]
    w2 = windows.index(2)
    w0 = windows.index(0)

    qc10 = rp_stats['qc10'].astype(bool)
    qc20 = rp_stats['qc20'].astype(bool)
    is_gauged = rp_stats['is_gauged'].astype(bool)
    n_yrs = rp_stats['n_complete_years']

    f1 = rp_stats['f1'][qc10]  # (N_qc10, M, R, W, 4)
    f2 = rp_stats['f2'][qc10]  # (N_qc10, M, 7, R, W, 4)
    f2c = rp_stats['f2_causal'][qc10]  # (N_qc10, M, 7, R, 2)
    phase = rp_stats['phase'][qc10]  # (N_qc10, M, 7, R, 8)
    fhv = rp_stats['fhv'][qc10]  # (N_qc10, M, 7)

    meta = {
        'n_qc10': int(qc10.sum()),
        'n_qc10_gauged': int((qc10 & is_gauged).sum()),
        'n_qc10_ungauged': int((qc10 & (~is_gauged)).sum()),
        'n_qc20': int(qc20.sum()),
        'median_hist_years_qc10': float(np.median(n_yrs[qc10])),
    }

    # Table D1: Strictly causal 7-day horizon event detection across all 7 models and 4 RPs
    def _disp(m: str) -> str:
        return 'Model without assimilation' if m == 'Baseline' else m

    d1_rows = []
    for r_i, rp in enumerate(rps):
        for m_name in models:
            s = summarize_4(f1[:, m_idx[m_name], r_i, w2, :])
            d1_rows.append(
                {
                    'return_period_yr': int(rp),
                    'method': _disp(m_name),
                    **s,
                }
            )
    table_d1 = pd.DataFrame(d1_rows)

    # Table D2: Strictly causal lead-resolved upward-crossing F1 across t+1..t+7
    d2_rows = []
    for r_i, rp in enumerate(rps):
        for m_name in models:
            row = {'return_period_yr': int(rp), 'method': _disp(m_name)}
            for l_i in range(7):
                row[f't+{l_i + 1}'] = summarize_4(
                    f2[:, m_idx[m_name], l_i, r_i, w2, :]
                )['f1']
            d2_rows.append(row)
    table_d2 = pd.DataFrame(d2_rows)

    # Table D3: Strictly causal 5-year decomposition (Recall, Precision, CSI)
    r5 = rps.index(5.0)
    d3_rows = []
    for metric_key in ('Recall', 'Precision', 'CSI'):
        for m_name in models:
            row = {'metric': metric_key, 'method': _disp(m_name)}
            for l_i in range(7):
                s = summarize_4(f2[:, m_idx[m_name], l_i, r5, w2, :])
                if metric_key == 'Recall':
                    row[f't+{l_i + 1}'] = s['recall']
                elif metric_key == 'Precision':
                    row[f't+{l_i + 1}'] = s['precision']
                else:
                    row[f't+{l_i + 1}'] = s['csi']
            d3_rows.append(row)
    table_d3 = pd.DataFrame(d3_rows)

    # Table D4: Exact-day exceedance & issue-date state decomposition (5-yr, t+1, t+3, t+7)
    d4_rows = []
    for lead in (1, 3, 7):
        l_i = lead - 1
        for m_name in models:
            ph = phase[:, m_idx[m_name], l_i, r5, :]
            pre = summarize_phase_4(ph[:, 0:4])
            ong = summarize_phase_4(ph[:, 4:8])
            all_d = summarize_phase_4(ph[:, 0:4] + ph[:, 4:8])
            d4_rows.append(
                {
                    'rp_yr': 5,
                    'lead': lead,
                    'method': _disp(m_name),
                    'all_pod': all_d['pod'],
                    'all_prec': all_d['precision'],
                    'all_far': all_d['far'],
                    'all_csi': all_d['csi'],
                    'pre_pod': pre['pod'],
                    'pre_far': pre['far'],
                    'pre_csi': pre['csi'],
                    'ong_pod': ong['pod'],
                    'ong_far': ong['far'],
                }
            )
    table_d4 = pd.DataFrame(d4_rows)

    # Table D5: Signed FHV and |FHV| + paired Wilcoxon tests on |FHV|
    d5_rows = []
    for kind in ('Median signed FHV (%)', 'Median |FHV| (%)'):
        for m_name in models:
            row = {'metric': kind, 'method': _disp(m_name)}
            for l_i in range(7):
                vals = fhv[:, m_idx[m_name], l_i]
                vals = vals[np.isfinite(vals)]
                row[f't+{l_i + 1}'] = (
                    float(np.median(vals))
                    if 'signed' in kind
                    else float(np.median(np.abs(vals)))
                )
            d5_rows.append(row)
    table_d5 = pd.DataFrame(d5_rows)

    fhv_iqr = {}
    for m_name in ('Baseline', config.GLOBAL_DA, config.GLOBAL_DA_SPLIT):
        fhv_iqr[_disp(m_name)] = {}
        for lead in (1, 7):
            v = np.abs(fhv[:, m_idx[m_name], lead - 1])
            v = v[np.isfinite(v)]
            fhv_iqr[_disp(m_name)][f't+{lead}'] = (
                float(np.quantile(v, 0.25)),
                float(np.quantile(v, 0.75)),
            )

    fhv_wilc_rows = []
    for m_a, m_b in (
        (config.GLOBAL_DA, 'Baseline'),
        (config.GLOBAL_DA_SPLIT, 'Baseline'),
        (config.GLOBAL_DA, config.GLOBAL_PP),
        (config.GLOBAL_DA_SPLIT, config.GLOBAL_PP),
        (config.PER_BASIN_DA, config.PER_BASIN_PP),
    ):
        for lead in (1, 3, 7):
            va = np.abs(fhv[:, m_idx[m_a], lead - 1])
            vb = np.abs(fhv[:, m_idx[m_b], lead - 1])
            ok = np.isfinite(va) & np.isfinite(vb)
            diff = va[ok] - vb[ok]  # negative = lower |FHV| = better
            res = stats.wilcoxon(diff, zero_method='wilcox', alternative='two-sided')
            fhv_wilc_rows.append(
                {
                    'comparison': f'{_disp(m_a)} vs. {_disp(m_b)}',
                    'lead': lead,
                    'n': int(ok.sum()),
                    'median_abs_a': float(np.median(va[ok])),
                    'median_abs_b': float(np.median(vb[ok])),
                    'median_diff': float(np.median(diff)),
                    'wilcoxon_W': float(res.statistic),
                    'p_value': float(res.pvalue),
                }
            )
    table_d5_wilcoxon = pd.DataFrame(fhv_wilc_rows)

    # Table D6: Paired basin-cluster bootstrap (2,000 resamples)
    boot_specs = [
        (config.GLOBAL_DA, 'Baseline', '7-day horizon', (2.0, 5.0, 10.0, 25.0)),
        (config.GLOBAL_DA_SPLIT, 'Baseline', '7-day horizon', (2.0, 5.0, 10.0, 25.0)),
        (config.GLOBAL_DA, config.GLOBAL_PP, '7-day horizon', (2.0, 5.0, 10.0, 25.0)),
        (config.GLOBAL_DA_SPLIT, config.GLOBAL_PP, '7-day horizon', (2.0, 5.0, 10.0, 25.0)),
        (config.PER_BASIN_DA, config.PER_BASIN_PP, '7-day horizon', (2.0, 5.0, 10.0, 25.0)),
        (config.GLOBAL_DA_SPLIT, config.GLOBAL_DA, '7-day horizon', (2.0, 5.0, 10.0, 25.0)),
        (config.GLOBAL_DA, config.GLOBAL_PP, 't+3', (5.0, 10.0)),
        (config.GLOBAL_DA_SPLIT, config.GLOBAL_PP, 't+3', (5.0, 10.0)),
        (config.GLOBAL_DA, config.GLOBAL_PP, 't+7', (5.0, 10.0)),
        (config.GLOBAL_DA_SPLIT, config.GLOBAL_PP, 't+7', (5.0, 10.0)),
    ]
    d6_rows = []
    for m_a, m_b, horizon, rp_list in boot_specs:
        for rp in rp_list:
            r_i = rps.index(rp)
            if horizon == '7-day horizon':
                ca = f1[:, m_idx[m_a], r_i, w2, :]
                cb = f1[:, m_idx[m_b], r_i, w2, :]
            else:
                l_i = int(horizon.replace('t+', '')) - 1
                ca = f2[:, m_idx[m_a], l_i, r_i, w2, :]
                cb = f2[:, m_idx[m_b], l_i, r_i, w2, :]
            res = paired_bootstrap_f1(ca, cb, n_boot=2000, seed=12345)
            d6_rows.append(
                {
                    'comparison': f'{_disp(m_a)} vs. {_disp(m_b)}',
                    'horizon': horizon,
                    'return_period_yr': int(rp),
                    **res,
                }
            )
    table_d6 = pd.DataFrame(d6_rows)

    # Sensitivity checks (ungauged-only, >= 20 yr, exact-day +/-0d)
    sens = {}
    for label, mask, w_use in (
        ('ungauged_qc10_5yr_w2', qc10 & (~is_gauged), w2),
        ('qc20_5yr_w2', qc20, w2),
        ('qc10_5yr_w0', qc10, w0),
    ):
        sub_f1 = rp_stats['f1'][mask]
        sens[label] = {
            'n_gauges': int(mask.sum()),
            'f1': {
                _disp(m_name): round(summarize_4(sub_f1[:, m_idx[m_name], r5, w_use, :])['f1'], 3)
                for m_name in ('Baseline', config.GLOBAL_DA, config.GLOBAL_DA_SPLIT, config.GLOBAL_PP, config.PER_BASIN_DA)
            },
        }

    return {
        'meta': meta,
        'table_d1': table_d1,
        'table_d2': table_d2,
        'table_d3': table_d3,
        'table_d4': table_d4,
        'table_d5': table_d5,
        'table_d5_wilcoxon': table_d5_wilcoxon,
        'fhv_iqr': fhv_iqr,
        'table_d6': table_d6,
        'sensitivity': sens,
    }
