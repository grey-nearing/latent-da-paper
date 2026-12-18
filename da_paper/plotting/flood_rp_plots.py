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

"""Appendix D flood return-period verification figure (Figure D1)."""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from da_paper import config, flood_rp
from da_paper.plotting import style

PLOT_MODELS = (
    'Baseline',
    config.GLOBAL_DA,
    config.GLOBAL_DA_SPLIT,
    config.PER_BASIN_DA,
    config.GLOBAL_PP,
    config.PER_BASIN_PP,
)

MARKERS = {
    'Baseline': 'o',
    config.GLOBAL_DA: 's',
    config.GLOBAL_DA_SPLIT: 'D',
    config.PER_BASIN_DA: '^',
    config.GLOBAL_PP: 'v',
    config.PER_BASIN_PP: 'P',
}


def plot_flood_return_periods(rp_stats: dict[str, np.ndarray]) -> plt.Figure:
    """Draw the 4-panel Appendix D flood verification figure on N = 4,230."""
    models = [str(m) for m in rp_stats['models']]
    m_idx = {m: i for i, m in enumerate(models)}
    rps = [float(r) for r in rp_stats['rps']]
    windows = [int(w) for w in rp_stats['windows']]
    w2 = windows.index(2)
    r5 = rps.index(5.0)
    qc10 = rp_stats['qc10'].astype(bool)
    is_gauged = rp_stats['is_gauged'].astype(bool)

    f1 = rp_stats['f1'][qc10]
    f2 = rp_stats['f2'][qc10]
    fhv = rp_stats['fhv'][qc10]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.93, bottom=0.13, wspace=0.22, hspace=0.34)

    # (a) Causal 7-day flood-onset F1 across return periods with 95% bootstrap CIs
    ax = axes[0, 0]
    x_rp = np.arange(len(rps))
    offsets = np.linspace(-0.24, 0.24, len(PLOT_MODELS))
    for off, m_name in zip(offsets, PLOT_MODELS, strict=True):
        vals, lo_e, hi_e = [], [], []
        for r_i in range(len(rps)):
            c = f1[:, m_idx[m_name], r_i, w2, :]
            val = flood_rp.summarize_4(c)['f1']
            lo, hi = flood_rp.bootstrap_f1_ci(c, n_boot=1000, seed=42 + r_i)
            vals.append(val)
            lo_e.append(max(0.0, val - lo))
            hi_e.append(max(0.0, hi - val))
        ax.errorbar(
            x_rp + off, vals, yerr=[lo_e, hi_e],
            fmt=MARKERS[m_name], color=style.COLOURS[m_name],
            markersize=6.0, capsize=2.5, lw=1.4, elinewidth=1.1,
        )
    ax.set_xticks(x_rp)
    ax.set_xticklabels([f'{int(r)}-yr' for r in rps])
    ax.set_ylabel('Threshold-crossing F1 score')
    ax.set_title(f'(a) 7-day horizon event F1 (N = {int(qc10.sum()):,})', loc='left', fontsize=11.8)
    ax.set_ylim(0.0, 0.52)
    ax.grid(visible=True, linestyle='--', alpha=0.4)

    # (b) 5-year flood-onset F1 across lead times t+1..t+7
    ax = axes[0, 1]
    leads = list(range(1, 8))
    for m_name in PLOT_MODELS:
        vals = [
            flood_rp.summarize_4(f2[:, m_idx[m_name], l - 1, r5, w2, :])['f1']
            for l in leads
        ]
        ax.plot(
            leads, vals, color=style.COLOURS[m_name], ls=style.LINESTYLES[m_name],
            marker=MARKERS[m_name], ms=5.5, lw=2.1,
        )
    ax.set_xticks(leads)
    ax.set_xlabel('Lead time (days)')
    ax.set_ylabel('5-year crossing F1 score')
    ax.set_title('(b) 5-year return-period detection by lead time', loc='left', fontsize=11.8)
    ax.grid(visible=True, linestyle='--', alpha=0.4)

    # (c) High-flow peak-volume bias |FHV| across lead times t+1..t+7
    ax = axes[1, 0]
    for m_name in PLOT_MODELS:
        meds = [
            float(np.nanmedian(np.abs(fhv[:, m_idx[m_name], l - 1])))
            for l in leads
        ]
        ax.plot(
            leads, meds, color=style.COLOURS[m_name], ls=style.LINESTYLES[m_name],
            marker=MARKERS[m_name], ms=5.5, lw=2.1,
        )
    ax.set_xticks(leads)
    ax.set_xlabel('Lead time (days)')
    ax.set_ylabel('Median |FHV| (%, lower = better)')
    ax.set_title('(c) Top-2% high-flow volume bias |FHV|', loc='left', fontsize=11.8)
    ax.grid(visible=True, linestyle='--', alpha=0.4)

    # (d) 5-year causal 7-day F1 split by gauged vs. ungauged
    ax = axes[1, 1]
    g_m = is_gauged[qc10]
    groups = (
        f'Gauged\n(N = {int(g_m.sum()):,})',
        f'Ungauged\n(N = {int((~g_m).sum()):,})',
    )
    x_g = np.arange(2)
    bar_w = 0.13
    for i_m, m_name in enumerate(PLOT_MODELS):
        pos = x_g + (i_m - (len(PLOT_MODELS) - 1) / 2) * bar_w
        v_g = flood_rp.summarize_4(f1[g_m, m_idx[m_name], r5, w2, :])['f1']
        v_u = flood_rp.summarize_4(f1[~g_m, m_idx[m_name], r5, w2, :])['f1']
        ax.bar(
            pos, [v_g, v_u], width=bar_w * 0.9,
            color=style.COLOURS[m_name], edgecolor='black', linewidth=0.5,
        )
    ax.set_xticks(x_g)
    ax.set_xticklabels(groups)
    ax.set_ylabel('5-year 7-day event F1')
    ax.set_title('(d) 5-year return-period detection: gauged vs. ungauged', loc='left', fontsize=11.8)
    ax.set_ylim(0.0, 0.42)
    ax.grid(visible=True, axis='y', linestyle='--', alpha=0.4)

    handles = [
        Line2D(
            [], [], color=style.COLOURS[m], ls=style.LINESTYLES[m],
            marker=MARKERS[m], ms=6.0, lw=2.0,
            label='Model without assimilation' if m == 'Baseline' else m,
        )
        for m in PLOT_MODELS
    ]
    fig.legend(
        handles=handles, loc='lower center', ncol=3, frameon=False,
        fontsize=style.FONT['legend'], bbox_to_anchor=(0.5, 0.015),
    )
    return fig
