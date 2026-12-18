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

"""Case-study forecast hydrographs over 2019-2022 (Figure 10)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import dates as mdates
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from da_paper import config, metrics
from da_paper.plotting import style

RP_SPECS = (
    (2, 'rp_2', '2-yr', '#b45309'),
    (5, 'rp_5', '5-yr', '#d97706'),
    (10, 'rp_10', '10-yr', '#dc2626'),
    (25, 'rp_25', '25-yr', '#881337'),
)


def case_study_summary_table(
    basins: pd.DataFrame, forecasts: pd.DataFrame
) -> pd.DataFrame:
    """Compute focal-year and full 2019-2022 NSE / SSNSE for all 4 case studies."""
    methods = (
        'Baseline',
        config.GLOBAL_DA,
        config.GLOBAL_DA_SPLIT,
        config.ORACLE_DA,
    )
    rows = []
    for b_id, meta in basins.iterrows():
        focal_yr = int(meta['year_shown'])
        sub_b = forecasts[forecasts[config.BASIN] == b_id]
        base_nse = {}
        for lead in (1, 7):
            s_all = sub_b[(sub_b[config.CONFIG] == 'Baseline') & (sub_b[config.LEAD] == lead)]
            base_nse[lead] = metrics.nse(s_all['q_obs'].to_numpy(), s_all['q_sim'].to_numpy())

        for m_name in methods:
            row = {
                'basin': b_id,
                'name': str(meta['name']),
                'focal_year': focal_yr,
                'is_gauged': bool(meta['is_gauged']),
                'area_km2': float(meta['area_km2']),
                'koppen_symbol': str(meta['koppen_symbol']),
                'rho_q1': float(meta['rho_q1']),
                'method': 'Model without assimilation' if m_name == 'Baseline' else m_name,
            }
            for lead in (1, 7):
                s_all = sub_b[(sub_b[config.CONFIG] == m_name) & (sub_b[config.LEAD] == lead)]
                s_yr = s_all[pd.to_datetime(s_all['valid_date']).dt.year == focal_yr]
                nse_yr = metrics.nse(s_yr['q_obs'].to_numpy(), s_yr['q_sim'].to_numpy())
                nse_all = metrics.nse(s_all['q_obs'].to_numpy(), s_all['q_sim'].to_numpy())
                row[f't{lead}_nse_focal'] = nse_yr
                row[f't{lead}_nse_all'] = nse_all
                if lead == 7:
                    row['t7_ssnse_all_pct'] = (
                        float('nan')
                        if m_name == 'Baseline'
                        else float(100.0 * metrics.skill_score(nse_all, base_nse[7]))
                    )
            rows.append(row)
    return pd.DataFrame(rows)


def _draw_rp_lines(ax: plt.Axes, meta: pd.Series, year: int, ylim_top: float) -> None:
    shown = []
    for _, col, lbl, hex_col in RP_SPECS:
        val = float(meta[col]) if col in meta and pd.notna(meta[col]) else float('nan')
        if np.isfinite(val) and 0.0 < val <= ylim_top * 0.94:
            shown.append((val, lbl, hex_col))
    if not shown:
        return
    for val, _, hex_col in shown:
        ax.axhline(val, color=hex_col, linestyle=':', linewidth=1.15, alpha=0.8, zorder=2)

    min_dy = 0.095 * ylim_top
    x_right = pd.Timestamp(f'{year}-12-28')
    x_stag = pd.Timestamp(f'{year}-11-18')
    placed = []
    for val, lbl, hex_col in shown:
        x_pos = x_right if not any(abs(val - py) < min_dy for py in placed) else x_stag
        if x_pos == x_right:
            placed.append(val)
        ax.text(
            x_pos, val + 0.006 * ylim_top, lbl,
            color=hex_col, fontsize=8.5, fontweight='bold',
            ha='right', va='bottom', zorder=7,
            bbox={'facecolor': 'white', 'alpha': 0.75, 'edgecolor': 'none', 'pad': 0.2},
        )


def plot_case_studies(
    basins: pd.DataFrame,
    forecasts: pd.DataFrame,
    forcing: pd.DataFrame,
) -> plt.Figure:
    """Draw the 2x2 2019-2022 case-study hydrograph figure (t+7 lead)."""
    fig = plt.figure(figsize=(14.0, 9.6))
    outer = fig.add_gridspec(2, 2, wspace=0.16, hspace=0.34, top=0.94, bottom=0.11, left=0.06, right=0.98)

    line_specs = (
        ('Baseline', '#80868b', '--', 1.6, 4.0),
        (config.GLOBAL_DA_SPLIT, style.COLOURS[config.GLOBAL_DA_SPLIT], '-', 1.8, 4.6),
        (config.ORACLE_DA, style.COLOURS[config.ORACLE_DA], '--', 1.6, 4.4),
    )

    for idx, (b_id, meta) in enumerate(basins.iterrows()):
        year = int(meta['year_shown'])
        letter = 'abcd'[idx]
        inner = outer[idx // 2, idx % 2].subgridspec(2, 1, height_ratios=(0.24, 0.76), hspace=0.05)
        ax_p = fig.add_subplot(inner[0])
        ax_q = fig.add_subplot(inner[1], sharex=ax_p)

        # Precipitation bars (rain vs snow by 0 C)
        f_sub = forcing[forcing[config.BASIN] == b_id].copy()
        f_sub['date'] = pd.to_datetime(f_sub['date'])
        f_sub = f_sub[f_sub['date'].dt.year == year].sort_values('date')
        rain = np.where(f_sub['temperature_2m_mean_c'] > 0, f_sub['precipitation_mm_d'], 0.0)
        snow = np.where(f_sub['temperature_2m_mean_c'] <= 0, f_sub['precipitation_mm_d'], 0.0)
        ax_p.bar(f_sub['date'], rain, width=1.0, color=style.RAIN_COLOUR, edgecolor='none', zorder=3)
        ax_p.bar(f_sub['date'], snow, width=1.0, bottom=rain, color=style.SNOW_COLOUR, edgecolor='none', zorder=3)
        ax_p.invert_yaxis()
        ax_p.set_ylabel('P\n(mm d⁻¹)', fontsize=9.0)
        ax_p.tick_params(labelbottom=False, labelsize=8.5)
        ax_p.grid(visible=True, linestyle=':', alpha=0.4)

        status = 'gauged' if bool(meta['is_gauged']) else 'ungauged'
        ax_p.set_title(
            f'({letter}) {meta["name"]} ({year}; {status})',
            loc='left', fontsize=11.5,
        )

        # Discharge curves at 7-day lead time
        sub_b = forecasts[(forecasts[config.BASIN] == b_id) & (forecasts[config.LEAD] == 7)].copy()
        sub_b['valid_date'] = pd.to_datetime(sub_b['valid_date'])
        sub_b = sub_b[sub_b['valid_date'].dt.year == year]

        base_df = sub_b[sub_b[config.CONFIG] == 'Baseline'].sort_values('valid_date')
        ax_q.plot(
            base_df['valid_date'], base_df['q_obs'],
            color='black', lw=1.6, zorder=5.5, label='Observed',
        )
        ymax = float(np.nanmax(base_df['q_obs'].to_numpy()))
        nse_parts = []
        for m_name, color, ls, lw, zo in line_specs:
            m_df = sub_b[sub_b[config.CONFIG] == m_name].sort_values('valid_date')
            ax_q.plot(m_df['valid_date'], m_df['q_sim'], color=color, ls=ls, lw=lw, zorder=zo)
            ymax = max(ymax, float(np.nanmax(m_df['q_sim'].to_numpy())))
            val_nse = metrics.nse(m_df['q_obs'].to_numpy(), m_df['q_sim'].to_numpy())
            short = 'No DA' if m_name == 'Baseline' else ('Gauged vs. Ungauged DA' if m_name == config.GLOBAL_DA_SPLIT else 'Oracle DA')
            nse_parts.append(f'{short} {val_nse:.2f}')

        ylim_top = ymax * 1.16
        ax_q.set_ylim(0, ylim_top)
        _draw_rp_lines(ax_q, meta, year, ylim_top)

        ax_q.text(
            0.015, 0.94, f't+7 NSE ({year}): ' + '  |  '.join(nse_parts),
            transform=ax_q.transAxes, ha='left', va='top', fontsize=8.3,
            bbox={'facecolor': 'white', 'alpha': 0.85, 'edgecolor': '#CBD2D9', 'lw': 0.6, 'pad': 2.5},
            zorder=8,
        )
        ax_q.set_xlim(pd.Timestamp(f'{year}-01-01'), pd.Timestamp(f'{year}-12-31'))
        ax_q.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax_q.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        ax_q.tick_params(labelsize=9.0)
        ax_q.set_ylabel('Specific discharge (mm d⁻¹)', fontsize=9.8)
        ax_q.grid(visible=True, linestyle='--', alpha=0.35)

    handles = [
        Line2D([], [], color='black', lw=1.8, label='Observed'),
        Line2D([], [], color='#80868b', ls='--', lw=1.8, label='Model without assimilation'),
        Line2D([], [], color=style.COLOURS[config.GLOBAL_DA_SPLIT], lw=2.0, label=config.GLOBAL_DA_SPLIT),
        Line2D([], [], color=style.COLOURS[config.ORACLE_DA], ls='--', lw=1.8, label='Oracle DA (in-sample)'),
        Patch(facecolor=style.RAIN_COLOUR, label='Rain'),
        Patch(facecolor=style.SNOW_COLOUR, label='Snow (≤ 0 °C)'),
        Line2D([], [], color='#dc2626', ls=':', lw=1.4, label='Bulletin 17C return periods'),
    ]
    fig.legend(
        handles=handles, loc='lower center', ncol=4, frameon=False,
        fontsize=10.2, bbox_to_anchor=(0.52, 0.01), columnspacing=1.5,
    )
    return fig
