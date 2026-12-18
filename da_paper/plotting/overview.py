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

"""Figures 2, 3, 4, 6, and 8: gauge maps, timeline, and gauged/ungauged splits."""

from __future__ import annotations

import datetime as dt

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib import ticker
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from da_paper import config, loyo, names
from da_paper.plotting import maps, risk_return, style


def _d(iso_str: str) -> float:
    y, m, day = map(int, iso_str.split('-'))
    return mdates.date2num(dt.date(y, m, day))


def plot_gauge_map(
    metadata: pd.DataFrame,
    training_non_eval: pd.DataFrame,
    world,
) -> plt.Figure:
    """Figure 2: 3-group global map (training-only, gauged eval, ungauged eval)."""
    gauged = metadata[metadata['is_gauged']]
    ungauged = metadata[~metadata['is_gauged']]

    fig, ax = plt.subplots(figsize=(13.5, 6.4))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.93, bottom=0.14)
    ax.set_facecolor('#F7FAFC')
    world.plot(ax=ax, color='#EAECEF', edgecolor='#B8BFC6', linewidth=0.35, zorder=1)

    ax.scatter(
        training_non_eval['gauge_lon'],
        training_non_eval['gauge_lat'],
        s=4.5,
        c='#7B8794',
        alpha=0.55,
        edgecolors='none',
        zorder=2,
        rasterized=True,
    )
    ax.scatter(
        gauged['gauge_lon'],
        gauged['gauge_lat'],
        s=9.0,
        c='#0072B2',
        alpha=0.88,
        edgecolors='white',
        linewidths=0.15,
        zorder=3,
        rasterized=True,
    )
    ax.scatter(
        ungauged['gauge_lon'],
        ungauged['gauge_lat'],
        s=11.0,
        c='#D55E00',
        alpha=0.95,
        edgecolors='white',
        linewidths=0.18,
        zorder=4,
        rasterized=True,
    )
    ax.set_xlim(-172, 180)
    ax.set_ylim(-58, 84)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(60))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(30))
    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(
            lambda v, _: f'{abs(v):.0f}°{"W" if v < 0 else "E" if v > 0 else ""}'
        )
    )
    ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(
            lambda v, _: 'EQ' if v == 0 else f'{abs(v):.0f}°{"S" if v < 0 else "N"}'
        )
    )
    ax.tick_params(length=0, labelsize=9.5, colors='#334E68')
    ax.grid(visible=True, linestyle=':', linewidth=0.45, color='#CBD2D9', zorder=1.2)
    for sp in ax.spines.values():
        sp.set_edgecolor('#BCCCDC')
        sp.set_linewidth(0.7)

    handles = [
        Line2D(
            [], [], marker='o', ls='none', markersize=6.5,
            markerfacecolor='#7B8794', markeredgecolor='none', alpha=0.8,
            label=f'Training only ({len(training_non_eval):,} active Caravan entries)',
        ),
        Line2D(
            [], [], marker='o', ls='none', markersize=7.5,
            markerfacecolor='#0072B2', markeredgecolor='white', markeredgewidth=0.5,
            label=f'Gauged evaluation (in training ≤ 2018; N = {len(gauged):,})',
        ),
        Line2D(
            [], [], marker='o', ls='none', markersize=7.5,
            markerfacecolor='#D55E00', markeredgecolor='white', markeredgewidth=0.5,
            label=f'Ungauged evaluation (not in training; N = {len(ungauged):,})',
        ),
    ]
    fig.legend(
        handles=handles,
        loc='lower center',
        ncol=3,
        fontsize=10.0,
        frameon=False,
        bbox_to_anchor=(0.515, 0.025),
        columnspacing=1.8,
        handletextpad=0.5,
    )
    return fig


def plot_forcing_availability(
    timeline_df: pd.DataFrame, n_eval_gauges: int
) -> plt.Figure:
    """Figure 3: Caravan-MultiMet v1.1 and Caravan streamflow timeline."""
    x_min = _d('1978-01-01')
    x_max = _d('2025-06-01')
    tr_start, tr_end = _d('1982-01-01'), _d('2023-09-30')
    spin_start, spin_end = _d('2018-01-01'), _d('2018-12-31')
    ev_start, ev_end = _d('2019-01-01'), _d('2022-12-31')

    c_reanal = '#6C7A89'
    c_nowcast = '#009E73'
    c_fcst = '#0072B2'
    c_backfill = '#D9E1E8'
    c_q_train = '#56B4E9'
    c_q_post = '#E69F00'
    c_q_eval = '#D55E00'

    rows: list[tuple] = [
        ('HEADER', 'Meteorological inputs (Caravan-MultiMet v1.1)'),
    ]
    for _, r in timeline_df[timeline_df['group'] == 'MET'].iterrows():
        lbl = str(r['label'])
        col = c_reanal if 'ERA5' in lbl else (c_nowcast if ('CPC' in lbl or 'IMERG' in lbl) else c_fcst)
        sec = (_d(r['secondary_start']), _d(r['secondary_end'])) if r['secondary_start'] else None
        rows.append(('MET', lbl, _d(r['start_date']), _d(r['end_date']), col, sec, str(r['annotation'])))
    rows.append(('GAP', ''))
    rows.append(('HEADER', 'Training streamflow targets (Caravan; 12,480 of 15,955 active in 1982–2023)'))
    for _, r in timeline_df[timeline_df['group'] == 'Q'].iterrows():
        sec = (_d(r['secondary_start']), _d(r['secondary_end'])) if r['secondary_start'] else None
        rows.append(('Q', str(r['label']), _d(r['start_date']), _d(r['end_date']), c_q_train, sec, str(r['annotation'])))
    rows.append(('GAP', ''))
    rows.append(('HEADER', 'Assimilation & evaluation streamflow (agency records / RivRetrieve)'))
    rows.append(
        (
            'EV',
            f'Evaluation gauges  (N = {n_eval_gauges:,} unique stations)',
            _d('2018-10-01'),
            _d('2022-12-31'),
            c_q_eval,
            None,
            '2019–2022 (+ Oct–Dec 2018 for DA)',
        )
    )

    y_positions = []
    y = 0.0
    for r in rows:
        y -= 0.45 if r[0] == 'GAP' else (0.78 if r[0] == 'HEADER' else 0.92)
        y_positions.append(y)
    y_bottom, y_top = y - 0.85, 0.35

    fig, ax = plt.subplots(figsize=(12.2, 7.2))
    fig.subplots_adjust(left=0.31, right=0.80, top=0.83, bottom=0.14)

    ax.axvspan(tr_start, tr_end, color='#F2F4F7', zorder=0)
    ax.axvline(tr_start, color='#7A869A', lw=1.0, ls='--', zorder=1)
    ax.axvline(tr_end, color='#7A869A', lw=1.0, ls='--', zorder=1)
    ax.axvspan(spin_start, spin_end, color='#FFF6E0', alpha=0.75, zorder=0.5)
    ax.axvspan(ev_start, ev_end, color='#FDECE6', alpha=0.85, zorder=0.6)
    ax.axvline(ev_start, color='#B83B14', lw=1.3, ls='-', zorder=2)
    ax.axvline(ev_end, color='#B83B14', lw=1.3, ls='-', zorder=2)

    ax.annotate(
        'Open Hydro Net training window\n(1982-01-01 to 2023-09-30)',
        xy=((tr_start + _d('2015-01-01')) / 2, y_top + 0.12),
        ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#4A5568',
        annotation_clip=False,
    )
    ax.annotate(
        '1-yr spin-up\n(2018)',
        xy=((spin_start + spin_end) / 2, y_top + 0.04),
        xytext=(_d('2014-01-01'), y_top + 0.85),
        ha='center', va='bottom', fontsize=8.4, fontweight='bold', color='#9C6500',
        arrowprops={'arrowstyle': '->', 'color': '#B7791F', 'lw': 0.9},
        annotation_clip=False,
    )
    ax.annotate(
        'Evaluation\n(2019–2022)',
        xy=((ev_start + ev_end) / 2, y_top + 0.04),
        xytext=(_d('2021-01-01'), y_top + 0.85),
        ha='center', va='bottom', fontsize=8.8, fontweight='bold', color='#B83B14',
        arrowprops={'arrowstyle': '->', 'color': '#B83B14', 'lw': 1.0},
        annotation_clip=False,
    )

    bar_h = 0.56
    yticks, ylabels = [], []
    for r, yp in zip(rows, y_positions, strict=True):
        kind = r[0]
        if kind == 'GAP':
            continue
        if kind == 'HEADER':
            ax.text(
                x_min - 180, yp, r[1], ha='left', va='center',
                fontsize=9.6, fontweight='bold', color='#1F2933', clip_on=False,
            )
            ax.axhline(yp - 0.36, color='#E4E7EB', lw=0.7, zorder=1)
            continue
        _, lbl, s_dt, e_dt, col, sec, note = r
        yticks.append(yp)
        ylabels.append(lbl)
        s_cl = max(s_dt, x_min)
        e_cl = min(e_dt, x_max)
        if kind == 'MET' and sec is not None:
            ax.barh(
                yp, sec[1] - sec[0], left=sec[0], height=bar_h,
                color=c_backfill, edgecolor='#8A99A8', hatch='///', lw=0.6, zorder=3,
            )
        ax.barh(
            yp, e_cl - s_cl, left=s_cl, height=bar_h,
            color=col, edgecolor='white', lw=0.6, zorder=4,
        )
        if kind == 'Q' and sec is not None:
            ax.barh(
                yp, sec[1] - sec[0], left=sec[0], height=bar_h,
                color=c_q_post, edgecolor='#8C5A00', hatch='\\\\\\', lw=0.7, zorder=5,
            )
        if s_dt < x_min:
            ax.text(
                x_min + 120, yp, '◄', ha='left', va='center',
                fontsize=7.5, color='white', fontweight='bold', zorder=6,
            )
        ax.text(
            x_max + 220, yp, note, ha='left', va='center',
            fontsize=8.1, color='#334E68', clip_on=False,
        )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_bottom, y_top)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8.8, color='#1F2933')
    ax.tick_params(axis='y', length=0, pad=6)
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.xaxis.set_minor_locator(mdates.YearLocator(1))
    ax.tick_params(axis='x', labelsize=9.2, colors='#1F2933')
    ax.set_xlabel('Calendar year (UTC)', fontsize=10, labelpad=6)
    ax.grid(visible=False)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_color('#7A869A')

    legend_handles = [
        Patch(facecolor=c_reanal, label='Reanalysis (ERA5-Land)'),
        Patch(facecolor=c_nowcast, label='Precipitation nowcast'),
        Patch(facecolor=c_fcst, label='Weather forecast (1–10 d; 1–7 d used)'),
        Patch(facecolor=c_backfill, edgecolor='#8A99A8', hatch='///', label='ERA5-Land backfill (missing dates)'),
        Patch(facecolor=c_q_train, label='Caravan streamflow (≤ 2018)'),
        Patch(facecolor=c_q_post, edgecolor='#8C5A00', hatch='\\\\\\', label='Post-2018 Caravan training tail'),
        Patch(facecolor=c_q_eval, label='Evaluation streamflow (2019–2022)'),
    ]
    fig.legend(
        handles=legend_handles, loc='lower center', ncol=4,
        fontsize=8.2, frameon=False, bbox_to_anchor=(0.52, 0.01),
        handlelength=1.8, columnspacing=1.2,
    )
    return fig


def plot_baseline_nse_map(
    skill: pd.DataFrame,
    metadata: pd.DataFrame,
    backdrop: maps.Backdrop,
) -> plt.Figure:
    """Figure 4: Standalone global map of Baseline 1-day NSE on N = 4,499."""
    b_nse = (
        skill[(skill[config.CONFIG] == config.GLOBAL_DA) & (skill[config.LEAD] == 1)]
        .set_index(config.BASIN)[config.NSE_BASE]
    )
    meta = metadata.set_index(config.BASIN).reindex(b_nse.index)
    vals = b_nse.to_numpy(dtype=float)
    g_mask = meta['is_gauged'].to_numpy(dtype=bool)

    fig, ax = plt.subplots(figsize=(13.2, 6.2))
    fig.subplots_adjust(left=0.045, right=0.985, top=0.90, bottom=0.19)
    maps._draw_background(ax, backdrop)
    maps._format_lon_lat(ax)

    edges = [0.0, 0.2, 0.4, 0.6, 0.75, 0.85]
    cmap_b = plt.get_cmap('YlGnBu')
    cols_b = ['#B2182B', '#EF8A62', *[cmap_b(x) for x in (0.28, 0.48, 0.66, 0.82, 0.96)]]
    cls = np.digitize(vals, edges)
    cnts = np.bincount(cls, minlength=len(cols_b))
    lons = meta['gauge_lon'].to_numpy()
    lats = meta['gauge_lat'].to_numpy()
    for z, k in enumerate(np.argsort(-cnts)):
        m = cls == k
        if m.any():
            ax.scatter(
                lons[m], lats[m], s=7.5, c=[cols_b[k]],
                edgecolors='white', linewidths=0.15, zorder=3 + z, rasterized=True,
            )

    ax.set_title(
        f'1-day lead-time NSE without assimilation (N = {len(vals):,}; 2019–2022) — '
        f'overall median {np.nanmedian(vals):.2f} '
        f'(gauged {np.nanmedian(vals[g_mask]):.2f}, '
        f'ungauged {np.nanmedian(vals[~g_mask]):.2f})',
        loc='left',
        fontsize=12.5,
    )

    cmap_l = ListedColormap(cols_b)
    norm_l = BoundaryNorm(np.arange(len(cols_b) + 1) - 0.5, len(cols_b))
    pos = ax.get_position()
    cax = fig.add_axes((pos.x0 + 0.14 * pos.width, pos.y0 - 0.115, 0.72 * pos.width, 0.036))
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm_l, cmap=cmap_l),
        cax=cax,
        orientation='horizontal',
    )
    bar.set_ticks(np.arange(1, len(cols_b)) - 0.5)
    bar.set_ticklabels([f'{e:g}' for e in edges])
    bar.ax.tick_params(labelsize=9.5, length=2)
    tot = cnts.sum()
    for k, col in enumerate(cols_b):
        rgb = col if isinstance(col, tuple) else tuple(int(col.lstrip('#')[i : i + 2], 16) / 255 for i in (0, 2, 4))
        lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
        bar.ax.text(
            k, 0.5, f'{100 * cnts[k] / tot:.0f}%',
            ha='center', va='center', fontsize=9.0, fontweight='bold',
            color='white' if lum < 0.52 else 'black', transform=bar.ax.transData,
        )
    bar.set_label('NSE without assimilation (1-day lead time)', fontsize=11.0, fontweight='bold')
    bar.outline.set_linewidth(0.6)
    return fig


def plot_gauged_vs_ungauged_skill(
    skill: pd.DataFrame, metadata: pd.DataFrame
) -> plt.Figure:
    """Figure 6: Lead-time curves & 7-day CDFs split by gauged vs. ungauged."""
    gauged_set = set(metadata.loc[metadata['is_gauged'], config.BASIN])
    ungauged_set = set(metadata.loc[~metadata['is_gauged'], config.BASIN])

    specs = [
        (config.GLOBAL_DA, config.GLOBAL_DA, style.COLOURS[config.GLOBAL_DA], '-', 'o', 2.3),
        (config.GLOBAL_DA_SPLIT, config.GLOBAL_DA_SPLIT, style.COLOURS[config.GLOBAL_DA_SPLIT], '-', 's', 2.5),
        (config.PER_BASIN_DA, config.PER_BASIN_DA, style.COLOURS[config.PER_BASIN_DA], '--', '^', 2.1),
        (config.ORACLE_DA, 'Oracle DA (in-sample)', style.COLOURS[config.ORACLE_DA], '--', 'D', 1.9),
        (config.GLOBAL_PP, config.GLOBAL_PP, style.COLOURS[config.GLOBAL_PP], '-.', 'v', 2.1),
        (config.PER_BASIN_PP, config.PER_BASIN_PP, style.COLOURS[config.PER_BASIN_PP], ':', 'P', 2.0),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.93, bottom=0.14, wspace=0.22, hspace=0.34)
    leads = list(config.LEADS)

    for col_i, (label, bset) in enumerate(
        (
            (f'Gauged (in training ≤ 2018; N = {len(gauged_set):,})', gauged_set),
            (f'Ungauged (not in training; N = {len(ungauged_set):,})', ungauged_set),
        )
    ):
        sub = skill[skill[config.BASIN].isin(bset)]
        ax_top = axes[0, col_i]
        for key, disp, color, ls, mk, lw in specs:
            meds = [
                100.0 * sub[(sub[config.CONFIG] == key) & (sub[config.LEAD] == l)][config.SKILL].median()
                for l in leads
            ]
            ax_top.plot(leads, meds, color=color, ls=ls, marker=mk, ms=5.5, lw=lw, label=disp)
        ax_top.set_title(f'({"ab"[col_i]}) {label}', loc='left', fontsize=11.5)
        ax_top.set_xlabel('Lead time (days)')
        ax_top.set_ylabel('Median reduction in model error (%)')
        ax_top.set_xticks(leads)
        ax_top.set_ylim(0, 78 if col_i == 1 else 58)
        ax_top.yaxis.set_major_formatter(style.percent_formatter())
        ax_top.grid(visible=True, linestyle='--', alpha=0.4)

        ax_bot = axes[1, col_i]
        sub7 = sub[sub[config.LEAD] == 7]
        for key, _, color, ls, _, lw in specs:
            vals = np.sort(100.0 * sub7[sub7[config.CONFIG] == key][config.SKILL].dropna().to_numpy())
            y = np.arange(1, len(vals) + 1) / len(vals)
            ax_bot.plot(vals, y, color=color, ls=ls, lw=lw)
        ax_bot.axvline(0, color='black', lw=1.4, zorder=2)
        ax_bot.axhline(0.5, color='#9aa0a6', lw=0.9, ls=':', zorder=2)
        ax_bot.set_title(f'({"cd"[col_i]}) {label} (7-day CDF)', loc='left', fontsize=11.5)
        ax_bot.set_xlabel('Reduction in model error at t+7 (%)')
        ax_bot.set_ylabel('Fraction of basins')
        ax_bot.set_xlim(-25, 75 if col_i == 1 else 50)
        ax_bot.set_ylim(0, 1.02)
        ax_bot.xaxis.set_major_formatter(style.percent_formatter())
        ax_bot.grid(visible=True, linestyle='--', alpha=0.4)

    handles = [
        Line2D([], [], color=c, ls=ls, marker=mk, ms=6.0, lw=lw, label=lbl)
        for _, lbl, c, ls, mk, lw in specs
    ]
    fig.legend(
        handles=handles, loc='lower center', ncol=3, frameon=False,
        fontsize=style.FONT['legend'], bbox_to_anchor=(0.5, 0.015),
    )
    return fig


def plot_risk_return_gauged_ungauged(
    in_sample_skill: pd.DataFrame,
    method_skill: pd.DataFrame,
    metadata: pd.DataFrame,
    in_sample_choices: pd.DataFrame,
) -> plt.Figure:
    """Figure 8: 4-7 day risk-return Pareto frontiers split by gauged vs. ungauged."""
    gauged_set = set(metadata.loc[metadata['is_gauged'], config.BASIN])
    ungauged_set = set(metadata.loc[~metadata['is_gauged'], config.BASIN])
    choice_map = in_sample_choices.set_index('method')['global_choice'].to_dict()

    lr_colours = style.learning_rate_colours()
    da = in_sample_skill[in_sample_skill[config.CONFIG].map(names.is_da)]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 7.2))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.91, bottom=0.30, wspace=0.22)

    panels = [
        (
            f'(a) Gauged (in training ≤ 2018; N = {len(gauged_set):,}), 4–7 d',
            gauged_set,
            choice_map['Global DA (gauged)'],
            ((-95, 6), (-55, -72), (-14, 0)),
        ),
        (
            f'(b) Ungauged (not in training; N = {len(ungauged_set):,}), 4–7 d',
            ungauged_set,
            choice_map['Global DA (ungauged)'],
            ((6, 46), (-42, -38), (-14, -22)),
        ),
    ]

    for ax, (title, bset, choice, offsets) in zip(axes, panels, strict=True):
        da_sub = da[da[config.BASIN].isin(bset)]
        sc_sub = method_skill[method_skill[config.BASIN].isin(bset)]
        sweep = loyo.risk_return_table(da_sub, config.SELECTION_LEADS)
        refs = loyo.risk_return_table(sc_sub, config.SELECTION_LEADS)
        pb = (refs.loc[config.PER_BASIN_DA, 'p10'], refs.loc[config.PER_BASIN_DA, 'median'])
        ora = (refs.loc[config.ORACLE_DA, 'p10'], refs.loc[config.ORACLE_DA, 'median'])
        off_scale = ora[1] > risk_return.OFF_SCALE_FACTOR * sweep['median'].max()
        pts = [*zip(sweep['p10'], sweep['median'], strict=True), pb]
        if not off_scale:
            pts.append(ora)
        risk_return._set_limits(ax, pts)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + (0.20 if off_scale else 0.14) * (hi - lo))
        risk_return._draw_sweep(ax, sweep, lr_colours)

        star = (sweep.loc[choice, 'p10'], sweep.loc[choice, 'median'])
        ax.scatter(
            *star, marker='*', s=480, color=style.COLOURS[config.GLOBAL_DA_SPLIT],
            edgecolor='black', linewidth=0.8, zorder=7,
        )
        p_ch = names.parse_da(choice)
        exp_i = int(round(np.log10(p_ch.learning_rate)))
        lbl_star = (
            f'{config.GLOBAL_DA_SPLIT}\n'
            f'($w={p_ch.window}$ d, $\\eta_{{\\mathrm{{dyn}}}}=10^{{{exp_i}}}$, '
            f'$\\alpha={p_ch.ratio:g}$)'
        )
        risk_return._label(ax, star, lbl_star, offsets[0])
        risk_return._reference_marker(ax, pb, config.PER_BASIN_DA, offsets[1])

        if off_scale:
            corner = (0.955, 0.91)
            ax.scatter(
                *corner, transform=ax.transAxes, marker='D', s=210,
                facecolor=risk_return.ORACLE_FILL, edgecolor=risk_return.ORACLE_EDGE,
                linewidth=2.2, zorder=8, clip_on=False,
            )
            ax.annotate(
                f'Oracle DA\n({ora[1]:+.1f}%, P10 {ora[0]:+.1f}%)',
                xy=corner, xycoords='axes fraction', xytext=(0.76, 0.90),
                textcoords='axes fraction', ha='right', va='center',
                fontsize=style.FONT['annotation'] - 1,
                arrowprops={'arrowstyle': '->', 'color': risk_return.ORACLE_EDGE, 'lw': 1.1},
                zorder=9,
            )
        else:
            risk_return._reference_marker(ax, ora, config.ORACLE_DA, offsets[2])
        ax.set_title(title, loc='left', fontsize=style.FONT['label'])

    lr_handles = [
        Line2D(
            [], [], marker='o', ls='none', markersize=9,
            markerfacecolor=lr_colours[lr], markeredgecolor='black',
            markeredgewidth=0.7, label=f'{lr:g}',
        )
        for lr in sorted(lr_colours)
    ]
    ratio_handles = [
        Line2D(
            [], [], marker=mk, ls='none', markersize=9,
            markerfacecolor='white', markeredgecolor='black',
            markeredgewidth=1.0, label=f'$\\alpha = {r:g}$',
        )
        for r, mk in risk_return.RATIO_MARKERS.items()
    ] + [
        Line2D([], [], marker='o', ls='none', markersize=6.5,
               markerfacecolor=risk_return.STATIC_COLOUR, markeredgecolor='none', label='Static only'),
        Line2D([], [], marker='*', ls='none', markersize=13,
               markerfacecolor=style.COLOURS[config.GLOBAL_DA_SPLIT], markeredgecolor='black',
               label=config.GLOBAL_DA_SPLIT),
        Line2D([], [], color='black', lw=1.8, label='Pareto frontier'),
    ]
    fig.legend(
        handles=lr_handles, loc='lower center', ncol=4,
        title='Dynamic learning rate ($\\eta_{\\mathrm{dyn}}$)',
        title_fontsize=style.FONT['legend'], fontsize=style.FONT['legend'],
        bbox_to_anchor=(0.5, 0.115), frameon=False,
    )
    fig.legend(
        handles=ratio_handles, loc='lower center', ncol=6,
        fontsize=style.FONT['legend'], bbox_to_anchor=(0.5, 0.025), frameon=False,
    )
    return fig
