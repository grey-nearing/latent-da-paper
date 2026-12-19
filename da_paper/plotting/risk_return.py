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

"""Fig. 6: risk-return of the 112 assimilation configurations.

Each marker is one configuration: median skill across basins (return)
against the 10th-percentile skill (risk), with the per-basin mean skill
taken over 1-3-day (a) and 4-7-day (b) lead times. Colour = dynamic
learning rate, marker = static : dynamic ratio, grey = static only. The
in-sample best configuration (star), the baseline (cross), Per-basin DA
(filled diamond) and Oracle DA (open diamond) are added as references.
"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from da_paper import config, loyo, names
from da_paper.plotting import style

LEAD_GROUPS = {
    '(a) 1- to 3-day lead times': (1, 2, 3),
    '(b) 4- to 7-day lead times': (4, 5, 6, 7),
}
#: Label offsets (points) of the Global DA / Per-basin DA / Oracle DA
#: markers in each panel, chosen so that labels do not overlap.
LABEL_OFFSETS = {
    '(a) 1- to 3-day lead times': ((-24, 18), (-16, 20), (-16, 8)),
    '(b) 4- to 7-day lead times': ((-58, -90), (-56, -46), (-14, 10)),
}
RATIO_MARKERS = {0.1: 'o', 0.3: 's', 1.0: '^'}
STATIC_COLOUR = '0.78'
ORACLE_FILL, ORACLE_EDGE = '#e1f5fe', '#01579b'
#: An oracle marker above this multiple of the sweep maximum is drawn in
#: the panel corner with an arrow instead of stretching the axis.
OFF_SCALE_FACTOR = 1.6


def _nice_step(span: float, target: int = 7) -> float:
    raw = span / target
    for step in (0.5, 1, 2, 5, 10, 20):
        if raw <= step:
            return step
    return 50


def _draw_sweep(
    ax: plt.Axes, sweep: pd.DataFrame, lr_colours: dict[float, tuple]
) -> None:
    parsed = {cid: names.parse_da(cid) for cid in sweep.index}
    static = [c for c, p in parsed.items() if p.family == 'S']
    dynamic = [c for c, p in parsed.items() if p.family != 'S']
    ax.scatter(
        sweep.loc[static, 'p10'],
        sweep.loc[static, 'median'],
        s=26,
        color=STATIC_COLOUR,
        edgecolor='none',
        zorder=2,
    )
    for cid in dynamic:
        p = parsed[cid]
        ax.scatter(
            sweep.loc[cid, 'p10'],
            sweep.loc[cid, 'median'],
            s=100,
            marker=RATIO_MARKERS[p.ratio],
            color=lr_colours[p.learning_rate],
            edgecolor='black',
            linewidth=0.7,
            zorder=3,
        )
    x, y = sweep['p10'].to_numpy(), sweep['median'].to_numpy()
    frontier = sweep[loyo.pareto_mask(x, y)].sort_values('p10')
    ax.scatter(
        frontier['p10'],
        frontier['median'],
        s=175,
        facecolor='none',
        edgecolor='black',
        linewidth=1.4,
        zorder=4,
    )
    ax.scatter([0], [0], marker='X', s=180, color='black', zorder=6)
    ax.axhline(0, color='0.6', linewidth=0.8, zorder=1)
    ax.axvline(0, color='0.6', linewidth=0.8, zorder=1)
    ax.xaxis.set_major_formatter(style.percent_formatter())
    ax.yaxis.set_major_formatter(style.percent_formatter())
    ax.set_xlabel('10th-percentile error reduction (%)')
    ax.set_ylabel('Median error reduction (%)')
    # Staircase through the frontier, down to the axis limits.
    xlo, ylo = ax.get_xlim()[0], ax.get_ylim()[0]
    fx, fy = frontier['p10'].to_numpy(), frontier['median'].to_numpy()
    ax.plot(
        np.concatenate([[xlo], fx, [fx[-1]]]),
        np.concatenate([[fy[0]], fy, [ylo]]),
        drawstyle='steps-post',
        color='black',
        linewidth=1.8,
        zorder=2.5,
    )


def _set_limits(ax: plt.Axes, points: list[tuple[float, float]]) -> None:
    xs = np.array([p[0] for p in points] + [0.0])
    ys = np.array([p[1] for p in points] + [0.0])
    px, py = 0.06 * np.ptp(xs), 0.1 * np.ptp(ys)
    ax.set_xlim(xs.min() - px, xs.max() + px)
    ax.set_ylim(ys.min() - py, ys.max() + py)
    ax.xaxis.set_major_locator(
        MultipleLocator(_nice_step(np.ptp(ax.get_xlim())))
    )
    ax.yaxis.set_major_locator(
        MultipleLocator(_nice_step(np.ptp(ax.get_ylim())))
    )


def _reference_marker(
    ax: plt.Axes,
    point: tuple[float, float],
    scheme: str,
    label_offset: tuple[int, int],
) -> None:
    if scheme == config.ORACLE_DA:
        face, edge, lw = ORACLE_FILL, ORACLE_EDGE, 2.2
    else:
        face, edge, lw = style.COLOURS[scheme], 'black', 0.9
    ax.scatter(
        *point,
        marker='D',
        s=210,
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
        zorder=8,
    )
    _label(ax, point, scheme, label_offset)


def _label(
    ax: plt.Axes,
    point: tuple[float, float],
    text: str,
    offset: tuple[int, int],
    *,
    ha: str | None = None,
) -> None:
    ax.annotate(
        text,
        xy=point,
        xytext=offset,
        textcoords='offset points',
        ha=ha if ha is not None else ('right' if offset[0] < 0 else 'left'),
        va='bottom' if offset[1] > 0 else 'top',
        fontsize=style.FONT['annotation'],
        arrowprops={
            'arrowstyle': '-',
            'color': 'black',
            'linewidth': 0.9,
            'shrinkB': 8,
        },
        zorder=9,
    )


def plot_risk_return(
    in_sample_skill: pd.DataFrame,
    scheme_skill: pd.DataFrame,
    global_choice: str,
) -> plt.Figure:
    """Draw the two-panel risk-return figure.

    Parameters
    ----------
    in_sample_skill : pd.DataFrame
        Skill table of the individual DA configurations (all years).
    scheme_skill : pd.DataFrame
        Skill table with ``Per-basin DA`` and ``Oracle DA``.
    global_choice : str
        The in-sample best configuration (star marker).
    """
    lr_colours = style.learning_rate_colours()
    da = in_sample_skill[in_sample_skill[config.CONFIG].map(names.is_da)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 7.2))
    fig.subplots_adjust(
        left=0.08, right=0.985, top=0.93, bottom=0.3, wspace=0.22
    )
    for ax, (title, leads) in zip(axes, LEAD_GROUPS.items(), strict=True):
        sweep = loyo.risk_return_table(da, leads)
        refs = loyo.risk_return_table(scheme_skill, leads)
        per_basin = (
            refs.loc[config.PER_BASIN_DA, 'p10'],
            refs.loc[config.PER_BASIN_DA, 'median'],
        )
        oracle = (
            refs.loc[config.ORACLE_DA, 'p10'],
            refs.loc[config.ORACLE_DA, 'median'],
        )
        off_scale = oracle[1] > OFF_SCALE_FACTOR * sweep['median'].max()
        points = [*zip(sweep['p10'], sweep['median'], strict=True), per_basin]
        if not off_scale:
            points.append(oracle)
        _set_limits(ax, points)
        if off_scale:
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi + 0.15 * (hi - lo))
        _draw_sweep(ax, sweep, lr_colours)
        star = (
            refs.loc[config.GLOBAL_DA, 'p10'],
            refs.loc[config.GLOBAL_DA, 'median'],
        )
        ax.scatter(
            *star,
            marker='*',
            s=480,
            color=style.COLOURS[config.GLOBAL_DA],
            edgecolor='black',
            linewidth=0.8,
            zorder=7,
        )
        global_offset, per_basin_offset, oracle_offset = LABEL_OFFSETS[title]
        _label(ax, star, 'Global DA', global_offset)
        _reference_marker(ax, per_basin, config.PER_BASIN_DA, per_basin_offset)
        if off_scale:
            corner = (0.955, 0.905)
            ax.scatter(
                *corner,
                transform=ax.transAxes,
                marker='D',
                s=210,
                facecolor=ORACLE_FILL,
                edgecolor=ORACLE_EDGE,
                linewidth=2.2,
                zorder=8,
                clip_on=False,
            )
            ax.annotate(
                '',
                xy=(corner[0], corner[1] + 0.08),
                xytext=(corner[0], corner[1] + 0.02),
                xycoords='axes fraction',
                textcoords='axes fraction',
                arrowprops={
                    'arrowstyle': '-|>',
                    'color': 'black',
                    'linewidth': 1.6,
                },
            )
            ax.annotate(
                f'Oracle DA ({oracle[1]:+.1f} %, {oracle[0]:+.1f} %)',
                xy=corner,
                xycoords='axes fraction',
                xytext=(-12, 0),
                textcoords='offset points',
                ha='right',
                va='center',
                fontsize=style.FONT['annotation'],
            )
        else:
            _reference_marker(ax, oracle, config.ORACLE_DA, oracle_offset)
        ax.set_title(title, loc='left')

    handles_lr = [
        Line2D(
            [],
            [],
            linestyle='',
            marker='o',
            markersize=9,
            color=lr_colours[lr],
            markeredgecolor='black',
            label=f'{lr:g}',
        )
        for lr in config.LEARNING_RATES
    ]
    handles_ratio = [
        Line2D(
            [],
            [],
            linestyle='',
            marker=m,
            markersize=9,
            color='0.75',
            markeredgecolor='black',
            label=f'{r:g}',
        )
        for r, m in RATIO_MARKERS.items()
    ]
    handles_ref = [
        Line2D(
            [],
            [],
            linestyle='',
            marker='X',
            markersize=11,
            color='black',
            label='Model without assimilation',
        ),
        Line2D(
            [],
            [],
            linestyle='',
            marker='*',
            markersize=15,
            color=style.COLOURS[config.GLOBAL_DA],
            markeredgecolor='black',
            label='Global DA',
        ),
        Line2D(
            [],
            [],
            linestyle='',
            marker='D',
            markersize=9,
            markerfacecolor=style.COLOURS[config.PER_BASIN_DA],
            markeredgecolor='black',
            label='Per-basin DA',
        ),
        Line2D(
            [],
            [],
            linestyle='',
            marker='D',
            markersize=9,
            markerfacecolor=ORACLE_FILL,
            markeredgecolor=ORACLE_EDGE,
            markeredgewidth=2,
            label='Oracle DA',
        ),
        Line2D(
            [],
            [],
            color='black',
            linewidth=1.8,
            marker='o',
            markersize=8,
            markerfacecolor='none',
            label='Pareto frontier',
        ),
        Line2D(
            [],
            [],
            linestyle='',
            marker='o',
            markersize=6.5,
            color=STATIC_COLOUR,
            label='Static only',
        ),
    ]
    for x, (title, handles, ncol) in zip(
        (0.08, 0.36, 0.6),
        (
            ('Dynamic learning rate', handles_lr, 2),
            ('Static : dynamic LR', handles_ratio, 2),
            ('References', handles_ref, 3),
        ),
        strict=True,
    ):
        legend = fig.legend(
            handles=handles,
            title=title,
            ncol=ncol,
            loc='upper left',
            bbox_to_anchor=(x, 0.12),
            title_fontsize=style.FONT['legend'],
            handletextpad=0.4,
            columnspacing=1.0,
        )
        legend.get_title().set_fontweight('bold')
        legend.get_title().set_ha('left')
        fig.add_artist(legend)
    return fig


def plot_risk_return_combined(
    in_sample_skill: pd.DataFrame,
    scheme_skill: pd.DataFrame,
    metadata: pd.DataFrame,
    in_sample_choices: pd.DataFrame,
) -> plt.Figure:
    """Draw the combined 2x2 risk-return figure (Fig. 6).

    Top row: all 4,499 gauges over (a) 1-3 d and (b) 4-7 d lead times.
    Bottom row: 4-7 d lead times split by training membership into
    (c) gauged (N = 3,094) and (d) ungauged (N = 1,405) catchments.
    """
    gauged_set = set(metadata.loc[metadata['is_gauged'], config.BASIN])
    ungauged_set = set(metadata.loc[~metadata['is_gauged'], config.BASIN])
    all_set = set(metadata[config.BASIN])
    choice_map = in_sample_choices.set_index('method')['global_choice'].to_dict()

    lr_colours = style.learning_rate_colours()
    da = in_sample_skill[in_sample_skill[config.CONFIG].map(names.is_da)]

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 10.8))
    fig.subplots_adjust(
        left=0.075, right=0.985, top=0.955, bottom=0.165, wspace=0.22, hspace=0.32
    )

    # Top row: All gauges (1-3 d and 4-7 d)
    top_specs = [
        (
            f'(a) All gauges (N = {len(all_set):,}), 1–3 d',
            (1, 2, 3),
            ((-10, 26), (38, -155), (-32, 22), (-14, 10)),
        ),
        (
            f'(b) All gauges (N = {len(all_set):,}), 4–7 d',
            (4, 5, 6, 7),
            ((-98, 18), (-82, -144), (-58, -86), (-14, 10)),
        ),
    ]
    for ax, (title, leads, offsets) in zip(axes[0], top_specs, strict=True):
        sweep = loyo.risk_return_table(da, leads)
        refs = loyo.risk_return_table(scheme_skill, leads)
        global_da = (
            refs.loc[config.GLOBAL_DA, 'p10'],
            refs.loc[config.GLOBAL_DA, 'median'],
        )
        per_basin = (
            refs.loc[config.PER_BASIN_DA, 'p10'],
            refs.loc[config.PER_BASIN_DA, 'median'],
        )
        gu_split = (
            refs.loc[config.GLOBAL_DA_SPLIT, 'p10'],
            refs.loc[config.GLOBAL_DA_SPLIT, 'median'],
        )
        oracle = (
            refs.loc[config.ORACLE_DA, 'p10'],
            refs.loc[config.ORACLE_DA, 'median'],
        )
        off_scale = oracle[1] > OFF_SCALE_FACTOR * sweep['median'].max()
        points = [
            *zip(sweep['p10'], sweep['median'], strict=True),
            global_da,
            per_basin,
            gu_split,
        ]
        if not off_scale:
            points.append(oracle)
        _set_limits(ax, points)
        if off_scale:
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi + 0.16 * (hi - lo))
        else:
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi + 0.14 * (hi - lo))
        _draw_sweep(ax, sweep, lr_colours)

        ax.scatter(
            *global_da,
            marker='*',
            s=460,
            color=style.COLOURS[config.GLOBAL_DA],
            edgecolor='black',
            linewidth=0.8,
            zorder=7,
        )
        ax.scatter(
            *gu_split,
            marker='*',
            s=460,
            color=style.COLOURS[config.GLOBAL_DA_SPLIT],
            edgecolor='black',
            linewidth=0.8,
            zorder=7.5,
        )
        _label(ax, global_da, 'Global DA', offsets[0])
        gu_ha = 'right' if offsets[1][0] > 0 else None
        _label(ax, gu_split, config.GLOBAL_DA_SPLIT, offsets[1], ha=gu_ha)
        _reference_marker(ax, per_basin, config.PER_BASIN_DA, offsets[2])
        if off_scale:
            corner = (0.955, 0.905)
            ax.scatter(
                *corner,
                transform=ax.transAxes,
                marker='D',
                s=200,
                facecolor=ORACLE_FILL,
                edgecolor=ORACLE_EDGE,
                linewidth=2.2,
                zorder=8,
                clip_on=False,
            )
            ax.annotate(
                '',
                xy=(corner[0], corner[1] + 0.08),
                xytext=(corner[0], corner[1] + 0.02),
                xycoords='axes fraction',
                textcoords='axes fraction',
                arrowprops={
                    'arrowstyle': '-|>',
                    'color': 'black',
                    'linewidth': 1.5,
                },
            )
            ax.annotate(
                f'Oracle DA ({oracle[1]:+.1f}%, P10 {oracle[0]:+.1f}%)',
                xy=corner,
                xycoords='axes fraction',
                xytext=(-12, 0),
                textcoords='offset points',
                ha='right',
                va='center',
                fontsize=style.FONT['annotation'] - 0.5,
            )
        else:
            _reference_marker(ax, oracle, config.ORACLE_DA, offsets[3])
        ax.set_title(title, loc='left', fontsize=style.FONT['label'])

    # Bottom row: 4-7 d split by gauged vs. ungauged
    bot_specs = [
        (
            f'(c) Gauged (in training ≤ 2018; N = {len(gauged_set):,}), 4–7 d',
            gauged_set,
            str(choice_map['Global DA (gauged)']),
            ((-92, 14), (-42, -62), (-14, 0)),
        ),
        (
            f'(d) Ungauged (not in training; N = {len(ungauged_set):,}), 4–7 d',
            ungauged_set,
            str(choice_map['Global DA (ungauged)']),
            ((14, 34), (-32, 26), (-12, -22)),
        ),
    ]
    for ax, (title, bset, choice, offsets) in zip(axes[1], bot_specs, strict=True):
        da_sub = da[da[config.BASIN].isin(bset)]
        sc_sub = scheme_skill[scheme_skill[config.BASIN].isin(bset)]
        sweep = loyo.risk_return_table(da_sub, config.SELECTION_LEADS)
        refs = loyo.risk_return_table(sc_sub, config.SELECTION_LEADS)
        pb = (refs.loc[config.PER_BASIN_DA, 'p10'], refs.loc[config.PER_BASIN_DA, 'median'])
        ora = (refs.loc[config.ORACLE_DA, 'p10'], refs.loc[config.ORACLE_DA, 'median'])
        off_scale = ora[1] > OFF_SCALE_FACTOR * sweep['median'].max()
        pts = [*zip(sweep['p10'], sweep['median'], strict=True), pb]
        if not off_scale:
            pts.append(ora)
        _set_limits(ax, pts)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + (0.26 if off_scale else 0.14) * (hi - lo))
        _draw_sweep(ax, sweep, lr_colours)

        star = (sweep.loc[choice, 'p10'], sweep.loc[choice, 'median'])
        ax.scatter(
            *star,
            marker='*',
            s=460,
            color=style.COLOURS[config.GLOBAL_DA_SPLIT],
            edgecolor='black',
            linewidth=0.8,
            zorder=7,
        )
        p_ch = names.parse_da(choice)
        exp_i = int(round(np.log10(p_ch.learning_rate)))
        lbl_star = (
            f'{config.GLOBAL_DA_SPLIT}\n'
            f'($w={p_ch.window}$ d, $\\eta_{{\\mathrm{{dyn}}}}=10^{{{exp_i}}}$, '
            f'$\\alpha={p_ch.ratio:g}$)'
        )
        _label(ax, star, lbl_star, offsets[0])
        _reference_marker(ax, pb, config.PER_BASIN_DA, offsets[1])

        if off_scale:
            corner = (0.955, 0.905)
            ax.scatter(
                *corner,
                transform=ax.transAxes,
                marker='D',
                s=200,
                facecolor=ORACLE_FILL,
                edgecolor=ORACLE_EDGE,
                linewidth=2.2,
                zorder=8,
                clip_on=False,
            )
            ax.annotate(
                '',
                xy=(corner[0], corner[1] + 0.08),
                xytext=(corner[0], corner[1] + 0.02),
                xycoords='axes fraction',
                textcoords='axes fraction',
                arrowprops={
                    'arrowstyle': '-|>',
                    'color': 'black',
                    'linewidth': 1.5,
                },
            )
            ax.annotate(
                f'Oracle DA ({ora[1]:+.1f}%, P10 {ora[0]:+.1f}%)',
                xy=corner,
                xycoords='axes fraction',
                xytext=(-12, 0),
                textcoords='offset points',
                ha='right',
                va='center',
                fontsize=style.FONT['annotation'] - 0.5,
            )
        else:
            _reference_marker(ax, ora, config.ORACLE_DA, offsets[2])
        ax.set_title(title, loc='left', fontsize=style.FONT['label'])

    # Unified bottom legends
    handles_lr = [
        Line2D(
            [], [], linestyle='', marker='o', markersize=9,
            color=lr_colours[lr], markeredgecolor='black', label=f'{lr:g}',
        )
        for lr in config.LEARNING_RATES
    ]
    handles_ratio = [
        Line2D(
            [], [], linestyle='', marker=m, markersize=9,
            color='0.75', markeredgecolor='black', label=f'{r:g}',
        )
        for r, m in RATIO_MARKERS.items()
    ]
    handles_ref = [
        Line2D([], [], linestyle='', marker='X', markersize=10, color='black',
               label='Model without assimilation'),
        Line2D([], [], linestyle='', marker='*', markersize=14,
               color=style.COLOURS[config.GLOBAL_DA], markeredgecolor='black',
               label='Global DA'),
        Line2D([], [], linestyle='', marker='*', markersize=14,
               color=style.COLOURS[config.GLOBAL_DA_SPLIT], markeredgecolor='black',
               label=config.GLOBAL_DA_SPLIT),
        Line2D([], [], linestyle='', marker='D', markersize=8.5,
               markerfacecolor=style.COLOURS[config.PER_BASIN_DA], markeredgecolor='black',
               label='Per-basin DA'),
        Line2D([], [], linestyle='', marker='D', markersize=8.5,
               markerfacecolor=ORACLE_FILL, markeredgecolor=ORACLE_EDGE, markeredgewidth=2,
               label='Oracle DA'),
        Line2D([], [], color='black', linewidth=1.8, marker='o', markersize=7.5,
               markerfacecolor='none', label='Pareto frontier'),
        Line2D([], [], linestyle='', marker='o', markersize=6.5, color=STATIC_COLOUR,
               label='Static only'),
    ]
    for x, (ltitle, handles, ncol) in zip(
        (0.06, 0.28, 0.45),
        (
            ('Dynamic learning rate ($\\eta_{\\mathrm{dyn}}$)', handles_lr, 2),
            ('Static : dynamic ($\\alpha$)', handles_ratio, 2),
            ('References', handles_ref, 3),
        ),
        strict=True,
    ):
        legend = fig.legend(
            handles=handles,
            title=ltitle,
            ncol=ncol,
            loc='upper left',
            bbox_to_anchor=(x, 0.088),
            title_fontsize=style.FONT['legend'],
            fontsize=style.FONT['legend'] - 0.5,
            handletextpad=0.4,
            columnspacing=0.9,
            frameon=False,
        )
        legend.get_title().set_fontweight('bold')
        legend.get_title().set_ha('left')
        fig.add_artist(legend)
    return fig
