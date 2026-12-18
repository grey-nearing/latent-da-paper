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

"""Figures 5 & C1: skill-score CDFs at 1, 3, and 7 days and NSE box plots."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from da_paper import config
from da_paper.plotting import style

CDF_LEADS: tuple[int, ...] = (1, 3, 7)
CDF_XLIM = (-25.0, 65.0)
BOX_WHISKERS = (10, 90)
LEGEND_GAP = 0.078


def _ecdf(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(values.dropna().to_numpy())
    return x, np.arange(1, len(x) + 1) / len(x)


def _draw_cdf_panel(
    ax: plt.Axes, skill: pd.DataFrame, methods: tuple[str, ...], lead: int
) -> None:
    sub = skill[skill[config.LEAD] == lead]
    for method in methods:
        values = 100.0 * sub.loc[sub[config.CONFIG] == method, config.SKILL]
        x, y = _ecdf(values)
        ax.plot(
            x, y,
            color=style.COLOURS[method],
            linestyle=style.LINESTYLES[method],
            linewidth=2.3,
            zorder=4,
        )
    ax.axvline(0, color='black', linewidth=1.6, zorder=3)
    ax.axhline(0.5, color='#9aa0a6', linewidth=0.9, linestyle=':', zorder=2)
    ax.set_xlim(*CDF_XLIM)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(style.percent_formatter())
    ax.set_xticks([-20, 0, 20, 40, 60])
    ax.grid(visible=True, linestyle='--', alpha=0.4)


def _draw_box_panel(
    ax: plt.Axes, skill: pd.DataFrame, methods: tuple[str, ...]
) -> float:
    members = [config.BASELINE, *methods]
    n_m = len(members)
    box_w = 0.72 / n_m
    step = box_w + 0.02
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * step

    for method, offset in zip(members, offsets, strict=True):
        series = []
        for lead in config.LEADS:
            sub = skill[skill[config.LEAD] == lead]
            if method == config.BASELINE:
                values = sub.groupby(config.BASIN)[config.NSE_BASE].first()
            else:
                values = sub.loc[sub[config.CONFIG] == method, config.NSE]
            series.append(values.dropna().to_numpy())
        ax.boxplot(
            series,
            positions=np.array(config.LEADS) + offset,
            widths=box_w,
            whis=BOX_WHISKERS,
            showfliers=False,
            patch_artist=True,
            boxprops={
                'facecolor': style.COLOURS[method],
                'edgecolor': 'black',
                'linewidth': 0.75,
            },
            medianprops={'color': 'black', 'linewidth': 1.8},
            whiskerprops={'linewidth': 0.85},
            capprops={'linewidth': 0.85},
            zorder=3,
        )
    lead1 = skill[skill[config.LEAD] == 1]
    reference = float(
        lead1.groupby(config.BASIN)[config.NSE_BASE].first().median()
    )
    ax.axhline(
        reference, color='black', linestyle='--', linewidth=1.6, zorder=4
    )
    ax.set_xticks(list(config.LEADS))
    ax.set_xticklabels([str(lead) for lead in config.LEADS])
    ax.set_xlim(0.4, len(config.LEADS) + 0.6)
    ax.set_ylim(-0.25, 1.02)
    ax.set_xlabel('Lead time (days)')
    ax.set_ylabel('Per-basin NSE')
    ax.grid(visible=True, linestyle='--', alpha=0.4)
    return reference


def plot_skill_distribution(
    skill: pd.DataFrame, methods: tuple[str, ...]
) -> plt.Figure:
    """Draw the four-panel skill distribution figure (Fig. 5 & Fig. C1)."""
    fig = plt.figure(figsize=(12.6, 9.2))
    grid = fig.add_gridspec(
        2, 1, height_ratios=(0.78, 1.12), hspace=0.64, top=0.95, bottom=0.115
    )
    top = grid[0].subgridspec(1, len(CDF_LEADS), wspace=0.18)
    axes = [fig.add_subplot(top[i]) for i in range(len(CDF_LEADS))]
    for i, (ax, lead) in enumerate(zip(axes, CDF_LEADS, strict=True)):
        _draw_cdf_panel(ax, skill, methods, lead)
        ax.set_title(f'({"abc"[i]}) {lead}-day lead time', loc='left')
        if i > 0:
            ax.tick_params(labelleft=False)
    axes[0].set_ylabel('Fraction of basins')
    axes[1].set_xlabel('Reduction in model error (%)')

    ax_box = fig.add_subplot(grid[1])
    reference = _draw_box_panel(ax_box, skill, methods)
    ax_box.set_title('(d) Per-basin NSE across lead times', loc='left')

    line_handles = [
        Line2D(
            [], [], color=style.COLOURS[m], linestyle=style.LINESTYLES[m],
            linewidth=2.3, label=m,
        )
        for m in methods
    ] + [
        Line2D([], [], color='black', linewidth=1.6, label='Model without assimilation (0%)'),
        Line2D([], [], color='#9aa0a6', linestyle=':', linewidth=0.9, label='Median basin'),
    ]
    legend_y = axes[1].get_position().y0 - LEGEND_GAP
    fig.legend(
        handles=line_handles, loc='upper center',
        bbox_to_anchor=(0.5, legend_y), ncol=4,
        handlelength=2.4, columnspacing=1.2, fontsize=9.8,
    )

    box_handles = [
        Patch(facecolor=style.COLOURS[m], edgecolor='black', label=m)
        for m in (config.BASELINE, *methods)
    ]
    box_handles[0].set_label('Model without assimilation')
    box_handles += [
        Line2D([], [], color='black', linewidth=1.8, label='Median'),
        Patch(facecolor='white', edgecolor='black', label='Box = IQR, whiskers = 10th–90th pct'),
        Line2D(
            [], [], color='black', linestyle='--', linewidth=1.6,
            label=f'1-day lead median without assimilation ({reference:.2f})',
        ),
    ]
    fig.legend(
        handles=box_handles, loc='upper center',
        bbox_to_anchor=(0.5, 0.045), ncol=3,
        handlelength=1.6, columnspacing=1.4, fontsize=10.0,
    )
    return fig
