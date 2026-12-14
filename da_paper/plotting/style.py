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

"""Shared figure style: CVD-safe colours, line styles, rc params, saving."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from da_paper import config

LOGGER = logging.getLogger(__name__)

COLOURS: dict[str, str] = {
    config.BASELINE: '#808080',
    'Baseline': '#808080',
    config.GLOBAL_DA: '#785EF0',
    config.GLOBAL_DA_SPLIT: '#009E73',
    config.PER_BASIN_DA: '#33BBEE',
    config.ORACLE_DA: '#0072B2',
    config.GLOBAL_PP: '#E69F00',
    config.PER_BASIN_PP: '#EE3377',
    config.ORACLE_PP: '#CC3311',
}
LINESTYLES: dict[str, str] = {
    config.BASELINE: '-',
    'Baseline': '-',
    config.GLOBAL_DA: '-',
    config.GLOBAL_DA_SPLIT: '-',
    config.PER_BASIN_DA: '--',
    config.ORACLE_DA: '--',
    config.GLOBAL_PP: '-.',
    config.PER_BASIN_PP: ':',
    config.ORACLE_PP: ':',
}
RAIN_COLOUR = '#1f78b4'
SNOW_COLOUR = '#b0b0b0'
GRID_KWARGS = {'alpha': 0.3, 'linewidth': 0.6}

FONT = {'tick': 11, 'label': 13, 'title': 14, 'legend': 11, 'annotation': 11}


def apply_rc() -> None:
    """Set rc parameters shared by all figures (call once per script)."""
    mpl.use('Agg')
    plt.rcParams.update(
        {
            'font.family': 'DejaVu Sans',
            'font.size': FONT['tick'],
            'axes.labelsize': FONT['label'],
            'axes.titlesize': FONT['title'],
            'axes.titleweight': 'bold',
            'axes.labelweight': 'bold',
            'xtick.labelsize': FONT['tick'],
            'ytick.labelsize': FONT['tick'],
            'legend.fontsize': FONT['legend'],
            'legend.frameon': False,
            'axes.grid': True,
            'grid.alpha': GRID_KWARGS['alpha'],
            'grid.linewidth': GRID_KWARGS['linewidth'],
            'savefig.dpi': 300,
            'savefig.facecolor': 'white',
            'pdf.fonttype': 42,
        }
    )


def percent_formatter(decimals: int = 0) -> FuncFormatter:
    """Tick formatter ``+20%`` / ``0%`` / ``-5%``."""

    def _fmt(value: float, _: int) -> str:
        if abs(value) < 1e-9:
            return '0%'
        return f'{value:+.{decimals}f}%'

    return FuncFormatter(_fmt)


def learning_rate_colours() -> dict[float, tuple]:
    """Viridis colour of every dynamic learning rate (low = dark)."""
    cmap = plt.get_cmap('viridis')
    rates = config.LEARNING_RATES
    return {
        lr: cmap(i / (len(rates) - 1)) for i, lr in enumerate(sorted(rates))
    }


def save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    """Write ``<stem>.png`` (300 dpi) and ``<stem>.pdf``; close figure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(
            out_dir / f'{stem}.{ext}', bbox_inches='tight', facecolor='white'
        )
    plt.close(fig)
    LOGGER.info('Wrote %s/%s.{png,pdf}', out_dir, stem)
