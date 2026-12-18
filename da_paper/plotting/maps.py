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

"""Fig. 3 / A2: maps of the per-basin skill score at 1- and 7-day leads.

Each panel colours the basins by skill-score class; classes are drawn from
the most to the least populated so that rare colours stay visible, and the
share of basins per class is printed in the colour bar. The backdrop is
the Köppen-Geiger main climate group (Beck et al., 2023).
"""

import dataclasses

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib import ticker
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from PIL import Image

from da_paper import config, strata
from da_paper.plotting import style

#: Skill-score class edges in % (open-ended at both ends).
CLASS_EDGES: tuple[float, ...] = (-5, 0, 5, 10, 20, 30)
_RDBU = plt.get_cmap('RdBu')
CLASS_COLOURS = [_RDBU(x) for x in (0.03, 0.25, 0.58, 0.67, 0.77, 0.87, 0.97)]
#: Muted fill of each Köppen-Geiger main group.
GROUP_COLOURS = {
    'A': '#cfe2f3',
    'B': '#f6e3c5',
    'C': '#dcebd1',
    'D': '#e2dfee',
    'E': '#d9dde3',
}
EXTENT = (-130, 160, -50, 72)
POINT_SIZE = 5
LUMINANCE_WEIGHTS = (0.299, 0.587, 0.114)
_DARK_TEXT_THRESHOLD = 0.5


@dataclasses.dataclass(frozen=True)
class Backdrop:
    """Map background: country polygons and the Köppen-Geiger group image.

    Parameters
    ----------
    world : geopandas.GeoDataFrame
        Country boundaries.
    image : np.ndarray
        RGBA image of the climate groups (rows from 90° N).
    extent : tuple
        ``(-180, 180, -90, 90)`` for ``imshow``.
    """

    world: object
    image: np.ndarray
    extent: tuple[float, float, float, float] = (-180.0, 180.0, -90.0, 90.0)


def koppen_group_image(raster_path: str, alpha: float = 0.45) -> np.ndarray:
    """Read the Köppen-Geiger raster and colour it by main group (RGBA)."""
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(raster_path) as im:
        codes = np.asarray(im, dtype=np.uint8)
    lut = np.zeros((256, 4), dtype=np.float32)
    for code in range(1, 31):
        group = strata.koppen_group(pd.Series([code])).iloc[0]
        rgb = GROUP_COLOURS[group].lstrip('#')
        lut[code, :3] = [int(rgb[i : i + 2], 16) / 255 for i in (0, 2, 4)]
        lut[code, 3] = alpha
    return lut[codes]


def _format_lon_lat(ax: plt.Axes) -> None:
    ax.xaxis.set_major_locator(ticker.MultipleLocator(50))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(25))
    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(
            lambda v, _: (
                f'{abs(v):.0f}°{"W" if v < 0 else "E" if v > 0 else ""}'
            )
        )
    )
    ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(
            lambda v, _: (
                'EQ' if v == 0 else f'{abs(v):.0f}°{"S" if v < 0 else "N"}'
            )
        )
    )
    ax.tick_params(length=0)


def _draw_background(ax: plt.Axes, backdrop: Backdrop) -> None:
    backdrop.world.plot(ax=ax, color='#f4f5f7', edgecolor='none', zorder=1)
    ax.imshow(
        backdrop.image,
        extent=backdrop.extent,
        origin='upper',
        interpolation='nearest',
        zorder=1.5,
        aspect='auto',
    )
    backdrop.world.boundary.plot(
        ax=ax, color='#b0b4b9', linewidth=0.35, zorder=1.6
    )
    ax.set_xlim(EXTENT[0], EXTENT[1])
    ax.set_ylim(EXTENT[2], EXTENT[3])
    ax.grid(visible=True, linestyle=':', linewidth=0.4, color='0.7', alpha=0.6)


def _scatter_by_class(
    ax: plt.Axes, lon: np.ndarray, lat: np.ndarray, values: np.ndarray
) -> np.ndarray:
    """Scatter basins class by class (most frequent first); return counts."""
    classes = np.digitize(values, CLASS_EDGES)
    counts = np.bincount(classes, minlength=len(CLASS_COLOURS))
    for z, k in enumerate(np.argsort(-counts)):
        mask = classes == k
        if mask.any():
            ax.scatter(
                lon[mask],
                lat[mask],
                s=POINT_SIZE,
                c=[CLASS_COLOURS[k]],
                edgecolors='white',
                linewidths=0.15,
                zorder=3 + z,
            )
    return counts


def _colourbar(
    fig: plt.Figure, ax: plt.Axes, counts: np.ndarray, label: str
) -> None:
    n_classes = len(CLASS_COLOURS)
    cmap = ListedColormap(CLASS_COLOURS)
    norm = BoundaryNorm(np.arange(n_classes + 1) - 0.5, n_classes)
    pos = ax.get_position()
    cax = fig.add_axes(
        (pos.x0 + 0.12 * pos.width, pos.y0 - 0.075, 0.76 * pos.width, 0.028)
    )
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        orientation='horizontal',
    )
    bar.set_ticks(np.arange(1, n_classes) - 0.5)
    bar.set_ticklabels([f'{e:+.0f}%' for e in CLASS_EDGES])
    bar.ax.tick_params(labelsize=style.FONT['tick'] - 2, length=2)
    total = counts.sum()
    for k, colour in enumerate(CLASS_COLOURS):
        luminance = float(np.dot(LUMINANCE_WEIGHTS, colour[:3]))
        bar.ax.text(
            k,
            0.5,
            f'{100 * counts[k] / total:.0f}%',
            ha='center',
            va='center',
            fontsize=style.FONT['tick'] - 2,
            color='white' if luminance < _DARK_TEXT_THRESHOLD else 'black',
            transform=bar.ax.transData,
        )
    bar.set_label(label, fontsize=style.FONT['label'], fontweight='bold')
    bar.outline.set_linewidth(0.6)


def plot_skill_maps(
    skill: pd.DataFrame,
    basins: pd.DataFrame,
    schemes: tuple[str, str],
    backdrop: Backdrop,
    leads: tuple[int, int] = (1, 7),
) -> plt.Figure:
    """Draw the 2 x 2 skill map (columns: schemes, rows: lead times).

    Parameters
    ----------
    skill : pd.DataFrame
        Skill table containing both ``schemes``.
    basins : pd.DataFrame
        Indexed by basin with ``gauge_lat`` and ``gauge_lon``.
    schemes : tuple[str, str]
        Scheme of the left and of the right column.
    backdrop : Backdrop
        Country boundaries and climate-group image.
    leads : tuple[int, int]
        Lead time of the top and of the bottom row.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.2))
    fig.subplots_adjust(
        left=0.04, right=0.99, top=0.95, bottom=0.16, hspace=0.62, wspace=0.08
    )
    letters = iter('abcd')
    for lead, row in zip(leads, axes, strict=True):
        for scheme, ax in zip(schemes, row, strict=True):
            sub = skill[
                (skill[config.CONFIG] == scheme) & (skill[config.LEAD] == lead)
            ]
            sub = sub.dropna(subset=[config.SKILL]).set_index(config.BASIN)
            values = 100 * sub[config.SKILL].to_numpy()
            coords = basins.loc[sub.index]
            _draw_background(ax, backdrop)
            _format_lon_lat(ax)
            counts = _scatter_by_class(
                ax,
                coords['gauge_lon'].to_numpy(),
                coords['gauge_lat'].to_numpy(),
                values,
            )
            ax.set_title(
                f'({next(letters)}) {scheme}, {lead}-day lead time\n'
                f'median reduction {np.median(values):+.1f}%, '
                f'{100 * np.mean(values > 0):.0f}% of basins improved',
                loc='left',
                fontsize=style.FONT['label'],
            )
            _colourbar(
                fig, ax, counts, f'Reduction in model error at t+{lead} (%)'
            )
    handles = [
        Patch(facecolor=GROUP_COLOURS[g], edgecolor='0.6', label=f'{g} {name}')
        for g, name in strata.KOPPEN_GROUPS.items()
    ]
    fig.legend(
        handles=handles,
        loc='lower center',
        ncol=5,
        title='Köppen-Geiger climate (Beck et al., 2023)',
        title_fontsize=style.FONT['legend'],
        bbox_to_anchor=(0.5, -0.04),
    )
    return fig


def _scatter_custom(
    ax: plt.Axes,
    lon: np.ndarray,
    lat: np.ndarray,
    values: np.ndarray,
    edges: list[float],
    colours: list,
) -> np.ndarray:
    classes = np.digitize(values, edges)
    counts = np.bincount(classes, minlength=len(colours))
    for z, k in enumerate(np.argsort(-counts)):
        mask = classes == k
        if mask.any():
            ax.scatter(
                lon[mask],
                lat[mask],
                s=POINT_SIZE,
                c=[colours[k]],
                edgecolors='white',
                linewidths=0.15,
                zorder=3 + z,
            )
    return counts


def _colourbar_custom(
    fig: plt.Figure,
    ax: plt.Axes,
    counts: np.ndarray,
    edges: list[float],
    colours: list,
    tick_labels: list[str],
    label: str,
) -> None:
    n_classes = len(colours)
    cmap = ListedColormap(colours)
    norm = BoundaryNorm(np.arange(n_classes + 1) - 0.5, n_classes)
    pos = ax.get_position()
    cax = fig.add_axes(
        (pos.x0 + 0.12 * pos.width, pos.y0 - 0.075, 0.76 * pos.width, 0.028)
    )
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        orientation='horizontal',
    )
    bar.set_ticks(np.arange(1, n_classes) - 0.5)
    bar.set_ticklabels(tick_labels)
    bar.ax.tick_params(labelsize=style.FONT['tick'] - 2, length=2)
    total = counts.sum()
    for k, colour in enumerate(colours):
        if isinstance(colour, str):
            h = colour.lstrip('#')
            rgb = (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
        else:
            rgb = colour[:3]
        luminance = float(np.dot(LUMINANCE_WEIGHTS, rgb))
        bar.ax.text(
            k,
            0.5,
            f'{100 * counts[k] / total:.0f}%',
            ha='center',
            va='center',
            fontsize=style.FONT['tick'] - 2,
            color='white' if luminance < _DARK_TEXT_THRESHOLD else 'black',
            transform=bar.ax.transData,
        )
    bar.set_label(label, fontsize=style.FONT['label'], fontweight='bold')
    bar.outline.set_linewidth(0.6)


def plot_spatial_overview(
    skill: pd.DataFrame,
    basins: pd.DataFrame,
    metadata: pd.DataFrame,
    backdrop: Backdrop,
    scheme: str = config.GLOBAL_DA_SPLIT,
) -> plt.Figure:
    """Draw the coherent 2 x 2 spatial overview map for Section 3.5 (Fig. 7).

    (a) 1-day NSE without assimilation; (b) observed lag-1 streamflow
    autocorrelation rho_Q(1); (c) 1-day error reduction under ``scheme``;
    (d) 7-day error reduction under ``scheme``.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.4))
    fig.subplots_adjust(
        left=0.04, right=0.99, top=0.945, bottom=0.16, hspace=0.62, wspace=0.08
    )

    meta = metadata.set_index(config.BASIN).reindex(basins.index)
    lons = basins['gauge_lon'].to_numpy()
    lats = basins['gauge_lat'].to_numpy()
    g_mask = meta['is_gauged'].to_numpy(dtype=bool)

    # (a) 1-day NSE without assimilation
    ax = axes[0, 0]
    nse1 = basins['nse_base_1'].to_numpy(dtype=float)
    nse_edges = [0.0, 0.2, 0.4, 0.6, 0.75, 0.85]
    cmap_nse = plt.get_cmap('YlGnBu')
    nse_cols = ['#B2182B', '#EF8A62', *[cmap_nse(x) for x in (0.28, 0.48, 0.66, 0.82, 0.96)]]
    _draw_background(ax, backdrop)
    _format_lon_lat(ax)
    cnts_a = _scatter_custom(ax, lons, lats, nse1, nse_edges, nse_cols)
    ax.set_title(
        f'(a) 1-day NSE without assimilation\n'
        f'median {np.nanmedian(nse1):.2f} '
        f'(gauged {np.nanmedian(nse1[g_mask]):.2f}, ungauged {np.nanmedian(nse1[~g_mask]):.2f})',
        loc='left',
        fontsize=style.FONT['label'],
    )
    _colourbar_custom(
        fig, ax, cnts_a, nse_edges, nse_cols,
        [f'{e:g}' for e in nse_edges],
        '1-day NSE without assimilation',
    )

    # (b) Observed streamflow persistence rho_Q(1)
    ax = axes[0, 1]
    rho = basins['rho_q1'].to_numpy(dtype=float)
    rho_edges = [0.5, 0.7, 0.85, 0.95]
    cmap_rho = plt.get_cmap('YlGnBu')
    rho_cols = [cmap_rho(x) for x in (0.18, 0.38, 0.58, 0.78, 0.95)]
    _draw_background(ax, backdrop)
    _format_lon_lat(ax)
    cnts_b = _scatter_custom(ax, lons, lats, rho, rho_edges, rho_cols)
    ax.set_title(
        f'(b) Observed streamflow persistence ($\\rho_Q(1)$)\n'
        f'median {np.nanmedian(rho):.2f} '
        f'({100 * np.mean(rho >= 0.95):.0f}% $\\geq$ 0.95, {100 * np.mean(rho < 0.7):.0f}% < 0.70)',
        loc='left',
        fontsize=style.FONT['label'],
    )
    _colourbar_custom(
        fig, ax, cnts_b, rho_edges, rho_cols,
        ['0.50', '0.70', '0.85', '0.95'],
        'Lag-1 streamflow autocorrelation $\\rho_Q(1)$',
    )

    # (c) and (d): 1-day and 7-day error reduction under Gauged vs. Ungauged DA
    for ax, letter, lead in zip((axes[1, 0], axes[1, 1]), ('c', 'd'), (1, 7), strict=True):
        sub = skill[
            (skill[config.CONFIG] == scheme) & (skill[config.LEAD] == lead)
        ].dropna(subset=[config.SKILL]).set_index(config.BASIN)
        vals = 100.0 * sub[config.SKILL].to_numpy()
        coords = basins.loc[sub.index]
        _draw_background(ax, backdrop)
        _format_lon_lat(ax)
        cnts = _scatter_by_class(
            ax,
            coords['gauge_lon'].to_numpy(),
            coords['gauge_lat'].to_numpy(),
            vals,
        )
        ax.set_title(
            f'({letter}) {scheme}, {lead}-day lead time\n'
            f'median reduction {np.median(vals):+.1f}%, '
            f'{100 * np.mean(vals > 0):.0f}% of basins improved',
            loc='left',
            fontsize=style.FONT['label'],
        )
        _colourbar(
            fig, ax, cnts, f'Reduction in model error at t+{lead} (%)'
        )

    handles = [
        Patch(facecolor=GROUP_COLOURS[g], edgecolor='0.6', label=f'{g} {name}')
        for g, name in strata.KOPPEN_GROUPS.items()
    ]
    fig.legend(
        handles=handles,
        loc='lower center',
        ncol=5,
        title='Köppen-Geiger climate (Beck et al., 2023)',
        title_fontsize=style.FONT['legend'],
        bbox_to_anchor=(0.5, -0.04),
    )
    return fig
