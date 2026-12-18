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

"""Catchment stratifications: characteristic classes, climate groups, regions.

The class edges of Fig. 4 / A3 and the Results text, the Köppen-Geiger
main groups of Table 3 and the geographic regions quoted in Sect. 3.3 are
defined here and nowhere else.
"""

import dataclasses

import numpy as np
import pandas as pd

from da_paper import config, io


@dataclasses.dataclass(frozen=True)
class Characteristic:
    """One catchment characteristic and its four classes.

    Parameters
    ----------
    column : str
        Column of the basin frame returned by :func:`basin_frame`.
    label : str
        Axis / row label.
    edges : tuple[float, ...]
        Five increasing edges (first ``-inf``, last ``inf``); classes are
        left-closed, right-open.
    classes : tuple[str, ...]
        Four class names, lowest to highest.
    fmt : str
        Format spec for the edge values in range labels.
    """

    column: str
    label: str
    edges: tuple[float, ...]
    classes: tuple[str, ...]
    fmt: str = 'g'

    def cut(self, values: pd.Series) -> pd.Series:
        """Assign every basin to a class (ordered categorical)."""
        return pd.cut(
            values.astype(float),
            list(self.edges),
            right=False,
            labels=list(self.classes),
        )

    def range_label(self, i: int) -> str:
        """Format the range of class ``i`` (``< 0.7``, ``0.7–0.85``)."""
        lo, hi = self.edges[i], self.edges[i + 1]
        if np.isinf(lo):
            return f'< {hi:{self.fmt}}'
        if np.isinf(hi):
            return f'≥ {lo:{self.fmt}}'
        return f'{lo:{self.fmt}}–{hi:{self.fmt}}'


INF = float('inf')
#: HydroATLAS stores lake area fraction ``lka_pc_sse`` in tenths of a percent.
_HYDROATLAS_TENTHS_PER_PCT = 10.0
FLOW_PERSISTENCE = Characteristic(
    'rho_q1',
    'Flow persistence $\\rho_Q(1)$',
    (-INF, 0.7, 0.85, 0.95, INF),
    ('Flashy', 'Moderate', 'Persistent', 'Very persistent'),
)
BASELINE_NSE = Characteristic(
    'nse_base_1',
    'NSE without assimilation (1-day lead)',
    (-INF, 0.2, 0.6, 0.85, INF),
    ('Poor', 'Weak', 'Good', 'Strong'),
)
AREA = Characteristic(
    'area',
    'Catchment area (km²)',
    (-INF, 100, 500, 2000, INF),
    ('Small', 'Medium', 'Large', 'Very large'),
    fmt=',.0f',
)
SNOW_FRACTION = Characteristic(
    'frac_snow',
    'Snow fraction of precipitation',
    (-INF, 0.01, 0.15, 0.3, INF),
    ('Rain-fed', 'Light snow', 'Mixed', 'Snow-dominated'),
)
MEAN_PRECIPITATION = Characteristic(
    'p_mean',
    'Mean precipitation (mm d⁻¹)',
    (-INF, 2.5, 3.25, 4.0, INF),
    ('Low', 'Moderate', 'High', 'Very high'),
)
SOIL_SAND = Characteristic(
    'snd_pc_sav',
    'Soil sand fraction (%)',
    (-INF, 35, 45, 55, INF),
    ('Low', 'Moderate', 'High', 'Very high'),
)
SURFACE_WATER = Characteristic(
    'surf_water_pct',
    'Lake & wetland extent (%)',
    (-INF, 0.5, 5, 20, INF),
    ('Negligible', 'Low', 'Moderate', 'High'),
)
#: The seven characteristics of Fig. 4 / A3, in figure order.
CHARACTERISTICS: tuple[Characteristic, ...] = (
    FLOW_PERSISTENCE,
    BASELINE_NSE,
    AREA,
    SNOW_FRACTION,
    MEAN_PRECIPITATION,
    SOIL_SAND,
    SURFACE_WATER,
)
#: Attributes read from ``attributes.zarr``.
ATTRIBUTE_VARIABLES: tuple[str, ...] = (
    'gauge_lat',
    'gauge_lon',
    'area',
    'frac_snow',
    'p_mean',
    'snd_pc_sav',
    'lka_pc_sse',
    'wet_pc_sg1',
)

#: Köppen-Geiger main group of every class code (Beck et al., 2023).
KOPPEN_GROUPS: dict[str, str] = {
    'A': 'Tropical',
    'B': 'Arid',
    'C': 'Temperate',
    'D': 'Cold',
    'E': 'Polar',
}
_GROUP_OF_CODE = (
    dict.fromkeys(range(1, 4), 'A')
    | dict.fromkeys(range(4, 8), 'B')
    | dict.fromkeys(range(8, 17), 'C')
    | dict.fromkeys(range(17, 29), 'D')
    | dict.fromkeys(range(29, 31), 'E')
)


def koppen_group(codes: pd.Series) -> pd.Series:
    """Map Köppen-Geiger class codes to their main group letter (A-E)."""
    return codes.map(_GROUP_OF_CODE).rename('koppen_group')


# Geographic regions (Sect. 3.3). Boundaries follow the original analysis:
# the United States is split at 100° W, with CONUS taken as 24-49° N and
# east of 125° W; the remaining CAMELS / HYSETS gauges are in Canada.
_LAT_CONUS = (24.0, 49.0)
_LON_CONUS_WEST = -125.0
_LON_US_SPLIT = -100.0


def region(basin: str, lat: float, lon: float) -> str:  # noqa: PLR0911
    """Classify a gauge into a geographic region (a flat decision list)."""
    source = basin.split('_', maxsplit=1)[0]
    if source in ('camels', 'hysets'):
        if _LAT_CONUS[0] < lat < _LAT_CONUS[1] and lon > _LON_CONUS_WEST:
            return 'Eastern US' if lon > _LON_US_SPLIT else 'Western US'
        return 'Canada'
    if source == 'camelsgb':
        return 'Great Britain'
    if source == 'GRDC':
        if -30 < lon < 45 and lat > 35:  # noqa: PLR2004
            return 'Europe (GRDC)'
        if lat < 15 and lon < -30:  # noqa: PLR2004
            return 'South America (GRDC)'
        if lat < 0 and 10 < lon < 60:  # noqa: PLR2004
            return 'Southern Africa (GRDC)'
        if lon > 100:  # noqa: PLR2004
            return 'Australia (GRDC)'
        return 'Other GRDC'
    return source


def basin_frame(paths: config.Paths, skill: pd.DataFrame) -> pd.DataFrame:
    """Assemble the per-basin attributes needed by the stratified analyses.

    Parameters
    ----------
    paths : Paths
        Data locations.
    skill : pd.DataFrame
        A skill table (any configuration) providing ``nse_base`` at a 1-day
        lead time.

    Returns
    -------
    pd.DataFrame
        Indexed by basin: ``gauge_lat``, ``gauge_lon``, ``area``,
        ``frac_snow``, ``p_mean``, ``snd_pc_sav``, ``lka_pc_sse``,
        ``wet_pc_sg1``, ``surf_water_pct``, ``rho_q1``, ``nse_base_1``,
        ``koppen_code``, ``koppen_group``, ``region``.
    """
    basins = pd.Index(sorted(skill[config.BASIN].unique()), name=config.BASIN)
    out = io.load_attributes(paths, ATTRIBUTE_VARIABLES).reindex(basins)
    out['surf_water_pct'] = out['lka_pc_sse'].fillna(
        0.0
    ) / _HYDROATLAS_TENTHS_PER_PCT + out['wet_pc_sg1'].fillna(0.0)
    out['rho_q1'] = io.load_flow_persistence(paths).reindex(basins)
    lead1 = skill[skill[config.LEAD] == 1]
    out['nse_base_1'] = (
        lead1.groupby(config.BASIN)[config.NSE_BASE].first().reindex(basins)
    )
    codes = io.load_koppen_classes(paths).reindex(basins)
    out['koppen_code'] = codes
    out['koppen_group'] = koppen_group(codes)
    out['region'] = [
        region(b, la, lo)
        for b, la, lo in zip(
            basins, out['gauge_lat'], out['gauge_lon'], strict=True
        )
    ]
    return out


def class_table(
    skill: pd.DataFrame,
    basins: pd.DataFrame,
    schemes: tuple[str, ...],
    leads: tuple[int, ...] = (1, 7),
    characteristics: tuple[Characteristic, ...] = CHARACTERISTICS,
    include_koppen: bool = True,
) -> pd.DataFrame:
    """Median and 10th-percentile skill score per catchment class.

    Parameters
    ----------
    skill : pd.DataFrame
        Skill table containing ``schemes``.
    basins : pd.DataFrame
        Output of :func:`basin_frame`.
    schemes : tuple[str, ...]
        Schemes to tabulate (columns of Fig. 4).
    leads : tuple[int, ...]
        Lead times to tabulate.
    characteristics : tuple[Characteristic, ...]
        Characteristics to stratify by.
    include_koppen : bool
        If True, append the five Köppen–Geiger climate groups (A–E) as an
        additional characteristic section.

    Returns
    -------
    pd.DataFrame
        One row per (characteristic, class): ``characteristic``, ``class``,
        ``range``, ``n`` and, for every lead and scheme, ``median t+L
        <scheme>`` and ``p10 t+L <scheme>`` in %.
    """
    wide = (
        skill[
            skill[config.LEAD].isin(leads) & skill[config.CONFIG].isin(schemes)
        ]
        .pivot_table(
            index=config.BASIN,
            columns=[config.CONFIG, config.LEAD],
            values=config.SKILL,
        )
        .reindex(basins.index)
        * 100
    )
    rows = []
    for char in characteristics:
        classes = char.cut(basins[char.column])
        for i, name in enumerate(char.classes):
            members = wide[classes == name]
            row = {
                'characteristic': char.label,
                'class': name,
                'range': char.range_label(i),
                'n': len(members),
            }
            for lead in leads:
                for scheme in schemes:
                    values = members[(scheme, lead)]
                    row[f'median t+{lead} {scheme}'] = values.median()
                    row[f'p10 t+{lead} {scheme}'] = values.quantile(0.1)
            rows.append(row)
    if include_koppen and 'koppen_group' in basins.columns:
        for letter, desc in KOPPEN_GROUPS.items():
            members = wide[basins['koppen_group'] == letter]
            row = {
                'characteristic': 'Köppen–Geiger climate group',
                'class': desc,
                'range': f'Group {letter}',
                'n': len(members),
            }
            for lead in leads:
                for scheme in schemes:
                    values = members[(scheme, lead)]
                    row[f'median t+{lead} {scheme}'] = values.median()
                    row[f'p10 t+{lead} {scheme}'] = values.quantile(0.1)
            rows.append(row)
    return pd.DataFrame(rows)
