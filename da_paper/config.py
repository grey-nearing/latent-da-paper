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

"""Experimental protocol constants and released-archive paths.

Everything the paper's evaluation protocol depends on is defined once
here: evaluation years (2019-2022), lead times (1-7 days), selection
objective (mean SSNSE over leads 4-7), minimum sample sizes, method
names, and paths resolved from ``DA_DATA_DIR`` and ``DA_OUTPUT_DIR``.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

# ---------------------------------------------------------------- protocol
#: Evaluation (and leave-one-year-out fold) years — strictly post-2018.
YEARS: tuple[int, ...] = (2019, 2020, 2021, 2022)
#: Forecast lead times in days.
LEADS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)
#: Lead times whose mean skill score is the selection objective.
SELECTION_LEADS: tuple[int, ...] = (4, 5, 6, 7)
#: Minimum valid (obs, sim) pairs for an NSE from sufficient statistics.
MIN_VALID_DAYS: int = 10
#: Minimum valid days at a 1-day lead time per year and setting.
MIN_DAYS_PER_YEAR: int = 30
#: Skill scores below this threshold (in %) count a gauge as "harmed".
HARM_THRESHOLD_PCT: float = -5.0

# ---------------------------------------------------------------- settings
#: Assimilation window lengths in days.
WINDOWS: tuple[int, ...] = (7, 14, 30, 90)
#: Dynamic learning rates swept in the 112-setting experiment.
LEARNING_RATES: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1)
#: Static-to-dynamic learning-rate ratios (HS and T families only).
RATIOS: tuple[float, ...] = (0.1, 0.3, 1.0)
#: Embedding families: S = static only, HS = Es + El1, T = Es + El1 + El2.
FAMILIES: tuple[str, ...] = ('S', 'HS', 'T')
#: Autoregressive post-processing lag orders evaluated in Appendix B.
ARP_ORDERS: tuple[int, ...] = (1, 2, 3, 7, 30)

# ----------------------------------------------------------------- methods
BASELINE = 'baseline'
GLOBAL_DA = 'Global DA'
GLOBAL_DA_SPLIT = 'Global DA (gauged/ungauged)'
GLOBAL_PP = 'Global PP'
PER_BASIN_DA = 'Per-basin DA'
PER_BASIN_PP = 'Per-basin PP'
ORACLE_DA = 'Oracle DA'
ORACLE_PP = 'Oracle PP'
IN_SAMPLE_GLOBAL_DA = 'In-sample Global DA'

#: Out-of-sample updating methods, in manuscript order.
LOYO_METHODS: tuple[str, ...] = (
    GLOBAL_DA,
    GLOBAL_DA_SPLIT,
    GLOBAL_PP,
    PER_BASIN_DA,
    PER_BASIN_PP,
)
#: In-sample retrospective upper bounds.
ORACLE_METHODS: tuple[str, ...] = (ORACLE_DA, ORACLE_PP)
#: All seven evaluated updating methods, in manuscript order.
ALL_METHODS: tuple[str, ...] = (*LOYO_METHODS, *ORACLE_METHODS)

#: Mapping from AR(30) raw names in yearly_sums_post_processing_arp.parquet.
AR30_TO_METHOD: dict[str, str] = {
    'Global Rec-AR(30)': GLOBAL_PP,
    'Per-basin Rec-AR(30)': PER_BASIN_PP,
    'Oracle Rec-AR(30)': ORACLE_PP,
}


def window_method(window: int, *, split: bool = False) -> str:
    """Return the Global DA method name for one assimilation window length."""
    if split:
        return f'{GLOBAL_DA_SPLIT} w{window}'
    return f'{GLOBAL_DA} w{window}'


# ------------------------------------------------------------ case studies
CASE_STUDIES: tuple[tuple[str, str, int], ...] = (
    ('GRDC_4149950', 'Peace River at Arcadia, USA', 2022),
    ('GRDC_6341500', 'Tollense at Klempenow, Germany', 2020),
    ('camelsgb_39027', 'River Pang at Pangbourne, UK', 2020),
    ('camelsbr_84949000', 'Rio Turvo at Turvo, Brazil', 2020),
)

# ----------------------------------------------------------------- columns
BASIN = 'basin'
CONFIG = 'config'
YEAR = 'year'
LEAD = 'lead'
SUM_COLUMNS: tuple[str, ...] = ('n', 'so', 'soo', 'ss', 'sss', 'sos')
NSE = 'nse'
NSE_BASE = 'nse_base'
SKILL = 'ss'

# ----------------------------------------------------------------- subdatasets
SUBDATASET_ORDER: tuple[tuple[str, str], ...] = (
    ('HYSETS', 'Arsenault et al. (2020)'),
    ('GRDC', 'Färber et al. (2025)'),
    ('CAMELS-US', 'Newman et al. (2015); Addor et al. (2017)'),
    ('CAMELS-GB', 'Coxon et al. (2020)'),
    ('Caravan-IL', 'Morin (2024)'),
    ('CAMELS-BR', 'Chagas et al. (2020)'),
    ('LamaH-Ice', 'Helgason and Nijssen (2024)'),
    ('CAMELS-AUS', 'Fowler et al. (2021); Fowler et al. (2025)'),
)


# ------------------------------------------------------------------- paths
@dataclasses.dataclass(frozen=True)
class Paths:
    """Locations of released archive inputs and generated outputs."""

    data_dir: Path
    output_dir: Path

    @classmethod
    def from_env(
        cls,
        data_dir: str | os.PathLike | None = None,
        output_dir: str | os.PathLike | None = None,
    ) -> Paths:
        """Resolve paths from arguments, else environment, else defaults."""
        root = Path(__file__).resolve().parent.parent
        data = data_dir or os.environ.get('DA_DATA_DIR') or root / 'data'
        out = output_dir or os.environ.get('DA_OUTPUT_DIR') or root / 'outputs'
        return cls(Path(data).expanduser(), Path(out).expanduser())

    @property
    def precomputed(self) -> Path:
        return self.data_dir / 'precomputed'

    @property
    def attributes_zarr(self) -> Path:
        env = os.environ.get('DA_ATTRIBUTES_ZARR')
        return Path(env) if env else self.data_dir / 'attributes.zarr'

    @property
    def evaluation_metadata(self) -> Path:
        return self.data_dir / 'evaluation_basins_metadata.csv'

    @property
    def training_non_eval(self) -> Path:
        return self.data_dir / 'training_basins_non_eval.csv'

    @property
    def data_timeline(self) -> Path:
        return self.data_dir / 'data_availability_timeline.csv'

    @property
    def flood_rp_stats(self) -> Path:
        return self.precomputed / 'flood_rp_basin_stats.npz'

    @property
    def koppen_dir(self) -> Path:
        return self.data_dir / 'koppen_geiger'

    @property
    def basemap(self) -> Path:
        return self.data_dir / 'basemap' / 'ne_110m_admin_0_countries.shp'

    @property
    def case_studies(self) -> Path:
        return self.data_dir / 'case_studies'

    @property
    def figures(self) -> Path:
        return self.output_dir / 'figures'

    @property
    def tables(self) -> Path:
        return self.output_dir / 'tables'

    @property
    def loyo(self) -> Path:
        return self.output_dir / 'loyo'
