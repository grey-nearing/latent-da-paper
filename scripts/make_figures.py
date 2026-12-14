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

"""Generate every figure of the manuscript (Figs. 2-10, C1-C2, D1) from scratch.

Note: Catchment-characteristics skill stratification is rendered as native
color-coded tables (Table 7 in Sect. 3.5 and Table C2 in Appendix C) by
``scripts/make_tables.py``.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
from collections.abc import Callable

import pandas as pd

from da_paper import config, io, loyo, strata
from da_paper.plotting import (
    case_studies,
    cdf,
    flood_rp_plots,
    maps,
    overview,
    risk_return,
    style,
)

LOGGER = logging.getLogger(__name__)

MAIN_METHODS = (
    config.GLOBAL_DA,
    config.GLOBAL_DA_SPLIT,
    config.ORACLE_DA,
    config.GLOBAL_PP,
    config.ORACLE_PP,
)
LOYO_METHODS = (
    config.GLOBAL_DA,
    config.GLOBAL_DA_SPLIT,
    config.PER_BASIN_DA,
    config.GLOBAL_PP,
    config.PER_BASIN_PP,
)


@dataclasses.dataclass
class _Inputs:
    paths: config.Paths
    protocol: loyo.Protocol
    basins: pd.DataFrame
    backdrop: maps.Backdrop | None = None

    def get_backdrop(self) -> maps.Backdrop:
        if self.backdrop is None:
            self.backdrop = maps.Backdrop(
                world=io.load_basemap(self.paths),
                image=maps.koppen_group_image(io.koppen_raster_path(self.paths)),
            )
        return self.backdrop


def _fig02(inp: _Inputs) -> None:
    fig = overview.plot_gauge_map(
        inp.protocol.metadata,
        io.load_training_non_eval(inp.paths),
        inp.get_backdrop().world,
    )
    style.save(fig, inp.paths.figures, 'fig02_gauge_map')


def _fig03(inp: _Inputs) -> None:
    fig = overview.plot_forcing_availability(
        io.load_data_timeline(inp.paths), len(inp.protocol.basins)
    )
    style.save(fig, inp.paths.figures, 'fig03_forcing_availability')


def _fig04(inp: _Inputs) -> None:
    fig = overview.plot_baseline_nse_map(
        inp.protocol.skill, inp.protocol.metadata, inp.get_backdrop()
    )
    style.save(fig, inp.paths.figures, 'fig04_baseline_nse_map')


def _fig05(inp: _Inputs) -> None:
    fig = cdf.plot_skill_distribution(inp.protocol.skill, MAIN_METHODS)
    style.save(fig, inp.paths.figures, 'fig05_skill_distribution')


def _fig06(inp: _Inputs) -> None:
    fig = overview.plot_gauged_vs_ungauged_skill(
        inp.protocol.skill, inp.protocol.metadata
    )
    style.save(fig, inp.paths.figures, 'fig06_gauged_vs_ungauged')


def _fig07(inp: _Inputs) -> None:
    choice = inp.protocol.in_sample.set_index('method').loc[
        config.GLOBAL_DA, 'global_choice'
    ]
    fig = risk_return.plot_risk_return(
        inp.protocol.in_sample_skill, inp.protocol.skill, str(choice)
    )
    style.save(fig, inp.paths.figures, 'fig07_risk_return')


def _fig08(inp: _Inputs) -> None:
    fig = overview.plot_risk_return_gauged_ungauged(
        inp.protocol.in_sample_skill,
        inp.protocol.skill,
        inp.protocol.metadata,
        inp.protocol.in_sample,
    )
    style.save(fig, inp.paths.figures, 'fig08_risk_return_gauged_ungauged')


def _fig09(inp: _Inputs) -> None:
    fig = maps.plot_skill_maps(
        inp.protocol.skill,
        inp.basins,
        (config.GLOBAL_DA_SPLIT, config.ORACLE_DA),
        inp.get_backdrop(),
    )
    style.save(fig, inp.paths.figures, 'fig09_skill_map')


def _fig10(inp: _Inputs) -> None:
    cases, forecasts, forcing = io.load_case_studies(inp.paths)
    fig = case_studies.plot_case_studies(cases, forecasts, forcing)
    style.save(fig, inp.paths.figures, 'fig10_case_studies')


def _figC1(inp: _Inputs) -> None:
    fig = cdf.plot_skill_distribution(inp.protocol.skill, LOYO_METHODS)
    style.save(fig, inp.paths.figures, 'figC1_skill_distribution_loyo')


def _figC2(inp: _Inputs) -> None:
    fig = maps.plot_skill_maps(
        inp.protocol.skill,
        inp.basins,
        (config.GLOBAL_DA, config.PER_BASIN_DA),
        inp.get_backdrop(),
    )
    style.save(fig, inp.paths.figures, 'figC2_skill_map_loyo')


def _figD1(inp: _Inputs) -> None:
    rp_stats = io.load_flood_rp_stats(inp.paths)
    fig = flood_rp_plots.plot_flood_return_periods(rp_stats)
    style.save(fig, inp.paths.figures, 'figD1_flood_return_periods')


FIGURES: dict[str, Callable[[_Inputs], None]] = {
    '2': _fig02,
    '3': _fig03,
    '4': _fig04,
    '5': _fig05,
    '6': _fig06,
    '7': _fig07,
    '8': _fig08,
    '9': _fig09,
    '10': _fig10,
    'C1': _figC1,
    'C2': _figC2,
    'D1': _figD1,
}


def _get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--data-dir', help='released archive (DA_DATA_DIR)')
    parser.add_argument('--output-dir', help='outputs root (DA_OUTPUT_DIR)')
    parser.add_argument(
        '--figure', nargs='+', choices=list(FIGURES), default=list(FIGURES)
    )
    return parser.parse_args()


def _main() -> None:
    args = _get_args()
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s %(name)s: %(message)s'
    )
    style.apply_rc()
    paths = config.Paths.from_env(args.data_dir, args.output_dir)
    protocol = io.load_protocol(paths)
    inp = _Inputs(paths, protocol, strata.basin_frame(paths, protocol.skill))
    for key in args.figure:
        LOGGER.info('Building Figure %s', key)
        FIGURES[key](inp)
    LOGGER.info('Done; all figures written to %s', paths.figures)


if __name__ == '__main__':
    _main()
