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

"""End-to-end reproducibility & internal-consistency tests on N = 4,499."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from da_paper import config, io

BANNED_TERMS = (
    r'\bpooled\b',
    r'\btwo-tier\b',
    r'\bunseen\b',
    r'\bcohort\b',
    r'\bbaseline\b',
    r'\bstratif\w*',
    r'\bflood-onset\b',
    r'gauged/ungauged',
)


@pytest.fixture(scope='module')
def paths() -> config.Paths:
    p = config.Paths.from_env()
    if not (p.loyo / 'method_skill.parquet').exists():
        pytest.skip('Run scripts/run_all.sh first to populate outputs/')
    return p


def test_exact_4499_basin_set(paths: config.Paths) -> None:
    proto = io.load_protocol(paths)
    assert len(proto.basins) == 4499
    assert int(proto.metadata['is_gauged'].sum()) == 3094
    assert int((~proto.metadata['is_gauged']).sum()) == 1405
    # Zero NaN SSNSE across all 7 main methods and all 7 leads
    main = proto.skill[proto.skill[config.CONFIG].isin(config.ALL_METHODS)]
    assert len(main) == 4499 * len(config.ALL_METHODS) * len(config.LEADS)
    assert main[config.SKILL].notna().all()


def test_all_tables_and_figures_exist_and_clean(paths: config.Paths) -> None:
    expected_tables = [
        'table01_subdatasets',
        'table03_skill_by_lead',
        'table04_marginals',
        'table05_window_length',
        'table06_kge_decomposition',
        'table07_catchment_characteristics',
        'table08_climate_groups',
        'table09_case_studies',
        'tableB1_arp_sensitivity',
        'tableC1_causal7d',
        'tableC2_lead_f1',
        'tableC3_5yr_decomp',
        'tableC4_phase',
        'tableC5_fhv',
        'tableD1_wilcoxon_ssnse',
        'tableD2_wilcoxon_fhv',
        'tableD3_bootstrap_rp',
        'tableE1_catchment_characteristics_loyo',
    ]
    for stem in expected_tables:
        for ext in ('csv', 'md', 'tex'):
            p = paths.tables / f'{stem}.{ext}'
            assert p.exists() and p.stat().st_size > 0, f'Missing {p}'
        md_txt = (paths.tables / f'{stem}.md').read_text()
        for pat in BANNED_TERMS:
            assert not re.search(pat, md_txt, re.I), f'Banned {pat} in {stem}.md'

    expected_figs = [
        'fig02_gauge_map',
        'fig03_forcing_availability',
        'fig04_baseline_nse_map',
        'fig05_skill_distribution',
        'fig06_gauged_vs_ungauged',
        'fig07_risk_return',
        'fig08_risk_return_gauged_ungauged',
        'fig09_skill_map',
        'fig10_case_studies',
        'figC1_return_periods',
        'figE1_skill_distribution_loyo',
        'figE2_skill_map_loyo',
    ]
    for stem in expected_figs:
        for ext in ('png', 'pdf'):
            p = paths.figures / f'{stem}.{ext}'
            assert p.exists() and p.stat().st_size > 5000, f'Missing {p}'


def test_cross_table_identities(paths: config.Paths) -> None:
    t1 = pd.read_csv(paths.tables / 'table01_subdatasets.csv')
    tot = t1[t1['sub_dataset'] == 'Total'].iloc[0]
    assert int(tot['stations']) == 4499
    assert int(tot['gauged']) == 3094
    assert int(tot['ungauged']) == 1405
    assert int(t1[t1['sub_dataset'] != 'Total']['stations'].sum()) == 4499

    t3 = pd.read_csv(paths.tables / 'table03_skill_by_lead.csv')
    assert len(t3) == 3 * (1 + len(config.ALL_METHODS))
    t3_all = t3[t3['panel'].str.startswith('All')]
    gda_t7 = float(t3_all[t3_all['method'] == config.GLOBAL_DA]['t+7'].iloc[0])
    gpp_t7 = float(t3_all[t3_all['method'] == config.GLOBAL_PP]['t+7'].iloc[0])
    assert gda_t7 > gpp_t7

    ledger = json.loads((paths.output_dir / 'manuscript_ledger.json').read_text())
    assert ledger['n_total'] == 4499
    assert ledger['appendix_d_meta']['n_qc10'] == 4230
    assert ledger['appendix_d_meta']['n_qc10_gauged'] + ledger['appendix_d_meta']['n_qc10_ungauged'] == 4230
