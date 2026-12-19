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

"""End-to-end reproducibility, schema, provenance, and hygiene tests (N = 4,499)."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from da_paper import config, io

REPO_ROOT = Path(__file__).resolve().parent.parent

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

# Exact AssimilationConfig._DA_KEYS in google-research/flood-forecasting@v1.14.0
FLOOD_FORECASTING_V114_DA_KEYS = {
    'assimilation_components',
    'assimilation_window',
    'regularization_weight',
    'early_stopping_tolerance',
    'epochs',
    'initial_learning_rate',
    'optimizer',
    'loss',
    'clip_gradient_norm',
}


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
        'table08_case_studies',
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
        'fig04_skill_distribution',
        'fig05_gauged_vs_ungauged',
        'fig06_risk_return',
        'fig07_skill_map',
        'fig08_case_studies',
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

    # Regression check: Table 4 alpha=1 row must exclude the 16 static-only S settings (N=32, not 48)
    t4 = pd.read_csv(paths.tables / 'table04_marginals.csv')
    t4_ratio = t4[t4['axis'].str.contains('ratio', case=False)]
    assert (t4_ratio['settings'] == 32).all(), f'Unexpected ratio setting counts:\n{t4_ratio}'
    a1 = t4_ratio[t4_ratio['level'].astype(str) == '1'].iloc[0]
    assert round(float(a1['med_13']), 1) == pytest.approx(20.2)
    assert round(float(a1['p10_13']), 1) == pytest.approx(1.9)
    assert round(float(a1['med_47']), 1) == pytest.approx(6.7)
    assert round(float(a1['p10_47']), 1) == pytest.approx(-1.7)

    ledger = json.loads((paths.output_dir / 'manuscript_ledger.json').read_text())
    assert ledger['n_total'] == 4499
    assert ledger['appendix_d_meta']['n_qc10'] == 4230
    assert (
        ledger['appendix_d_meta']['n_qc10_gauged']
        + ledger['appendix_d_meta']['n_qc10_ungauged']
        == 4230
    )


def test_configs_provenance_and_metadata_files() -> None:
    grid = pd.read_csv(REPO_ROOT / 'configs' / 'da_sweep_grid.csv')
    assert len(grid) == 113
    assert (grid['config_id'] == 'baseline').sum() == 1
    assert (grid['embedding_family'] == 'S').sum() == 16
    assert (grid['embedding_family'] == 'HS').sum() == 48
    assert (grid['embedding_family'] == 'T').sum() == 48
    assert (REPO_ROOT / 'configs' / 'open_hydro_net_base_config.yml').exists()

    # Validate da_inference_template.yml strictly matches flood-forecasting@v1.14.0 schema
    da_tpl = yaml.safe_load((REPO_ROOT / 'configs' / 'da_inference_template.yml').read_text())
    assert da_tpl['assimilate'] is True
    assert 'assimilation_config' in da_tpl and isinstance(da_tpl['assimilation_config'], dict)
    acfg = da_tpl['assimilation_config']
    assert set(acfg).issubset(FLOOD_FORECASTING_V114_DA_KEYS)
    assert acfg['loss'] == 'NSE'
    assert acfg['epochs'] == 50
    assert acfg['regularization_weight'] == pytest.approx(0.25)
    assert acfg['clip_gradient_norm'] == pytest.approx(1.0)
    assert acfg['early_stopping_tolerance'] == pytest.approx(0.05)
    assert 'static_embedding' in acfg['assimilation_components']

    # Validate RivRetrieve R helper matches CRAN RivRetrieve 0.2.0 argument names
    r_text = (REPO_ROOT / 'scripts' / 'download_streamflow_rivretrieve.R').read_text()
    assert 'site = station_id' in r_text
    assert 'start_date = start_date' in r_text
    assert 'end_date = end_date' in r_text
    assert 'sites = station_id' not in r_text
    assert 'startDate =' not in r_text
    assert 'endDate =' not in r_text

    # Validate accurate basin_data_sources.csv retrieval breakdown
    prov = pd.read_csv(REPO_ROOT / 'data_provenance' / 'basin_data_sources.csv')
    assert len(prov) == 4502
    final = prov[prov['in_final_4499'].astype(bool)]
    assert len(final) == 4499
    assert int((final['retrieval_method'] == 'rivretrieve').sum()) == 3899
    assert int((final['retrieval_method'] == 'nrfa_api').sum()) == 274
    assert int((final['retrieval_method'] == 'direct_agency').sum()) == 326
    assert int(final['rivretrieve_supported'].sum()) == 3899

    zen_meta = json.loads((REPO_ROOT / '.zenodo.json').read_text())
    assert len(zen_meta['creators']) == 5
    assert any('25378561' in r['identifier'] for r in zen_meta['related_identifiers'])

    cff = (REPO_ROOT / 'CITATION.cff').read_text()
    assert '10.5281/zenodo.25378561' in cff
    assert 'grey-nearing/latent-da-paper' in cff

    readme = (REPO_ROOT / 'README.md').read_text()
    assert '10.5281/zenodo.25378561' in readme
    assert 'Gauged vs. Ungauged DA' in readme
    assert 'gauged/ungauged' not in readme.lower()

    # Dry-run of RivRetrieve + UK NRFA script succeeds without network or R
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / 'scripts' / 'download_streamflow_rivretrieve.py'), '--dry-run'],
        check=True,
        capture_output=True,
        text=True,
    )
    combined = res.stdout + res.stderr
    assert '3899 RivRetrieve-supported' in combined
    assert '274 UK NRFA API' in combined

    # CLI --help smoke checks for all four portable provenance builders
    for script_name in (
        'rebuild_archive_from_predictions.py',
        'fit_arp_post_processing.py',
        'build_flood_rp_stats.py',
        'build_case_studies.py',
    ):
        spath = REPO_ROOT / 'scripts' / 'provenance' / script_name
        assert spath.exists(), f'Missing provenance script {spath}'
        hres = subprocess.run(
            [sys.executable, str(spath), '--help'],
            check=True,
            capture_output=True,
            text=True,
        )
        assert 'usage:' in hres.stdout.lower()


def test_provenance_date_alignment_convention(tmp_path: Path) -> None:
    """Verify 00:00 UTC Caravan-MultiMet alignment: lead 0 = d-1, lead L = d+(L-1)."""
    mod_path = REPO_ROOT / 'scripts' / 'provenance' / 'rebuild_archive_from_predictions.py'
    spec = importlib.util.spec_from_file_location('rebuild_mod', mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Synthetic calendar discharge where day index k has value float(k)
    cal_dates = pd.date_range('2018-12-30', '2019-01-15', freq='D')
    vals = np.arange(len(cal_dates), dtype=np.float32)[:, None]
    ds = xr.Dataset(
        {'streamflow': (('date', 'basin'), vals)},
        coords={'date': cal_dates, 'basin': np.array(['B1'], dtype='<U8')},
    )
    zpath = tmp_path / 'streamflow.zarr'
    ds.to_zarr(zpath, mode='w', consolidated=True, zarr_format=2)

    issue_dates = pd.DatetimeIndex(['2019-01-01', '2019-01-02'])
    obs0, obs_leads, n_matched = mod.aligned_obs_leads(
        zpath, np.array(['B1']), issue_dates
    )
    assert n_matched == 1
    # 2018-12-30 -> 0, 2018-12-31 -> 1, 2019-01-01 -> 2, ..., 2019-01-07 -> 8
    assert obs0[0, 0] == pytest.approx(1.0)  # 2019-01-01 lead 0 -> 2018-12-31
    assert obs0[0, 1] == pytest.approx(2.0)  # 2019-01-02 lead 0 -> 2019-01-01
    assert np.allclose(obs_leads[0, 0], [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    assert np.allclose(obs_leads[0, 1], [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
