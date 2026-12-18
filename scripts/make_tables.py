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

"""Generate every manuscript table (.csv, .md, .tex) and manuscript_ledger.json.

Produces Tables 1, 3-9, B1, C1-C2, and D1-D6 on the strict N = 4,499
(2019-2022) dataset (and N = 4,230 QC >= 10 yr gauges in Appendix D),
plus a single machine-readable ``manuscript_ledger.json`` backing every
prose number with zero hardcoded values.
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from da_paper import config, flood_rp, io, loyo, names, strata, tables
from da_paper.plotting import case_studies

LOGGER = logging.getLogger(__name__)


def _fmt_p(p: float) -> str:
    if p == 0.0 or p < 1e-300:
        return '< 1e-300'
    if p < 1e-4:
        return f'{p:.1e}'
    return f'{p:.4f}'


def build_table01(metadata: pd.DataFrame) -> tuple[pd.DataFrame, str, str]:
    rows = []
    md_rows, tex_rows = [], []
    for name, source in config.SUBDATASET_ORDER:
        sub = metadata[metadata['sub_dataset'] == name]
        tot = int(len(sub))
        g = int(sub['is_gauged'].sum())
        u = tot - g
        rows.append({'sub_dataset': name, 'source': source, 'stations': tot, 'gauged': g, 'ungauged': u})
        md_rows.append([name, source, f'{tot:,}', f'{g:,}', f'{u:,}'])
        tex_rows.append([name, source, f'{tot:,}', f'{g:,}', f'{u:,}'])
    tot_all = int(len(metadata))
    g_all = int(metadata['is_gauged'].sum())
    u_all = tot_all - g_all
    rows.append({'sub_dataset': 'Total', 'source': '', 'stations': tot_all, 'gauged': g_all, 'ungauged': u_all})
    md_rows.append(['Total', '', f'{tot_all:,}', f'{g_all:,}', f'{u_all:,}'])
    tex_rows.append(['\\textbf{Total}', '', f'\\textbf{{{tot_all:,}}}', f'\\textbf{{{g_all:,}}}', f'\\textbf{{{u_all:,}}}'])
    hdr = ['Sub-dataset', 'Source', 'Stations', 'Gauged', 'Ungauged']
    tex = tables.tex_tabular([hdr], tex_rows, 'llrrr', midrules_before=(len(tex_rows) - 1,))
    md = tables.markdown_table(hdr, md_rows)
    return pd.DataFrame(rows), tex, md


def build_table03(
    skill: pd.DataFrame, subsets: list[tuple[str, set[str]]]
) -> tuple[pd.DataFrame, str, str]:
    rows = []
    md_rows, tex_rows, midrules = [], [], []
    hdr = [
        'Panel', 'Method',
        *[f't+{l}' for l in config.LEADS],
        'IQR (t+1)', 'IQR (t+7)', 'P10 (t+1)', 'P10 (t+7)',
        'Imp. % (t+1)', 'Imp. % (t+7)',
    ]
    for p_i, (panel_lbl, bset) in enumerate(subsets):
        if p_i > 0:
            midrules.append(len(tex_rows))
        summ = loyo.summarise(skill, bset).set_index([config.CONFIG, config.LEAD])
        # Baseline NSE row
        base_vals = [summ.loc[(config.GLOBAL_DA, l), 'median_nse_base'] for l in config.LEADS]
        base_iqr1 = summ.loc[(config.GLOBAL_DA, 1), 'iqr_nse_base']
        base_iqr7 = summ.loc[(config.GLOBAL_DA, 7), 'iqr_nse_base']
        base_p10_1 = summ.loc[(config.GLOBAL_DA, 1), 'p10_nse_base']
        base_p10_7 = summ.loc[(config.GLOBAL_DA, 7), 'p10_nse_base']
        rows.append({
            'panel': panel_lbl, 'n': len(bset), 'method': 'NSE without assimilation',
            **{f't+{l}': base_vals[l - 1] for l in config.LEADS},
            'iqr_t1': base_iqr1, 'iqr_t7': base_iqr7,
            'p10_t1': base_p10_1, 'p10_t7': base_p10_7,
            'imp_t1': np.nan, 'imp_t7': np.nan,
        })
        base_str = [
            panel_lbl, 'NSE without assimilation',
            *[f'{v:.3f}' for v in base_vals],
            f'{base_iqr1:.3f}', f'{base_iqr7:.3f}',
            f'{base_p10_1:.2f}', f'{base_p10_7:.2f}', '–', '–',
        ]
        md_rows.append(base_str)
        tex_rows.append(base_str)
        for m in config.ALL_METHODS:
            meds = [summ.loc[(m, l), 'median'] for l in config.LEADS]
            iqr1, iqr7 = summ.loc[(m, 1), 'iqr'], summ.loc[(m, 7), 'iqr']
            p10_1, p10_7 = summ.loc[(m, 1), 'p10'], summ.loc[(m, 7), 'p10']
            imp1, imp7 = summ.loc[(m, 1), 'pct_improved'], summ.loc[(m, 7), 'pct_improved']
            rows.append({
                'panel': panel_lbl, 'n': len(bset), 'method': m,
                **{f't+{l}': meds[l - 1] for l in config.LEADS},
                'iqr_t1': iqr1, 'iqr_t7': iqr7,
                'p10_t1': p10_1, 'p10_t7': p10_7,
                'imp_t1': imp1, 'imp_t7': imp7,
            })
            row_s = [
                panel_lbl, m,
                *[tables.signed(v) for v in meds],
                f'{iqr1:.1f}', f'{iqr7:.1f}',
                tables.signed(p10_1), tables.signed(p10_7),
                f'{imp1:.0f}', f'{imp7:.0f}',
            ]
            md_rows.append(row_s)
            tex_rows.append(row_s)
    tex = tables.tex_tabular([hdr], tex_rows, 'll' + 'r' * 13, midrules_before=tuple(midrules))
    md = tables.markdown_table(hdr, md_rows)
    return pd.DataFrame(rows), tex, md


def build_table04_marginals(in_sample_skill: pd.DataFrame) -> tuple[pd.DataFrame, str, str]:
    da = in_sample_skill[in_sample_skill[config.CONFIG].map(names.is_da)]
    rr13 = loyo.risk_return_table(da, (1, 2, 3))
    rr47 = loyo.risk_return_table(da, (4, 5, 6, 7))
    df = pd.DataFrame({
        'config': rr13.index,
        'med_13': rr13['median'].to_numpy(),
        'p10_13': rr13['p10'].to_numpy(),
        'med_47': rr47.loc[rr13.index, 'median'].to_numpy(),
        'p10_47': rr47.loc[rr13.index, 'p10'].to_numpy(),
    })
    parsed = df['config'].map(names.parse_da)
    fam_map = {'S': 'Es (static only)', 'HS': 'Es + El1', 'T': 'Es + El1 + El2'}
    df['family'] = parsed.map(lambda p: fam_map[p.family])
    df['window'] = parsed.map(lambda p: f'{p.window} days')
    df['lr'] = parsed.map(lambda p: f'{p.learning_rate:g}')
    df['ratio'] = parsed.map(lambda p: '– (static only)' if p.ratio is None else f'{p.ratio:g}')

    axes_spec = [
        ('Target embeddings', 'family', ['Es (static only)', 'Es + El1', 'Es + El1 + El2']),
        ('Window length (w)', 'window', ['7 days', '14 days', '30 days', '90 days']),
        ('Learning rate (ηdyn)', 'lr', ['0.0001', '0.001', '0.01', '0.1']),
        ('Static-to-dynamic ratio (α)', 'ratio', ['0.1', '0.3', '1']),
    ]
    rows, md_rows, tex_rows, midrules = [], [], [], []
    for a_i, (axis_lbl, col, levels) in enumerate(axes_spec):
        if a_i > 0:
            midrules.append(len(tex_rows))
        for lvl in levels:
            sub = df[df[col] == lvl]
            r = {
                'axis': axis_lbl, 'level': lvl, 'settings': int(len(sub)),
                'med_13': float(sub['med_13'].mean()), 'p10_13': float(sub['p10_13'].mean()),
                'med_47': float(sub['med_47'].mean()), 'p10_47': float(sub['p10_47'].mean()),
            }
            rows.append(r)
            s = [
                axis_lbl, lvl, str(r['settings']),
                tables.signed(r['med_13']), tables.signed(r['p10_13']),
                tables.signed(r['med_47']), tables.signed(r['p10_47']),
            ]
            md_rows.append(s)
            tex_rows.append(s)
    hdr = ['Axis', 'Level', 'Settings', '1–3 d Median (%)', '1–3 d P10 (%)', '4–7 d Median (%)', '4–7 d P10 (%)']
    tex = tables.tex_tabular([hdr], tex_rows, 'llrrrrr', midrules_before=tuple(midrules))
    md = tables.markdown_table(hdr, md_rows)
    return pd.DataFrame(rows), tex, md


def build_table05_windows(
    skill: pd.DataFrame, subsets: list[tuple[str, set[str]]]
) -> tuple[pd.DataFrame, str, str]:
    methods = [
        *[(config.window_method(w), f'Global DA (w = {w} d)') for w in config.WINDOWS],
        *[(config.window_method(w, split=True), f'Gauged vs. Ungauged DA (w = {w} d)') for w in config.WINDOWS],
        (config.GLOBAL_PP, 'Global PP (AR(30))'),
    ]
    rows, md_rows, tex_rows, midrules = [], [], [], []
    hdr = ['Panel', 'Method', *[f't+{l}' for l in config.LEADS], 'P10 (t+7)', 'Imp. % (t+7)']
    for p_i, (panel_lbl, bset) in enumerate(subsets):
        if p_i > 0:
            midrules.append(len(tex_rows))
        summ = loyo.summarise(skill, bset).set_index([config.CONFIG, config.LEAD])
        for raw_m, disp_m in methods:
            meds = [summ.loc[(raw_m, l), 'median'] for l in config.LEADS]
            p10_7 = summ.loc[(raw_m, 7), 'p10']
            imp7 = summ.loc[(raw_m, 7), 'pct_improved']
            rows.append({
                'panel': panel_lbl, 'method': disp_m, 'raw_method': raw_m,
                **{f't+{l}': meds[l - 1] for l in config.LEADS},
                'p10_t7': p10_7, 'imp_t7': imp7,
            })
            s = [panel_lbl, disp_m, *[tables.signed(v) for v in meds], tables.signed(p10_7), f'{imp7:.0f}']
            md_rows.append(s)
            tex_rows.append(s)
    tex = tables.tex_tabular([hdr], tex_rows, 'll' + 'r' * 9, midrules_before=tuple(midrules))
    md = tables.markdown_table(hdr, md_rows)
    return pd.DataFrame(rows), tex, md


def build_table06_kge(
    kge: pd.DataFrame, subsets: list[tuple[str, set[str]]]
) -> tuple[pd.DataFrame, str, str]:
    comps = (
        ('kge_prime', "KGE'"),
        ('r', 'Correlation (r)'),
        ('gamma', 'Variability ratio (γ)'),
        ('beta', 'Bias ratio (β)'),
    )
    leads = (1, 4, 7)
    hdr = [
        'Component', 'Method',
        *[f'{tag} t+{l}' for tag in ('All', 'Gauged', 'Ungauged') for l in leads],
    ]
    rows, md_rows, tex_rows, midrules = [], [], [], []
    for c_i, (key, label) in enumerate(comps):
        if c_i > 0:
            midrules.append(len(tex_rows))
        # Baseline median row
        b_row = {'component': label, 'method': 'Model without assimilation (median)'}
        b_cells = [label, 'Model without assimilation (median)']
        for (_, bset), tag in zip(subsets, ('all', 'gauged', 'ungauged'), strict=True):
            sub = kge[(kge[config.CONFIG] == config.GLOBAL_DA) & kge[config.BASIN].isin(bset)]
            for l in leads:
                val = float(sub[sub[config.LEAD] == l][f'{key}_base'].median())
                b_row[f'{tag}_t{l}'] = val
                b_cells.append(f'{val:.3f}')
        rows.append(b_row)
        md_rows.append(b_cells)
        tex_rows.append(b_cells)
        for m in config.ALL_METHODS:
            m_row = {'component': label, 'method': m}
            m_cells = [label, m]
            for (_, bset), tag in zip(subsets, ('all', 'gauged', 'ungauged'), strict=True):
                sub = kge[(kge[config.CONFIG] == m) & kge[config.BASIN].isin(bset)]
                for l in leads:
                    val = float(100.0 * sub[sub[config.LEAD] == l][f'{key}_red'].median())
                    m_row[f'{tag}_t{l}'] = val
                    m_cells.append(tables.signed(val))
            rows.append(m_row)
            md_rows.append(m_cells)
            tex_rows.append(m_cells)
    tex = tables.tex_tabular([hdr], tex_rows, 'll' + 'r' * 9, midrules_before=tuple(midrules))
    md = tables.markdown_table(hdr, md_rows)
    return pd.DataFrame(rows), tex, md


def build_catchment_table(
    skill: pd.DataFrame,
    basins: pd.DataFrame,
    methods: tuple[str, ...],
) -> tuple[pd.DataFrame, str, str]:
    """Native table replacing old Fig. 7 (Table 7) and old Fig. C3 (Table C2)."""
    tbl = strata.class_table(skill, basins, methods, leads=(1, 7))
    # Clean LaTeX markup from characteristic labels for plain/Doc readability
    clean_lbl = {
        'Flow persistence $\\rho_Q(1)$': 'Flow persistence ρQ(1)',
    }
    tbl['characteristic'] = tbl['characteristic'].replace(clean_lbl)
    hdr = ['Characteristic', 'Class', 'Range', 'N'] + [
        f'{m} t+{l}' for l in (1, 7) for m in methods
    ]
    md_rows, tex_rows, midrules = [], [], []
    prev_char = None
    for _, r in tbl.iterrows():
        if prev_char is not None and r['characteristic'] != prev_char:
            midrules.append(len(tex_rows))
        prev_char = r['characteristic']
        vals = [
            tables.signed(r[f'median t+{l} {m}'])
            for l in (1, 7)
            for m in methods
        ]
        row_s = [str(r['characteristic']), str(r['class']), str(r['range']), f"{int(r['n']):,}", *vals]
        md_rows.append(row_s)
        tex_rows.append(row_s)
    tex = tables.tex_tabular(
        [hdr], tex_rows, 'lllr' + 'r' * (2 * len(methods)), midrules_before=tuple(midrules)
    )
    md = tables.markdown_table(hdr, md_rows)
    return tbl, tex, md


def build_table08_koppen(
    skill: pd.DataFrame, groups: pd.Series
) -> tuple[pd.DataFrame, str, str]:
    methods = (config.GLOBAL_DA, config.GLOBAL_DA_SPLIT, config.ORACLE_DA)
    leads = (1, 7)
    sub = skill[skill[config.CONFIG].isin(methods) & skill[config.LEAD].isin(leads)].copy()
    sub['group'] = sub[config.BASIN].map(groups)
    hdr = [
        'Group', 'Description', 'N',
        *[f'{m} t+{l} (%)' for m in methods for l in leads],
        *[f'{m} Imp. t+{l} (%)' for m in (config.GLOBAL_DA, config.GLOBAL_DA_SPLIT) for l in leads],
    ]
    rows, md_rows, tex_rows = [], [], []
    for letter, desc in strata.KOPPEN_GROUPS.items():
        g = sub[sub['group'] == letter]
        n = int(g[config.BASIN].nunique())
        row = {'group': letter, 'description': desc, 'n': n}
        med_s, imp_s = [], []
        for m in methods:
            for l in leads:
                vals = 100.0 * g[(g[config.CONFIG] == m) & (g[config.LEAD] == l)][config.SKILL].dropna()
                med = float(vals.median()) if len(vals) else np.nan
                imp = float(100.0 * (vals > 0).mean()) if len(vals) else np.nan
                row[f'{m} median t+{l}'] = med
                row[f'{m} improved t+{l}'] = imp
                med_s.append(tables.signed(med) if np.isfinite(med) else '–')
                if m in (config.GLOBAL_DA, config.GLOBAL_DA_SPLIT):
                    imp_s.append(f'{imp:.0f}' if np.isfinite(imp) else '–')
        rows.append(row)
        s = [letter, desc, f'{n:,}', *med_s, *imp_s]
        md_rows.append(s)
        tex_rows.append(s)
    tex = tables.tex_tabular([hdr], tex_rows, 'llr' + 'r' * (len(hdr) - 3))
    md = tables.markdown_table(hdr, md_rows)
    return pd.DataFrame(rows), tex, md


def build_table09_case_studies(
    cs_basins: pd.DataFrame, cs_forecasts: pd.DataFrame
) -> tuple[pd.DataFrame, str, str]:
    df = case_studies.case_study_summary_table(cs_basins, cs_forecasts)
    hdr = [
        'Catchment (Year; Status; Area; Köppen; ρQ(1))',
        'Method',
        't+1 NSE (focal yr)',
        't+1 NSE (2019–22)',
        't+7 NSE (focal yr)',
        't+7 NSE (2019–22)',
        't+7 SSNSE (2019–22, %)',
    ]
    md_rows, tex_rows, midrules = [], [], []
    prev_b = None
    for _, r in df.iterrows():
        if prev_b is not None and r['basin'] != prev_b:
            midrules.append(len(tex_rows))
        prev_b = r['basin']
        status = 'gauged' if r['is_gauged'] else 'ungauged'
        lbl = f"{r['name']} ({int(r['focal_year'])}; {status}; {int(round(r['area_km2'])):,} km²; {r['koppen_symbol']}; {r['rho_q1']:.2f})"
        ss7 = '–' if not np.isfinite(r['t7_ssnse_all_pct']) else tables.signed(r['t7_ssnse_all_pct'])
        s = [
            lbl, str(r['method']),
            f"{r['t1_nse_focal']:.2f}", f"{r['t1_nse_all']:.2f}",
            f"{r['t7_nse_focal']:.2f}", f"{r['t7_nse_all']:.2f}", ss7,
        ]
        md_rows.append(s)
        tex_rows.append(s)
    tex = tables.tex_tabular([hdr], tex_rows, 'llrrrrr', midrules_before=tuple(midrules))
    md = tables.markdown_table(hdr, md_rows)
    return df, tex, md


def build_tableB1_arp(
    arp_skill: pd.DataFrame, method_skill: pd.DataFrame
) -> tuple[pd.DataFrame, str, str]:
    arp_sum = loyo.summarise(arp_skill).set_index([config.CONFIG, config.LEAD])
    da_sum = loyo.summarise(method_skill).set_index([config.CONFIG, config.LEAD])
    blocks = [
        (
            'Global (4-fold LOYO)',
            [
                ('Global Rec-AR(1)', 'AR(1)', arp_sum),
                ('Global Rec-AR(2)', 'AR(2)', arp_sum),
                ('Global Rec-AR(3)', 'AR(3)', arp_sum),
                ('Global Rec-AR(7)', 'AR(7)', arp_sum),
                ('Global Rec-AR(30)', 'AR(30) [Global PP]', arp_sum),
                ('Global Dir-AR(30)', 'Direct AR(30)', arp_sum),
                (config.GLOBAL_DA, 'Global DA (ref.)', da_sum),
                (config.GLOBAL_DA_SPLIT, f'{config.GLOBAL_DA_SPLIT} (ref.)', da_sum),
            ],
        ),
        (
            'Per-basin (4-fold LOYO)',
            [
                ('Per-basin Rec-AR(1)', 'AR(1)', arp_sum),
                ('Per-basin Rec-AR(2)', 'AR(2)', arp_sum),
                ('Per-basin Rec-AR(3)', 'AR(3)', arp_sum),
                ('Per-basin Rec-AR(7)', 'AR(7)', arp_sum),
                ('Per-basin Rec-AR(30)', 'AR(30) [Per-basin PP]', arp_sum),
                (config.PER_BASIN_DA, 'Per-basin DA (ref.)', da_sum),
            ],
        ),
        (
            'Oracle (in-sample)',
            [
                ('Oracle Rec-AR(1)', 'AR(1)', arp_sum),
                ('Oracle Rec-AR(2)', 'AR(2)', arp_sum),
                ('Oracle Rec-AR(3)', 'AR(3)', arp_sum),
                ('Oracle Rec-AR(7)', 'AR(7)', arp_sum),
                ('Oracle Rec-AR(30)', 'AR(30) [Oracle PP]', arp_sum),
                (config.ORACLE_DA, 'Oracle DA (ref.)', da_sum),
            ],
        ),
    ]
    hdr = ['Calibration', 'Method', *[f't+{l}' for l in config.LEADS], 'P10 (t+7)']
    rows, md_rows, tex_rows, midrules = [], [], [], []
    for b_i, (cal, items) in enumerate(blocks):
        if b_i > 0:
            midrules.append(len(tex_rows))
        for raw, disp, src in items:
            meds = [src.loc[(raw, l), 'median'] for l in config.LEADS]
            p10_7 = src.loc[(raw, 7), 'p10']
            rows.append({
                'calibration': cal, 'method': disp, 'raw': raw,
                **{f't+{l}': meds[l - 1] for l in config.LEADS}, 'p10_t7': p10_7,
            })
            s = [cal, disp, *[tables.signed(v) for v in meds], tables.signed(p10_7)]
            md_rows.append(s)
            tex_rows.append(s)
    tex = tables.tex_tabular([hdr], tex_rows, 'll' + 'r' * 8, midrules_before=tuple(midrules))
    md = tables.markdown_table(hdr, md_rows)
    return pd.DataFrame(rows), tex, md


def build_tableC1_wilcoxon(
    skill: pd.DataFrame, subsets: dict[str, set[str]]
) -> tuple[pd.DataFrame, str, str]:
    comps = (
        (config.GLOBAL_DA, 'Baseline'),
        (config.GLOBAL_DA_SPLIT, 'Baseline'),
        (config.GLOBAL_DA, config.GLOBAL_PP),
        (config.GLOBAL_DA_SPLIT, config.GLOBAL_PP),
        (config.GLOBAL_DA_SPLIT, config.GLOBAL_DA),
        (config.PER_BASIN_DA, config.PER_BASIN_PP),
        (config.PER_BASIN_DA, config.GLOBAL_DA_SPLIT),
    )
    df = loyo.paired_wilcoxon_table(skill, subsets, comps, leads=(1, 3, 7))
    hdr = ['Population', 'Lead', 'Comparison', 'N', 'Median A (%)', 'Median B (%)', 'Median Δ (pp)', '% A > B', 'p-value']
    md_rows, tex_rows = [], []
    for _, r in df.iterrows():
        s = [
            str(r['subset']), f"t+{int(r['lead'])}", str(r['comparison']), f"{int(r['n']):,}",
            tables.signed(r['median_a_pct']), tables.signed(r['median_b_pct']),
            tables.signed(r['median_paired_diff_pp'], 2),
            f"{r['pct_a_better']:.1f}%", _fmt_p(float(r['p_value'])),
        ]
        md_rows.append(s)
        tex_rows.append(s)
    tex = tables.tex_tabular([hdr], tex_rows, 'lllrrrrrr')
    md = tables.markdown_table(hdr, md_rows)
    return df, tex, md


def _write_flood_rp_tables(out_dir, rp_res: dict) -> None:
    # C1 (Return-period 7-day horizon detection)
    c1 = rp_res['table_d1']
    hdr1 = ['Return period', 'Events', 'Method', 'Recall (POD)', 'Precision', 'FAR', 'F1', 'CSI', 'Freq. bias']
    r1 = [
        [
            f"{int(r['return_period_yr'])}-yr", f"{int(r['n_obs']):,}", str(r['method']),
            f"{r['recall']:.3f}", f"{r['precision']:.3f}", f"{r['far']:.3f}",
            f"{r['f1']:.3f}", f"{r['csi']:.3f}", f"{r['freq_bias']:.2f}",
        ]
        for _, r in c1.iterrows()
    ]
    tables.write_table(out_dir, 'tableC1_causal7d', c1, tables.tex_tabular([hdr1], r1, 'lrlrrrrrr'), tables.markdown_table(hdr1, r1))

    # C2 (Strictly causal lead-resolved F1)
    c2 = rp_res['table_d2']
    hdr2 = ['Return period', 'Method', *[f't+{l}' for l in config.LEADS]]
    r2 = [
        [f"{int(r['return_period_yr'])}-yr", str(r['method']), *[f"{r[f't+{l}']:.3f}" for l in config.LEADS]]
        for _, r in c2.iterrows()
    ]
    tables.write_table(out_dir, 'tableC2_lead_f1', c2, tables.tex_tabular([hdr2], r2, 'llrrrrrrr'), tables.markdown_table(hdr2, r2))

    # C3 (5-year lead-resolved Recall, Precision, CSI)
    c3 = rp_res['table_d3']
    hdr3 = ['Metric', 'Method', *[f't+{l}' for l in config.LEADS]]
    r3 = [
        [str(r['metric']), str(r['method']), *[f"{r[f't+{l}']:.3f}" for l in config.LEADS]]
        for _, r in c3.iterrows()
    ]
    tables.write_table(out_dir, 'tableC3_5yr_decomp', c3, tables.tex_tabular([hdr3], r3, 'llrrrrrrr'), tables.markdown_table(hdr3, r3))

    # C4 (Exact-day exceedance by issue-date state)
    c4 = rp_res['table_d4']
    hdr4 = ['RP', 'Lead', 'Method', 'All POD', 'All Prec.', 'All FAR', 'All CSI', 'Below POD', 'Below FAR', 'Below CSI', 'Above POD', 'Above FAR']
    r4 = [
        [
            f"{int(r['rp_yr'])}-yr", f"t+{int(r['lead'])}", str(r['method']),
            f"{r['all_pod']:.3f}", f"{r['all_prec']:.3f}", f"{r['all_far']:.3f}", f"{r['all_csi']:.3f}",
            f"{r['pre_pod']:.3f}", f"{r['pre_far']:.3f}", f"{r['pre_csi']:.3f}",
            f"{r['ong_pod']:.3f}", f"{r['ong_far']:.3f}",
        ]
        for _, r in c4.iterrows()
    ]
    tables.write_table(out_dir, 'tableC4_phase', c4, tables.tex_tabular([hdr4], r4, 'lllrrrrrrrrr'), tables.markdown_table(hdr4, r4))

    # C5 (High-flow volume bias FHV)
    c5 = rp_res['table_d5']
    hdr5 = ['Metric', 'Method', *[f't+{l}' for l in config.LEADS]]
    r5 = [
        [
            str(r['metric']), str(r['method']),
            *[
                tables.signed(r[f't+{l}']) if 'signed' in str(r['metric']) else f"{r[f't+{l}']:.1f}"
                for l in config.LEADS
            ],
        ]
        for _, r in c5.iterrows()
    ]
    tables.write_table(out_dir, 'tableC5_fhv', c5, tables.tex_tabular([hdr5], r5, 'llrrrrrrr'), tables.markdown_table(hdr5, r5))

    # D2 (Paired Wilcoxon signed-rank tests on |FHV| — centralized in Appendix D!)
    d2_w = rp_res['table_d5_wilcoxon']
    hdr_w = ['Comparison', 'Lead', 'N', 'Median |FHV| A (%)', 'Median |FHV| B (%)', 'Paired Δ (pp)', 'p-value']
    r_w = [
        [
            str(r['comparison']), f"t+{int(r['lead'])}", f"{int(r['n']):,}",
            f"{r['median_abs_a']:.1f}", f"{r['median_abs_b']:.1f}",
            tables.signed(float(r['median_diff'])),
            _fmt_p(float(r['p_value'])),
        ]
        for _, r in d2_w.iterrows()
    ]
    tables.write_table(out_dir, 'tableD2_wilcoxon_fhv', d2_w, tables.tex_tabular([hdr_w], r_w, 'llrrrrr'), tables.markdown_table(hdr_w, r_w))

    # D3 (Paired basin-cluster bootstrap tests on return-period threshold crossings — centralized in Appendix D!)
    d3_b = rp_res['table_d6']
    hdr6 = ['Comparison', 'Horizon', 'RP', 'n', 'ΔRecall', 'ΔPrecision', 'ΔF1', '95% CI (ΔF1)', 'p-value']
    r6 = [
        [
            str(r['comparison']), str(r['horizon']), f"{int(r['return_period_yr'])}-yr", f"{int(r['n']):,}",
            f"{r['d_recall']:+.3f}", f"{r['d_precision']:+.3f}", f"{r['d_f1']:+.3f}",
            f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]",
            '< 0.001' if float(r['p_two']) < 0.001 else f"{float(r['p_two']):.3f}",
        ]
        for _, r in d3_b.iterrows()
    ]
    tables.write_table(out_dir, 'tableD3_bootstrap_rp', d3_b, tables.tex_tabular([hdr6], r6, 'lllrrrrrr'), tables.markdown_table(hdr6, r6))


def _build_ledger(
    protocol: loyo.Protocol,
    basins_df: pd.DataFrame,
    t3: pd.DataFrame,
    t9: pd.DataFrame,
    cs_forecasts: pd.DataFrame,
    cs_forcing: pd.DataFrame,
    rp_res: dict,
) -> dict:
    meta = protocol.metadata
    all_set = set(protocol.basins)
    gauged_set = set(meta.loc[meta['is_gauged'], config.BASIN])
    ungauged_set = set(meta.loc[~meta['is_gauged'], config.BASIN])

    # Effective lead-time median NSEs + P90 SSNSE
    eff_nse, p90_t7 = {}, {}
    for lbl, bset in (('All', all_set), ('Gauged', gauged_set), ('Ungauged', ungauged_set)):
        s = loyo.summarise(protocol.skill, bset).set_index([config.CONFIG, config.LEAD])
        eff_nse[lbl] = {
            'Baseline': {f't+{l}': round(float(s.loc[(config.GLOBAL_DA, l), 'median_nse_base']), 3) for l in config.LEADS},
            **{
                m: {f't+{l}': round(float(s.loc[(m, l), 'median_nse']), 3) for l in config.LEADS}
                for m in config.ALL_METHODS
            },
        }
        p90_t7[lbl] = {m: round(float(s.loc[(m, 7), 'p90']), 1) for m in config.ALL_METHODS}

    # Regional 7-day medians
    sk7 = protocol.skill[protocol.skill[config.LEAD] == 7].copy()
    sk7['region'] = sk7[config.BASIN].map(basins_df['region'])
    regional = {}
    for reg, grp in sk7.groupby('region'):
        regional[str(reg)] = {
            'n': int(grp[config.BASIN].nunique()),
            'Global DA': round(float(100.0 * grp[grp[config.CONFIG] == config.GLOBAL_DA][config.SKILL].median()), 1),
            config.GLOBAL_DA_SPLIT: round(float(100.0 * grp[grp[config.CONFIG] == config.GLOBAL_DA_SPLIT][config.SKILL].median()), 1),
            'Oracle DA': round(float(100.0 * grp[grp[config.CONFIG] == config.ORACLE_DA][config.SKILL].median()), 1),
        }

    # Per-basin DA fold-stability diagnostic
    pb = protocol.choices[protocol.choices['method'] == config.PER_BASIN_DA]
    n_uniq = pb.groupby(config.BASIN)[config.CONFIG].nunique()
    fold_stab = {
        'same_all_4_folds_pct': round(float(100.0 * (n_uniq == 1).mean()), 1),
        'gauged_same_4_folds_pct': round(float(100.0 * (n_uniq.reindex(sorted(gauged_set)) == 1).mean()), 1),
        'ungauged_same_4_folds_pct': round(float(100.0 * (n_uniq.reindex(sorted(ungauged_set)) == 1).mean()), 1),
        'mean_unique_configs_per_basin': round(float(n_uniq.mean()), 2),
    }

    # Case-study focal-year event details (peak dates, recession biases, rainfall)
    cs_events = {}
    for b_id, name, yr in config.CASE_STUDIES:
        sub1 = cs_forecasts[(cs_forecasts[config.BASIN] == b_id) & (cs_forecasts[config.LEAD] == 1)].copy()
        sub1['valid_date'] = pd.to_datetime(sub1['valid_date'])
        sub1 = sub1[sub1['valid_date'].dt.year == yr]
        base1 = sub1[sub1[config.CONFIG] == 'Baseline'].sort_values('valid_date').reset_index(drop=True)
        gda1 = sub1[sub1[config.CONFIG] == config.GLOBAL_DA_SPLIT].sort_values('valid_date').reset_index(drop=True)
        pk_idx = int(np.nanargmax(base1['q_obs'].to_numpy()))
        pk_date = base1['valid_date'].iloc[pk_idx]
        pk_obs = float(base1['q_obs'].iloc[pk_idx])

        sub7 = cs_forecasts[(cs_forecasts[config.BASIN] == b_id) & (cs_forecasts[config.LEAD] == 7)].copy()
        sub7['valid_date'] = pd.to_datetime(sub7['valid_date'])
        sub7 = sub7[sub7['valid_date'].dt.year == yr]
        base7 = sub7[sub7[config.CONFIG] == 'Baseline'].sort_values('valid_date')
        gda7 = sub7[sub7[config.CONFIG] == config.GLOBAL_DA_SPLIT].sort_values('valid_date')

        extra = {}
        if b_id == 'camelsgb_39027':
            for lbl, m0, m1 in (('Jan-Aug', 1, 8), ('Jan-Dec', 1, 12)):
                mm = (base1['valid_date'].dt.month >= m0) & (base1['valid_date'].dt.month <= m1)
                o = base1.loc[mm, 'q_obs'].to_numpy()
                sb = base1.loc[mm, 'q_sim'].to_numpy()
                sg = gda1.loc[mm, 'q_sim'].to_numpy()
                ok = np.isfinite(o) & np.isfinite(sb) & np.isfinite(sg)
                extra[f'base_bias_{lbl}_pct'] = round(float(100.0 * (sb[ok].mean() - o[ok].mean()) / o[ok].mean()), 1)
                extra[f'gda_split_bias_{lbl}_pct'] = round(float(100.0 * (sg[ok].mean() - o[ok].mean()) / o[ok].mean()), 1)
        if b_id == 'camelsbr_84949000':
            f_sub = cs_forcing[cs_forcing[config.BASIN] == b_id].copy()
            f_sub['date'] = pd.to_datetime(f_sub['date'])
            f_row = f_sub[f_sub['date'] == pk_date]
            if len(f_row):
                extra['peak_day_precip_mm'] = round(float(f_row['precipitation_mm_d'].iloc[0]), 1)
            f_prev = f_sub[(f_sub['date'] >= pk_date - pd.Timedelta(days=2)) & (f_sub['date'] <= pk_date)]
            extra['peak_3d_precip_mm'] = round(float(f_prev['precipitation_mm_d'].sum()), 1)

        cs_events[b_id] = {
            'name': name,
            'focal_year': yr,
            'obs_peak_date': str(pk_date.date()),
            'obs_peak_mm_d': round(pk_obs, 2),
            'base_t7_peak_mm_d': round(float(np.nanmax(base7['q_sim'].to_numpy())), 2),
            'gda_split_t7_peak_mm_d': round(float(np.nanmax(gda7['q_sim'].to_numpy())), 2),
            'extra': extra,
        }

    return {
        'n_total': len(protocol.basins),
        'n_gauged': len(gauged_set),
        'n_ungauged': len(ungauged_set),
        'pct_gauged': round(100.0 * len(gauged_set) / len(protocol.basins), 1),
        'pct_ungauged': round(100.0 * len(ungauged_set) / len(protocol.basins), 1),
        'fold_choices': protocol.folds.to_dict(orient='records'),
        'in_sample_choices': protocol.in_sample.to_dict(orient='records'),
        'effective_lead_nse': eff_nse,
        'p90_ssnse_t7': p90_t7,
        'regional_t7': regional,
        'per_basin_fold_stability': fold_stab,
        'case_study_events': cs_events,
        'appendix_d_meta': rp_res['meta'],
        'appendix_d_fhv_iqr': rp_res['fhv_iqr'],
        'appendix_d_sensitivity': rp_res['sensitivity'],
    }


def _get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--data-dir', help='released archive (DA_DATA_DIR)')
    parser.add_argument('--output-dir', help='outputs root (DA_OUTPUT_DIR)')
    return parser.parse_args()


def _main() -> None:
    args = _get_args()
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s %(name)s: %(message)s'
    )
    paths = config.Paths.from_env(args.data_dir, args.output_dir)
    protocol = io.load_protocol(paths)
    meta = protocol.metadata
    out = paths.tables
    out.mkdir(parents=True, exist_ok=True)

    all_set = set(protocol.basins)
    gauged_set = set(meta.loc[meta['is_gauged'], config.BASIN])
    ungauged_set = set(meta.loc[~meta['is_gauged'], config.BASIN])
    subsets_list = [
        (f'All evaluation gauges (N = {len(all_set):,})', all_set),
        (f'Gauged (in training ≤ 2018; N = {len(gauged_set):,})', gauged_set),
        (f'Ungauged (not in training; N = {len(ungauged_set):,})', ungauged_set),
    ]
    subsets_dict = {
        f'All (N = {len(all_set):,})': all_set,
        f'Gauged (N = {len(gauged_set):,})': gauged_set,
        f'Ungauged (N = {len(ungauged_set):,})': ungauged_set,
    }

    # Table 1
    tables.write_table(out, 'table01_subdatasets', *build_table01(meta))
    # Table 3
    t3_num, t3_tex, t3_md = build_table03(protocol.skill, subsets_list)
    tables.write_table(out, 'table03_skill_by_lead', t3_num, t3_tex, t3_md)
    # Table 4 (marginals)
    tables.write_table(out, 'table04_marginals', *build_table04_marginals(protocol.in_sample_skill))
    # Table 5 (window lengths)
    tables.write_table(out, 'table05_window_length', *build_table05_windows(protocol.skill, subsets_list))
    # Table 6 (KGE' decomposition)
    LOGGER.info("Computing KGE' decomposition on N = %d", len(all_set))
    kge = loyo.kge_table(protocol.sums)
    tables.write_table(out, 'table06_kge_decomposition', *build_table06_kge(kge, subsets_list))
    # Table 7 (catchment characteristics — replaces old Fig. 7!)
    basins_df = strata.basin_frame(paths, protocol.skill)
    t7_methods = (config.GLOBAL_DA, config.GLOBAL_DA_SPLIT, config.ORACLE_DA, config.GLOBAL_PP, config.ORACLE_PP)
    tables.write_table(out, 'table07_catchment_characteristics', *build_catchment_table(protocol.skill, basins_df, t7_methods))
    # Table 8 (Köppen-Geiger)
    groups = strata.koppen_group(io.load_koppen_classes(paths))
    tables.write_table(out, 'table08_climate_groups', *build_table08_koppen(protocol.skill, groups))
    # Table 9 (case studies)
    cs_basins, cs_forecasts, cs_forcing = io.load_case_studies(paths)
    t9_num, t9_tex, t9_md = build_table09_case_studies(cs_basins, cs_forecasts)
    tables.write_table(out, 'table09_case_studies', t9_num, t9_tex, t9_md)
    # Table B1 (AR(p) sensitivity)
    tables.write_table(out, 'tableB1_arp_sensitivity', *build_tableB1_arp(protocol.arp_skill, protocol.skill))
    # Table D1 (paired Wilcoxon signed-rank tests on continuous SSNSE — Appendix D)
    tables.write_table(out, 'tableD1_wilcoxon_ssnse', *build_tableC1_wilcoxon(protocol.skill, subsets_dict))
    # Table E1 (out-of-sample catchment characteristics — Appendix E)
    tE1_methods = (config.GLOBAL_DA, config.GLOBAL_DA_SPLIT, config.PER_BASIN_DA, config.GLOBAL_PP, config.PER_BASIN_PP)
    tables.write_table(out, 'tableE1_catchment_characteristics_loyo', *build_catchment_table(protocol.skill, basins_df, tE1_methods))

    # Tables C1-C5 (Appendix C return-period evaluation) & D2-D3 (Appendix D statistical tests)
    LOGGER.info('Computing Appendix C return-period tables & Appendix D statistical tests')
    rp_stats = io.load_flood_rp_stats(paths)
    rp_res = flood_rp.compute_all_tables(rp_stats)
    _write_flood_rp_tables(out, rp_res)

    # Machine-readable prose ledger
    ledger = _build_ledger(protocol, basins_df, t3_num, t9_num, cs_forecasts, cs_forcing, rp_res)
    (paths.output_dir / 'manuscript_ledger.json').write_text(json.dumps(ledger, indent=2))
    LOGGER.info('Wrote all tables and manuscript_ledger.json to %s', paths.output_dir)


if __name__ == '__main__':
    _main()
