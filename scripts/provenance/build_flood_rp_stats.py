#!/usr/bin/env python3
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

"""Build ``flood_rp_basin_stats.npz`` from Zenodo daily predictions & observations.

Clean, portable provenance script (zero hardcoded local paths) that recomputes
every array in ``precomputed/flood_rp_basin_stats.npz`` (inputs to Tables C1-C5,
D2, D3, and Figure C1):

* Strictly causal 7-day-horizon flood-onset contingency counts (``f1``) at
  2-, 5-, 10-, and 25-year return periods and timing windows ``+/-0 d`` and
  ``+/-2 d``;
* Strictly causal lead-resolved upward-crossing contingency counts (``f2`` and
  ``f2_causal``) at leads ``t+1 .. t+7``;
* Daily exceedance & issue-date flood-phase contingency counts (``phase``);
* High-flow top-2% flow-duration-curve volume bias ``FHV`` (``fhv``) across
  leads ``t+1 .. t+7``.

Return-period thresholds (2-, 5-, 10-, and 25-year) can be supplied in two ways:
1. ``--thresholds-parquet`` (default recommended): reads the derived Bulletin 17C
   quantile scalars and QC flags from
   ``evaluation_metrics/precomputed/return_period_thresholds.parquet`` (zero
   daily observations); OR
2. ``--historical-streamflow-zarr``: fits annual-maximum Log-Pearson Type III
   thresholds directly from a multi-decade user-rebuilt ``streamflow.zarr``
   (using USGS Bulletin 17C EMA via ``flood-forecasting-return-periods`` if
   installed, or a ``scipy.stats.pearson3`` LP-III fallback otherwise).

Usage
-----
::

    python scripts/provenance/build_flood_rp_stats.py \\
        --predictions-dir /path/to/zenodo_predictions \\
        --streamflow-zarr /path/to/streamflow.zarr \\
        --metadata-csv /path/to/evaluation_metrics/evaluation_basins_metadata.csv \\
        --thresholds-parquet /path/to/evaluation_metrics/precomputed/return_period_thresholds.parquet \\
        --output-npz /path/to/rebuilt_precomputed/flood_rp_basin_stats.npz
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import zarr
from scipy import stats

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from da_paper import config

LOGGER = logging.getLogger(__name__)

RPS = (2.0, 5.0, 10.0, 25.0)
WINDOWS = (0, 2)
RP_MODELS = (
    ('Baseline', 'baseline'),
    ('Global DA', 'Global_DA'),
    ('Gauged vs. Ungauged DA', 'Gauged_vs_Ungauged_DA'),
    ('Per-basin DA', 'Per_basin_DA'),
    ('Global PP', 'Global_PP'),
    ('Per-basin PP', 'Per_basin_PP'),
    ('Oracle PP', 'Oracle_PP'),
)


def _open_zarr_any(path: Path) -> xr.Dataset:
    if path.suffix == '.zip':
        return xr.open_zarr(zarr.storage.ZipStore(str(path), mode='r'), consolidated=True)
    return xr.open_zarr(path, consolidated=True)


def _aligned_obs_leads(
    streamflow_zarr: Path, basins: np.ndarray, issue_dates: pd.DatetimeIndex
) -> tuple[np.ndarray, np.ndarray]:
    """Align ``streamflow.zarr`` using Caravan-MultiMet 00:00 UTC convention."""
    start_need = issue_dates[0] - pd.Timedelta(days=1)
    end_need = issue_dates[-1] + pd.Timedelta(days=6)
    with xr.open_zarr(streamflow_zarr, consolidated=True) as ds:
        q = ds['streamflow']
        if q.dims == ('date', 'basin'):
            q = q.transpose('basin', 'date')
        avail = set(map(str, q['basin'].to_numpy()))
        present = [str(b) for b in basins if str(b) in avail]
        if not present:
            raise ValueError(
                f'None of the {len(basins)} requested basins exist in {streamflow_zarr}.'
            )
        q_sub = q.sel(basin=present, date=slice(start_need, end_need)).load()
        q_dates = pd.DatetimeIndex(q_sub['date'].to_index())
        vals_present = q_sub.to_numpy().astype(np.float64)

    b_cnt, t_cnt = len(basins), len(issue_dates)
    vals = np.full((b_cnt, len(q_dates)), np.nan, dtype=np.float64)
    pos_map = {str(b): i for i, b in enumerate(basins)}
    for pi, b in enumerate(present):
        vals[pos_map[b]] = vals_present[pi]

    date_idx = {d: i for i, d in enumerate(q_dates)}
    obs0 = np.full((b_cnt, t_cnt), np.nan, dtype=np.float64)
    obs_leads = np.full((b_cnt, t_cnt, 7), np.nan, dtype=np.float64)
    for ti, d in enumerate(issue_dates):
        d0 = d - pd.Timedelta(days=1)
        if d0 in date_idx:
            obs0[:, ti] = vals[:, date_idx[d0]]
        for l_idx in range(7):
            dv = d + pd.Timedelta(days=l_idx)
            if dv in date_idx:
                obs_leads[:, ti, l_idx] = vals[:, date_idx[dv]]
    return obs0, obs_leads


def _fit_thresholds_from_historical_zarr(
    hist_zarr: Path, basins: np.ndarray
) -> pd.DataFrame:
    """Fit annual-maximum LP-III return-period thresholds directly from streamflow.zarr."""
    try:
        from return_periods import (  # type: ignore[import-not-found]
            extract_peaks_utilities,
            return_period_calculator,
        )

        use_gema = True
        LOGGER.info('Using flood-forecasting-return-periods (Bulletin 17C GEMA).')
    except ImportError:
        use_gema = False
        LOGGER.warning(
            'flood-forecasting-return-periods not installed; falling back to '
            'scipy.stats.pearson3 annual-maximum Log-Pearson III fitting.'
        )

    rps_arr = np.array(RPS, dtype=float)
    with xr.open_zarr(hist_zarr, consolidated=True) as ds:
        q = ds['streamflow']
        if q.dims == ('date', 'basin'):
            q = q.transpose('basin', 'date')
        q_dates = pd.DatetimeIndex(q['date'].to_index())
        avail = set(map(str, q['basin'].to_numpy()))
        rows = []
        for b in map(str, basins):
            row: dict[str, object] = {
                'basin': b,
                'n_complete_years': 0,
                'gema_ok': False,
                'qc10': False,
                'qc20': False,
            }
            for rp in RPS:
                row[f'gema_rp_{rp:g}'] = float('nan')
            if b not in avail:
                rows.append(row)
                continue
            vals = q.sel(basin=b).to_numpy().astype(np.float64)
            s = pd.Series(np.where(np.isfinite(vals) & (vals >= 0.0), vals, np.nan), index=q_dates)
            if use_gema:
                peaks = extract_peaks_utilities.extract_annual_maximums(
                    hydrograph_series=s,
                    max_missing_days_in_year=100,
                    water_year_start_month=1,
                ).dropna()
            else:
                grp = s.groupby(s.index.year)
                peaks_dict = {
                    int(yr): float(sub.max())
                    for yr, sub in grp
                    if int(sub.notna().sum()) >= 265
                }
                peaks = pd.Series(peaks_dict, dtype=float)
            peaks = peaks[peaks >= 0.0]
            n_yr = len(peaks)
            row['n_complete_years'] = int(n_yr)
            if n_yr >= 5 and int((peaks > 0).sum()) >= 5:
                try:
                    if use_gema:
                        calc = return_period_calculator.ReturnPeriodCalculator(
                            peaks_series=peaks, fitter='gema', use_multiple_grubbs_beck=True
                        )
                        q_rp = calc.flow_values_from_return_periods(rps_arr)
                    else:
                        log_p = np.log10(peaks[peaks > 0].to_numpy())
                        skew, loc, scale = stats.pearson3.fit(log_p)
                        q_rp = np.power(10.0, stats.pearson3.ppf(1.0 - 1.0 / rps_arr, skew, loc=loc, scale=scale))
                    if np.all(np.isfinite(q_rp)) and np.all(np.diff(q_rp) >= -1e-9):
                        row['gema_ok'] = True
                        row['qc10'] = bool(n_yr >= 10)
                        row['qc20'] = bool(n_yr >= 20)
                        for rp, qv in zip(RPS, q_rp):
                            row[f'gema_rp_{rp:g}'] = float(qv)
                except Exception:
                    pass
            rows.append(row)
    return pd.DataFrame(rows)


def _crossings_from_series(x: np.ndarray, thr: float) -> tuple[np.ndarray, np.ndarray]:
    fin = np.isfinite(x)
    above = np.where(fin, (x >= thr).astype(np.float32), np.nan)
    diff = np.diff(above)
    return np.where(diff > 0.5)[0], np.where(np.isnan(diff))[0]


def _match_crossings_causal(
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    b_nan_idx: np.ndarray,
    lo_tol: int,
    hi_tol: int,
) -> tuple[int, int]:
    if len(a_idx) == 0:
        return 0, 0
    tp = 0
    tot = 0
    has_nan = len(b_nan_idx) > 0
    has_b = len(b_idx) > 0
    for ai in a_idx:
        lo = ai - lo_tol
        hi = ai + hi_tol
        if has_nan:
            pos = np.searchsorted(b_nan_idx, lo)
            if pos < len(b_nan_idx) and b_nan_idx[pos] <= hi:
                continue
        tot += 1
        if has_b:
            pos = np.searchsorted(b_idx, lo)
            if pos < len(b_idx) and b_idx[pos] <= hi:
                tp += 1
    return tp, tot


def _eval_causal_7d_one_basin(
    obs0: np.ndarray, pred_7: np.ndarray, thr: float
) -> dict[int, tuple[int, int, int, int]]:
    t_cnt = len(obs0)
    obs_fin = np.isfinite(obs0)
    obs_above = obs_fin & (obs0 >= thr)
    obs_onset_mask = np.zeros(t_cnt, dtype=bool)
    obs_onset_mask[1:] = (
        obs_fin[:-1] & obs_fin[1:] & (~obs_above[:-1]) & obs_above[1:]
    )
    obs_onsets = np.where(obs_onset_mask)[0]
    obs_onsets = obs_onsets[(obs_onsets >= 7) & (obs_onsets <= t_cnt - 3)]

    sim_exceed = np.zeros((t_cnt, 7), dtype=bool)
    sim_valid = np.zeros((t_cnt, 7), dtype=bool)
    pre_flood_alarm = np.zeros(t_cnt, dtype=bool)
    for l_idx in range(7):
        lead = l_idx + 1
        vals = pred_7[: t_cnt - lead, l_idx]
        fin = np.isfinite(vals)
        sim_valid[lead:, l_idx] = fin
        sim_exceed[lead:, l_idx] = fin & (vals >= thr)
        pre_flood_alarm[lead:] |= sim_exceed[lead:, l_idx] & (~obs_above[: t_cnt - lead])

    pred_onset_mask = np.zeros(t_cnt, dtype=bool)
    pred_onset_mask[1:] = (~pre_flood_alarm[:-1]) & pre_flood_alarm[1:]
    pred_onsets = np.where(pred_onset_mask)[0]
    pred_onsets = pred_onsets[(pred_onsets >= 7) & (pred_onsets <= t_cnt - 3)]

    out = {}
    for w in WINDOWS:
        tp_rec = 0
        n_obs = 0
        for d_star in obs_onsets:
            any_valid = False
            hit = False
            for dt in range(-w, w + 1):
                dp = d_star + dt
                if dp < 7 or dp >= t_cnt:
                    continue
                min_l = max(1, dt + 1)
                if min_l > 7:
                    continue
                if np.any(sim_valid[dp, min_l - 1 :]):
                    any_valid = True
                if np.any(sim_exceed[dp, min_l - 1 :]):
                    hit = True
                    break
            if any_valid:
                n_obs += 1
                if hit:
                    tp_rec += 1
        tp_prec = 0
        n_pred = 0
        for dp in pred_onsets:
            lo = max(0, dp - w)
            hi = min(t_cnt, dp + w + 1)
            if not np.all(obs_fin[lo:hi]):
                continue
            n_pred += 1
            hit_p = False
            for d_star in range(lo, hi):
                if not obs_onset_mask[d_star]:
                    continue
                min_l = max(1, dp - d_star + 1)
                if min_l > 7:
                    continue
                for l_idx in range(min_l - 1, 7):
                    lead = l_idx + 1
                    if dp >= lead and sim_exceed[dp, l_idx] and (not obs_above[dp - lead]):
                        hit_p = True
                        break
                if hit_p:
                    break
            if hit_p:
                tp_prec += 1
        out[w] = (tp_rec, n_obs, tp_prec, n_pred)
    return out


_RP_SHARED: dict = {}


def _worker_rp(bi: int):
    obs0 = _RP_SHARED['obs0'][bi]
    obs_leads = _RP_SHARED['obs_leads'][bi]
    thrs = _RP_SHARED['thrs'][bi]
    models = _RP_SHARED['models']
    n_m, n_rp, n_w = len(models), len(RPS), len(WINDOWS)
    phase = np.zeros((n_m, 7, n_rp, 8), dtype=np.int32)
    f1 = np.zeros((n_m, n_rp, n_w, 4), dtype=np.int32)
    f2 = np.zeros((n_m, 7, n_rp, n_w, 4), dtype=np.int32)
    f2_causal = np.zeros((n_m, 7, n_rp, 2), dtype=np.int32)
    fhv = np.full((n_m, 7), np.nan, dtype=np.float64)
    obs0_fin = np.isfinite(obs0)

    obs_cross = {}
    for l_idx in range(7):
        ol = obs_leads[:, l_idx]
        for r_idx in range(n_rp):
            thr = thrs[r_idx]
            obs_cross[(l_idx, r_idx)] = (
                _crossings_from_series(ol, thr)
                if (np.isfinite(thr) and thr > 0)
                else None
            )

    for m_idx, mk in enumerate(models):
        pred = _RP_SHARED['preds'][mk][bi]
        for l_idx in range(7):
            ol = obs_leads[:, l_idx]
            sl = pred[:, l_idx]
            v = np.isfinite(ol) & np.isfinite(sl)
            nv = int(v.sum())
            if nv >= 50:
                k = max(1, int(np.ceil(0.02 * nv)))
                o_top = np.sort(ol[v])[-k:]
                s_top = np.sort(sl[v])[-k:]
                denom = float(o_top.sum())
                if denom > 1e-6:
                    fhv[m_idx, l_idx] = 100.0 * (float(s_top.sum()) - denom) / denom

        for r_idx in range(n_rp):
            thr = thrs[r_idx]
            if not (np.isfinite(thr) and thr > 0):
                continue
            c7 = _eval_causal_7d_one_basin(obs0, pred, thr)
            for w_idx, w in enumerate(WINDOWS):
                f1[m_idx, r_idx, w_idx] = c7[w]
            o0_hi = obs0 >= thr
            for l_idx in range(7):
                lead = l_idx + 1
                ol = obs_leads[:, l_idx]
                sl = pred[:, l_idx]
                v_p = obs0_fin & np.isfinite(ol) & np.isfinite(sl)
                ol_hi = ol >= thr
                sl_hi = sl >= thr
                m_pre = v_p & (~o0_hi)
                phase[m_idx, l_idx, r_idx, 0] = int(np.sum(m_pre & ol_hi & sl_hi))
                phase[m_idx, l_idx, r_idx, 1] = int(np.sum(m_pre & ol_hi & (~sl_hi)))
                phase[m_idx, l_idx, r_idx, 2] = int(np.sum(m_pre & (~ol_hi) & sl_hi))
                phase[m_idx, l_idx, r_idx, 3] = int(np.sum(m_pre & (~ol_hi) & (~sl_hi)))
                m_on = v_p & o0_hi
                phase[m_idx, l_idx, r_idx, 4] = int(np.sum(m_on & ol_hi & sl_hi))
                phase[m_idx, l_idx, r_idx, 5] = int(np.sum(m_on & ol_hi & (~sl_hi)))
                phase[m_idx, l_idx, r_idx, 6] = int(np.sum(m_on & (~ol_hi) & sl_hi))
                phase[m_idx, l_idx, r_idx, 7] = int(np.sum(m_on & (~ol_hi) & (~sl_hi)))

                oc = obs_cross[(l_idx, r_idx)]
                if oc is not None:
                    o_c, o_n = oc
                    s_c, s_n = _crossings_from_series(sl, thr)
                    for w_idx, w in enumerate(WINDOWS):
                        c_tol = min(w, lead - 1)
                        tp_r, n_o = _match_crossings_causal(o_c, s_c, s_n, w, c_tol)
                        tp_p, n_s = _match_crossings_causal(s_c, o_c, o_n, c_tol, w)
                        f2[m_idx, l_idx, r_idx, w_idx] = (tp_r, n_o, tp_p, n_s)
                    hi_off = min(2, lead - 1)
                    if len(o_c) > 0:
                        tp_c = 0
                        for k_o in o_c:
                            if len(s_c) > 0 and np.any(
                                (s_c >= k_o - 2) & (s_c <= k_o + hi_off)
                            ):
                                tp_c += 1
                        f2_causal[m_idx, l_idx, r_idx] = (tp_c, len(o_c))
    return bi, phase, f1, f2, f2_causal, fhv


def _get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--predictions-dir',
        type=Path,
        required=True,
        help='Directory containing predictions_baseline_and_headline.zarr.zip.',
    )
    parser.add_argument(
        '--streamflow-zarr',
        type=Path,
        required=True,
        help='User-rebuilt streamflow.zarr covering 2018-12-31..2023-01-06.',
    )
    parser.add_argument(
        '--metadata-csv',
        type=Path,
        required=True,
        help='Path to evaluation_metrics/evaluation_basins_metadata.csv.',
    )
    thr_group = parser.add_mutually_exclusive_group(required=True)
    thr_group.add_argument(
        '--thresholds-parquet',
        type=Path,
        help='Derived Bulletin 17C thresholds parquet (return_period_thresholds.parquet).',
    )
    thr_group.add_argument(
        '--historical-streamflow-zarr',
        type=Path,
        help='Multi-decade streamflow.zarr from which to fit LP-III return periods directly.',
    )
    parser.add_argument(
        '--output-npz',
        type=Path,
        required=True,
        help='Destination path for flood_rp_basin_stats.npz.',
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=min(16, mp.cpu_count() or 4),
        help='Number of parallel worker processes.',
    )
    return parser.parse_args()


def _main() -> None:
    t0 = time.time()
    args = _get_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    args.output_npz.parent.mkdir(parents=True, exist_ok=True)

    head_path = args.predictions_dir / 'predictions_baseline_and_headline.zarr.zip'
    with _open_zarr_any(head_path) as ds_h:
        basins = ds_h['basin'].to_numpy().astype(str)
        issue_dates = pd.DatetimeIndex(ds_h['date'].to_index())
        preds_all: dict[str, np.ndarray] = {}
        for display_name, var_name in RP_MODELS:
            if var_name == 'baseline':
                arr = ds_h[var_name].sel(lead_0_7=list(config.LEADS)).to_numpy().astype(np.float32)
            else:
                arr = ds_h[var_name].to_numpy().astype(np.float32)
            preds_all[display_name] = arr

    eval_obs0, eval_obs_leads = _aligned_obs_leads(
        args.streamflow_zarr, basins, issue_dates
    )

    meta = pd.read_csv(args.metadata_csv).set_index('basin')
    is_gauged = meta.loc[basins, 'is_gauged'].to_numpy(dtype=bool)

    if args.thresholds_parquet is not None:
        rp_df = pd.read_parquet(args.thresholds_parquet).set_index('basin').loc[basins]
    else:
        rp_df = _fit_thresholds_from_historical_zarr(
            args.historical_streamflow_zarr, basins
        ).set_index('basin').loc[basins]

    qc10 = rp_df['qc10'].to_numpy(dtype=bool)
    qc20 = rp_df['qc20'].to_numpy(dtype=bool)
    n_complete_years = rp_df['n_complete_years'].to_numpy(dtype=np.int32)
    thrs = rp_df[[f'gema_rp_{r:g}' for r in RPS]].to_numpy(dtype=np.float64)

    model_names = tuple(m[0] for m in RP_MODELS)
    _RP_SHARED['obs0'] = eval_obs0
    _RP_SHARED['obs_leads'] = eval_obs_leads
    _RP_SHARED['thrs'] = thrs
    _RP_SHARED['preds'] = preds_all
    _RP_SHARED['models'] = model_names

    b_cnt = len(basins)
    n_m = len(model_names)
    phase_t = np.zeros((b_cnt, n_m, 7, len(RPS), 8), dtype=np.int32)
    f1_t = np.zeros((b_cnt, n_m, len(RPS), len(WINDOWS), 4), dtype=np.int32)
    f2_t = np.zeros((b_cnt, n_m, 7, len(RPS), len(WINDOWS), 4), dtype=np.int32)
    f2c_t = np.zeros((b_cnt, n_m, 7, len(RPS), 2), dtype=np.int32)
    fhv_t = np.full((b_cnt, n_m, 7), np.nan, dtype=np.float64)

    LOGGER.info(
        'Computing flood return-period stats for %d gauges (qc10=%d, qc20=%d) on %d workers...',
        b_cnt,
        int(qc10.sum()),
        int(qc20.sum()),
        args.workers,
    )
    if args.workers > 1:
        with mp.get_context('fork').Pool(args.workers) as pool:
            for bi, ph, f1, f2, f2c, fhv in pool.imap_unordered(
                _worker_rp, range(b_cnt), chunksize=32
            ):
                phase_t[bi] = ph
                f1_t[bi] = f1
                f2_t[bi] = f2
                f2c_t[bi] = f2c
                fhv_t[bi] = fhv
    else:
        for bi in range(b_cnt):
            _, ph, f1, f2, f2c, fhv = _worker_rp(bi)
            phase_t[bi] = ph
            f1_t[bi] = f1
            f2_t[bi] = f2
            f2c_t[bi] = f2c
            fhv_t[bi] = fhv

    np.savez_compressed(
        args.output_npz,
        basins=np.array(basins),
        models=np.array(model_names),
        rps=np.array(RPS, dtype=np.float64),
        windows=np.array(WINDOWS, dtype=np.int32),
        qc10=qc10,
        qc20=qc20,
        is_gauged=is_gauged,
        n_complete_years=n_complete_years,
        phase=phase_t,
        f1=f1_t,
        f2=f2_t,
        f2_causal=f2c_t,
        fhv=fhv_t,
    )
    LOGGER.info('Wrote %s in %.1fs', args.output_npz, time.time() - t0)


if __name__ == '__main__':
    _main()
