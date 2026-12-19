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

"""Fit all 16 AR(p) autoregressive post-processing benchmarks from predictions.

Clean, portable provenance script (zero hardcoded local paths) that fits all 16
zero-intercept autoregressive error post-processing benchmarks evaluated in the
manuscript strictly on the 4,499 evaluation gauges over 2019-2022:

* Recursive zero-intercept ``AR(p)`` for ``p in {1, 2, 3, 7, 30}`` under:
  - ``Global Rec-AR(p)`` (4-fold LOYO, equal-basin residual-energy weighting),
  - ``Per-basin Rec-AR(p)`` (4-fold LOYO, spectral-radius stability guard),
  - ``Oracle Rec-AR(p)`` (in-sample 2019-2022 upper bound);
* ``Global Dir-AR(30)`` (4-fold LOYO direct multi-step lead-specific regression).

Inputs are:
1. ``predictions_baseline_and_headline.zarr.zip`` (Open Hydro Net without
   assimilation, leads 0-7 over 2019-2022);
2. A user-rebuilt ``streamflow.zarr`` store (aligned via the Caravan-MultiMet
   00:00 UTC convention: ``lead 0 = date - 1d``, ``lead L = date + (L - 1)d``);
3. Optionally, ``--warmup-baseline-npz`` (``baseline_lead0_warmup_dec2018.npz``
   containing Open Hydro Net's simulated lead-0 hindcasts for 2-31 December
   2018, zero observations) so that the first 30 days of January 2019 use the
   exact trailing 30-day hindcast residuals rather than zero-padded pre-2019
   lags. Even without ``--warmup-baseline-npz``, all 4-fold LOYO training
   equations are strictly identical (calibration never uses 2018) and Table 3
   medians match within 0.03 percentage points.

Usage
-----
::

    python scripts/provenance/fit_arp_post_processing.py \\
        --predictions-dir /path/to/zenodo_predictions \\
        --streamflow-zarr /path/to/streamflow.zarr \\
        --warmup-baseline-npz /path/to/evaluation_metrics/precomputed/baseline_lead0_warmup_dec2018.npz \\
        --output-dir /path/to/rebuilt_precomputed
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import zarr

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from da_paper import config

LOGGER = logging.getLogger(__name__)

ARP_ORDERS = (1, 2, 3, 7, 30)


def _open_zarr_any(path: Path) -> xr.Dataset:
    if path.suffix == '.zip':
        return xr.open_zarr(zarr.storage.ZipStore(str(path), mode='r'), consolidated=True)
    return xr.open_zarr(path, consolidated=True)


def _aligned_obs_for_dates(
    streamflow_zarr: Path, basins: np.ndarray, issue_dates: pd.DatetimeIndex
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``obs0 (B, T)`` at ``d - 1d`` and ``obs_leads (B, T, 7)`` at ``d + 0..6d``."""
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


def _build_lag_tensor(err0: np.ndarray, max_p: int) -> tuple[np.ndarray, np.ndarray]:
    b_cnt, t_cnt = err0.shape
    fin0 = np.isfinite(err0)
    val0 = np.where(fin0, err0, 0.0)
    lag_vals = np.zeros((b_cnt, t_cnt, max_p), dtype=np.float64)
    lag_fin = np.zeros((b_cnt, t_cnt, max_p), dtype=bool)
    lag_vals[:, :, 0] = val0
    lag_fin[:, :, 0] = fin0
    for k in range(1, max_p):
        lag_vals[:, k:, k] = val0[:, :-k]
        lag_fin[:, k:, k] = fin0[:, :-k]
    return lag_vals, lag_fin


def _solve_batch_ridge(
    xtx: np.ndarray,
    xty: np.ndarray,
    ridge: float = 0.0,
    fallback: np.ndarray | None = None,
) -> np.ndarray:
    dim = xtx.shape[-1]
    mat = xtx.copy()
    d_idx = np.arange(dim)
    diag = mat[..., d_idx, d_idx]
    pen = np.zeros_like(diag)
    if ridge > 0.0:
        pen += ridge * np.maximum(diag, 1e-12)
    pen += 1e-10 * np.maximum(diag, 1.0)
    mat[..., d_idx, d_idx] += pen
    try:
        return np.linalg.solve(mat, xty[..., None])[..., 0]
    except np.linalg.LinAlgError:
        beta = np.zeros(xty.shape, dtype=np.float64)
        for idx in np.ndindex(xty.shape[:-1]):
            try:
                beta[idx] = np.linalg.solve(mat[idx], xty[idx])
            except np.linalg.LinAlgError:
                beta[idx] = 0.0 if fallback is None else fallback
        return beta


def _recursive_forecast_weights(phi: np.ndarray, max_lead: int = 7) -> np.ndarray:
    """Convert zero-intercept 1-step AR(p) weights to multi-step lead weights."""
    lead_shape = phi.shape[:-1]
    p = phi.shape[-1]
    weights = np.zeros((*lead_shape, max_lead, p), dtype=np.float64)
    for l_idx in range(max_lead):
        w_l = np.zeros((*lead_shape, p), dtype=np.float64)
        for k in range(1, p + 1):
            shift = (l_idx + 1) - k
            a_k = phi[..., k - 1]
            if shift <= 0:
                w_l[..., -shift] += a_k
            else:
                w_l += a_k[..., None] * weights[..., shift - 1, :]
        weights[..., l_idx, :] = w_l
    return weights


def _check_spectral_radius(ar_coeffs: np.ndarray) -> np.ndarray:
    b_cnt, p = ar_coeffs.shape
    if p == 1:
        return np.abs(ar_coeffs[:, 0])
    comp = np.zeros((b_cnt, p, p), dtype=np.float64)
    comp[:, 0, :] = ar_coeffs
    idx = np.arange(p - 1)
    comp[:, idx + 1, idx] = 1.0
    return np.max(np.abs(np.linalg.eigvals(comp)), axis=-1)


def _apply_linear_weights_and_clip(
    sim_leads: np.ndarray, lag_sub: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    if weights.ndim == 2:
        e_hat = np.matmul(lag_sub, weights.T)
    else:
        e_hat = np.matmul(lag_sub, weights.swapaxes(-1, -2))
    corr = sim_leads + e_hat
    return np.where(np.isnan(corr), sim_leads, np.maximum(0.0, corr))


def _compute_normal_eqs(
    target: np.ndarray, lag_vals: np.ndarray, valid_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b_cnt, _, p = lag_vals.shape
    xtx = np.empty((b_cnt, p, p), dtype=np.float64)
    xty = np.empty((b_cnt, p), dtype=np.float64)
    n_rows = valid_mask.sum(axis=1)
    y = np.where(valid_mask, target, 0.0)
    yty = (y * y).sum(axis=1)
    for i0 in range(0, b_cnt, 500):
        i1 = min(b_cnt, i0 + 500)
        m = valid_mask[i0:i1]
        x = lag_vals[i0:i1] * m[:, :, None]
        yc = y[i0:i1, :, None]
        xt = x.transpose(0, 2, 1)
        xtx[i0:i1] = np.matmul(xt, x)
        xty[i0:i1] = np.matmul(xt, yc)[:, :, 0]
    return xtx, xty, n_rows, yty


def _fit_global_equal_weight(
    xtx_b: np.ndarray,
    xty_b: np.ndarray,
    n_b: np.ndarray,
    yty_b: np.ndarray,
) -> np.ndarray:
    ok = (n_b >= 30) & (yty_b > 1e-12)
    w = np.where(ok, 1.0 / np.maximum(yty_b, 1e-12), 0.0)
    xtx_g = np.einsum('b,bde->de', w, xtx_b)
    xty_g = np.einsum('b,bd->d', w, xty_b)
    return _solve_batch_ridge(xtx_g, xty_g, ridge=0.0)


def _yearly_sums_4yr(
    basins: np.ndarray,
    eval_yrs: np.ndarray,
    eval_obs: np.ndarray,
    pred_4yr: np.ndarray,
    method_name: str,
) -> pd.DataFrame:
    b_cnt = len(basins)
    leads = np.array(config.LEADS, dtype=np.int64)
    valid = np.isfinite(eval_obs) & np.isfinite(pred_4yr)
    o = np.where(valid, eval_obs, 0.0)
    s = np.where(valid, pred_4yr, 0.0)
    frames = []
    for yr in config.YEARS:
        m = eval_yrs == yr
        frames.append(
            pd.DataFrame(
                {
                    'basin': np.repeat(basins, 7),
                    'config': method_name,
                    'year': np.int64(yr),
                    'lead': np.tile(leads, b_cnt),
                    'n': valid[:, m].sum(axis=1).ravel().astype('int32'),
                    'so': o[:, m].sum(axis=1).ravel(),
                    'soo': (o[:, m] ** 2).sum(axis=1).ravel(),
                    'ss': s[:, m].sum(axis=1).ravel(),
                    'sss': (s[:, m] ** 2).sum(axis=1).ravel(),
                    'sos': (o[:, m] * s[:, m]).sum(axis=1).ravel(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _method_to_var(method_name: str) -> str:
    return (
        method_name.replace(' ', '_')
        .replace('-', '_')
        .replace('(', '_')
        .replace(')', '')
    )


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
        help='User-rebuilt streamflow.zarr (dims: date x basin, mm/d).',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        required=True,
        help='Destination directory for yearly_sums_post_processing_arp.parquet.',
    )
    parser.add_argument(
        '--warmup-baseline-npz',
        type=Path,
        default=None,
        help='Optional baseline_lead0_warmup_dec2018.npz for exact Jan 2019 30-day lag warm-up.',
    )
    parser.add_argument(
        '--out-zarr',
        type=Path,
        default=None,
        help='Optional output path (.zarr or .zarr.zip) for daily simulated AR(p) predictions.',
    )
    return parser.parse_args()


def _main() -> None:
    t0 = time.time()
    args = _get_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    head_path = args.predictions_dir / 'predictions_baseline_and_headline.zarr.zip'
    with _open_zarr_any(head_path) as ds_h:
        basins = ds_h['basin'].to_numpy().astype(str)
        eval_dates = pd.DatetimeIndex(ds_h['date'].to_index())
        sim_eval_all = ds_h['baseline'].to_numpy().astype(np.float64)  # (B, T_eval, 8)

    sim0_eval = sim_eval_all[:, :, 0]
    eval_sim_leads = sim_eval_all[:, :, 1:8]

    if args.warmup_baseline_npz is not None:
        w_npz = np.load(args.warmup_baseline_npz, allow_pickle=True)
        w_basins = [str(b) for b in w_npz['basins']]
        b_map = {b: i for i, b in enumerate(w_basins)}
        w_idx = np.array([b_map[str(b)] for b in basins], dtype=np.int64)
        w_dates = pd.DatetimeIndex(w_npz['dates'])
        w_sim0 = w_npz['sim_lead0'][w_idx].astype(np.float64)
        full_dates = w_dates.append(eval_dates)
        sim0_full = np.concatenate([w_sim0, sim0_eval], axis=1)
        LOGGER.info(
            'Loaded %d warm-up hindcast days (%s to %s) from %s',
            len(w_dates),
            w_dates[0].date(),
            w_dates[-1].date(),
            args.warmup_baseline_npz,
        )
    else:
        full_dates = eval_dates
        sim0_full = sim0_eval

    obs0_full, obs_leads_full = _aligned_obs_for_dates(
        args.streamflow_zarr, basins, full_dates
    )
    years = full_dates.year.to_numpy()
    in_eval = np.isin(years, config.YEARS)
    eval_yrs = years[in_eval]
    eval_t = int(in_eval.sum())
    eval_obs_leads = obs_leads_full[:, in_eval, :]

    err0 = obs0_full - sim0_full
    b_cnt, t_cnt = err0.shape
    max_p = max(ARP_ORDERS)
    lags_issue, lags_issue_fin = _build_lag_tensor(err0, max_p)
    lags_rec = np.zeros((b_cnt, t_cnt, max_p), dtype=np.float64)
    lags_rec_fin = np.zeros((b_cnt, t_cnt, max_p), dtype=bool)
    lags_rec[:, 1:, :] = lags_issue[:, :-1, :]
    lags_rec_fin[:, 1:, :] = lags_issue_fin[:, :-1, :]

    # Full-timeline forecast residuals for Direct AR(30) (only eval indices are used)
    err_leads_full = np.full((b_cnt, t_cnt, 7), np.nan, dtype=np.float64)
    err_leads_full[:, in_eval, :] = eval_obs_leads - eval_sim_leads

    sums_frames: list[pd.DataFrame] = []
    saved_preds: dict[str, np.ndarray] = {}

    for p in ARP_ORDERS:
        fin_all = np.isfinite(err0) & lags_rec_fin[:, :, :p].all(axis=2)
        in_win = in_eval.copy()
        for k in range(1, p + 1):
            in_win[:k] = False
            in_win[k:] &= in_eval[:-k]

        # Oracle (in-sample on 2019-2022)
        xtx_a, xty_a, n_a, yty_a = _compute_normal_eqs(
            err0[:, in_win], lags_rec[:, in_win, :p], fin_all[:, in_win]
        )
        phi_g_a = _fit_global_equal_weight(xtx_a, xty_a, n_a, yty_a)
        phi_or = _solve_batch_ridge(xtx_a, xty_a, fallback=phi_g_a)
        too_few = n_a < max(30, 2 * p + 5)
        if too_few.any():
            phi_or[too_few] = phi_g_a
        rad_or = _check_spectral_radius(phi_or)
        if (rad_or >= 0.999).any():
            phi_or[rad_or >= 0.999] = phi_g_a
        w_or = _recursive_forecast_weights(phi_or)
        pred_or = _apply_linear_weights_and_clip(
            eval_sim_leads, lags_issue[:, in_eval, :p], w_or
        )

        # 4-fold LOYO over 2019-2022
        pred_g = np.empty((b_cnt, eval_t, 7), dtype=np.float64)
        pred_pb = np.empty((b_cnt, eval_t, 7), dtype=np.float64)
        for yr in config.YEARS:
            in_held = years == yr
            bad_t = (~in_eval) | in_held
            for k in range(1, p + 1):
                bad_t[:k] = True
                bad_t[k:] |= (~in_eval[:-k]) | in_held[:-k]
            keep = ~bad_t
            xtx_b, xty_b, n_b, yty_b = _compute_normal_eqs(
                err0[:, keep], lags_rec[:, keep, :p], fin_all[:, keep]
            )
            phi_g = _fit_global_equal_weight(xtx_b, xty_b, n_b, yty_b)
            w_g = _recursive_forecast_weights(phi_g)

            phi_pb = _solve_batch_ridge(xtx_b, xty_b, fallback=phi_g)
            bad_pb = (n_b < max(30, 2 * p + 5)) | (
                _check_spectral_radius(phi_pb) >= 0.999
            )
            if bad_pb.any():
                phi_pb[bad_pb] = phi_g
            w_pb = _recursive_forecast_weights(phi_pb)

            m_yr = eval_yrs == yr
            sim_yr = eval_sim_leads[:, m_yr, :]
            lag_yr = lags_issue[:, in_eval, :p][:, m_yr, :]
            pred_g[:, m_yr, :] = _apply_linear_weights_and_clip(sim_yr, lag_yr, w_g)
            pred_pb[:, m_yr, :] = _apply_linear_weights_and_clip(sim_yr, lag_yr, w_pb)

        for mname, arr in (
            (f'Global Rec-AR({p})', pred_g),
            (f'Per-basin Rec-AR({p})', pred_pb),
            (f'Oracle Rec-AR({p})', pred_or),
        ):
            sums_frames.append(_yearly_sums_4yr(basins, eval_yrs, eval_obs_leads, arr, mname))
            if args.out_zarr is not None:
                saved_preds[mname] = arr.astype(np.float32)
        LOGGER.info('Fitted Global / Per-basin / Oracle Rec-AR(%d)', p)

    # Direct AR(30) Global (for Appendix B Table B1)
    p = 30
    pred_dir_g = np.empty((b_cnt, eval_t, 7), dtype=np.float64)
    for yr in config.YEARS:
        in_held = years == yr
        bad_t = (~in_eval) | in_held
        for k in range(1, p):
            bad_t[:k] = True
            bad_t[k:] |= (~in_eval[:-k]) | in_held[:-k]
        for lead_step in range(1, 8):
            bad_t[-lead_step:] = True
            bad_t[:-lead_step] |= (~in_eval[lead_step:]) | in_held[lead_step:]
        keep = ~bad_t
        w_dir_g = np.empty((7, p), dtype=np.float64)
        for l_idx in range(7):
            fin_l = np.isfinite(err_leads_full[:, keep, l_idx]) & lags_issue_fin[
                :, keep, :p
            ].all(axis=2)
            xtx_l, xty_l, n_l, yty_l = _compute_normal_eqs(
                err_leads_full[:, keep, l_idx], lags_issue[:, keep, :p], fin_l
            )
            w_dir_g[l_idx] = _fit_global_equal_weight(xtx_l, xty_l, n_l, yty_l)
        m_yr = eval_yrs == yr
        pred_dir_g[:, m_yr, :] = _apply_linear_weights_and_clip(
            eval_sim_leads[:, m_yr, :],
            lags_issue[:, in_eval, :p][:, m_yr, :],
            w_dir_g,
        )
    sums_frames.append(
        _yearly_sums_4yr(basins, eval_yrs, eval_obs_leads, pred_dir_g, 'Global Dir-AR(30)')
    )
    if args.out_zarr is not None:
        saved_preds['Global Dir-AR(30)'] = pred_dir_g.astype(np.float32)
    LOGGER.info('Fitted Global Dir-AR(30)')

    arp_df = pd.concat(sums_frames, ignore_index=True)
    out_parquet = args.output_dir / 'yearly_sums_post_processing_arp.parquet'
    arp_df.to_parquet(out_parquet, index=False)
    LOGGER.info('Wrote %s (%d rows) in %.1fs', out_parquet, len(arp_df), time.time() - t0)

    if args.out_zarr is not None:
        data_vars = {}
        for mname, arr in saved_preds.items():
            vname = _method_to_var(mname)
            data_vars[vname] = (('basin', 'date', 'lead'), arr, {'method': mname, 'units': 'mm/d'})
        ds_out = xr.Dataset(
            data_vars,
            coords={
                'basin': np.asarray(basins, dtype='<U32'),
                'date': eval_dates,
                'lead': np.array(config.LEADS, dtype=np.int32),
            },
        )
        if args.out_zarr.suffix == '.zip':
            if args.out_zarr.exists():
                args.out_zarr.unlink()
            with zarr.storage.ZipStore(str(args.out_zarr), mode='w') as store:
                ds_out.chunk({'basin': 250, 'date': -1, 'lead': -1}).to_zarr(
                    store, mode='w', consolidated=True, zarr_format=2
                )
        else:
            ds_out.chunk({'basin': 250, 'date': -1, 'lead': -1}).to_zarr(
                args.out_zarr, mode='w', consolidated=True, zarr_format=2
            )
        LOGGER.info('Wrote daily AR(p) predictions to %s', args.out_zarr)


if __name__ == '__main__':
    _main()
