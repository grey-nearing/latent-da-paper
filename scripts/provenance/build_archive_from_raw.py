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

"""Build the strict N = 4,499 (2019-2022) Zenodo archive from raw caches.

This provenance script constructs the compact, redistributable Zenodo
``evaluation_metrics/`` directory (containing zero raw daily streamflow
time series except the four illustrative case-study gauges, matching
Karan Ruparell's original Zenodo record design) so that ``da_paper`` and
``scripts/run_all.sh`` reproduce every table, figure, statistical test,
and prose number from scratch with zero hardcoded numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import multiprocessing as mp
import time
from pathlib import Path

import numcodecs
import numpy as np
import pandas as pd
import xarray as xr
import zarr

LOGGER = logging.getLogger(__name__)

YEARS_EVAL = (2019, 2020, 2021, 2022)
LEADS = (1, 2, 3, 4, 5, 6, 7)
ARP_ORDERS = (1, 2, 3, 7, 30)
RPS = (2.0, 5.0, 10.0, 25.0)
WINDOWS = (0, 2)

SUBDATASET_LABELS = {
    'hysets': 'HYSETS',
    'GRDC': 'GRDC',
    'camels': 'CAMELS-US',
    'camelsgb': 'CAMELS-GB',
    'il': 'Caravan-IL',
    'camelsbr': 'CAMELS-BR',
    'lamahice': 'LamaH-Ice',
    'camelsaus': 'CAMELS-AUS',
}

CASE_STUDIES = (
    ('GRDC_4149950', 'Peace River at Arcadia, USA', 2022),
    ('GRDC_6341500', 'Tollense at Klempenow, Germany', 2020),
    ('camelsgb_39027', 'River Pang at Pangbourne, UK', 2020),
    ('camelsbr_84949000', 'Rio Turvo at Turvo, Brazil', 2020),
)

RP_MODELS = (
    'Baseline',
    'Global DA',
    'Global DA (gauged/ungauged)',
    'Per-basin DA',
    'Global PP',
    'Per-basin PP',
    'Oracle PP',
)

# ----------------------------------------------------------------- AR(p) math


def _build_lag_tensor(
    err0: np.ndarray, max_p: int
) -> tuple[np.ndarray, np.ndarray]:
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


def _recursive_forecast_weights(
    phi: np.ndarray, max_lead: int = 7
) -> np.ndarray:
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
    b_cnt, t_sub, p = lag_vals.shape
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
    leads = np.array(LEADS, dtype=np.int64)
    valid = np.isfinite(eval_obs) & np.isfinite(pred_4yr)
    o = np.where(valid, eval_obs, 0.0)
    s = np.where(valid, pred_4yr, 0.0)
    frames = []
    for yr in YEARS_EVAL:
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


def refit_arp_strict_4499(
    basins_4499: list[str], baseline_npz: Path
) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Refit AR(p) (p in 1,2,3,7,30 + Direct AR(30)) strictly on the 4,499 gauges."""
    t0 = time.time()
    data = np.load(baseline_npz)
    all_basins = np.array([str(b) for b in data['basins']])
    b_map = {b: i for i, b in enumerate(all_basins)}
    idx = np.array([b_map[b] for b in basins_4499], dtype=np.int64)
    basins = all_basins[idx]
    dates = pd.DatetimeIndex(data['dates'])
    years = dates.year.to_numpy()
    obs = data['obs'][idx]
    sim = data['sim'][idx]
    b_cnt, t_cnt, _ = obs.shape
    in_eval = np.isin(years, YEARS_EVAL)
    eval_yrs = years[in_eval]
    eval_t = int(in_eval.sum())
    eval_dates = dates[in_eval]

    obs_leads = obs[:, :, 1:8]
    sim_leads = sim[:, :, 1:8]
    err0 = obs[:, :, 0] - sim[:, :, 0]
    err_leads = obs_leads - sim_leads

    max_p = max(ARP_ORDERS)
    lags_issue, lags_issue_fin = _build_lag_tensor(err0, max_p)
    lags_rec = np.zeros((b_cnt, t_cnt, max_p), dtype=np.float64)
    lags_rec_fin = np.zeros((b_cnt, t_cnt, max_p), dtype=bool)
    lags_rec[:, 1:, :] = lags_issue[:, :-1, :]
    lags_rec_fin[:, 1:, :] = lags_issue_fin[:, :-1, :]

    eval_obs_leads = obs_leads[:, in_eval, :]
    eval_sim_leads = sim_leads[:, in_eval, :]
    eval_obs0 = obs[:, in_eval, 0]

    sums_frames: list[pd.DataFrame] = []
    ar30_preds: dict[str, np.ndarray] = {}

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

        # 4-fold LOYO
        pred_g = np.empty((b_cnt, eval_t, 7), dtype=np.float64)
        pred_pb = np.empty((b_cnt, eval_t, 7), dtype=np.float64)
        for yr in YEARS_EVAL:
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
            pred_g[:, m_yr, :] = _apply_linear_weights_and_clip(
                sim_yr, lag_yr, w_g
            )
            pred_pb[:, m_yr, :] = _apply_linear_weights_and_clip(
                sim_yr, lag_yr, w_pb
            )

        sums_frames.append(
            _yearly_sums_4yr(basins, eval_yrs, eval_obs_leads, pred_g, f'Global Rec-AR({p})')
        )
        sums_frames.append(
            _yearly_sums_4yr(basins, eval_yrs, eval_obs_leads, pred_pb, f'Per-basin Rec-AR({p})')
        )
        sums_frames.append(
            _yearly_sums_4yr(basins, eval_yrs, eval_obs_leads, pred_or, f'Oracle Rec-AR({p})')
        )
        if p == 30:
            ar30_preds['Global PP'] = pred_g.astype(np.float32)
            ar30_preds['Per-basin PP'] = pred_pb.astype(np.float32)
            ar30_preds['Oracle PP'] = pred_or.astype(np.float32)
            LOGGER.info('Refitted strict 4,499 AR(30) (Global/Per-basin/Oracle)')

    # Direct AR(30) Global (for Appendix B Table B1)
    p = 30
    pred_dir_g = np.empty((b_cnt, eval_t, 7), dtype=np.float64)
    for yr in YEARS_EVAL:
        in_held = years == yr
        bad_t = (~in_eval) | in_held
        for k in range(1, p):
            bad_t[:k] = True
            bad_t[k:] |= (~in_eval[:-k]) | in_held[:-k]
        # Also ensure target date t+L stays in training years
        for lead_step in range(1, 8):
            bad_t[-lead_step:] = True
            bad_t[:-lead_step] |= (~in_eval[lead_step:]) | in_held[lead_step:]
        keep = ~bad_t
        w_dir_g = np.empty((7, p), dtype=np.float64)
        for l_idx in range(7):
            fin_l = np.isfinite(err_leads[:, keep, l_idx]) & lags_issue_fin[
                :, keep, :p
            ].all(axis=2)
            xtx_l, xty_l, n_l, yty_l = _compute_normal_eqs(
                err_leads[:, keep, l_idx], lags_issue[:, keep, :p], fin_l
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

    arp_sums = pd.concat(sums_frames, ignore_index=True)
    LOGGER.info('Refitted all AR(p) on 4,499 gauges in %.1fs', time.time() - t0)
    return arp_sums, ar30_preds, eval_obs0, eval_obs_leads, eval_dates


# --------------------------------------------------- Flood RP per-basin stats


def _crossings_from_series(
    x: np.ndarray, thr: float
) -> tuple[np.ndarray, np.ndarray]:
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
    """Match events in ``a_idx`` against ``b_idx`` inside ``[ai - lo_tol, ai + hi_tol]``."""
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
                        # Strictly causal window: forecast issue date t = dp - lead < d*
                        # Recall (given obs d*): dp in [d* - w, d* + min(w, lead - 1)]
                        # Precision (given pred dp): d* in [dp - min(w, lead - 1), dp + w]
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


def _zen_to_cns(cfg: str) -> str:
    if cfg.startswith('S_'):
        return f'S58_{cfg.replace("_lr", "_lrs")}_bgn0.25'
    return f'S58_{cfg.replace("_lr", "_lrd")}_bgn0.25'


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--scratch-dir',
        type=Path,
        default=Path(
            '/usr/local/google/home/gsnearing/.gemini/jetski/brain/'
            '55010514-25e4-415f-8d61-d3f3197e4f7f/scratch'
        ),
    )
    parser.add_argument(
        '--audit-csv',
        type=Path,
        default=Path(
            '/usr/local/google/home/gsnearing/.gemini/jetski/brain/'
            '1ed8991e-06f0-4677-bb03-f6de33b52660/scratch/'
            'basin_pretraining_and_dedup_audit.csv'
        ),
    )
    parser.add_argument(
        '--flood-forecasting-dir',
        type=Path,
        default=Path('/usr/local/google/home/gsnearing/Projects/flood-forecasting'),
    )
    parser.add_argument(
        '--caravan-zarr-dir',
        type=Path,
        default=Path('/usr/local/google/home/gsnearing/Projects/caravan_data/Caravan-zarr'),
    )
    parser.add_argument(
        '--archive-dir',
        type=Path,
        default=Path('/usr/local/google/home/gsnearing/Projects/da-paper-archive'),
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

    scratch = args.scratch_dir
    zen_em = scratch / 'da_zenodo' / 'evaluation_metrics'
    opt_dir = scratch / 'option_a_2019_2022'
    out_em = args.archive_dir / 'evaluation_metrics'
    (out_em / 'precomputed').mkdir(parents=True, exist_ok=True)
    (out_em / 'case_studies').mkdir(parents=True, exist_ok=True)

    # 1. Build evaluation_basins_metadata.csv (4,502 unique post-AU-exclusion stations)
    df4502 = pd.read_csv(opt_dir / 'option_a_basins_4502.csv')
    df4499 = pd.read_csv(opt_dir / 'option_a_basins_4499.csv')
    basins_4502 = df4502['canonical_basin'].astype(str).tolist()
    basins_4499 = df4499['canonical_basin'].astype(str).tolist()
    set_4499 = set(basins_4499)
    assert len(basins_4502) == 4502 and len(basins_4499) == 4499

    meta = pd.DataFrame(
        {
            'basin': df4502['canonical_basin'].astype(str),
            'prefix': df4502['prefix'].astype(str),
            'sub_dataset': df4502['prefix'].astype(str).map(SUBDATASET_LABELS),
            'country': df4502['country'].astype(str),
            'is_gauged': df4502['station_phys_in_15955'].astype(bool),
            'gauge_lat': df4502['gauge_lat'].astype(float),
            'gauge_lon': df4502['gauge_lon'].astype(float),
            'area_km2': df4502['area'].astype(float),
        }
    )
    meta.to_csv(out_em / 'evaluation_basins_metadata.csv', index=False)
    (out_em / 'evaluation_basins.txt').write_text('\n'.join(basins_4499) + '\n')
    LOGGER.info(
        'Wrote evaluation_basins_metadata.csv (%d unique post-AU stations; %d final defined)',
        len(meta),
        len(basins_4499),
    )

    # 2. Build training_basins_non_eval.csv for Figure 2 (active 1982-2023 training gauges not in 4,499)
    tr15 = sorted(
        b.strip()
        for b in (
            args.flood_forecasting_dir
            / 'model/example-configs/multimet-basins-list-without-chirps.txt'
        )
        .read_text()
        .splitlines()
        if b.strip()
    )
    tr15_set = set(tr15)
    ds_a = xr.open_zarr(args.caravan_zarr_dir / 'attributes.zarr', chunks={})
    df_a = ds_a[['gauge_lat', 'gauge_lon']].to_dataframe().loc[tr15]
    ds_q = xr.open_zarr(args.caravan_zarr_dir / 'streamflow.zarr', chunks={})
    q_tr = ds_q['streamflow'].sel(basin=tr15, date=slice('1982-01-01', '2023-09-30')).values
    if ds_q['streamflow'].dims.index('basin') == 1:
        q_tr = q_tr.T
    tr12_set = {b for b, n in zip(tr15, np.isfinite(q_tr).sum(axis=1)) if n > 0}
    audit = pd.read_csv(args.audit_csv)
    matched_eval = set()
    for _, r in audit[audit['canonical_basin'].astype(str).isin(set_4499)].iterrows():
        b = str(r['basin'])
        if b in tr15_set:
            matched_eval.add(b)
        m = str(r['matched_15955_ids']) if pd.notna(r['matched_15955_ids']) else ''
        for tok in m.replace(',', ';').split(';'):
            tok = tok.strip()
            if tok in tr15_set:
                matched_eval.add(tok)
    tr_only_active = sorted(tr12_set - matched_eval)
    tr_non_eval_df = df_a.loc[tr_only_active].reset_index().rename(columns={'index': 'basin'})
    tr_non_eval_df.to_csv(out_em / 'training_basins_non_eval.csv', index=False)
    LOGGER.info(
        'Wrote training_basins_non_eval.csv (%d active non-eval training entries; %d matched to 4,499 eval)',
        len(tr_non_eval_df),
        len(matched_eval & tr12_set),
    )

    # 3. Build data_availability_timeline.csv for Figure 3 (verified MultiMet v1.1 + Caravan spans)
    timeline_rows = [
        # (group, label, start_date, end_date, secondary_start, secondary_end, annotation)
        ('MET', 'ERA5-Land  (reanalysis backfill; 5 vars)', '1950-01-01', '2024-10-31', '', '', '1950-01 to 2024-10'),
        ('MET', 'CPC  (gauge precip.; hindcast)', '1979-01-01', '2024-07-31', '', '', '1979-01 to 2024-07'),
        ('MET', 'IMERG v07 Early  (sat. precip.; hindcast)', '2000-06-01', '2024-10-31', '1982-01-01', '2000-05-31', '2000-06 to 2024-10'),
        ('MET', 'ECMWF IFS HRES  (NWP; 5 vars, 1–10 d)', '2016-01-01', '2024-09-30', '1982-01-01', '2015-12-31', '2016-01 to 2024-09'),
        ('MET', 'GraphCast  (ML NWP; 2 vars, 1–10 d)', '2016-01-02', '2023-12-21', '1982-01-01', '2016-01-01', '2016-01 to 2023-12'),
        ('Q', 'CAMELS-US  (n = 670)', '1980-01-01', '2014-12-31', '', '', '1980–2014'),
        ('Q', 'CAMELS-GB  (n = 671)', '1970-10-01', '2015-09-30', '', '', '1970–2015'),
        ('Q', 'LamaH-CE  (n = 859)', '1981-01-01', '2018-01-01', '', '', '1981–Jan 2018'),
        ('Q', 'CAMELS-BR  (n = 870)', '1980-01-01', '2018-12-31', '', '', '1980–2018'),
        ('Q', 'HYSETS  (n = 8,694 active / 12,162 listed)', '1951-01-01', '2018-12-31', '', '', '1951–2018'),
        ('Q', 'CAMELS-CL  (n = 498 active; 222 post-2018)', '1951-01-01', '2020-06-06', '2019-01-01', '2020-06-06', '1951–Jun 2020 (0 in test)'),
        ('Q', 'CAMELS-AUS  (n = 218; 168 post-2018)', '1950-01-02', '2022-02-28', '2019-01-01', '2022-02-28', '1950–Feb 2022 (101 dropped)'),
    ]
    pd.DataFrame(
        timeline_rows,
        columns=['group', 'label', 'start_date', 'end_date', 'secondary_start', 'secondary_end', 'annotation'],
    ).to_csv(out_em / 'data_availability_timeline.csv', index=False)

    # 4. Filter baseline + DA yearly sums to 2019-2022 and 4,502 post-AU stations
    #    (preserving the 3 zero-variance stations so da_paper derives N=4,499 algorithmically!)
    set_4502 = set(basins_4502)
    for kind in ('baseline', 'data_assimilation'):
        src = zen_em / 'precomputed' / f'yearly_sums_{kind}.parquet'
        df = pd.read_parquet(src)
        df = df.rename(
            columns={
                'Basin ID': 'basin',
                'Config ID': 'config',
                'Year': 'year',
                'Lead Time (Days)': 'lead',
            }
        )
        df['basin'] = df['basin'].astype(str)
        df['config'] = df['config'].astype(str)
        df = df[df['year'].isin(YEARS_EVAL) & df['basin'].isin(set_4502)].reset_index(drop=True)
        dst = out_em / 'precomputed' / f'yearly_sums_{kind}.parquet'
        df.to_parquet(dst, index=False)
        LOGGER.info('Wrote %s (%d rows)', dst.name, len(df))

    # 5. Refit AR(p) post-processing strictly on N=4,499 over 2019-2022
    arp_sums, ar30_preds, eval_obs0, eval_obs_leads, eval_dates = refit_arp_strict_4499(
        basins_4499, scratch / 'baseline_5485.npz'
    )
    arp_path = out_em / 'precomputed' / 'yearly_sums_post_processing_arp.parquet'
    arp_sums.to_parquet(arp_path, index=False)
    LOGGER.info('Wrote %s (%d rows)', arp_path.name, len(arp_sums))

    # 6. Exact 2019-2022 lag-1 observed streamflow autocorrelation rho_Q(1)
    rho_rows = []
    for bi, b in enumerate(basins_4499):
        o = eval_obs0[bi]
        v = np.isfinite(o[:-1]) & np.isfinite(o[1:])
        r1 = float(np.corrcoef(o[:-1][v], o[1:][v])[0, 1]) if v.sum() >= 30 else float('nan')
        rho_rows.append({'basin': b, 'config': 'Observed', 'lead': 1, 'Flow Autocorr Lag-1': r1})
    rho_df = pd.DataFrame(rho_rows)
    rho_df.to_parquet(out_em / 'precomputed' / 'flow_and_error_autocorrelation.parquet', index=False)
    LOGGER.info(
        'Wrote 2019-2022 flow_and_error_autocorrelation.parquet (N=%d, median rho_Q(1)=%.4f)',
        len(rho_df),
        float(rho_df['Flow Autocorr Lag-1'].median()),
    )

    # 7. Exact N=4,499 (N=4,230 QC >= 10 yr) flood return-period per-basin stats
    #    Map 4,499 indices into cached 4,502 DA daily arrays (verified 0 fold-choice diffs!)
    idx4502_map = {b: i for i, b in enumerate(basins_4502)}
    idx_4499_in_4502 = np.array([idx4502_map[b] for b in basins_4499], dtype=np.int64)

    base_npz = np.load(scratch / 'baseline_5485.npz')
    base_bmap = {str(b): i for i, b in enumerate(base_npz['basins'])}
    idx_4499_in_5485 = np.array([base_bmap[b] for b in basins_4499], dtype=np.int64)
    in_eval_mask = np.isin(pd.DatetimeIndex(base_npz['dates']).year.to_numpy(), YEARS_EVAL)
    sim_leads_4yr = base_npz['sim'][idx_4499_in_5485][:, in_eval_mask, 1:8].astype(np.float32)

    pred_gda = np.load(opt_dir / 'global_da_4502_2019_2022.npy')[idx_4499_in_4502]
    pred_gda_gu = np.load(opt_dir / 'global_da_cohort_4502_2019_2022.npy')[idx_4499_in_4502]
    pred_pbda = np.load(opt_dir / 'per_basin_da_4502_2019_2022.npy')[idx_4499_in_4502]

    rp_all = pd.read_parquet(scratch / 'return_periods_5485.parquet').set_index('basin')
    rp_4499 = rp_all.loc[basins_4499]
    qc_overlap = (rp_4499['overlap_n'] < 30) | (rp_4499['overlap_r'] >= 0.95)
    qc_scale = (
        (rp_4499['source'] != 'grdc')
        | (rp_4499['overlap_n'] < 30)
        | ((rp_4499['scale_ratio'] >= 0.1) & (rp_4499['scale_ratio'] <= 10.0))
    )
    qc10 = ((rp_4499['n_complete_years'] >= 10) & rp_4499['gema_ok'] & qc_overlap & qc_scale).to_numpy()
    qc20 = ((rp_4499['n_complete_years'] >= 20) & rp_4499['gema_ok'] & qc_overlap & qc_scale).to_numpy()
    thrs = rp_4499[[f'gema_rp_{r:g}' for r in RPS]].to_numpy(dtype=np.float64)
    is_gauged_4499 = df4499['station_phys_in_15955'].to_numpy(dtype=bool)
    LOGGER.info(
        'Flood RP QC masks on N=4,499: qc10=%d (gauged=%d, ungauged=%d), qc20=%d',
        int(qc10.sum()),
        int((qc10 & is_gauged_4499).sum()),
        int((qc10 & (~is_gauged_4499)).sum()),
        int(qc20.sum()),
    )

    preds_all = {
        'Baseline': sim_leads_4yr,
        'Global DA': pred_gda,
        'Global DA (gauged/ungauged)': pred_gda_gu,
        'Per-basin DA': pred_pbda,
        'Global PP': ar30_preds['Global PP'],
        'Per-basin PP': ar30_preds['Per-basin PP'],
        'Oracle PP': ar30_preds['Oracle PP'],
    }
    _RP_SHARED['obs0'] = eval_obs0
    _RP_SHARED['obs_leads'] = eval_obs_leads
    _RP_SHARED['thrs'] = thrs
    _RP_SHARED['preds'] = preds_all
    _RP_SHARED['models'] = RP_MODELS

    b_cnt = len(basins_4499)
    n_m = len(RP_MODELS)
    phase_t = np.zeros((b_cnt, n_m, 7, len(RPS), 8), dtype=np.int32)
    f1_t = np.zeros((b_cnt, n_m, len(RPS), len(WINDOWS), 4), dtype=np.int32)
    f2_t = np.zeros((b_cnt, n_m, 7, len(RPS), len(WINDOWS), 4), dtype=np.int32)
    f2c_t = np.zeros((b_cnt, n_m, 7, len(RPS), 2), dtype=np.int32)
    fhv_t = np.full((b_cnt, n_m, 7), np.nan, dtype=np.float64)

    t_rp = time.time()
    n_workers = min(32, mp.cpu_count() or 8)
    with mp.get_context('fork').Pool(n_workers) as pool:
        for bi, ph, f1, f2, f2c, fhv in pool.imap_unordered(_worker_rp, range(b_cnt), chunksize=32):
            phase_t[bi] = ph
            f1_t[bi] = f1
            f2_t[bi] = f2
            f2c_t[bi] = f2c
            fhv_t[bi] = fhv
    LOGGER.info('Computed per-basin flood RP stats for 4,499 gauges in %.1fs', time.time() - t_rp)

    np.savez_compressed(
        out_em / 'precomputed' / 'flood_rp_basin_stats.npz',
        basins=np.array(basins_4499),
        models=np.array(RP_MODELS),
        rps=np.array(RPS, dtype=np.float64),
        windows=np.array(WINDOWS, dtype=np.int32),
        qc10=qc10,
        qc20=qc20,
        is_gauged=is_gauged_4499,
        n_complete_years=rp_4499['n_complete_years'].to_numpy(dtype=np.int32),
        phase=phase_t,
        f1=f1_t,
        f2=f2_t,
        f2_causal=f2c_t,
        fhv=fhv_t,
    )
    LOGGER.info('Wrote flood_rp_basin_stats.npz')

    # 8. Package 2019-2022 case studies (4 basins, leads 1 & 7, all 8 models + forcing + RPs)
    ins_skill = pd.read_parquet(opt_dir / 'option_a_in_sample_skill.parquet')
    ins_47 = (
        ins_skill[ins_skill['lead'].isin((4, 5, 6, 7))]
        .groupby(['basin', 'config'], observed=True)['ss']
        .mean()
        .reset_index()
    )
    basin_loc = {}
    case_set = {b for b, _, _ in CASE_STUDIES}
    for tag in ('st59', 'st60'):
        root = scratch / 'raw_baseline' / tag / 'E_baseline_0da'
        for p in sorted(root.glob('shard_*/test/model_epoch*/test_results*.zarr')):
            shard = p.parts[-4]
            grp = zarr.open_group(p, mode='r')
            for loc_i, b in enumerate(map(str, grp['basin'][:])):
                if b in case_set:
                    basin_loc[b] = (tag, shard, loc_i)

    blosc = numcodecs.Blosc()

    def _decode_oracle_4yr(basin_id: str, cfg: str) -> np.ndarray:
        tag, shard, loc_i = basin_loc[basin_id]
        dst = scratch / 'pb_da_chunks' / tag / _zen_to_cns(cfg) / shard
        full = np.empty((2191, 7), dtype=np.float32)
        for h, (ts, te) in ((0, (0, 1096)), (1, (1096, 2191))):
            a0 = np.frombuffer(blosc.decode((dst / f'{loc_i}.0.{h}.0.0').read_bytes()), dtype='<f4').reshape(1096, 4, 10)[:, 1:4, 0]
            a1 = np.frombuffer(blosc.decode((dst / f'{loc_i}.0.{h}.1.0').read_bytes()), dtype='<f4').reshape(1096, 4, 10)[:, 0:4, 0]
            full[ts:te] = np.concatenate([a0, a1], axis=1)[: te - ts]
        return full[in_eval_mask]

    koppen_df = pd.read_csv(zen_em / 'koppen_geiger' / 'basin_koppen_1991_2020_0p00833333.csv')
    koppen_df = koppen_df.rename(columns={'Basin ID': 'basin'})
    koppen_code_map = koppen_df.set_index('basin')['kg_code'].astype(int).to_dict()
    kg_sym = {}
    for line in (zen_em / 'koppen_geiger' / 'legend.txt').read_text().splitlines():
        parts = line.strip().split()
        if parts and parts[0].endswith(':') and parts[0][:-1].isdigit():
            kg_sym[int(parts[0][:-1])] = parts[1]

    zen_forcing = pd.read_parquet(zen_em / 'case_studies' / 'case_study_forcing.parquet')
    b_to_4499 = {b: i for i, b in enumerate(basins_4499)}
    rho_map = rho_df.set_index('basin')['Flow Autocorr Lag-1'].to_dict()
    meta_idx = meta.set_index('basin')

    cs_basin_rows = []
    cs_fcst_frames = []
    cs_forc_frames = []

    for b_id, display_name, focal_yr in CASE_STUDIES:
        bi = b_to_4499[b_id]
        sub_o = ins_47[ins_47['basin'] == b_id].sort_values('ss', ascending=False)
        ora_cfg = str(sub_o.iloc[0]['config'])
        ora_da = _decode_oracle_4yr(b_id, ora_cfg)
        rp_row = rp_4499.loc[b_id]

        cs_basin_rows.append(
            {
                'basin': b_id,
                'name': display_name,
                'year_shown': focal_yr,
                'is_gauged': bool(meta_idx.loc[b_id, 'is_gauged']),
                'area_km2': float(meta_idx.loc[b_id, 'area_km2']),
                'koppen_symbol': kg_sym.get(koppen_code_map.get(b_id, -1), ''),
                'rho_q1': float(rho_map[b_id]),
                'oracle_da': ora_cfg,
                'n_complete_years': int(rp_row['n_complete_years']),
                'rp_2': float(rp_row['gema_rp_2']),
                'rp_5': float(rp_row['gema_rp_5']),
                'rp_10': float(rp_row['gema_rp_10']),
                'rp_25': float(rp_row['gema_rp_25']),
            }
        )

        cs_models = {
            'Baseline': sim_leads_4yr[bi],
            'Global DA': pred_gda[bi],
            'Global DA (gauged/ungauged)': pred_gda_gu[bi],
            'Per-basin DA': pred_pbda[bi],
            'Oracle DA': ora_da,
            'Global PP': ar30_preds['Global PP'][bi],
            'Per-basin PP': ar30_preds['Per-basin PP'][bi],
            'Oracle PP': ar30_preds['Oracle PP'][bi],
        }
        for lead in (1, 7):
            l_idx = lead - 1
            valid_dates = eval_dates + pd.Timedelta(days=lead)
            q_obs = eval_obs_leads[bi, :, l_idx]
            for m_name, arr in cs_models.items():
                cs_fcst_frames.append(
                    pd.DataFrame(
                        {
                            'basin': b_id,
                            'config': m_name,
                            'lead': lead,
                            'issue_date': eval_dates,
                            'valid_date': valid_dates,
                            'q_obs': q_obs.astype(np.float32),
                            'q_sim': arr[:, l_idx].astype(np.float32),
                        }
                    )
                )

        if b_id in set(zen_forcing['basin']):
            f_df = zen_forcing[zen_forcing['basin'] == b_id].copy()
            f_df['date'] = pd.to_datetime(f_df['date'])
            f_df = f_df[f_df['date'].dt.year.isin(YEARS_EVAL)].sort_values('date')
            cs_forc_frames.append(f_df)
        else:
            with xr.open_dataset(scratch / 'case_study_nc' / f'{b_id}.nc') as ds_nc:
                sub_nc = ds_nc[['total_precipitation_sum', 'temperature_2m_mean']].sel(
                    date=slice('2019-01-01', '2022-12-31')
                )
                cs_forc_frames.append(
                    pd.DataFrame(
                        {
                            'basin': b_id,
                            'date': pd.DatetimeIndex(sub_nc['date'].to_index()),
                            'precipitation_mm_d': sub_nc['total_precipitation_sum'].to_numpy().astype(np.float32),
                            'temperature_2m_mean_c': sub_nc['temperature_2m_mean'].to_numpy().astype(np.float32),
                        }
                    )
                )

    pd.DataFrame(cs_basin_rows).to_csv(out_em / 'case_studies' / 'case_study_basins.csv', index=False)
    pd.concat(cs_fcst_frames, ignore_index=True).to_parquet(
        out_em / 'case_studies' / 'case_study_forecasts.parquet', index=False
    )
    pd.concat(cs_forc_frames, ignore_index=True).to_parquet(
        out_em / 'case_studies' / 'case_study_forcing.parquet', index=False
    )
    LOGGER.info('Wrote 2019-2022 case_studies/ bundle (4 gauges x 8 methods)')

    # 9. SHA-256 checksums for all top-level archive files
    chk_lines = []
    for p in sorted(out_em.rglob('*')):
        if p.is_file() and 'attributes.zarr' not in p.parts:
            rel = p.relative_to(args.archive_dir)
            chk_lines.append(f'{_sha256_file(p)}  {rel}')
    (args.archive_dir / 'checksums.sha256').write_text('\n'.join(chk_lines) + '\n')
    LOGGER.info('Wrote checksums.sha256 (%d files). Archive build complete!', len(chk_lines))


if __name__ == '__main__':
    _main()
