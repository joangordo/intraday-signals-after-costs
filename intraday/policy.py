"""A learned buy/sell policy with holding periods of any number of minutes.

1. Every minute, models forecast the return of entering at the next open and
   exiting H minutes later, for a menu of horizons H (1, 2, 3, 5, 7, 10, 15, 30,
   60 and 120 minutes by default). Ridge regression and gradient boosting, one
   model per horizon, refitted walk-forward on an expanding window.
2. A decision rule turns the forecasts into trades, re-evaluated every minute:
   * flat: buy (or sell short) if the best forecast over all horizons that end
     before the close beats the round-trip cost by more than the entry threshold;
   * in a position: keep it while some horizon still forecasts a gain above the
     exit threshold, otherwise close it (or reverse it if the opposite trade
     qualifies); everything is closed at the end of the session.
   The holding period is therefore whatever the forecasts dictate: 4 minutes,
   23 minutes or 3 hours. The two thresholds are tuned on validation.
"""
import logging
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import N1
from .forecast import refit_days
from .grid import paths

log = logging.getLogger("intraday")
LEARNERS = ["Ridge", "GBM"]
LOOKBACKS = [1, 2, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90, 120]


def _shift_right(x, n):
    out = np.full_like(x, np.nan)
    out[:, n:] = x[:, :x.shape[1] - n]
    return out


def _rolling_sum(x, n):
    c = np.cumsum(np.nan_to_num(x), axis=1)
    out = c.copy()
    out[:, n:] = c[:, n:] - c[:, :-n]
    out[:, :n - 1] = np.nan
    return out


def minute_features(mkt, t):
    """dict name -> (days x 390) float32, known at the close of each minute."""
    a, L1 = mkt.assets[t], mkt.L1
    p, _ = paths(a, L1)
    logp = np.log(p)
    r1 = np.diff(logp, axis=1)                     # return of minute m at column m
    m = np.arange(N1)[None, :]
    f = {}
    for L in LOOKBACKS:   # return of the last L minutes (from the session open for the first ones)
        x = logp[:, 1:] - _shift_right(logp[:, 1:], L)
        x[:, L - 1] = logp[:, L] - logp[:, 0]
        f[f"ret_{L}m"] = x
    f["ret_since_open"] = logp[:, 1:] - logp[:, :1]
    f["gap"] = np.repeat(np.log(a.O1[:, :1] / a.prev_close[:, None]), N1, axis=1)
    f["rv_15m"] = np.sqrt(_rolling_sum(r1 ** 2, 15))
    f["rv_60m"] = np.sqrt(_rolling_sum(r1 ** 2, 60))
    f["minute_of_day"] = np.broadcast_to(m, r1.shape).astype(float)
    f["minutes_to_close"] = (L1[:, None] - m).astype(float)
    v5 = a.V5
    typical = np.nan_to_num(np.nanmean(np.stack([np.roll(v5, k, axis=0) for k in range(1, 21)]), axis=0), nan=1.0)
    typical[:20] = np.nan
    rel = v5 / np.where(typical > 0, typical, np.nan)
    last_bar = np.clip((np.arange(N1) + 1) // 5 - 1, -1, 77)   # last completed 5-minute bar
    f["volume_rel"] = np.where(last_bar[None, :] >= 0, rel[:, np.maximum(last_bar, 0)], np.nan)
    for other in mkt.tickers:
        if other != t:
            po, _ = paths(mkt.assets[other], L1)
            lo = np.log(po)
            for L in (5, 30):
                x = lo[:, 1:] - _shift_right(lo[:, 1:], L)
                x[:, L - 1] = lo[:, L] - lo[:, 0]
                f[f"{other}_ret_{L}m"] = x
    return {k: v.astype(np.float32) for k, v in f.items()}


def targets(asset, L1, h):
    """log(open(m+1+h) / open(m+1)): enter at the next open, exit h minutes later.
    NaN if the exit would fall after the session close."""
    _, oext = paths(asset, L1)
    y = np.full((len(L1), N1), np.nan)
    m = np.arange(N1 - 1)
    exit_idx = np.minimum(m + 1 + h, N1)
    y[:, :N1 - 1] = np.log(oext[:, exit_idx] / oext[:, m + 1])
    ok = (np.arange(N1)[None, :] + h) <= L1[:, None]
    return np.where(ok, y, np.nan)


def _make(name, cfg):
    f = cfg["flex"]
    if name == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    return HistGradientBoostingRegressor(max_iter=f["gbm_iterations"], learning_rate=0.05, max_depth=4,
                                         min_samples_leaf=500, l2_regularization=1.0, random_state=cfg["seed"])


def walk_forward(mkt, t, cfg, feats=None):
    """{learner: array (horizons x days x 390)} of forecasts (log returns), NaN where none."""
    f = cfg["flex"]
    horizons = f["learn_horizons"]
    a, L1 = mkt.assets[t], mkt.L1
    feats = feats or minute_features(mkt, t)
    names = list(feats)
    first = f["first_decision_minute"]
    D = len(mkt.dates)
    decide = (np.arange(N1)[None, :] >= first) & (np.arange(N1)[None, :] < L1[:, None])
    train_mask = decide & ((np.arange(N1)[None, :] - first) % f["train_stride"] == 0)
    d_all, m_all = np.nonzero(decide)
    d_tr, m_tr = np.nonzero(train_mask)
    X_all = np.stack([feats[n][d_all, m_all] for n in names], axis=1)
    X_tr = np.stack([feats[n][d_tr, m_tr] for n in names], axis=1)
    X_all[~np.isfinite(X_all)], X_tr[~np.isfinite(X_tr)] = np.nan, np.nan
    ys = {h: targets(a, L1, h) for h in horizons}
    out = {name: np.full((len(horizons), D, N1), np.nan, dtype=np.float32) for name in LEARNERS}
    cuts = refit_days(mkt.dates, f["forecast_start"], f["refit_months"]) + [D]
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        pred = np.where((d_all >= c0) & (d_all < c1))[0]
        if len(pred) == 0:
            continue
        for j, h in enumerate(horizons):
            y = ys[h][d_tr, m_tr] * 1e4                     # basis points
            rows = np.where((d_tr < c0) & ~np.isnan(y))[0][-f["max_train_rows"]:]
            if len(rows) < 2000:
                continue
            for name in LEARNERS:
                Xr, Xp = X_tr[rows], X_all[pred]
                if name == "Ridge":   # linear model: fill missing look-backs with 0
                    Xr, Xp = np.nan_to_num(Xr), np.nan_to_num(Xp)
                model = _make(name, cfg).fit(Xr, y[rows])
                out[name][j, d_all[pred], m_all[pred]] = model.predict(Xp) / 1e4
    return out


def all_forecasts(mkt, cfg):
    res = {}
    for t in mkt.tickers:
        t0 = time.time()
        res[t] = walk_forward(mkt, t, cfg)
        log.info(f"  {t}: {len(cfg['flex']['learn_horizons'])} horizons x {len(LEARNERS)} learners "
                 f"({time.time() - t0:.0f} s)")
    return res


def simulate(F, L1, horizons, entry_bp, exit_bp, side, cost_bp, first):
    """Run the decision rule minute by minute. F: (horizons x days x 390) forecasts.
    Returns a (days x 390) one-minute position matrix (position held during each minute)."""
    H = np.asarray(horizons)[:, None]
    D = F.shape[1]
    c2 = 2 * cost_bp
    pos = np.zeros(D)
    P = np.zeros((D, N1))
    for m in range(first, N1 - 1):
        f = F[:, :, m].astype(np.float64) * 1e4                      # bp
        fits = (H <= (L1 - m)[None, :]) & ~np.isnan(f)
        any_fit = fits.any(axis=0)
        best_long = np.where(any_fit, np.max(np.where(fits, f, -np.inf), axis=0), -np.inf)
        best_short = np.where(any_fit, np.max(np.where(fits, -f, -np.inf), axis=0), -np.inf)
        enter_long = best_long - c2 > entry_bp
        enter_short = (best_short - c2 > entry_bp) & (side == "long_short")
        prefer_long = best_long >= best_short
        open_new = np.where(enter_long & (prefer_long | ~enter_short), 1.0, np.where(enter_short, -1.0, 0.0))
        keep_long, keep_short = best_long > exit_bp, best_short > exit_bp
        new = np.where(pos == 0, open_new,
                       np.where(pos > 0, np.where(keep_long, 1.0, np.where(enter_short, -1.0, 0.0)),
                                np.where(keep_short, -1.0, np.where(enter_long, 1.0, 0.0))))
        new = np.where(m + 1 <= L1, new, 0.0)
        P[:, m + 1] = new
        pos = new
    return P
