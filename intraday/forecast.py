"""Short-horizon return forecasts on the 5-minute grid, walk-forward.

At the close of decision bar k (10:00 at the earliest) each model forecasts the
log return from close(k) to close(k + h), for h = 1 bar (5 minutes) or 6 bars
(30 minutes). Every feature of bar k uses only bars <= k of the same day and
earlier days. Models are refitted every few months on an expanding window
(capped at the most recent rows) and never see the day they forecast.
"""
import logging
import time

import numpy as np
import pandas as pd
from beatbh.models import diebold_mariano
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import N5

log = logging.getLogger("intraday")
MODELS = ["AR", "Ridge", "GBM"]
AR_FEATURES = [f"ret_lag{i}" for i in range(6)]


def bar_returns(asset):
    r = np.empty_like(asset.C5)
    r[:, 0] = np.log(asset.C5[:, 0] / asset.O5[:, 0])
    r[:, 1:] = np.log(asset.C5[:, 1:] / asset.C5[:, :-1])
    return r


def _lag(x, n):
    out = np.full_like(x, np.nan)
    out[:, n:] = x[:, :x.shape[1] - n] if n else x
    return out


def _rolling_sum(x, n):
    c = np.cumsum(np.nan_to_num(x), axis=1)
    out = c.copy()
    out[:, n:] = c[:, n:] - c[:, :-n]
    out[:, :n - 1] = np.nan
    return out


def features(mkt, t):
    """dict name -> (days x 78) array of features known at the close of each bar."""
    a, L = mkt.assets[t], mkt.L5
    r = bar_returns(a)
    k = np.arange(N5)[None, :]
    f = {f"ret_lag{i}": _lag(r, i) for i in range(6)}
    f["ret_day"] = np.log(a.C5 / a.O5[:, :1])
    f["gap"] = np.repeat(np.log(a.O5[:, :1] / a.prev_close[:, None]), N5, axis=1)
    f["rv_30m"] = np.sqrt(_rolling_sum(r ** 2, 6))
    vol6 = _rolling_sum(a.V5, 6)
    typical = pd.DataFrame(vol6).rolling(20, min_periods=5).mean().shift(1).values
    f["volume_rel"] = vol6 / typical
    f["time_of_day"] = np.broadcast_to(k / L[:, None], a.C5.shape).copy()
    vwap = np.cumsum(a.DV5, axis=1) / np.maximum(np.cumsum(a.V5, axis=1), 1e-12)
    f["dist_vwap"] = np.log(a.C5 / np.where(vwap > 0, vwap, a.C5))
    for other in mkt.tickers:
        if other != t:
            f[f"{other}_ret"] = bar_returns(mkt.assets[other])
    return f


def target(asset, L5, h):
    """log close(k + h) / close(k), NaN when k + h is past the session's last bar."""
    y = np.full(asset.C5.shape, np.nan)
    y[:, :N5 - h] = np.log(asset.C5[:, h:] / asset.C5[:, :N5 - h])
    return np.where(np.arange(N5)[None, :] + h <= L5[:, None], y, np.nan)


def decision_mask(L5, h, first_bar, trading_only=False):
    """Bars at which a forecast is made. For trading, one decision every h bars."""
    k = np.arange(N5)[None, :]
    mask = (k >= first_bar) & (k + h <= L5[:, None])
    if trading_only:
        mask &= (k - first_bar) % h == 0
    return mask


def make_model(name, cfg):
    if name == "AR":
        return LinearRegression()
    if name == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    return HistGradientBoostingRegressor(max_iter=cfg["models"]["gbm_iterations"], learning_rate=0.05,
                                         max_depth=4, min_samples_leaf=200, l2_regularization=1.0,
                                         random_state=cfg["seed"])


def refit_days(dates, start, months):
    """Day positions at which models are refitted: first trading day of each period."""
    i0 = dates.searchsorted(pd.Timestamp(start))
    out, cur = [i0], dates[i0]
    while True:
        nxt = (cur + pd.DateOffset(months=months)).replace(day=1)
        i = dates.searchsorted(nxt)
        if i >= len(dates):
            break
        out.append(i)
        cur = dates[i]
    return out


def walk_forward(mkt, t, h, cfg, feats=None):
    """Forecast matrices (days x 78) for every model; NaN where no forecast is made."""
    m = cfg["models"]
    a, L = mkt.assets[t], mkt.L5
    feats = feats or features(mkt, t)
    names = list(feats)
    mask = decision_mask(L, h, m["first_decision_bar"])
    d_idx, k_idx = np.nonzero(mask)
    X = np.stack([feats[n][d_idx, k_idx] for n in names], axis=1)
    X[~np.isfinite(X)] = np.nan
    y = target(a, L, h)[d_idx, k_idx] * 1e4  # basis points: better conditioned
    ar_cols = [names.index(c) for c in AR_FEATURES]
    cuts = refit_days(mkt.dates, m["forecast_start"], m["refit_months"]) + [len(mkt.dates)]
    out = {name: np.full(a.C5.shape, np.nan) for name in MODELS}
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        train = np.where((d_idx < c0) & ~np.isnan(y))[0][-m["max_train_rows"]:]
        pred = np.where((d_idx >= c0) & (d_idx < c1))[0]
        if len(pred) == 0 or len(train) < 1000:
            continue
        for name in MODELS:
            cols = ar_cols if name == "AR" else slice(None)
            Xtr, Xp = X[train][:, cols], X[pred][:, cols]
            if name == "GBM":
                ok_tr, ok_p = np.ones(len(train), bool), np.ones(len(pred), bool)
            else:  # linear models need complete rows
                ok_tr, ok_p = ~np.isnan(Xtr).any(axis=1), ~np.isnan(Xp).any(axis=1)
            model = make_model(name, cfg).fit(Xtr[ok_tr], y[train][ok_tr])
            fc = np.full(len(pred), np.nan)
            if ok_p.any():
                fc[ok_p] = model.predict(Xp[ok_p]) / 1e4
            out[name][d_idx[pred], k_idx[pred]] = fc
    return out


def all_forecasts(mkt, cfg):
    """{(ticker, h): {model: forecast matrix}}."""
    res = {}
    for t in mkt.tickers:
        feats = features(mkt, t)
        for h in cfg["models"]["horizons_bars"]:
            t0 = time.time()
            res[(t, h)] = walk_forward(mkt, t, h, cfg, feats)
            log.info(f"  {t}, {5 * h}-minute horizon: done ({time.time() - t0:.0f} s)")
    return res


def evaluate(fc, mkt, cfg, days):
    """Accuracy at the trading decision points (non-overlapping) on days [a, b):
    out-of-sample R^2 and Diebold-Mariano against the zero forecast, and hit rate."""
    a, b = days
    first = cfg["models"]["first_decision_bar"]
    rows = []
    for (t, h), models in fc.items():
        y_all = target(mkt.assets[t], mkt.L5, h)
        mask = decision_mask(mkt.L5, h, first, trading_only=True)
        mask[:a], mask[b:] = False, False
        for name, F in models.items():
            ok = mask & ~np.isnan(F) & ~np.isnan(y_all)
            y, f = y_all[ok], F[ok]
            dm, p = diebold_mariano(y - f, y)
            nonzero = f != 0
            rows.append({"asset": t, "horizon": f"{5 * h} min", "model": name, "n": int(ok.sum()),
                         "R2_oos_%": 100 * (1 - np.sum((y - f) ** 2) / np.sum(y ** 2)),
                         "hit_rate_%": 100 * np.mean(np.sign(f[nonzero]) == np.sign(y[nonzero])),
                         "DM_vs_zero": dm, "DM_p": p})
    return pd.DataFrame(rows).set_index(["asset", "horizon", "model"])


def positions(F, L5, h, threshold, side, first_bar):
    """Trade at every decision bar where |forecast| > threshold; hold for h bars."""
    P = np.zeros(F.shape)
    for k in range(first_bar, N5 - h + 1, h):
        f = F[:, k]
        go = np.nan_to_num(np.abs(f)) > threshold
        s = np.where(go, np.sign(np.nan_to_num(f)), 0.0)
        if side == "long_only":
            s = np.maximum(s, 0.0)
        valid = k + h <= L5
        P[:, k + 1:k + h + 1] = (s * valid)[:, None]
    return P
