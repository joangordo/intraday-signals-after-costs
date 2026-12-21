"""Part 3: which stocks will do better than the others in the next 30 minutes?

Target: each stock's return over the next h minutes (enter at the next open, exit
h minutes later) minus the average of all available stocks at that moment, divided
by the stock's recent daily volatility so that stocks are comparable.
Features, known at the decision minute: returns over 1 to 120 minutes and since the
open, the overnight gap, the same returns relative to the other stocks, 30-minute
realised volatility, relative volume, the stock's relative return in the same window
on previous days (Heston, Korajczyk & Sadka, 2010), the market's recent returns and
the time of day. Return-type features are divided by the stock's daily volatility.

The question: does learning from many stocks improve the forecasts? Models are
fitted walk-forward (a) on each stock's own history only and (b) on nested groups of
5, 10, 25 and 50 stocks, and every model forecasts every stock. Accuracy is measured
by the information coefficient (rank correlation between forecasts and outcomes across
stocks at each moment) and the out-of-sample R², separately for stocks the pooled
model was trained on and stocks it has never seen.
"""
import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import N1, N5
from .engine import hac_mean_test
from .forecast import refit_days

log = logging.getLogger("intraday")
LOOKBACKS = [1, 5, 15, 30, 60, 120]


@dataclass
class Rows:
    X: np.ndarray          # (rows x features) float32
    y: np.ndarray          # target: relative return / daily volatility
    rel: np.ndarray        # relative log return
    ret: np.ndarray        # absolute simple return of the block (for the portfolio)
    sigma: np.ndarray      # daily volatility used for scaling
    stock: np.ndarray
    day: np.ndarray
    slot: np.ndarray       # index into the decision-minute grid
    names: list
    minutes: np.ndarray    # the decision-minute grid
    rebalance: np.ndarray  # True at non-overlapping moments (every h minutes from the first decision)


def decision_grid(cfg):
    p = cfg["cross"]
    return np.arange(p["first_decision_minute"], N1 - p["horizon_min"], p["decision_step_min"])


def build_rows(panel, cfg):
    p = cfg["cross"]
    h = p["horizon_min"]
    M = decision_grid(cfg)
    S, D, nM = len(panel.tickers), len(panel.dates), len(M)
    valid_m = (M[None, :] + h) <= panel.L1[:, None]
    dr = panel.daily_returns()
    sigma = pd.DataFrame(dr.T).rolling(20, min_periods=10).std().shift(1).values.T      # up to day d-1
    feats = {f"ret_{k}m": np.full((S, D, nM), np.nan, np.float32) for k in LOOKBACKS}
    for name in ("ret_open", "gap", "rv_30m", "volume_rel"):
        feats[name] = np.full((S, D, nM), np.nan, np.float32)
    y_log = np.full((S, D, nM), np.nan, np.float32)
    close = panel.close.astype(np.float64)
    prev_close = np.concatenate([np.full((S, 1), np.nan), close[:, :-1]], axis=1)
    last_bar = (M + 1) // 5 - 1
    for i in range(S):
        O = panel.O1[i].astype(np.float64)
        C = panel.C1[i].astype(np.float64)
        logp = np.log(np.concatenate([O[:, :1], C], axis=1))                 # col m+1 = close of minute m
        for k in LOOKBACKS:
            base = logp[:, np.maximum(M + 1 - k, 0)]
            feats[f"ret_{k}m"][i] = logp[:, M + 1] - base
        feats["ret_open"][i] = logp[:, M + 1] - logp[:, [0]]
        feats["gap"][i] = np.log(O[:, :1] / prev_close[i][:, None])
        r1 = np.diff(logp, axis=1)
        cs = np.concatenate([np.zeros((D, 1)), np.cumsum(np.nan_to_num(r1 ** 2), axis=1)], axis=1)
        feats["rv_30m"][i] = np.sqrt(cs[:, M + 1] - cs[:, np.maximum(M + 1 - 30, 0)])
        v = panel.V5[i].astype(np.float64)
        vc = np.concatenate([np.zeros((D, 1)), np.cumsum(v, axis=1)], axis=1)
        v30 = vc[:, last_bar + 1] - vc[:, np.maximum(last_bar - 5, 0)]
        typical = pd.DataFrame(v30).rolling(20, min_periods=5).mean().shift(1).values
        feats["volume_rel"][i] = v30 / np.where(typical > 0, typical, np.nan)
        oext = np.concatenate([O, close[i][:, None]], axis=1)
        y_log[i] = np.log(oext[:, np.minimum(M + 1 + h, N1)] / oext[:, M + 1])
    usable = panel.avail[:, :, None] & valid_m[None]
    y_log = np.where(usable, y_log, np.nan)
    with np.errstate(all="ignore"):
        mean_y = np.nanmean(y_log, axis=0)
        rel = y_log - mean_y
        for k in LOOKBACKS + ["open"]:
            name = f"ret_{k}m" if k != "open" else "ret_open"
            x = np.where(usable, feats[name], np.nan)
            feats[f"rel_{name}"] = (x - np.nanmean(x, axis=0)).astype(np.float32)
        market = {f"market_{k}": np.nanmean(np.where(usable, feats[k], np.nan), axis=0)
                  for k in ("ret_5m", "ret_30m", "ret_open")}
        hks1 = np.concatenate([np.full((S, 1, nM), np.nan), rel[:, :-1]], axis=1)
        hks20 = np.stack([pd.DataFrame(rel[i]).rolling(20, min_periods=5).mean().shift(1).values for i in range(S)])
    feats["same_window_prev_day"] = hks1.astype(np.float32)
    feats["same_window_prev_20d"] = hks20.astype(np.float32)
    for name in list(feats):                                   # scale-free: divide by daily volatility
        if name != "volume_rel":
            feats[name] = (feats[name] / sigma[:, :, None]).astype(np.float32)
    for name, x in market.items():
        feats[name] = np.broadcast_to(x[None], (S, D, nM)).astype(np.float32)
    feats["minute_of_day"] = np.broadcast_to(M[None, None, :].astype(np.float32), (S, D, nM))
    feats["minutes_to_close"] = np.broadcast_to((panel.L1[:, None] - M[None, :]).astype(np.float32)[None], (S, D, nM))
    keep = usable & np.isfinite(rel) & np.isfinite(sigma)[:, :, None] & (sigma[:, :, None] > 0)
    i_idx, d_idx, m_idx = np.nonzero(keep)
    names = list(feats)
    X = np.empty((len(i_idx), len(names)), dtype=np.float32)
    for j, n in enumerate(names):
        X[:, j] = feats[n][i_idx, d_idx, m_idx]
        feats[n] = None
    X[~np.isfinite(X)] = np.nan
    s = sigma[i_idx, d_idx]
    r = rel[i_idx, d_idx, m_idx]
    rebalance = ((M[m_idx] - p["first_decision_minute"]) % h) == 0
    return Rows(X, (r / s).astype(np.float32), r.astype(np.float32),
                np.expm1(y_log[i_idx, d_idx, m_idx]).astype(np.float32), s.astype(np.float32),
                i_idx.astype(np.int32), d_idx.astype(np.int32), m_idx.astype(np.int32), names, M, rebalance)


# --- Models -----------------------------------------------------------------------
def _model(kind, cfg, n_rows):
    if kind == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    return HistGradientBoostingRegressor(max_iter=cfg["cross"]["gbm_iterations"], learning_rate=0.05, max_depth=4,
                                         min_samples_leaf=max(200, n_rows // 2000), l2_regularization=1.0,
                                         random_state=cfg["seed"])


def _fit_predict(kind, cfg, X_tr, y_tr, X_p):
    if kind == "Ridge":
        X_tr, X_p = np.nan_to_num(X_tr), np.nan_to_num(X_p)
    return _model(kind, cfg, len(y_tr)).fit(X_tr, y_tr).predict(X_p).astype(np.float32)


def pooled_sizes(cfg, n_stocks):
    return sorted({k for k in cfg["cross"]["pooled_sizes"] if k < n_stocks} | {n_stocks})


def stock_order(cfg, n_stocks):
    """Fixed random order: pooled group K is the first K stocks (nested groups)."""
    return np.random.default_rng(cfg["seed"]).permutation(n_stocks)


def walk_forward(rows, panel, cfg):
    """{model name: forecasts of y for every row} (NaN before the first refit)."""
    p = cfg["cross"]
    S = len(panel.tickers)
    order = stock_order(cfg, S)
    sizes = pooled_sizes(cfg, S)
    names = [f"{s} {k}" for s in ["Single"] + [f"Pooled-{K}" for K in sizes] for k in ("GBM", "Ridge")]
    out = {n: np.full(len(rows.y), np.nan, np.float32) for n in names}
    by_stock = [np.where(rows.stock == i)[0] for i in range(S)]
    rng = np.random.default_rng(cfg["seed"])
    cuts = refit_days(panel.dates, p["forecast_start"], p["refit_months"]) + [len(panel.dates)]
    for c0, c1 in zip(cuts[:-1], cuts[1:]):
        t0 = time.time()
        pred_mask = (rows.day >= c0) & (rows.day < c1)
        if not pred_mask.any():
            continue
        for i in range(S):                                   # (a) each stock's own history
            idx = by_stock[i]
            tr, pr = idx[rows.day[idx] < c0], idx[(rows.day[idx] >= c0) & (rows.day[idx] < c1)]
            if len(tr) < 2000 or len(pr) == 0:
                continue
            for kind in ("GBM", "Ridge"):
                out[f"Single {kind}"][pr] = _fit_predict(kind, cfg, rows.X[tr], rows.y[tr], rows.X[pr])
        pr_all = np.where(pred_mask)[0]
        for K in sizes:                                      # (b) pooled groups, forecasting every stock
            members = np.isin(rows.stock, order[:K])
            tr = np.where(members & (rows.day < c0))[0]
            if len(tr) > p["max_train_rows"]:
                tr = np.sort(rng.choice(tr, p["max_train_rows"], replace=False))
            if len(tr) < 2000:
                continue
            for kind in ("GBM", "Ridge"):
                out[f"Pooled-{K} {kind}"][pr_all] = _fit_predict(kind, cfg, rows.X[tr], rows.y[tr], rows.X[pr_all])
        log.info(f"  refit {panel.dates[c0].date()}: forecasts until {panel.dates[c1 - 1].date()} ({time.time() - t0:.0f} s)")
    return out, order, sizes


# --- Evaluation -------------------------------------------------------------------
def ic_series(rows, pred, mask, min_stocks=8):
    """Spearman correlation across stocks of forecast vs outcome, one value per moment."""
    df = pd.DataFrame({"t": rows.day[mask].astype(np.int64) * 1000 + rows.slot[mask], "f": pred[mask],
                       "y": rows.rel[mask]}).dropna()
    df = df[df.groupby("t")["f"].transform("size") >= min_stocks]
    if df.empty:
        return pd.Series(dtype=float)
    g = df.groupby("t")
    a = g["f"].rank() - g["f"].transform("size").add(1) / 2          # centred ranks
    b = g["y"].rank() - g["y"].transform("size").add(1) / 2
    sums = pd.DataFrame({"t": df["t"], "ab": a * b, "aa": a * a, "bb": b * b}).groupby("t").sum()
    with np.errstate(all="ignore"):
        return (sums["ab"] / np.sqrt(sums["aa"] * sums["bb"])).replace([np.inf, -np.inf], np.nan).dropna()


def _r2(rows, pred, mask):
    m = mask & np.isfinite(pred)
    if m.sum() == 0:
        return np.nan
    f = pred[m] * rows.sigma[m]
    y = rows.rel[m]
    return 100 * (1 - np.sum((y - f) ** 2) / np.sum(y ** 2))


def _ic_stats(ic):
    if len(ic) < 30:
        return np.nan, np.nan, np.nan
    return ic.mean(), ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic))) if ic.std() > 0 else np.nan, 100 * (ic > 0).mean()


def learning_curve(rows, preds, order, sizes, days):
    """Accuracy of every model on days [a, b), at non-overlapping moments; pooled models
    are scored on all stocks, on the stocks they were trained on and on the others."""
    a, b = days
    base = (rows.day >= a) & (rows.day < b) & rows.rebalance
    out = []
    for name, pred in preds.items():
        kind = name.split()[-1]
        K = len(order) if name.startswith("Single") else int(name.split()[0].split("-")[1])
        seen_set = order[:K]
        groups = {"all": base}
        if name.startswith("Pooled") and K < len(order):
            seen = np.isin(rows.stock, seen_set)
            groups.update({"seen": base & seen, "unseen": base & ~seen})
        row = {"model": name.rsplit(" ", 1)[0], "learner": kind, "stocks_in_training": 1 if name.startswith("Single") else K}
        for g, m in groups.items():
            ic = ic_series(rows, pred, m)
            row[f"IC_{g}"], row[f"IC_t_{g}"], row[f"IC_pos_%_{g}"] = _ic_stats(ic)
            row[f"R2_%_{g}"] = _r2(rows, pred, m)
        out.append(row)
    return pd.DataFrame(out).set_index(["learner", "model"])


def compare(rows, preds, a_name, b_name, days):
    """Paired comparison of two models on the same moments: difference in IC and in
    mean squared error (Diebold-Mariano style, Newey-West)."""
    a, b = days
    m = (rows.day >= a) & (rows.day < b) & rows.rebalance & np.isfinite(preds[a_name]) & np.isfinite(preds[b_name])
    ic_a, ic_b = ic_series(rows, preds[a_name], m), ic_series(rows, preds[b_name], m)
    d_ic = (ic_a - ic_b).dropna()
    t = rows.day[m].astype(np.int64) * 1000 + rows.slot[m]
    err = lambda p: (rows.rel[m] - p[m] * rows.sigma[m]) ** 2  # noqa: E731
    mse = pd.DataFrame({"t": t, "d": err(preds[a_name]) - err(preds[b_name])}).groupby("t")["d"].mean()
    return {"comparison": f"{a_name} vs {b_name}", "IC_a": ic_a.mean(), "IC_b": ic_b.mean(),
            "IC_difference": d_ic.mean(), "p_IC_difference": hac_mean_test(d_ic.values),
            "MSE_difference_x1e8": 1e8 * mse.mean(), "p_MSE_difference": hac_mean_test(mse.values)}


# --- Long-short ranking portfolio -----------------------------------------------------
def score_cube(rows, pred, panel, mask):
    """(stocks x days x rebalance slots) forecast in return units, NaN if no forecast."""
    slots = np.unique(rows.slot[rows.rebalance])
    cube = np.full((len(panel.tickers), len(panel.dates), len(slots)), np.nan, np.float32)
    ret = np.full_like(cube, np.nan)
    m = mask & rows.rebalance & np.isfinite(pred)
    j = np.searchsorted(slots, rows.slot[m])
    cube[rows.stock[m], rows.day[m], j] = pred[m] * rows.sigma[m]
    ret[rows.stock[m], rows.day[m], j] = rows.ret[m]
    return cube, ret


def weights(cube, k, side):
    """Equal weights: long the k best, short the k worst (0.5 of capital per leg), or
    long only the k best (whole capital). Needs at least 2k stocks with a forecast."""
    S, D, R = cube.shape
    W = np.zeros_like(cube)
    for r in range(R):
        sc = cube[:, :, r]
        ok = np.isfinite(sc)
        enough = ok.sum(axis=0) >= 2 * k
        top = np.argpartition(np.where(ok, -sc, np.inf), k - 1, axis=0)[:k]
        cols = np.where(enough)[0]
        w_long = 0.5 / k if side == "long_short" else 1.0 / k
        W[top[:, cols], cols, r] = w_long
        if side == "long_short":
            bottom = np.argpartition(np.where(ok, sc, np.inf), k - 1, axis=0)[:k]
            W[bottom[:, cols], cols, r] = -0.5 / k
    return W


def portfolio_daily(W, ret):
    """Daily gross return and traded amount; positions are closed at the session end."""
    gross = np.nansum(W * np.nan_to_num(ret), axis=(0, 2))
    padded = np.concatenate([np.zeros(W.shape[:2] + (1,)), W, np.zeros(W.shape[:2] + (1,))], axis=2)
    traded = np.abs(np.diff(padded, axis=2)).sum(axis=(0, 2))
    return gross, traded


def portfolio_stats(gross, traded, cost_bp, capital, scenarios=()):
    c = cost_bp / 1e4
    net = gross - c * traded
    sd = net.std(ddof=1)
    eq = capital * np.cumprod(1 + net)
    out = {"ann_return_%": 100 * 252 * net.mean(), "volatility_%": 100 * np.sqrt(252) * sd,
           "sharpe": np.sqrt(252) * net.mean() / sd if sd > 0 else np.nan,
           "turnover_per_day": traded.mean(), "breakeven_bp": 1e4 * gross.sum() / traded.sum() if traded.sum() > 0 else np.nan,
           "gross_bp_per_day": 1e4 * gross.mean(), "profit_usd": eq[-1] - capital,
           "max_drawdown_%": 100 * np.min(np.r_[capital, eq] / np.maximum.accumulate(np.r_[capital, eq]) - 1),
           "p_hac": hac_mean_test(net)}
    for s in scenarios:
        n = gross - s / 1e4 * traded
        out[f"sharpe@{s:g}bp"] = np.sqrt(252) * n.mean() / n.std(ddof=1) if n.std() > 0 else np.nan
    return out, net


def placebo_pvalue(cube, ret, k, side, cost_bp, observed, draws, seed):
    """Random rankings among the same available stocks at the same moments. Use with
    cost_bp = 0 and the gross mean: random rankings turn over more than a persistent
    forecast, so with costs the test would reward low turnover rather than ranking skill."""
    rng = np.random.default_rng(seed)
    ok = np.isfinite(cube)
    better = 0
    for _ in range(draws):
        rand = np.where(ok, rng.random(cube.shape), np.nan).astype(np.float32)
        g, t = portfolio_daily(weights(rand, k, side), ret)
        better += (g - cost_bp / 1e4 * t).mean() >= observed
    return (1 + better) / (1 + draws)

