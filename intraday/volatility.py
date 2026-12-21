"""Daily volatility from intraday data: realized variance and HAR-RV vs GARCH.

RV(d) = sum of squared 5-minute log returns of day d plus its squared overnight
return, an estimate of the variance of the close-to-close return. Forecasts of
RV(d) use data up to day d-1 only:
* Naive:   RV(d-1).
* HAR:     OLS of RV(d) on the daily, weekly and monthly averages of past RV (Corsi, 2009).
* log-HAR: the same on log RV, back-transformed with a lognormal correction.
* GARCH:   GARCH(1,1) with Student-t errors on daily returns (from the beatbh package).
Losses: QLIKE (robust to noise in the RV proxy; Patton, 2011) and squared error.
"""
import numpy as np
import pandas as pd
from beatbh.models import wf_garch
from beatbh.strategies import basic_metrics, simulate, vol_positions
from scipy import stats

from .forecast import bar_returns

VOL_MODELS = ["Naive", "HAR", "log-HAR", "GARCH"]


def realized_variance(mkt):
    """Days x tickers, decimal squared log returns."""
    D = len(mkt.dates)
    out = {}
    for t in mkt.tickers:
        r = bar_returns(mkt.assets[t])
        valid = np.arange(r.shape[1])[None, :] <= mkt.L5[:, None]
        out[t] = (np.where(valid, r, 0.0) ** 2).sum(axis=1) + np.nan_to_num(mkt.overnight(t)) ** 2
    rv = pd.DataFrame(out, index=mkt.dates)
    rv.iloc[0] = np.nan  # no overnight return on the first day
    return rv.iloc[:D]


def _har_design(rv):
    lag = rv.shift(1)
    return pd.DataFrame({"daily": lag, "weekly": lag.rolling(5).mean(), "monthly": lag.rolling(22).mean()})


def wf_har(rv, start, every, log_form=False):
    """Walk-forward HAR forecasts of RV on positions [start, end); expanding window."""
    X = _har_design(np.log(rv) if log_form else rv)
    y = np.log(rv) if log_form else rv
    fc = pd.Series(np.nan, index=rv.index)
    for t0 in range(start, len(rv), every):
        t1 = min(t0 + every, len(rv))
        tr = pd.concat([X.iloc[:t0], y.iloc[:t0].rename("y")], axis=1).dropna()
        A = np.column_stack([np.ones(len(tr)), tr[X.columns].values])
        beta, *_ = np.linalg.lstsq(A, tr["y"].values, rcond=None)
        Xp = X.iloc[t0:t1].values
        pred = beta[0] + Xp @ beta[1:]
        if log_form:
            s2 = np.var(tr["y"].values - A @ beta, ddof=A.shape[1])
            pred = np.exp(pred + s2 / 2)
        fc.iloc[t0:t1] = pred
    return fc


def forecasts(mkt, cfg, start):
    """{model: DataFrame days x tickers} of variance forecasts (decimal^2)."""
    v = cfg["volatility"]
    rv = realized_variance(mkt)
    r_pct = mkt.daily_returns()
    out = {m: pd.DataFrame(index=mkt.dates, columns=mkt.tickers, dtype=float) for m in VOL_MODELS}
    for t in mkt.tickers:
        out["Naive"][t] = rv[t].shift(1)
        out["HAR"][t] = wf_har(rv[t], start, v["har_refit_days"]).clip(lower=1e-10)
        out["log-HAR"][t] = wf_har(rv[t].clip(lower=1e-12), start, v["har_refit_days"], log_form=True)
        y = r_pct[t].fillna(0.0).values
        _, var = wf_garch(y, start, len(y), 0, v["garch_refit_days"])
        out["GARCH"][t] = var / 1e4
    return rv, out


def qlike(proxy, fc):
    ratio = proxy / fc
    return ratio - np.log(ratio) - 1


def dm_loss(l1, l2):
    """Diebold-Mariano test on a loss differential (h = 1, Harvey-Leybourne-Newbold).
    Negative statistic: model 1 has the lower loss."""
    d = np.asarray(l1) - np.asarray(l2)
    n, var = len(d), np.var(d)
    if var == 0:
        return np.nan, np.nan
    dm = d.mean() / np.sqrt(var / n) * np.sqrt((n - 1) / n)
    return dm, 2 * stats.t.sf(abs(dm), df=n - 1)


def evaluate(rv, fc, days):
    a, b = days
    rows = []
    for t in rv.columns:
        proxy = rv[t].iloc[a:b]
        losses = {}
        for m in VOL_MODELS:
            f = fc[m][t].iloc[a:b]
            ok = proxy.notna() & f.notna() & (proxy > 0) & (f > 0)
            losses[m] = (qlike(proxy[ok], f[ok]), (proxy[ok] - f[ok]) ** 2)
        common = losses["GARCH"][0].index.intersection(losses["HAR"][0].index)
        for m in VOL_MODELS:
            q, se = losses[m]
            row = {"asset": t, "model": m, "QLIKE": q.mean(), "MSE_x1e8": 1e8 * se.mean(),
                   "QLIKE_vs_GARCH_%": 100 * (q.mean() / losses["GARCH"][0].mean() - 1)}
            if m != "GARCH":
                c = q.index.intersection(common)
                row["DM_vs_GARCH"], row["DM_p"] = dm_loss(q[c], losses["GARCH"][0][c])
            rows.append(row)
    return pd.DataFrame(rows).set_index(["asset", "model"])


# --- Volatility-managed exposure ------------------------------------------------
def _daily_cfg(cfg):
    v = cfg["volatility"]
    return {"strategy": {"rebalance_band": v["rebalance_band"], "execution_lag": 0},
            "costs": dict(v["daily_costs"])}


def vol_managed(mkt, fc, rf, cfg, days, factors=None, model="HAR"):
    """Per ticker: exposure min(1, factor x historical vol / forecast vol), as in the
    daily project. Returns {ticker: {factor: simulation}} and the buy & hold runs."""
    a, b = days
    bb = _daily_cfg(cfg)
    r_pct = mkt.daily_returns()
    hist = r_pct.expanding(min_periods=252).std().shift(1) / 100   # decimal daily vol
    capital = cfg["costs"]["capital"]
    out, bh = {}, {}
    for t in mkt.tickers:
        sigma = np.sqrt(fc[model][t].values[a:b].astype(float))
        r = r_pct[t].values[a:b]
        out[t] = {f: simulate(vol_positions(sigma, hist[t].values[a:b], f, bb), r, rf.values[a:b], bb, capital)
                  for f in (factors or cfg["volatility"]["vol_factors"])}
        bh[t] = simulate(np.ones(b - a), r, rf.values[a:b], bb, capital)
    return out, bh


def tune_factor(mkt, fc, rf, cfg, days, model):
    """Factor with the best validation Sharpe ratio (excess of T-bills), per ticker."""
    a, b = days
    sims, _ = vol_managed(mkt, fc, rf, cfg, days, model=model)
    capital = cfg["costs"]["capital"]
    return {t: max(runs, key=lambda f: np.nan_to_num(basic_metrics(runs[f]["equity"], capital, rf.values[a:b])["sharpe"], nan=-9))
            for t, runs in sims.items()}


def portfolio_returns(mkt, fc, rf, cfg, days, factors_by_model):
    """Equal-weight portfolio (one sleeve per ticker) daily returns for buy & hold and
    each volatility-managed model with its validation factors."""
    a, b = days
    capital = cfg["costs"]["capital"]
    curves = {}
    for model, factors in factors_by_model.items():
        sims = {}
        for t, f in factors.items():
            s, bh = vol_managed(mkt, fc, rf, cfg, days, factors=[f], model=model)
            sims[t] = s[t][f]
        curves[f"Vol. managed ({model})"] = np.sum([s["equity"] for s in sims.values()], axis=0)
    curves = {"Buy & hold": np.sum([s["equity"] for s in bh.values()], axis=0), **curves}
    total = capital * len(mkt.tickers)
    return pd.DataFrame({n: eq / np.r_[total, eq[:-1]] - 1 for n, eq in curves.items()},
                        index=mkt.dates[a:b]), curves
