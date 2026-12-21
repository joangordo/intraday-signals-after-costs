"""Intraday stylized facts, on the training days only."""
import numpy as np
import pandas as pd
from scipy import stats

from .forecast import bar_returns


def minute_returns(mkt, t, days):
    """Within-day 1-minute log returns of full sessions, as a (days x 389) array."""
    a, b = days
    full = mkt.L1[a:b] == 389
    C = mkt.assets[t].C1[a:b][full]
    return np.diff(np.log(C), axis=1)


def profile(mkt, days):
    """Standard deviation of 5-minute returns (bp) and share of volume, per bar."""
    a, b = days
    full = mkt.L5[a:b] == 77
    out = {}
    for t in mkt.tickers:
        r = bar_returns(mkt.assets[t])[a:b][full]
        v = mkt.assets[t].V5[a:b][full]
        out[(t, "std_bp")] = 1e4 * r.std(axis=0)
        out[(t, "volume_%")] = 100 * v.sum(axis=0) / v.sum()
    times = pd.date_range("09:30", periods=78, freq="5min").strftime("%H:%M")
    return pd.DataFrame(out, index=times)


def autocorrelation(mkt, days, lags=5):
    rows = {}
    for t in mkt.tickers:
        r = minute_returns(mkt, t, days)
        r = r - r.mean()
        rows[t] = {f"lag{k}": np.sum(r[:, k:] * r[:, :-k]) / np.sum(r ** 2) for k in range(1, lags + 1)}
    return pd.DataFrame(rows).T


def variance_ratio(r, q):
    """Lo-MacKinlay (1988) variance ratio with the heteroskedasticity-robust z*."""
    n = len(r)
    mu = r.mean()
    e = r - mu
    var_a = np.sum(e ** 2) / (n - 1)
    cs = np.r_[0.0, np.cumsum(r)]
    rq = cs[q:] - cs[:-q] - q * mu
    m = q * (n - q + 1) * (1 - q / n)
    vr = (np.sum(rq ** 2) / m) / var_a
    e2 = e ** 2
    denom = np.sum(e2) ** 2
    theta = sum((2 * (q - j) / q) ** 2 * n * np.sum(e2[j:] * e2[:-j]) / denom for j in range(1, q))
    z = np.sqrt(n) * (vr - 1) / np.sqrt(theta)
    return vr, z, 2 * stats.norm.sf(abs(z))


def variance_ratios(mkt, days, qs=(5, 15, 30, 60)):
    """Variance ratios of q-minute vs 1-minute returns. VR < 1: mean reversion (bid-ask
    bounce at short horizons); VR = 1: random walk; VR > 1: momentum."""
    rows = []
    for t in mkt.tickers:
        r = minute_returns(mkt, t, days).ravel()
        for q in qs:
            vr, z, p = variance_ratio(r, q)
            rows.append({"asset": t, "q_minutes": q, "VR": vr, "z_robust": z, "p": p})
    return pd.DataFrame(rows).set_index(["asset", "q_minutes"])


def overnight_vs_intraday(mkt, days):
    """Annualised mean log return earned overnight vs during the session."""
    a, b = days
    rows = {}
    for t in mkt.tickers:
        on = mkt.overnight(t)[a:b]
        L = mkt.L5[a:b]
        A = mkt.assets[t]
        intra = np.log(A.C5[a:b][np.arange(b - a), L] / A.O5[a:b, 0])
        total = np.nansum(on) + np.nansum(intra)
        rows[t] = {"overnight_%_pa": 100 * 252 * np.nanmean(on), "intraday_%_pa": 100 * 252 * np.nanmean(intra),
                   "overnight_share_%": 100 * np.nansum(on) / total if total else np.nan,
                   "overnight_vol_%_pa": 100 * np.sqrt(252) * np.nanstd(on),
                   "intraday_vol_%_pa": 100 * np.sqrt(252) * np.nanstd(intra)}
    return pd.DataFrame(rows).T


def cumulative_components(mkt, t):
    on = pd.Series(mkt.overnight(t), index=mkt.dates).fillna(0)
    A = mkt.assets[t]
    intra = pd.Series(np.log(A.C5[np.arange(len(mkt.dates)), mkt.L5] / A.O5[:, 0]), index=mkt.dates)
    return pd.DataFrame({"overnight": on.cumsum(), "intraday": intra.cumsum()})
