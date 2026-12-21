"""Simulated minute bars in the same cache format as the Alpaca download.

Used by `python -m intraday --synthetic` (runs the whole study without an API key)
and by the tests. The simulation has the features that matter at this scale:
stochastic volatility, fat tails, a U-shaped intraday volatility profile,
correlated assets, overnight gaps, half days, missing minutes, and a bid-ask
bounce on traded prices. It contains no predictable returns unless asked to:
`momentum_beta` injects the Gao et al. (2018) effect into the last half-hour, and
`trend_phi` makes each minute's return continue the average of the previous five.
"""
import numpy as np
import pandas as pd

from .data import N1, OPEN_MIN, cache_dir

BASE_VOL = {"SPY": 0.010, "QQQ": 0.013, "GLD": 0.009, "TLT": 0.009}
DRIFT = {"SPY": 0.0004, "QQQ": 0.0005, "GLD": 0.0002, "TLT": 0.0000}
START_PRICE = {"SPY": 200.0, "QQQ": 110.0, "GLD": 105.0, "TLT": 120.0}
CORR = np.array([[1.00, 0.90, 0.05, -0.35],
                 [0.90, 1.00, 0.05, -0.30],
                 [0.05, 0.05, 1.00, 0.25],
                 [-0.35, -0.30, 0.25, 1.00]])


def trading_days(start, end):
    """Weekdays minus the main US holidays; half days after Thanksgiving and on 24 Dec."""
    days = pd.bdate_range(start, end)
    thanksgiving = {pd.Timestamp(y, 11, 1) + pd.offsets.WeekOfMonth(week=3, weekday=3)
                    for y in range(days[0].year, days[-1].year + 1)}
    closed = {d for d in days if (d.month, d.day) in ((1, 1), (7, 4), (12, 25))} | thanksgiving
    days = pd.DatetimeIndex([d for d in days if d not in closed])
    half = np.array([(d - pd.Timedelta(days=1)) in thanksgiving or (d.month, d.day) == (12, 24)
                     for d in days])
    return days, half


def intraday_profile():
    """U-shaped volatility multiplier per minute, mean square 1."""
    s = np.arange(N1)
    u = 1 + 1.6 * np.exp(-s / 18) + 0.7 * np.exp(-(N1 - 1 - s) / 22)
    return u / np.sqrt(np.mean(u ** 2))


def simulate(tickers, start, end, momentum_beta=0.0, seed=0, half_spread=0.00005, trend_phi=0.0):
    """Returns (dict ticker -> minute DataFrame, trading days, half-day mask)."""
    rng = np.random.default_rng(seed)
    days, half = trading_days(start, end)
    D, k = len(days), len(tickers)
    idx = [list(BASE_VOL).index(t) if t in BASE_VOL else i % 4 for i, t in enumerate(tickers)]
    chol = np.linalg.cholesky(CORR[np.ix_(idx, idx)])
    logvol = np.zeros(D)
    for d in range(1, D):  # common stochastic volatility, AR(1) in logs
        logvol[d] = 0.98 * logvol[d - 1] + 0.13 * rng.standard_normal()
    tdraw = lambda *shape: rng.standard_t(5, shape) / np.sqrt(5 / 3)  # noqa: E731
    z_min = tdraw(D, N1, k) @ chol.T
    z_on = tdraw(D, k) @ chol.T
    u = intraday_profile()
    last = np.where(half, 209, N1 - 1)
    valid = np.arange(N1)[None, :] <= last[:, None]
    out = {}
    for j, t in enumerate(tickers):
        sig = BASE_VOL.get(t, 0.01) * np.exp(logvol - 0.5 * 0.13 ** 2 / (1 - 0.98 ** 2))
        sig *= np.exp(0.05 * rng.standard_normal(D))
        mu = DRIFT.get(t, 0.0)
        r_min = mu * 0.5 / N1 + sig[:, None] * np.sqrt(0.8 / N1) * u * z_min[:, :, j]
        r_min = np.where(valid, r_min, 0.0)
        if trend_phi:
            for m in range(1, N1):
                r_min[:, m] += trend_phi * r_min[:, max(0, m - 5):m].mean(axis=1) * valid[:, m]
        r_on = mu * 0.5 + 0.45 * sig * z_on[:, j]
        if momentum_beta:
            r_first = r_on + r_min[:, :30].sum(axis=1)
            tail = (np.arange(N1)[None, :] > last[:, None] - 30) & valid
            r_min = r_min + np.where(tail, momentum_beta * r_first[:, None] / 30, 0.0)
        total = r_on + r_min.sum(axis=1)
        close_eff = np.log(START_PRICE.get(t, 100.0)) + np.cumsum(total)
        open_eff = np.r_[np.log(START_PRICE.get(t, 100.0)), close_eff[:-1]] + r_on
        path = open_eff[:, None] + np.cumsum(r_min, axis=1)            # efficient log price at minute end
        start_of_min = np.concatenate([open_eff[:, None], path[:, :-1]], axis=1)
        bounce = lambda: 1 + half_spread * rng.choice([-1.0, 1.0], size=(D, N1))  # noqa: E731
        c, o = np.exp(path) * bounce(), np.exp(start_of_min) * bounce()
        h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 2e-5, (D, N1))))
        l_ = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 2e-5, (D, N1))))
        vol = (2e5 * u ** 2 * rng.lognormal(0, 0.5, (D, N1))).round()
        keep = valid.copy()
        if t in ("GLD", "TLT"):  # a few minutes without trades
            drop = rng.random((D, N1)) < 0.003
            drop[:, 0] = False
            drop[np.arange(D), last] = False
            keep &= ~drop
        dd, ss = np.nonzero(keep)
        time = days[dd] + pd.to_timedelta(OPEN_MIN + ss, unit="min")
        out[t] = pd.DataFrame({"time": time, "o": o[dd, ss], "h": h[dd, ss], "l": l_[dd, ss],
                               "c": c[dd, ss], "v": vol[dd, ss], "vw": (o[dd, ss] + c[dd, ss]) / 2})
    return out, days, half


def write_synthetic(cfg, momentum_beta=0.0, seed=None, trend_phi=0.0):
    """Write simulated bars to the synthetic cache (one Parquet per ticker and year)."""
    d = cfg["data"]
    minutes, _, _ = simulate(d["tickers"], d["start"], d["end"], momentum_beta,
                             cfg["seed"] if seed is None else seed, trend_phi=trend_phi)
    for t, df in minutes.items():
        folder = cache_dir(cfg) / t
        folder.mkdir(parents=True, exist_ok=True)
        for year, part in df.groupby(df["time"].dt.year):
            part.to_parquet(folder / f"{year}.parquet", index=False)
    return minutes
