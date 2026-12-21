"""Intraday backtest accounting on the 5-minute or the 1-minute grid.

A position matrix P (days x 78 five-minute bars, or days x 390 one-minute bars)
holds, for every bar, the exposure
(-1, 0 or +1 times the capital) carried through that bar. A position for bar j
is decided with information up to the close of bar j-1 and executed at the
open of bar j. Accounting, per bar:
* a position that starts or changes at bar j earns open(j) -> close(j);
* a position that continues earns close(j-1) -> close(j);
* a position that ends or flips at bar j earns close(j-1) -> open(j) (its exit price);
* every position is closed at the last close of the session (no overnight risk).
Costs are charged per side on the traded amount: cost x |P(j) - P(j-1)|.
Positions keep a constant notional (P x capital) through each bar, so the P&L of a
trade is the sum of its bar returns. Holding a fixed number of shares instead
would differ by a second-order term, below 0.01 bp for a 30-minute trade.
"""
import numpy as np
import pandas as pd
from beatbh.sharpe_tests import newey_west

GRIDS = {"5min": ("O5", "C5", 5), "1min": ("O1", "C1", 1)}


def minutes_per_bar(grid):
    return GRIDS[grid][2]


def _padded(asset, L, grid="5min"):
    """Open/close with one extra column (the closing auction) so the final
    close-out is just another change of position. L: last valid bar per day."""
    o, c, _ = GRIDS[grid]
    O0, C0 = getattr(asset, o), getattr(asset, c)
    close = C0[np.arange(len(L)), L]
    O = np.concatenate([O0, close[:, None]], axis=1)
    C = np.concatenate([C0, close[:, None]], axis=1)
    return O, C


def clip_to_session(P, L):
    """Zero every position after the session's last bar."""
    return np.where(np.arange(P.shape[1])[None, :] <= L[:, None], P, 0.0)


def bar_pnl(P, asset, L, grid="5min"):
    """Per-bar gross P&L (days x bars+1, as a fraction of capital) and traded amount."""
    O, C = _padded(asset, L, grid)
    Pp = np.zeros_like(O)
    Pp[:, :P.shape[1]] = clip_to_session(P, L)
    prev = np.zeros_like(Pp)
    prev[:, 1:] = Pp[:, :-1]
    c_prev = np.concatenate([O[:, :1], C[:, :-1]], axis=1)
    change = Pp != prev
    ref = np.where(change, O, c_prev)
    pnl = Pp * (C / ref - 1)
    pnl += np.where(change & (prev != 0), prev * (O / c_prev - 1), 0.0)
    return pnl, np.abs(Pp - prev), Pp


def daily(P, asset, L, grid="5min"):
    """Daily gross P&L and daily traded amount (both as fractions of capital)."""
    pnl, traded, _ = bar_pnl(P, asset, L, grid)
    return pnl.sum(axis=1), traded.sum(axis=1)


def trades(P, asset, L, grid="5min"):
    """One row per round trip: entry day and bar, bars held, side, gross return.
    The exit gap (close of the last bar held -> exit open) belongs to the trade."""
    pnl, _, Pp = bar_pnl(P, asset, L, grid)
    D, K = Pp.shape
    # split the P&L of a bar where the position changes: the gap part belongs to the old trade
    O, C = _padded(asset, L, grid)
    c_prev = np.concatenate([O[:, :1], C[:, :-1]], axis=1)
    prev = np.zeros_like(Pp)
    prev[:, 1:] = Pp[:, :-1]
    gap = np.where((Pp != prev) & (prev != 0), prev * (O / c_prev - 1), 0.0)
    own = pnl - gap
    s, own_f, gap_f = Pp.ravel(), own.ravel(), gap.ravel()
    s_prev = np.r_[0.0, s[:-1]]
    s_next = np.r_[s[1:], 0.0]
    starts = np.where((s != 0) & (s != s_prev))[0]
    ends = np.where((s != 0) & (s != s_next))[0]
    csum = np.r_[0.0, np.cumsum(own_f)]
    gross = csum[ends + 1] - csum[starts] + gap_f[np.minimum(ends + 1, len(s) - 1)]
    return pd.DataFrame({"day": starts // K, "bar": starts % K, "bars": ends - starts + 1,
                         "side": s[starts], "gross": gross})


def hac_mean_test(x):
    """Two-sided p-value of H0: E[x] = 0, Newey-West standard error."""
    from scipy import stats

    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    T = len(x)
    if T < 30 or np.allclose(x, 0):
        return np.nan
    lags = int(4 * (T / 100) ** (2 / 9))
    var = newey_west((x - x.mean())[:, None], lags)[0, 0]
    return 2 * stats.norm.sf(abs(x.mean() / np.sqrt(var / T))) if var > 0 else np.nan


def summarize(P, asset, L, cost_bp, capital, scenarios_bp=(), dates=None, grid="5min"):
    """Trading statistics of a position matrix at a cost (bp per side)."""
    gross, traded = daily(P, asset, L, grid)
    tr = trades(P, asset, L, grid)
    held = minutes_per_bar(grid) * tr["bars"]
    c = cost_bp / 1e4
    net = gross - c * traded
    sd = net.std(ddof=1)
    equity = capital * np.cumprod(1 + net)
    peak = np.maximum.accumulate(np.r_[capital, equity])
    traded_sum = traded.sum()
    out = {
        "trades": len(tr),
        "trades_per_day": len(tr) / len(net),
        "avg_holding_min": held.mean() if len(tr) else np.nan,
        "median_holding_min": held.median() if len(tr) else np.nan,
        "p10_holding_min": held.quantile(0.1) if len(tr) else np.nan,
        "p90_holding_min": held.quantile(0.9) if len(tr) else np.nan,
        "win_rate_%": 100 * np.mean(tr["gross"] - 2 * c > 0) if len(tr) else np.nan,
        "avg_gross_bp": 1e4 * tr["gross"].mean() if len(tr) else np.nan,
        "avg_net_bp": 1e4 * (tr["gross"] - 2 * c).mean() if len(tr) else np.nan,
        "breakeven_bp": 1e4 * gross.sum() / traded_sum if traded_sum > 0 else np.nan,
        "ann_return_%": 100 * 252 * net.mean(),
        "volatility_%": 100 * np.sqrt(252) * sd,
        "sharpe": np.sqrt(252) * net.mean() / sd if sd > 0 else np.nan,
        "max_drawdown_%": 100 * np.min(np.r_[capital, equity] / peak - 1),
        "profit_usd": equity[-1] - capital,
        "p_hac": hac_mean_test(net),
    }
    for s in scenarios_bp:
        n = gross - s / 1e4 * traded
        sd_s = n.std(ddof=1)
        out[f"sharpe@{s:g}bp"] = np.sqrt(252) * n.mean() / sd_s if sd_s > 0 else np.nan
    return out, pd.Series(net, index=dates) if dates is not None else net


def placebo_pvalue(P, asset, L5, cost_bp, draws, seed, grid="5min"):
    """Same trades on the wrong days: rows of P are shuffled among days with the same
    session length, keeping the number, timing and length of trades. One-sided p-value
    of the observed mean daily net P&L against this placebo distribution."""
    c = cost_bp / 1e4
    gross, traded = daily(P, asset, L5, grid)
    observed = (gross - c * traded).mean()
    if not np.any(P):
        return np.nan
    rng = np.random.default_rng(seed)
    groups = [np.where(L5 == v)[0] for v in np.unique(L5)]
    better = 0
    for _ in range(draws):
        perm = np.arange(len(P))
        for g in groups:
            perm[g] = rng.permutation(g)
        g_, t_ = daily(P[perm], asset, L5, grid)
        better += (g_ - c * t_).mean() >= observed
    return (1 + better) / (1 + draws)
