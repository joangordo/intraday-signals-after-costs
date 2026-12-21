"""Every combination of look-back and holding period, in minutes.

A rule (L, h) works in consecutive blocks of h minutes. At the close of minute t
it looks at the return of the last L minutes, takes a position at the open of
minute t+1 and holds it until the open of minute t+1+h (or the session close),
when the next block's decision is executed. Four variants per (L, h):
* momentum long-short: the sign of the look-back return;
* reversal long-short: the opposite sign;
* momentum long-only / reversal long-only: only the long side of each.
With L and h from 1 to 120 minutes that is 14,400 combinations per variant and
asset. Blocks are computed vectorised over days; tests check the result against
the minute-by-minute backtest engine.
"""
import logging
import time

import numpy as np

from .data import N1

log = logging.getLogger("intraday")
VARIANTS = ["momentum long-short", "reversal long-short", "momentum long-only", "reversal long-only"]


def grid_values(spec):
    """[start, stop, step] or an explicit list."""
    if isinstance(spec, dict):
        return list(range(spec["start"], spec["stop"] + 1, spec.get("step", 1)))
    return list(spec)


def paths(asset, L1):
    """p: (days x 391) price path, p[:, 0] = session open and p[:, m+1] = close of minute m.
    oext: (days x 391) execution prices, opens of minutes 0..389 and the session close."""
    D = len(L1)
    close = asset.C1[np.arange(D), L1]
    p = np.concatenate([asset.O1[:, :1], asset.C1], axis=1)
    oext = np.concatenate([asset.O1, close[:, None]], axis=1)
    return p, oext


def cumulative_minute_returns(p):
    """S[:, k] = sum of the simple close-to-close returns of minutes 1..k (S[:, 0] = 0)."""
    r = p[:, 2:] / p[:, 1:-1] - 1
    return np.concatenate([np.zeros((len(p), 1)), np.cumsum(r, axis=1)], axis=1)


def blocks(p, oext, L1, L, h, S=None):
    """Signal sign and block return (days x blocks) of rule (L, h). The block return
    follows the engine's constant-notional convention: open -> close of the first
    minute, close -> close of the following ones, and close -> exit open."""
    t = np.arange(L - 1, N1 - 1, h)               # decision minutes; entry at t+1 <= 389
    if len(t) == 0:
        return None, None
    S = cumulative_minute_returns(p) if S is None else S
    look = np.log(p[:, t + 1] / p[:, t + 1 - L])
    first = p[:, t + 2] / oext[:, t + 1] - 1                       # minute t+1, from its open
    last = np.minimum(t + h, N1 - 1)
    middle = S[:, last] - S[:, t + 1]                              # minutes t+2 .. last
    exit_idx = np.minimum(t + 1 + h, N1)
    gap = oext[:, exit_idx] / p[:, exit_idx] - 1                   # close of last minute -> exit open
    valid = (t + 1)[None, :] <= L1[:, None]
    ret = np.where(valid, first + middle + gap, 0.0)
    sign = np.where(valid, np.sign(look), 0.0)
    return sign, ret


def _gross_traded(pos, ret):
    padded = np.concatenate([np.zeros((len(pos), 1)), pos, np.zeros((len(pos), 1))], axis=1)
    return (pos * ret).sum(axis=1), np.abs(np.diff(padded, axis=1)).sum(axis=1)


def rule_daily(sign, ret):
    """dict variant -> (daily gross, daily traded)."""
    g_ls, t_ls = _gross_traded(sign, ret)
    g_lm, t_lm = _gross_traded(np.maximum(sign, 0.0), ret)
    g_lr, t_lr = _gross_traded(np.maximum(-sign, 0.0), ret)
    return {VARIANTS[0]: (g_ls, t_ls), VARIANTS[1]: (-g_ls, t_ls),
            VARIANTS[2]: (g_lm, t_lm), VARIANTS[3]: (g_lr, t_lr)}


def rule_positions(p, oext, L1, L, h, variant):
    """The rule as a (days x 390) one-minute position matrix, for the engine."""
    sign, _ = blocks(p, oext, L1, L, h)
    pos = {VARIANTS[0]: sign, VARIANTS[1]: -sign, VARIANTS[2]: np.maximum(sign, 0.0),
           VARIANTS[3]: np.maximum(-sign, 0.0)}[variant]
    P = np.zeros((len(L1), N1))
    for k, t in enumerate(range(L - 1, N1 - 1, h)):
        P[:, t + 1:min(t + 1 + h, N1)] = pos[:, [k]]
    return P


def run_grid(mkt, t, cfg, periods):
    """Daily net returns at base cost of every rule and variant, plus per-period
    break-even costs. periods: {name: (a, b)} day ranges for the break-even sums.
    Returns (net: {variant: float32 array rules x days}, rules: list of (L, h),
    breakeven: {variant: {period: array rules}})."""
    f = cfg["flex"]
    Ls, Hs = grid_values(f["lookbacks"]), grid_values(f["holdings"])
    rules = [(L, h) for L in Ls for h in Hs]
    a = mkt.assets[t]
    p, oext = paths(a, mkt.L1)
    S = cumulative_minute_returns(p)
    c = cfg["costs"]["base_bp"] / 1e4
    D = len(mkt.dates)
    net = {v: np.zeros((len(rules), D), dtype=np.float32) for v in VARIANTS}
    be = {v: {name: np.full(len(rules), np.nan) for name in periods} for v in VARIANTS}
    t0 = time.time()
    for i, (L, h) in enumerate(rules):
        sign, ret = blocks(p, oext, mkt.L1, L, h, S)
        if sign is None:
            continue
        for v, (g, tr) in rule_daily(sign, ret).items():
            net[v][i] = g - c * tr
            for name, (lo, hi) in periods.items():
                traded = tr[lo:hi].sum()
                be[v][name][i] = 1e4 * g[lo:hi].sum() / traded if traded > 0 else np.nan
    log.info(f"  {t}: {len(rules):,} look-back x holding combinations x 4 variants ({time.time() - t0:.0f} s)")
    return net, rules, be


def sharpe_rows(x):
    """Annualised Sharpe ratio of each row (rules x days)."""
    x = x.astype(np.float64)
    sd = x.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, np.sqrt(252) * x.mean(axis=1) / sd, np.nan)
