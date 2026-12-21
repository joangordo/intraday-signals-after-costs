"""Part 3 data: a point-in-time universe of individual stocks and their minute bars.

Universe. The stocks are chosen with information available at the start, to avoid
survivorship bias: the S&P 500 members on the first trading day of 2016 (public
membership history), ranked by median daily dollar volume over the selection
window (January-March 2016); the top N (50 by default) are kept, and the study
starts after the window. Symbols are queried "as of" 2016 so that later name
changes (e.g. FB -> META) are followed; stocks that were later acquired or
delisted simply stop having data, and their days are marked unavailable.

Panel. All stocks on one calendar of trading days: (stocks x days x 390) one-minute
opens and closes, 5-minute volumes, and an availability mask (a stock-day is
available if it has at least `min_coverage` of the expected minute bars).
"""
import json
import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ROOT
from .data import ALPACA_URL, HALF_DAY_LAST1, N1, N5, OPEN_MIN, _credentials, _fill_minutes, _pivot, _regular_session

log = logging.getLogger("intraday")
MEMBERSHIP_URL = "https://raw.githubusercontent.com/hanshof/sp500_constituents/main/sp_500_historical_components.csv"
MULTI_URL = "https://data.alpaca.markets/v2/stocks/bars"


def _dir(cfg):
    path = ROOT / cfg["data"]["cache_dir"] / "stocks"
    path.mkdir(parents=True, exist_ok=True)
    return path


# --- Universe ---------------------------------------------------------------------
def members_on(date, cfg):
    """S&P 500 members on `date` (Alpaca symbol format: BRK-B -> BRK.B)."""
    path = _dir(cfg) / "sp500_membership.csv"
    if not path.exists():
        pd.read_csv(MEMBERSHIP_URL).to_csv(path, index=False)
    df = pd.read_csv(path)
    row = df[df["date"] <= str(pd.Timestamp(date).date())].iloc[-1]
    return sorted(t.strip().replace("-", ".") for t in row["tickers"].split(",") if t.strip())


def rank_by_dollar_volume(daily, n):
    """daily: DataFrame(symbol, date, c, v). Median daily dollar volume, top n."""
    dv = (daily["c"] * daily["v"]).groupby(daily["symbol"]).median().sort_values(ascending=False)
    return dv.head(n)


def _get(session, url, params, headers):
    failures = 0
    while True:
        resp = session.get(url, params=params, headers=headers, timeout=60)
        if resp.status_code == 429 or resp.status_code >= 500:
            failures += 1
            if failures > 5:
                resp.raise_for_status()
            time.sleep(5 * failures)
            continue
        resp.raise_for_status()
        return resp.json()


def select_universe(cfg):
    """Top-N S&P 500 members by dollar volume in the selection window (cached)."""
    p = cfg["cross"]
    path = _dir(cfg) / "universe.json"
    key = {"asof": p["asof"], "window": p["selection_window"], "n": p["n_stocks"]}
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("key") == key:
            return saved["tickers"]
    import requests

    members = members_on(p["asof"], cfg)
    headers, session = _credentials(), requests.Session()
    rows = []
    for i in range(0, len(members), 50):
        params = {"symbols": ",".join(members[i:i + 50]), "timeframe": "1Day", "start": p["selection_window"][0],
                  "end": p["selection_window"][1], "limit": 10000, "adjustment": "raw", "feed": cfg["data"]["feed"],
                  "asof": p["asof"]}
        while True:
            body = _get(session, MULTI_URL, params, headers)
            for sym, bars in (body.get("bars") or {}).items():
                rows += [{"symbol": sym, "date": b["t"][:10], "c": b["c"], "v": b["v"]} for b in bars]
            if not body.get("next_page_token"):
                break
            params["page_token"] = body["next_page_token"]
            time.sleep(0.32)
        params.pop("page_token", None)
        time.sleep(0.32)
    top = rank_by_dollar_volume(pd.DataFrame(rows), p["n_stocks"])
    log.info(f"Universe: {len(members)} S&P 500 members on {p['asof']}; data for "
             f"{pd.DataFrame(rows)['symbol'].nunique()}; top {len(top)} by median dollar volume kept.")
    path.write_text(json.dumps({"key": key, "tickers": list(top.index),
                                "median_dollar_volume": {k: float(v) for k, v in top.items()}}, indent=1))
    return list(top.index)


# --- Minute bars ----------------------------------------------------------------------
def download_minutes(cfg, tickers):
    """One Parquet file per stock and year, symbols mapped as of the selection date."""
    import requests

    p, d = cfg["cross"], cfg["data"]
    headers, session = _credentials(), requests.Session()
    start, end = pd.Timestamp(p["start"]), pd.Timestamp(d["end"])
    for k, t in enumerate(tickers):
        folder = _dir(cfg) / t
        folder.mkdir(exist_ok=True)
        t0, n = time.time(), 0
        for year in range(start.year, end.year + 1):
            path = folder / f"{year}.parquet"
            y0, y1 = max(start, pd.Timestamp(year, 1, 1)), min(end, pd.Timestamp(year, 12, 31))
            if path.exists():
                continue
            params = {"symbols": t, "timeframe": "1Min", "start": y0.strftime("%Y-%m-%dT00:00:00Z"),
                      "end": (y1 + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z"), "limit": 10000,
                      "adjustment": "all", "feed": d["feed"], "asof": p["asof"], "sort": "asc"}
            rows = []
            while True:
                body = _get(session, MULTI_URL, params, headers)
                for bars in (body.get("bars") or {}).values():
                    rows.extend(bars)
                if not body.get("next_page_token"):
                    break
                params["page_token"] = body["next_page_token"]
                time.sleep(0.32)
            raw = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v", "n", "vw"])
            bars = _regular_session(raw)
            bars.to_parquet(path, index=False)   # an empty file marks a year without data
            n += len(bars)
        log.info(f"  [{k + 1}/{len(tickers)}] {t}: {n:,} new bars ({time.time() - t0:.0f} s)")


# --- Panel ------------------------------------------------------------------------------
@dataclass
class Panel:
    tickers: list
    dates: pd.DatetimeIndex
    L1: np.ndarray        # last valid minute per day (389 or 209)
    avail: np.ndarray     # (stocks x days) bool
    O1: np.ndarray        # (stocks x days x 390) float32, NaN where unavailable
    C1: np.ndarray
    V5: np.ndarray        # (stocks x days x 78) float32
    feed: str = "unknown"

    @property
    def close(self):
        """(stocks x days) closing price."""
        return self.C1[:, np.arange(len(self.dates)), self.L1]

    def daily_returns(self):
        """(stocks x days) close-to-close log returns, NaN across unavailable days."""
        c = self.close.astype(np.float64)
        out = np.full(c.shape, np.nan)
        out[:, 1:] = np.log(c[:, 1:] / c[:, :-1])
        return out


def build_panel(tickers, load, cfg, feed="unknown"):
    """load(ticker, columns=None) -> minute DataFrame. Two passes over the stocks (times
    first, then prices) so that only one stock's minutes are in memory at a time.
    Calendar: days on which at least half of the stocks trade with enough coverage."""
    min_cov = cfg["data"]["min_coverage"]
    counts, last = {}, None
    for t in tickers:
        tt = pd.DatetimeIndex(load(t, columns=["time"])["time"])
        day = pd.Series(tt.normalize())
        counts[t] = day.value_counts()
        ls = pd.Series(tt.hour * 60 + tt.minute - OPEN_MIN).groupby(day).max()
        last = ls if last is None else last.combine(ls, max, fill_value=-1)
    half = last < 240
    expected = pd.Series(np.where(half, HALF_DAY_LAST1 + 1, N1), index=last.index)
    ok = pd.DataFrame({t: counts[t].reindex(last.index).fillna(0) >= min_cov * expected for t in tickers})
    dates = pd.DatetimeIndex(sorted(ok.index[ok.mean(axis=1) >= 0.5]))
    ok = ok.reindex(dates)
    L1 = np.where(half.reindex(dates).values, HALF_DAY_LAST1, N1 - 1)
    S, D = len(tickers), len(dates)
    O1 = np.full((S, D, N1), np.nan, dtype=np.float32)
    C1 = np.full((S, D, N1), np.nan, dtype=np.float32)
    V5 = np.zeros((S, D, N5), dtype=np.float32)
    avail = ok.values.T.copy()
    for i, t in enumerate(tickers):
        rows = np.where(avail[i])[0]
        if len(rows) == 0:
            continue
        p = _pivot(load(t), dates, dates)
        o, c, v, _ = _fill_minutes(p["o"][rows], p["c"][rows], p["v"][rows], p["dv"][rows], L1[rows])
        O1[i, rows], C1[i, rows] = o, c
        V5[i, rows] = v.reshape(len(rows), N5, 5).sum(axis=2)
    log.info(f"Panel: {S} stocks x {D} days; available stock-days: {100 * avail.mean():.1f} %")
    return Panel(list(tickers), dates, L1, avail, O1, C1, V5, feed)


def disk_loader(cfg):
    """load(ticker, columns) reading the cached Parquet files of one stock."""
    start, end = pd.Timestamp(cfg["cross"]["start"]), pd.Timestamp(cfg["data"]["end"]) + pd.Timedelta(days=1)

    def load(t, columns=None):
        files = sorted((_dir(cfg) / t).glob("*.parquet"))
        parts = [x for x in (pd.read_parquet(f, columns=columns) for f in files) if len(x)]
        if not parts:
            return pd.DataFrame(columns=columns or ["time", "o", "h", "l", "c", "v", "vw"])
        df = pd.concat(parts, ignore_index=True)
        return df[(df["time"] >= start) & (df["time"] < end)].sort_values("time").reset_index(drop=True)
    return load


def available_tickers(cfg, tickers):
    load = disk_loader(cfg)
    return [t for t in tickers if len(load(t, columns=["time"]))]


def synthetic_panel(cfg, reversal_phi=0.0, seed=0):
    """Simulated stocks: market factor with stochastic volatility, stock-specific betas
    and volatilities, U-shaped intraday profile, bid-ask bounce. With reversal_phi > 0,
    each stock's minute return partly reverses its return relative to the cross-section
    over the last 30 minutes: a cross-sectional signal shared by every stock."""
    from .synthetic import intraday_profile, trading_days

    p = cfg["cross"]
    rng = np.random.default_rng(seed)
    days, half = trading_days(p["start"], cfg["data"]["end"])
    S, D = p["synthetic_stocks"], len(days)
    L1 = np.where(half, HALF_DAY_LAST1, N1 - 1)
    valid = np.arange(N1)[None, :] <= L1[:, None]
    u = intraday_profile()
    logvol = np.zeros(D)
    for d in range(1, D):
        logvol[d] = 0.98 * logvol[d - 1] + 0.13 * rng.standard_normal()
    mvol = 0.009 * np.exp(logvol - 0.5 * 0.13 ** 2 / (1 - 0.98 ** 2))
    beta = rng.uniform(0.7, 1.4, S)
    ivol = rng.uniform(0.008, 0.02, S)
    tdraw = lambda *shape: (rng.standard_t(5, shape) / np.sqrt(5 / 3)).astype(np.float32)  # noqa: E731
    scale = np.sqrt(0.8 / N1) * u
    f = tdraw(D, N1) * (mvol[:, None] * scale)                                   # market, days x minutes
    r = np.empty((S, D, N1), dtype=np.float32)
    for i in range(S):
        r[i] = beta[i] * f + tdraw(D, N1) * (ivol[i] * scale)[None, :]
    if reversal_phi:
        for m in range(1, N1):
            lo = max(0, m - 30)
            past = r[:, :, lo:m].sum(axis=2)
            rel = past - past.mean(axis=0, keepdims=True)
            r[:, :, m] -= reversal_phi * rel / 30
    r = np.where(valid[None], r, 0.0)
    on = (beta[:, None] * (0.45 * mvol * tdraw(D))[None, :] + 0.45 * ivol[:, None] * tdraw(S, D)).astype(np.float32)
    total = on + r.sum(axis=2)
    close_eff = np.log(50.0) + np.cumsum(total, axis=1)
    open_eff = np.concatenate([np.full((S, 1), np.log(50.0)), close_eff[:, :-1]], axis=1) + on
    path = open_eff[:, :, None] + np.cumsum(r, axis=2)
    start = np.concatenate([open_eff[:, :, None], path[:, :, :-1]], axis=2)
    bounce = lambda: (1 + 0.0001 * rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(S, D, N1)))  # noqa: E731
    C1 = (np.exp(path) * bounce()).astype(np.float32)
    O1 = (np.exp(start) * bounce()).astype(np.float32)
    close = C1[:, np.arange(D), L1]
    after = ~valid[None]
    C1 = np.where(after, close[:, :, None], C1)
    O1 = np.where(after, close[:, :, None], O1)
    V5 = np.broadcast_to((u.reshape(N5, 5) ** 2).sum(axis=1) * 1e5, (S, D, N5)).astype(np.float32).copy()
    V5 = np.where(np.arange(N5)[None, None, :] <= (L1 // 5)[None, :, None], V5, 0.0)
    avail = np.ones((S, D), dtype=bool)
    for i in range(0, S, 7):            # a few stocks "delisted" part-way, as in real data
        avail[i, int(D * rng.uniform(0.5, 0.9)):] = False
    O1 = np.where(avail[:, :, None], O1, np.nan).astype(np.float32)
    C1 = np.where(avail[:, :, None], C1, np.nan).astype(np.float32)
    tickers = [f"S{i + 1:02d}" for i in range(S)]
    return Panel(tickers, days, L1, avail, O1, C1, V5.astype(np.float32), f"synthetic (reversal phi = {reversal_phi})")
