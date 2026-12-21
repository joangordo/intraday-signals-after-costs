"""Minute bars (Alpaca, cached), the session grid, daily returns and the T-bill rate.

All prices are kept on a fixed grid of regular-session slots, New York time:
* 1-minute slots 0..389 (09:30-15:59), the bar labelled by its start time;
* 5-minute slots 0..77, bar k covering [09:30 + 5k, 09:35 + 5k).
Half days (13:00 close) end at 1-minute slot 209 and 5-minute slot 41; slots after
the close are padded with the closing price, so they carry zero return.
"""
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT

log = logging.getLogger("intraday")

ALPACA_URL = "https://data.alpaca.markets/v2/stocks/{symbol}/bars"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
OPEN_MIN, N1, N5 = 9 * 60 + 30, 390, 78
HALF_DAY_LAST1, HALF_DAY_LAST5 = 209, 41


# --- Download -----------------------------------------------------------------
def cache_dir(cfg):
    sub = "synthetic" if cfg.get("synthetic") else "alpaca"
    path = ROOT / cfg["data"]["cache_dir"] / sub
    path.mkdir(parents=True, exist_ok=True)
    return path


def _credentials():
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    key, secret = os.getenv("ALPACA_API_KEY_ID"), os.getenv("ALPACA_API_SECRET_KEY")
    if not key or not secret:
        raise RuntimeError("Alpaca keys not found. Copy .env.example to .env and fill in "
                           "ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY, or run with --synthetic.")
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def _regular_session(df):
    """Keep 09:30-15:59 New York time; store naive New York timestamps."""
    t = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    minutes = t.dt.hour * 60 + t.dt.minute
    keep = (minutes >= OPEN_MIN) & (minutes < OPEN_MIN + N1)
    out = df.loc[keep, ["o", "h", "l", "c", "v", "vw"]].astype("float64")
    out.insert(0, "time", t[keep].values)
    return out.reset_index(drop=True)


def _download_range(session, symbol, start, end, feed, headers):
    params = {"timeframe": "1Min", "start": start, "end": end, "limit": 10000,
              "adjustment": "all", "feed": feed, "sort": "asc"}
    rows, failures = [], 0
    while True:
        resp = session.get(ALPACA_URL.format(symbol=symbol), params=params, headers=headers, timeout=60)
        if resp.status_code == 429 or resp.status_code >= 500:
            failures += 1
            if failures > 5:
                resp.raise_for_status()
            time.sleep(5 * failures)
            continue
        if resp.status_code in (401, 403) and feed != "iex" and "subscription" in resp.text.lower():
            raise PermissionError(resp.text)
        resp.raise_for_status()
        body = resp.json()
        rows.extend(body.get("bars") or [])
        token = body.get("next_page_token")
        if not token:
            break
        params["page_token"] = token
        time.sleep(0.32)  # free plan: 200 requests per minute
    return pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v", "n", "vw"])


def download_alpaca(cfg):
    """One Parquet file per ticker and year; finished years are never downloaded again."""
    import requests

    d = cfg["data"]
    headers, feed = _credentials(), d["feed"]
    meta_path = cache_dir(cfg) / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    feed = meta.get("feed", feed)
    start, end = pd.Timestamp(d["start"]), pd.Timestamp(d["end"])
    session = requests.Session()
    for ticker in d["tickers"]:
        folder = cache_dir(cfg) / ticker
        folder.mkdir(exist_ok=True)
        for year in range(start.year, end.year + 1):
            path = folder / f"{year}.parquet"
            y0, y1 = max(start, pd.Timestamp(year, 1, 1)), min(end, pd.Timestamp(year, 12, 31))
            if path.exists() and pd.read_parquet(path, columns=["time"])["time"].max() >= y1 - pd.Timedelta(days=5):
                continue
            t0 = time.time()
            rng = (y0.strftime("%Y-%m-%dT00:00:00Z"), (y1 + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z"))
            try:
                raw = _download_range(session, ticker, *rng, feed, headers)
            except PermissionError:
                log.info("  The SIP feed was refused; falling back to IEX (thinner, noisier bars).")
                feed = "iex"
                raw = _download_range(session, ticker, *rng, feed, headers)
            bars = _regular_session(raw)
            bars.to_parquet(path, index=False)
            log.info(f"  {ticker} {year}: {len(bars):,} bars ({time.time() - t0:.0f} s)")
    meta["feed"] = feed
    meta_path.write_text(json.dumps(meta))
    return feed


def load_minutes(cfg):
    """dict ticker -> DataFrame(time, o, h, l, c, v, vw) of regular-session minute bars."""
    d = cfg["data"]
    start, end = pd.Timestamp(d["start"]), pd.Timestamp(d["end"]) + pd.Timedelta(days=1)
    out = {}
    for ticker in d["tickers"]:
        files = sorted((cache_dir(cfg) / ticker).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No minute data for {ticker} in {cache_dir(cfg)}")
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        out[ticker] = df[(df["time"] >= start) & (df["time"] < end)].sort_values("time").reset_index(drop=True)
    return out


# --- Session grid -------------------------------------------------------------
@dataclass
class Asset:
    O1: np.ndarray   # (D, 390) 1-minute open
    C1: np.ndarray   # (D, 390) 1-minute close
    O5: np.ndarray   # (D, 78) 5-minute open
    C5: np.ndarray   # (D, 78) 5-minute close
    V5: np.ndarray   # (D, 78) 5-minute volume
    DV5: np.ndarray  # (D, 78) 5-minute dollar volume (VWAP x volume)
    prev_close: np.ndarray  # (D,) previous session's closing price


@dataclass
class Market:
    dates: pd.DatetimeIndex
    L1: np.ndarray   # last valid 1-minute slot per day (389 or 209)
    L5: np.ndarray   # last valid 5-minute slot per day (77 or 41)
    assets: dict = field(default_factory=dict)
    feed: str = "unknown"

    @property
    def tickers(self):
        return list(self.assets)

    def close(self, t):
        """Official-close proxy: last 5-minute close of each day."""
        a = self.assets[t]
        return a.C5[np.arange(len(self.dates)), self.L5]

    def daily_returns(self):
        """Close-to-close log returns in % (first day NaN)."""
        return pd.DataFrame({t: 100 * np.log(self.close(t) / self.assets[t].prev_close)
                             for t in self.tickers}, index=self.dates)

    def overnight(self, t):
        a = self.assets[t]
        return np.log(a.O5[:, 0] / a.prev_close)

    def slice(self, start, stop):
        """Sub-market on day positions [start, stop) (prev_close kept)."""
        sl = slice(start, stop)
        assets = {t: Asset(*(getattr(a, f)[sl] for f in ("O1", "C1", "O5", "C5", "V5", "DV5", "prev_close")))
                  for t, a in self.assets.items()}
        return Market(self.dates[sl], self.L1[sl], self.L5[sl], assets, self.feed)


def _pivot(df, dates, day_pos):
    """Scatter minute bars onto (D, 390) arrays of open, close, volume, dollar volume."""
    D = len(dates)
    t = pd.DatetimeIndex(df["time"])
    d = day_pos.get_indexer(t.normalize())
    s = (t.hour * 60 + t.minute - OPEN_MIN).values
    ok = d >= 0
    out = {}
    for name, col in (("o", "o"), ("c", "c"), ("v", "v")):
        arr = np.full((D, N1), np.nan)
        arr[d[ok], s[ok]] = df[col].values[ok]
        out[name] = arr
    vw = df["vw"].fillna(df["c"]).values
    dv = np.full((D, N1), np.nan)
    dv[d[ok], s[ok]] = (vw * df["v"].values)[ok]
    out["dv"] = dv
    return out


def _fill_minutes(o, c, v, dv, L1):
    """Minutes without trades: open = close = last price, volume 0. Leading gaps use the
    first traded open of the day. After the close, prices are padded with the close."""
    c = pd.DataFrame(c).ffill(axis=1).values
    first_open = pd.DataFrame(o).bfill(axis=1).values[:, 0]
    lead = np.isnan(c)
    c = np.where(lead, first_open[:, None], c)
    prev_c = np.concatenate([first_open[:, None], c[:, :-1]], axis=1)
    o = np.where(np.isnan(o), prev_c, o)
    v, dv = np.nan_to_num(v), np.nan_to_num(dv)
    after = np.arange(N1)[None, :] > L1[:, None]
    close = c[np.arange(len(c)), L1]
    o = np.where(after, close[:, None], o)
    c = np.where(after, close[:, None], c)
    v, dv = np.where(after, 0.0, v), np.where(after, 0.0, dv)
    return o, c, v, dv


def build_market(minutes, cfg, feed="unknown"):
    """Align every ticker on the trading days they all cover, and build the grids."""
    min_cov = cfg["data"]["min_coverage"]
    per_day, last_slot = {}, None
    for t, df in minutes.items():
        tt = pd.DatetimeIndex(df["time"])
        days = pd.Series(tt.normalize())
        slot = pd.Series(tt.hour * 60 + tt.minute - OPEN_MIN)
        per_day[t] = days.value_counts()
        ls = slot.groupby(days).max()
        last_slot = ls if last_slot is None else last_slot.combine(ls, max, fill_value=-1)
    half = last_slot < 240                       # nothing after 13:30 -> 13:00 close
    expected = np.where(half, HALF_DAY_LAST1 + 1, N1)
    expected = pd.Series(expected, index=last_slot.index)
    ok = pd.Series(True, index=last_slot.index)
    for t, counts in per_day.items():
        ok &= counts.reindex(ok.index).fillna(0) >= min_cov * expected
    dates = pd.DatetimeIndex(sorted(ok.index[ok]))
    L1 = np.where(half.reindex(dates).values, HALF_DAY_LAST1, N1 - 1)
    L5 = np.where(L1 == HALF_DAY_LAST1, HALF_DAY_LAST5, N5 - 1)

    mkt = Market(dates, L1, L5, feed=feed)
    for t, df in minutes.items():
        p = _pivot(df, dates, dates)
        o1, c1, v1, dv1 = _fill_minutes(p["o"], p["c"], p["v"], p["dv"], L1)
        O5, C5 = o1[:, 0::5], c1[:, 4::5]
        V5 = v1.reshape(len(dates), N5, 5).sum(axis=2)
        DV5 = dv1.reshape(len(dates), N5, 5).sum(axis=2)
        close = C5[np.arange(len(dates)), L5]
        prev_close = np.r_[np.nan, close[:-1]]
        mkt.assets[t] = Asset(o1, c1, O5, C5, V5, DV5, prev_close)
    n_half = int((L1 == HALF_DAY_LAST1).sum())
    log.info(f"{len(dates)} trading days on the grid ({n_half} half days); "
             f"{len(last_slot) - len(dates)} days dropped for low coverage")
    return mkt


def day_index(dates, date, side="right"):
    return int(dates.searchsorted(pd.Timestamp(date), side=side))


def split_days(dates, cfg):
    s = cfg["split"]
    i_val, i_test = day_index(dates, s["train_end"]), day_index(dates, s["validation_end"])
    return {"train": (1, i_val), "validation": (i_val, i_test), "test": (i_test, len(dates))}


# --- Risk-free rate -----------------------------------------------------------
def load_risk_free(cfg, dates):
    """Daily return of cash (decimal) from the 3-month T-bill rate (FRED DTB3).
    Falls back to 0 % with a warning when FRED cannot be reached."""
    path = ROOT / cfg["data"]["cache_dir"] / "risk_free_dtb3.csv"
    zero = pd.Series(0.0, index=dates)
    if cfg.get("synthetic"):
        return pd.Series(0.02 / 252, index=dates)
    try:
        if not path.exists() or pd.read_csv(path, index_col=0, parse_dates=True).index.max() < dates[-1] - pd.Timedelta(days=10):
            raw = pd.read_csv(FRED_URL)
            raw.to_csv(path, index=False)
        raw = pd.read_csv(path)
        rate = pd.to_numeric(raw.iloc[:, 1], errors="coerce")
        rate.index = pd.to_datetime(raw.iloc[:, 0])
    except Exception as exc:
        log.info(f"WARNING: T-bill rate not available ({exc}). Cash earns 0 %.")
        return zero
    rate = rate.reindex(rate.index.union(dates)).ffill().reindex(dates).bfill()
    return rate / 100 / 252
