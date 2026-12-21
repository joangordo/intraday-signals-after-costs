import copy

import numpy as np
import pytest

from intraday.config import load_config
from intraday.data import build_market
from intraday.synthetic import simulate

TICKERS = ["SPY", "TLT", "GLD"]


def make_market(cfg, start="2019-01-01", end="2020-12-31", beta=0.0, seed=3):
    minutes, _, _ = simulate(TICKERS, start, end, momentum_beta=beta, seed=seed)
    return build_market(minutes, cfg)


@pytest.fixture(scope="session")
def cfg():
    return load_config(synthetic=True, overrides={
        "data": {"tickers": TICKERS},
        "models": {"forecast_start": "2019-07-01", "refit_months": 3, "gbm_iterations": 20, "max_train_rows": 20000},
        "stats": {"placebo_draws": 100, "bootstrap_reps": 200}})


@pytest.fixture(scope="session")
def market(cfg):
    return make_market(cfg)


def scrambled(mkt, day, bar5=None, seed=1):
    """Copy of the market with every price and volume after (day, bar5) replaced by noise.
    bar5=None scrambles from the start of `day`."""
    rng = np.random.default_rng(seed)
    out = copy.deepcopy(mkt)
    for a in out.assets.values():
        for name, n_per_bar in (("O5", 1), ("C5", 1), ("V5", 1), ("DV5", 1), ("O1", 5), ("C1", 5)):
            x = getattr(a, name)
            first = 0 if bar5 is None else (bar5 + 1) * n_per_bar
            noise = rng.uniform(0.8, 1.25, x.shape)
            x[day, first:] *= noise[day, first:]
            x[day + 1:] *= noise[day + 1:]
        closes = a.C5[np.arange(len(out.dates)), out.L5]
        a.prev_close[day + 1:] = closes[day:-1]
    return out
