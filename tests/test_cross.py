"""Part 3: universe, panel, cross-sectional features, ranking portfolio and pooled learning."""
import copy

import numpy as np
import pandas as pd
import pytest

from intraday import panel as pnl
from intraday import xsection as xs
from intraday.config import load_config
from intraday.synthetic import simulate


@pytest.fixture(scope="module")
def xcfg():
    return load_config(synthetic=True, overrides={
        "data": {"end": "2020-12-31"},
        "split": {"train_end": "2019-12-31", "validation_end": "2020-06-30"},
        "cross": {"synthetic_stocks": 12, "start": "2019-01-01", "forecast_start": "2019-10-01", "refit_months": 6,
                  "pooled_sizes": [4, 12], "gbm_iterations": 15, "max_train_rows": 50000, "portfolio_k": 2}})


@pytest.fixture(scope="module")
def xpanel(xcfg):
    return pnl.synthetic_panel(xcfg, 0.0, 3)


def test_universe_ranks_by_median_dollar_volume():
    daily = pd.DataFrame({"symbol": ["A"] * 3 + ["B"] * 3 + ["C"] * 3,
                          "c": [10, 10, 10, 100, 100, 100, 50, 50, 50],
                          "v": [1, 1, 1000, 5, 5, 5, 20, 20, 20]})
    assert list(pnl.rank_by_dollar_volume(daily, 2).index) == ["C", "B"]    # medians: A 10, B 500, C 1000


def test_panel_marks_missing_stock_days(xcfg):
    mins, days, _ = simulate(["SPY", "TLT", "GLD"], "2019-01-01", "2019-06-30", seed=1)
    cut = days[60]
    mins["GLD"] = mins["GLD"][mins["GLD"]["time"] < cut]            # "delisted" after day 60
    panel = pnl.build_panel(list(mins), lambda t, columns=None: mins[t], xcfg)
    g = panel.tickers.index("GLD")
    assert panel.avail[g, :60].all() and not panel.avail[g, 60:].any()
    assert np.isnan(panel.C1[g, 60:]).all() and panel.avail[0].all()
    assert set(np.unique(panel.L1)) <= {389, 209}


def scrambled(panel, day, minute, seed=1):
    rng = np.random.default_rng(seed)
    out = copy.deepcopy(panel)
    for arr in (out.O1, out.C1):
        noise = rng.uniform(0.8, 1.25, arr.shape).astype(np.float32)
        arr[:, day, minute + 1:] *= noise[:, day, minute + 1:]
        arr[:, day + 1:] *= noise[:, day + 1:]
    bar = (minute + 1) // 5
    out.V5[:, day, bar:] *= 3
    out.V5[:, day + 1:] *= 3
    return out


def test_features_use_only_the_past(xpanel, xcfg):
    day = 200
    minute = int(xs.decision_grid(xcfg)[10])
    a = xs.build_rows(xpanel, xcfg)
    b = xs.build_rows(scrambled(xpanel, day, minute), xcfg)
    key = lambda r: pd.MultiIndex.from_arrays([r.stock, r.day, r.slot])  # noqa: E731
    A = pd.DataFrame(a.X, index=key(a), columns=a.names)
    B = pd.DataFrame(b.X, index=key(b), columns=b.names)
    past_a = A[(A.index.get_level_values(1) < day) | ((A.index.get_level_values(1) == day) &
                                                     (a.minutes[A.index.get_level_values(2)] <= minute))]
    pd.testing.assert_frame_equal(past_a, B.loc[past_a.index])
    later = A.index[A.index.get_level_values(1) > day]
    assert not np.allclose(np.nan_to_num(A.loc[later].values), np.nan_to_num(B.loc[later].values))


def test_target_is_relative_to_the_cross_section(xpanel, xcfg):
    r = xs.build_rows(xpanel, xcfg)
    sums = pd.Series(r.rel).groupby([r.day, r.slot]).agg(["mean", "size"])
    full = sums[sums["size"] == sums["size"].max()]
    assert np.allclose(full["mean"], 0, atol=1e-6)


def test_ranking_weights_and_accounting():
    cube = np.array([[[0.3]], [[0.1]], [[-0.2]], [[0.05]], [[np.nan]]], dtype=np.float32)   # 5 stocks, 1 day, 1 slot
    ret = np.array([[[0.01]], [[0.0]], [[-0.02]], [[0.03]], [[0.5]]], dtype=np.float32)
    W = xs.weights(cube, 1, "long_short")
    assert W[0, 0, 0] == 0.5 and W[2, 0, 0] == -0.5 and np.abs(W).sum() == 1.0
    gross, traded = xs.portfolio_daily(W, ret)
    assert np.isclose(gross[0], 0.5 * 0.01 - 0.5 * -0.02) and np.isclose(traded[0], 2.0)   # in and out, both legs
    W_lo = xs.weights(cube, 2, "long_only")
    assert np.isclose(W_lo.sum(), 1.0) and W_lo[0, 0, 0] == 0.5 and W_lo[1, 0, 0] == 0.5
    assert not xs.weights(cube, 3, "long_short").any()          # fewer than 2k stocks with a forecast: no trade


def test_pooled_models_learn_a_shared_signal(xcfg):
    """A cross-sectional reversal planted in every stock is learned; without it, nothing is."""
    for phi, expect in ((0.3, True), (0.0, False)):
        panel = pnl.synthetic_panel(xcfg, phi, 5)
        rows = xs.build_rows(panel, xcfg)
        preds, order, sizes = xs.walk_forward(rows, panel, xcfg)
        days = (int(panel.dates.searchsorted(pd.Timestamp("2020-01-01"))), len(panel.dates))
        lc = xs.learning_curve(rows, preds, order, sizes, days)
        ic, t = lc.loc[("Ridge", "Pooled-12"), "IC_all"], lc.loc[("Ridge", "Pooled-12"), "IC_t_all"]
        assert (t > 3 and ic > 0.02) == expect, (phi, ic, t)
