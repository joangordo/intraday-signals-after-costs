"""Causality: anything computed for bar k of day d must not change when every price and
volume after it is replaced by noise. Each test also checks it is not vacuous."""
import numpy as np
import pandas as pd

from intraday import forecast as fcst
from intraday import momentum as mom
from intraday import volatility as vol
from intraday.data import N5

from .conftest import scrambled

DAY, BAR = 300, 30


def test_features_use_only_past_bars(market):
    f1 = fcst.features(market, "SPY")
    f2 = fcst.features(scrambled(market, DAY, BAR), "SPY")
    for name in f1:
        np.testing.assert_array_equal(f1[name][:DAY], f2[name][:DAY], err_msg=f"{name}: earlier days changed")
        np.testing.assert_array_equal(f1[name][DAY, :BAR + 1], f2[name][DAY, :BAR + 1],
                                      err_msg=f"{name} uses bars after the decision bar")
    assert not np.allclose(np.nan_to_num(f1["ret_lag0"][DAY + 1:]), np.nan_to_num(f2["ret_lag0"][DAY + 1:]))


def test_walk_forward_forecasts_never_see_the_future(market, cfg):
    cut = DAY
    a = fcst.walk_forward(market, "SPY", 1, cfg)
    b = fcst.walk_forward(scrambled(market, cut), "SPY", 1, cfg)
    for name in fcst.MODELS:
        np.testing.assert_array_equal(a[name][:cut], b[name][:cut], err_msg=f"{name} forecasts use future data")
        assert not np.allclose(np.nan_to_num(a[name][cut:]), np.nan_to_num(b[name][cut:])), f"{name}: vacuous"


def test_forecast_decision_only_moves_later_positions(market):
    F = np.random.default_rng(0).normal(0, 1e-4, (len(market.dates), N5))
    G = F.copy()
    G[:, BAR + 1:] = -G[:, BAR + 1:]
    for h in (1, 6):
        P, Q = fcst.positions(F, market.L5, h, 0.0, "long_short", 5), fcst.positions(G, market.L5, h, 0.0, "long_short", 5)
        np.testing.assert_array_equal(P[:, :BAR + 2], Q[:, :BAR + 2])  # decision at bar k sets bars k+1.. only
        assert not np.array_equal(P, Q)


def test_momentum_signal_is_known_at_ten(market):
    hh1 = mom.half_hour_returns(market, "SPY")
    hh2 = mom.half_hour_returns(scrambled(market, DAY, 5), "SPY")
    pd.testing.assert_series_equal(hh1["r_first"].iloc[:DAY + 1], hh2["r_first"].iloc[:DAY + 1])
    p1 = mom.positions(hh1["r_first"].values, market.L5, "long_short")
    p2 = mom.positions(hh2["r_first"].values, market.L5, "long_short")
    np.testing.assert_array_equal(p1[:DAY + 1], p2[:DAY + 1])
    assert not np.array_equal(p1[DAY + 1:], p2[DAY + 1:])
    full = market.L5 == 77
    full[0] = False  # no previous close on the first day
    assert np.abs(p1[full, :N5 - 6]).sum() == 0 and np.all(np.abs(p1[full, -6:]) == 1)


def test_har_forecast_of_day_d_uses_data_up_to_d_minus_1(market):
    rv = vol.realized_variance(market)["SPY"]
    rv2 = rv.copy()
    rv2.iloc[DAY:] *= np.random.default_rng(2).uniform(0.5, 2.0, len(rv) - DAY)
    f1, f2 = vol.wf_har(rv, 100, 21), vol.wf_har(rv2, 100, 21)
    pd.testing.assert_series_equal(f1.iloc[:DAY + 1], f2.iloc[:DAY + 1])
    assert not np.allclose(f1.iloc[DAY + 1:], f2.iloc[DAY + 1:])
