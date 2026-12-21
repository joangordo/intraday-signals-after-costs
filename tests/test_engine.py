"""Backtest accounting on hand-checkable examples."""
import numpy as np

from intraday import engine
from intraday.data import Asset, N5


def one_day(prices_open, prices_close, L5=77):
    O = np.full((1, N5), prices_close[-1], float)
    C = np.full((1, N5), prices_close[-1], float)
    O[0, :len(prices_open)], C[0, :len(prices_close)] = prices_open, prices_close
    a = Asset(None, None, O, C, np.ones((1, N5)), np.ones((1, N5)), np.array([100.0]))
    return a, np.array([L5])


def test_entry_continuation_exit_and_gaps():
    # bar:          0      1      2      3      4
    a, L = one_day([100, 101, 102, 103, 105], [101, 102, 104, 104, 106], L5=4)
    P = np.zeros((1, N5))
    P[0, 1:3] = 1          # long bars 1-2: enter at open(1)=101, exit at open(3)=103
    P[0, 3] = -1           # flip to short at open(3)=103 for bar 3, closed at open(4)=105
    pnl, traded, _ = engine.bar_pnl(P, a, L)
    # constant notional: the long earns open(1)->close(1), close(1)->close(2), close(2)->open(3)
    expected_long = (102 / 101 - 1) + (104 / 102 - 1) + (103 / 104 - 1)
    expected_short = -(104 / 103 - 1) - (105 / 104 - 1)
    assert np.isclose(pnl.sum(), expected_long + expected_short)
    assert traded.sum() == 1 + 2 + 1      # enter, flip, exit
    tr = engine.trades(P, a, L)
    assert list(tr["bars"]) == [2, 1] and list(tr["side"]) == [1, -1]
    np.testing.assert_allclose(tr["gross"], [expected_long, expected_short])


def test_positions_are_closed_at_the_session_close():
    a, L = one_day([100] * 42, list(np.linspace(100, 110, 42)), L5=41)  # half day
    P = np.zeros((1, N5))
    P[0, 36:] = 1          # also "holds" after the close, which must be ignored
    gross, traded = engine.daily(P, a, L)
    C = a.C5[0]
    assert np.isclose(gross[0], (C[36] / a.O5[0, 36] - 1) + np.sum(C[37:42] / C[36:41] - 1))
    assert traded[0] == 2


def test_trades_add_up_to_daily_pnl_and_breakeven_zeroes_profit(market):
    rng = np.random.default_rng(4)
    P = np.sign(rng.normal(size=(len(market.dates), N5))) * (rng.random((len(market.dates), N5)) < 0.3)
    a = market.assets["SPY"]
    gross, traded = engine.daily(P, a, market.L5)
    tr = engine.trades(P, a, market.L5)
    assert np.isclose(tr["gross"].sum(), gross.sum())
    s, _ = engine.summarize(P, a, market.L5, 1.0, 10_000)
    be = s["breakeven_bp"] / 1e4
    assert np.isclose((gross - be * traded).sum(), 0)


def test_placebo_rewards_only_real_information(market):
    a = market.assets["SPY"]
    cheat = np.zeros((len(market.dates), N5))
    cheat[:, 1:] = np.sign(np.log(a.C5[:, 1:] / a.C5[:, :-1]))   # knows each bar's return in advance
    noise = np.sign(np.random.default_rng(5).normal(size=cheat.shape))
    assert engine.placebo_pvalue(cheat, a, market.L5, 0.0, 50, 0) < 0.05
    assert engine.placebo_pvalue(noise, a, market.L5, 0.0, 50, 0) > 0.05
