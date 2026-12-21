"""The study can find an effect when one exists: plant intraday momentum in simulated data."""
from intraday import momentum as mom
from intraday import study
from intraday.engine import hac_mean_test

from .conftest import make_market


def gross_daily(mkt, cfg):
    hh = mom.half_hour_returns(mkt, "SPY")
    P = mom.positions(hh["r_first"].values, mkt.L5, "long_short")
    g, _ = study.daily_parts(P, mkt, "SPY", (1, len(mkt.dates)))
    return g.values


def test_planted_momentum_is_detected(cfg):
    g = gross_daily(make_market(cfg, "2017-01-01", "2020-12-31", beta=0.3, seed=11), cfg)
    assert g.mean() > 0 and hac_mean_test(g) < 0.01


def test_no_momentum_no_detection(cfg):
    g = gross_daily(make_market(cfg, "2017-01-01", "2020-12-31", beta=0.0, seed=11), cfg)
    assert hac_mean_test(g) > 0.05
