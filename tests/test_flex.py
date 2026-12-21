"""Part 2: the rule grid, the SPA test and the learned policy."""
import numpy as np
import pytest

from intraday import engine, grid, policy
from intraday.spa import spa_test

from .conftest import scrambled

DAY = 300


@pytest.fixture(scope="module")
def paths_spy(market):
    return grid.paths(market.assets["SPY"], market.L1)


@pytest.mark.parametrize("L,h", [(1, 1), (5, 3), (7, 23), (30, 60), (120, 120)])
def test_vectorised_rules_match_the_engine(market, paths_spy, L, h):
    """The fast block computation and the minute-by-minute engine agree."""
    p, oext = paths_spy
    a = market.assets["SPY"]
    sign, ret = grid.blocks(p, oext, market.L1, L, h)
    for v, (g, tr) in grid.rule_daily(sign, ret).items():
        P = grid.rule_positions(p, oext, market.L1, L, h, v)
        g_eng, tr_eng = engine.daily(P, a, market.L1, grid="1min")
        np.testing.assert_allclose(tr, tr_eng, err_msg=f"{v}: traded amounts differ")
        np.testing.assert_allclose(g, g_eng, atol=1e-5, err_msg=f"{v}: P&L differs")  # 2nd-order boundary terms


def test_rule_decisions_use_only_the_past(market, paths_spy):
    p, oext = paths_spy
    q, qext = grid.paths(scrambled(market, DAY, 40).assets["SPY"], market.L1)
    for L, h in ((3, 7), (30, 23)):
        P1 = grid.rule_positions(p, oext, market.L1, L, h, grid.VARIANTS[0])
        P2 = grid.rule_positions(q, qext, market.L1, L, h, grid.VARIANTS[0])
        np.testing.assert_array_equal(P1[:DAY], P2[:DAY])
        # at 5-minute bar 40 the last scrambled-free close is minute 204; positions up to minute 205 are fixed
        np.testing.assert_array_equal(P1[DAY, :206], P2[DAY, :206])
        assert not np.array_equal(P1[DAY + 1:], P2[DAY + 1:])


def test_spa_matches_the_arch_implementation():
    from arch.bootstrap import SPA

    rng = np.random.default_rng(0)
    x = rng.normal(0, 1e-3, (1500, 300))
    x[:, :5] += 1.2e-4          # a few weakly better rules
    ours = spa_test(x, reps=2000, block=10, seed=1)
    ref = SPA(np.zeros(len(x)), -x, block_size=10, reps=2000, bootstrap="stationary", seed=2)
    ref.compute()
    for name in ("consistent", "upper"):
        assert abs(ours[f"p_{name}"] - ref.pvalues[name]) < 0.06, name


def test_spa_separates_luck_from_a_real_edge():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 1e-3, (1500, 2000))
    best_noise = noise.mean(axis=0).argmax()
    null = spa_test(noise, reps=500, seed=0)
    assert null["best"] == best_noise and null["p_consistent"] > 0.1   # the luckiest of 2,000 is not "significant"
    real = noise.copy()
    real[:, 7] += 2.5e-4                                                 # one genuinely profitable rule
    alt = spa_test(real, reps=500, seed=0)
    assert alt["best"] == 7 and alt["p_consistent"] < 0.01


def test_grid_and_spa_find_a_planted_trend(cfg):
    from intraday.data import build_market
    from intraday.synthetic import simulate

    for phi, expect in ((0.3, True), (0.0, False)):
        mins, _, _ = simulate(["SPY", "TLT", "GLD"], "2019-01-01", "2020-06-30", seed=5, trend_phi=phi)
        m = build_market(mins, cfg)
        c = {**cfg, "flex": {**cfg["flex"], "lookbacks": [1, 3, 5, 10, 30], "holdings": [1, 3, 5, 10, 30]}}
        net, rules, _ = grid.run_grid(m, "SPY", c, {"all": (1, len(m.dates))})
        res = spa_test(net[grid.VARIANTS[0]][:, 1:].T, reps=300, seed=0)
        assert (res["p_consistent"] < 0.05) == expect, (phi, res)


def test_policy_holds_for_as_long_as_the_forecast_says(market):
    """With perfect foresight the policy is profitable and holding times vary;
    with zero forecasts it never trades."""
    a, L1 = market.assets["SPY"], market.L1
    horizons = [1, 3, 10, 30]
    perfect = np.stack([policy.targets(a, L1, h) for h in horizons]).astype(np.float32)
    P = policy.simulate(perfect, L1, horizons, 0.0, 0.0, "long_short", 1.0, 15)
    g, tr = engine.daily(P, a, L1, grid="1min")
    assert (g - 1e-4 * tr).mean() > 0
    held = engine.trades(P, a, L1, grid="1min")["bars"]
    assert held.nunique() > 10 and held.max() > 30
    zero = np.zeros_like(perfect)
    assert not np.any(policy.simulate(zero, L1, horizons, 0.0, 0.0, "long_short", 1.0, 15))


def test_policy_and_features_use_only_the_past(market, cfg):
    f1 = policy.minute_features(market, "SPY")
    f2 = policy.minute_features(scrambled(market, DAY, 40), "SPY")
    for name in f1:
        np.testing.assert_array_equal(f1[name][:DAY], f2[name][:DAY], err_msg=name)
        np.testing.assert_array_equal(f1[name][DAY, :205], f2[name][DAY, :205], err_msg=name)
    F = np.random.default_rng(0).normal(0, 3e-4, (3, len(market.dates), 390)).astype(np.float32)
    G = F.copy()
    G[:, :, 200:] *= -1
    P1 = policy.simulate(F, market.L1, [1, 5, 15], 0.0, 0.0, "long_short", 1.0, 15)
    P2 = policy.simulate(G, market.L1, [1, 5, 15], 0.0, 0.0, "long_short", 1.0, 15)
    np.testing.assert_array_equal(P1[:, :201], P2[:, :201])   # decision at minute m sets minute m+1
