"""Statistical building blocks."""
import numpy as np
import pandas as pd

from intraday import volatility as vol
from intraday.engine import hac_mean_test
from intraday.facts import variance_ratio


def test_variance_ratio_detects_dependence_but_not_noise():
    r = np.random.default_rng(0).standard_t(5, 100_000)
    assert variance_ratio(r, 5)[2] > 0.01
    x = r.copy()
    x[1:] += 0.1 * r[:-1]
    assert variance_ratio(x, 5)[0] > 1.1 and variance_ratio(x, 5)[2] < 1e-6


def test_har_recovers_a_har_process():
    rng = np.random.default_rng(1)
    n, rv = 4000, np.full(4000, 1e-4)
    for t in range(22, n):
        rv[t] = 1e-5 + 0.4 * rv[t - 1] + 0.3 * rv[t - 5:t].mean() + 0.2 * rv[t - 22:t].mean()
        rv[t] *= rng.lognormal(-0.02, 0.2)
    s = pd.Series(rv)
    fc = vol.wf_har(s, 1000, 250)
    truth = 1e-5 + 0.4 * s.shift(1) + 0.3 * s.shift(1).rolling(5).mean() + 0.2 * s.shift(1).rolling(22).mean()
    assert np.corrcoef(fc.iloc[1000:], truth.iloc[1000:])[0, 1] > 0.99


def test_qlike_is_minimised_by_the_true_variance():
    proxy = np.random.default_rng(2).chisquare(1, 50_000)  # unbiased proxy of variance 1
    losses = {f: vol.qlike(proxy, np.full_like(proxy, f)).mean() for f in (0.7, 1.0, 1.4)}
    assert min(losses, key=losses.get) == 1.0


def test_dm_and_hac_signs():
    rng = np.random.default_rng(3)
    good, bad = rng.normal(1, 0.5, 2000), rng.normal(1.2, 0.5, 2000)
    dm, p = vol.dm_loss(good, bad)
    assert dm < 0 and p < 0.01
    assert hac_mean_test(rng.normal(0, 1, 3000)) > 0.01
    assert hac_mean_test(rng.normal(0.2, 1, 3000)) < 1e-4
