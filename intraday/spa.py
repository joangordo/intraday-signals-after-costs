"""Data-snooping-robust test of the best of many rules: Hansen's (2005) SPA test.

Searching thousands of rules always finds one that "worked". The question is
whether the best rule is better than what the best of that many useless rules
would look like. H0: no rule has a positive expected daily return (cash = 0).
The test resamples days with the stationary bootstrap (Politis & Romano, 1994)
and compares the best studentised mean with its bootstrap distribution under H0.
Three p-values: 'consistent' (Hansen's recommended one), 'lower' and 'upper'
(the latter is White's 2000 Reality Check, studentised).

Bootstrap means are computed as (resampling counts) @ (returns), a single
matrix product, so 14,400 rules x 1,000 resamples take seconds. The test suite
checks the p-values against the implementation in the `arch` package.
"""
import numpy as np


def stationary_counts(T, reps, block, rng):
    """(reps x T) matrix: how many times each day appears in each resample."""
    idx = np.empty((reps, T), dtype=np.int64)
    idx[:, 0] = rng.integers(0, T, reps)
    restart = rng.random((reps, T)) < 1.0 / block
    fresh = rng.integers(0, T, (reps, T))
    for t in range(1, T):
        idx[:, t] = np.where(restart[:, t], fresh[:, t], (idx[:, t - 1] + 1) % T)
    counts = np.zeros((reps, T), dtype=np.float32)
    rows = np.repeat(np.arange(reps), T)
    np.add.at(counts, (rows, idx.ravel()), 1.0)
    return counts


def spa_test(returns, reps=1000, block=10, seed=0, chunk=250):
    """returns: (days x rules) daily returns relative to the benchmark (cash).
    Each bootstrap mean is studentised with the standard error of its own resample,
    as in the observed statistic (the same choice as the `arch` package).
    Returns dict with the three p-values and the index of the best rule."""
    x = np.asarray(returns, dtype=np.float32)
    T, K = x.shape
    rng = np.random.default_rng(seed)
    mean = x.mean(axis=0).astype(np.float64)
    var = x.astype(np.float64).var(axis=0, ddof=1)
    se = np.sqrt(var / T)
    usable = se > 0
    se = np.where(usable, se, np.inf)
    stat = np.where(usable, mean / se, -np.inf)
    t_obs = float(np.max(stat))   # not floored at 0, as in `arch`: if every rule loses, p is close to 1
    valid = mean >= -se * np.sqrt(2 * np.log(np.log(T)))          # Hansen's consistent selection
    centres = {"lower": np.minimum(mean, 0.0), "consistent": np.where(valid, 0.0, mean), "upper": np.zeros(K)}
    t_boot = {name: np.empty(reps) for name in centres}
    x2 = x * x
    for start in range(0, reps, chunk):
        n = min(chunk, reps - start)
        counts = stationary_counts(T, n, block, rng)
        m_star = (counts @ x).astype(np.float64) / T
        v_star = ((counts @ x2).astype(np.float64) / T - m_star ** 2) * T / (T - 1)
        se_star = np.sqrt(np.maximum(v_star, 0.0) / T)
        se_star = np.where((se_star > 0) & usable, se_star, np.inf)
        for name, mu in centres.items():
            z = (m_star - mean + mu) / se_star
            t_boot[name][start:start + n] = z.max(axis=1)
    out = {"best": int(np.argmax(stat)), "t_stat": t_obs, "n_rules": K, "n_days": T}
    for name in centres:
        out[f"p_{name}"] = float(np.mean(t_boot[name] > t_obs))
    return out
