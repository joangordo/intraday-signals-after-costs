"""Market intraday momentum (Gao, Han, Li & Zhou, 2018).

r_first: previous close -> 10:00 (overnight gap plus the first half-hour).
r_12:    the second-to-last half-hour (15:00 -> 15:30 on a full day).
r_last:  the last half-hour (15:30 -> close), the return to be predicted.
The trading rule has no parameters: at 15:30 take the sign of r_first (long-short)
or go long only if r_first > 0 (long-only), and close at the session's last price.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data import N5


def half_hour_returns(mkt, t):
    a, L = mkt.assets[t], mkt.L5
    rows = np.arange(len(L))
    r_first = np.log(a.C5[:, 5] / a.prev_close)
    r_12 = np.log(a.C5[rows, L - 6] / a.C5[rows, L - 12])
    r_last = np.log(a.C5[rows, L] / a.C5[rows, L - 6])
    return pd.DataFrame({"r_first": r_first, "r_12": r_12, "r_last": r_last}, index=mkt.dates)


def positions(r_first, L5, side):
    """Exposure on the last six 5-minute bars of each session."""
    sig = np.sign(np.nan_to_num(r_first))
    if side == "long_only":
        sig = np.maximum(sig, 0.0)
    k = np.arange(N5)[None, :]
    window = (k >= (L5 - 5)[:, None]) & (k <= L5[:, None])
    return window * sig[:, None]


def predictive_regression(hh, train, evals):
    """OLS of r_last on r_first and r_12 on the training days (HAC standard errors),
    and out-of-sample R^2 against the training mean (Campbell & Thompson, 2008)."""
    a, b = train
    tr = hh.iloc[a:b].dropna()
    rows = []
    for name, cols in (("r_first", ["r_first"]), ("r_first + r_12", ["r_first", "r_12"])):
        X = sm.add_constant(tr[cols])
        fit = sm.OLS(tr["r_last"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        row = {"predictors": name, "beta_r_first": fit.params["r_first"],
               "t_r_first": fit.tvalues["r_first"], "R2_train_%": 100 * fit.rsquared}
        for label, (c, d) in evals.items():
            ev = hh.iloc[c:d].dropna()
            pred = fit.predict(sm.add_constant(ev[cols], has_constant="add"))
            mse_model = np.mean((ev["r_last"] - pred) ** 2)
            mse_mean = np.mean((ev["r_last"] - tr["r_last"].mean()) ** 2)
            row[f"R2_oos_{label}_%"] = 100 * (1 - mse_model / mse_mean)
        rows.append(row)
    return pd.DataFrame(rows).set_index("predictors")
