"""Threshold tuning on validation, out-of-sample test, placebo and robustness windows."""
import numpy as np
import pandas as pd
from beatbh.sharpe_tests import holm, sharpe_tests

from . import engine
from . import forecast as fcst
from . import momentum as mom
from . import volatility as vol
from .data import day_index


def run(P, mkt, t, days, cfg, cost_bp=None, scenarios=True):
    """Statistics of positions P on day positions [a, b)."""
    a, b = days
    sub = mkt.slice(a, b)
    c = cfg["costs"]
    stats_, net = engine.summarize(P[a:b], sub.assets[t], sub.L5,
                                   c["base_bp"] if cost_bp is None else cost_bp, c["capital"],
                                   c["scenarios_bp"] if scenarios else (), sub.dates)
    return stats_, net


def daily_parts(P, mkt, t, days):
    a, b = days
    sub = mkt.slice(a, b)
    gross, traded = engine.daily(P[a:b], sub.assets[t], sub.L5)
    return pd.Series(gross, index=sub.dates), pd.Series(traded, index=sub.dates)


# --- Strategy definitions -------------------------------------------------------
def momentum_strategies(mkt, cfg):
    """{(ticker, 'Momentum', '30 min', side): positions}."""
    out = {}
    for t in mkt.tickers:
        hh = mom.half_hour_returns(mkt, t)
        for side in cfg["momentum"]["sides"]:
            out[(t, "Momentum", "last 30 min", side)] = mom.positions(hh["r_first"].values, mkt.L5, side)
    return out


def model_positions(fc, mkt, cfg, key, multiple):
    t, model, h, side = key
    m = cfg["models"]
    thr = multiple * 2 * cfg["costs"]["base_bp"] / 1e4
    return fcst.positions(fc[(t, h)][model], mkt.L5, h, thr, side, m["first_decision_bar"])


def model_keys(mkt, cfg):
    return [(t, model, h, side) for t in mkt.tickers for h in cfg["models"]["horizons_bars"]
            for model in fcst.MODELS for side in cfg["models"]["sides"]]


def label(key):
    t, model, h, side = key
    horizon = h if isinstance(h, str) else f"{5 * h} min"
    return t, model, horizon, side.replace("_", "-")


# --- Validation -----------------------------------------------------------------
def tune(fc, mkt, cfg, days):
    """Best threshold multiple per model strategy, by validation net Sharpe at base cost.
    Only thresholds with at least `min_trades` validation trades compete (a Sharpe ratio
    from a handful of trades is noise); if none has enough, the lowest threshold is kept."""
    rule, rows = cfg["selection"], []
    for key in model_keys(mkt, cfg):
        runs = [(mult, run(model_positions(fc, mkt, cfg, key, mult), mkt, key[0], days, cfg, scenarios=False)[0])
                for mult in sorted(cfg["models"]["threshold_multiples"])]
        eligible = [r for r in runs if r[1]["trades"] >= rule["min_trades"]] or runs[:1]
        mult, s = max(eligible, key=lambda r: np.nan_to_num(r[1]["sharpe"], nan=-99))
        deployable = (np.nan_to_num(s["sharpe"], nan=-99) >= rule["min_sharpe"]) and s["trades"] >= rule["min_trades"]
        rows.append({"key": key, "multiple": mult, **s, "deployable": deployable})
    return pd.DataFrame(rows)


# --- Test -----------------------------------------------------------------------
def test_table(strategies, mkt, cfg, days, placebo=True):
    """strategies: {key: positions}. One row per strategy at base cost, with cost
    scenarios, break-even cost, HAC and placebo p-values, Holm-adjusted HAC p-values."""
    rows, nets = [], {}
    a, b = days
    sub = mkt.slice(a, b)
    for i, (key, P) in enumerate(strategies.items()):
        s, net = run(P, mkt, key[0], days, cfg)
        if placebo:
            s["p_placebo"] = engine.placebo_pvalue(P[a:b], sub.assets[key[0]], sub.L5, cfg["costs"]["base_bp"],
                                                   cfg["stats"]["placebo_draws"], cfg["seed"] + i)
        rows.append(dict(zip(["asset", "model", "horizon", "side"], label(key)), **s))
        nets[label(key)] = net
    df = pd.DataFrame(rows).set_index(["asset", "model", "horizon", "side"])
    df.insert(df.columns.get_loc("p_hac") + 1, "p_hac_holm", holm(df["p_hac"].values))
    return df, nets


def momentum_by_year(mkt, cfg):
    """Parameter-free rule on every calendar year (the paper's sample ends in 2013)."""
    rows = []
    years = mkt.dates.year
    for key, P in momentum_strategies(mkt, cfg).items():
        if key[3] != "long_short":
            continue
        for y in np.unique(years):
            a, b = int(np.argmax(years == y)), int(len(years) - np.argmax(years[::-1] == y))
            a = max(a, 1)
            s, _ = run(P, mkt, key[0], (a, b), cfg)
            rows.append({"asset": key[0], "year": y, "sharpe@0bp": s["sharpe@0bp"],
                         "sharpe_base": s["sharpe"], "avg_gross_bp": s["avg_gross_bp"]})
    return pd.DataFrame(rows)


# --- Robustness -------------------------------------------------------------------
def window_days(dates, window):
    vs, ve, te = window
    return (day_index(dates, vs, "left"), day_index(dates, ve)), (day_index(dates, ve), day_index(dates, te))


def robustness(fc, mkt, rv_fc, rf, cfg):
    """Re-tune on each window's validation years, test on the following years, and
    stitch the test periods. Families are equal-weight averages over tickers."""
    fam_gross, fam_traded, labels = {}, {}, []
    vol_rets, selections = [], []
    base = cfg["costs"]["base_bp"] / 1e4
    for window in cfg["robustness"]["windows"]:
        val, test = window_days(mkt.dates, window)
        name = f"{mkt.dates[test[0]].year}-{mkt.dates[test[1] - 1].year}"
        labels.append(name)
        tuned = tune(fc, mkt, cfg, val).set_index("key")["multiple"]
        strategies = {k: model_positions(fc, mkt, cfg, k, tuned[k]) for k in model_keys(mkt, cfg)}
        strategies.update(momentum_strategies(mkt, cfg))
        for key, P in strategies.items():
            fam = (key[1], label(key)[2], label(key)[3])
            g, tr = daily_parts(P, mkt, key[0], test)
            fam_gross.setdefault(fam, {}).setdefault(name, []).append(g)
            fam_traded.setdefault(fam, {}).setdefault(name, []).append(tr)
        factors = {m: vol.tune_factor(mkt, rv_fc, rf, cfg, val, m) for m in ("HAR", "GARCH")}
        rets, _ = vol.portfolio_returns(mkt, rv_fc, rf, cfg, test, factors)
        vol_rets.append(rets)
        selections.append({"window": name, **{f"{m} factor ({t})": f for m, d in factors.items() for t, f in d.items()}})

    rows, stitched_net = [], {}
    for fam in fam_gross:
        row = dict(zip(["model", "horizon", "side"], fam))
        all_g, all_t = [], []
        for name in labels:
            g = pd.concat(fam_gross[fam][name], axis=1).mean(axis=1)
            tr = pd.concat(fam_traded[fam][name], axis=1).mean(axis=1)
            net = g - base * tr
            row[name] = np.sqrt(252) * net.mean() / net.std(ddof=1) if net.std() > 0 else np.nan
            all_g.append(g)
            all_t.append(tr)
        g, tr = pd.concat(all_g), pd.concat(all_t)
        net = g - base * tr
        stitched_net[fam] = net
        row["stitched"] = np.sqrt(252) * net.mean() / net.std(ddof=1) if net.std() > 0 else np.nan
        row["breakeven_bp"] = 1e4 * g.sum() / tr.sum() if tr.sum() > 0 else np.nan
        row["p_hac"] = engine.hac_mean_test(net.values)
        rows.append(row)
    table = pd.DataFrame(rows).set_index(["model", "horizon", "side"])
    table["p_hac_holm"] = holm(table["p_hac"].values)

    vr = pd.concat(vol_rets).sort_index()
    rf_s = rf.reindex(vr.index).values
    vol_table = pd.DataFrame({name: vr.loc[r.index].sub(rf.reindex(r.index).values, axis=0)
                              .apply(lambda x: np.sqrt(252) * x.mean() / x.std(ddof=1))
                              for name, r in zip(labels, vol_rets)})
    vol_table["stitched"] = vr.sub(rf_s, axis=0).apply(lambda x: np.sqrt(252) * x.mean() / x.std(ddof=1))
    vol_tests = sharpe_tests(vr, rf_s, cfg)
    return {"families": table, "vol": vol_table, "vol_tests": vol_tests, "vol_returns": vr,
            "vol_factors": pd.DataFrame(selections).set_index("window"), "windows": labels,
            "stitched_net": stitched_net}
