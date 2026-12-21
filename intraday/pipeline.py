"""Entry point: python -m intraday [--synthetic] [--quick] [--no-robustness] [--config FILE]."""
import argparse
import time
import warnings
from datetime import date

import numpy as np
import pandas as pd
from beatbh.sharpe_tests import sharpe_tests
from beatbh.strategies import basic_metrics

from . import facts, plots
from . import forecast as fcst
from . import momentum as mom
from . import study
from . import volatility as vol
from .config import ROOT, load_config
from .data import build_market, download_alpaca, load_minutes, load_risk_free, split_days
from .report import Reporter, inject_readme, md_table
from .synthetic import write_synthetic

TRADER_COLS = ["trades", "trades_per_day", "avg_holding_min", "win_rate_%", "avg_gross_bp", "avg_net_bp",
               "breakeven_bp", "profit_usd", "sharpe"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Do intraday trading signals survive transaction costs?")
    parser.add_argument("--config", help="alternative YAML configuration file")
    parser.add_argument("--synthetic", action="store_true", help="simulated minute data (no API key needed)")
    parser.add_argument("--inject-momentum", type=float, default=0.0,
                        help="with --synthetic: plant an intraday momentum effect of this size")
    parser.add_argument("--quick", action="store_true", help="coarser settings for a fast check")
    parser.add_argument("--no-robustness", action="store_true", help="skip the multi-window analysis")
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")  # estimation routines emit many harmless warnings
    cfg = load_config(args.config, quick=args.quick, synthetic=args.synthetic)
    out_dir = ROOT / cfg["output_dir"]
    rep, t0 = Reporter(out_dir), time.time()
    figs, c = rep.fig_dir, cfg["costs"]
    if cfg["synthetic"] or cfg["quick"]:
        rep.text("SYNTHETIC AND/OR QUICK RUN: results are not published to the README.")

    rep.section("1. DATA")
    if cfg["synthetic"]:
        write_synthetic(cfg, momentum_beta=args.inject_momentum)
        feed = f"synthetic (momentum beta = {args.inject_momentum})"
    else:
        feed = download_alpaca(cfg)
    mkt = build_market(load_minutes(cfg), cfg, feed)
    rf = load_risk_free(cfg, mkt.dates)
    rep.text(f"Feed: {feed}. Tickers: {', '.join(mkt.tickers)}. Average T-bill rate: {100 * 252 * rf.mean():.2f} % a year.")

    rep.section("2. CHRONOLOGICAL SPLIT")
    splits = split_days(mkt.dates, cfg)
    for name, (a, b) in splits.items():
        rep.text(f"{name:<11} {mkt.dates[a].date()} -> {mkt.dates[b - 1].date()}  ({b - a} days)")
    rep.text(f"Walk-forward forecasts start on {cfg['models']['forecast_start']} (needed by the robustness windows).")

    rep.section("3. INTRADAY STYLIZED FACTS (training days only)")
    train = splits["train"]
    prof = facts.profile(mkt, train)
    rep.table(prof, "03_1_intraday_profile", show=False)
    rep.text("Volatility of 5-minute returns (bp): first bar, midday (12:30) and last bar")
    rep.table(pd.DataFrame({t: prof[(t, "std_bp")].iloc[[0, 36, 77]].values for t in mkt.tickers},
                           index=["09:30", "12:30", "15:55"]).T, "03_1b_profile_summary", 2)
    acf = facts.autocorrelation(mkt, train)
    rep.text("\nAutocorrelation of 1-minute returns (negative at lag 1: bid-ask bounce)")
    rep.table(acf, "03_2_autocorrelation_1min", 4)
    vr = facts.variance_ratios(mkt, train)
    rep.text("\nLo-MacKinlay variance ratios of q-minute vs 1-minute returns (robust z)")
    rep.table(vr, "03_3_variance_ratios", 4)
    onv = facts.overnight_vs_intraday(mkt, train)
    rep.text("\nWhere the return is earned: overnight vs during the session")
    rep.table(onv, "03_4_overnight_vs_intraday", 2)
    plots.intraday_profile(prof, mkt.tickers, figs)
    plots.acf_and_vr(acf, vr, figs)
    plots.overnight(facts.cumulative_components(mkt, mkt.tickers[0]), mkt.tickers[0], figs)

    rep.section("4. INTRADAY MOMENTUM (Gao, Han, Li & Zhou, 2018)")
    rep.text("Rule fixed in advance, no parameters: at 15:30 trade the sign of the return from the previous")
    rep.text("close to 10:00 and close at the end of the session. One trade a day, 30 minutes long.")
    hh = {t: mom.half_hour_returns(mkt, t) for t in mkt.tickers}
    reg = pd.concat({t: mom.predictive_regression(hh[t], train, {"val": splits["validation"], "test": splits["test"]})
                     for t in mkt.tickers}, names=["asset"])
    rep.text("\nPredictive regression of the last half-hour, estimated on train; out-of-sample R^2 on validation and test")
    rep.table(reg, "04_1_momentum_regression", 3)
    by_year = study.momentum_by_year(mkt, cfg)
    rep.text("\nLong-short rule by calendar year: Sharpe before costs (the paper's sample ends in 2013)")
    rep.table(by_year.pivot(index="year", columns="asset", values="sharpe@0bp"), "04_2_momentum_by_year", 2)
    mom_strats = study.momentum_strategies(mkt, cfg)

    rep.section("5. SHORT-HORIZON FORECASTS (5 and 30 minutes)")
    rep.text("Models: AR on six lags of own 5-minute returns; Ridge and gradient boosting on 15 features")
    rep.text("(lags, return so far today, overnight gap, 30-minute volatility, relative volume, time of day,")
    rep.text("distance to VWAP and the other assets' last 5-minute return). Walk-forward, expanding window.")
    fc = fcst.all_forecasts(mkt, cfg)
    for name in ("validation", "test"):
        rep.text(f"\nForecast accuracy on {name} (non-overlapping decision points). DM < 0 with DM_p < 0.05: better than "
                 "predicting zero.")
        acc = fcst.evaluate(fc, mkt, cfg, splits[name])
        rep.table(acc, f"05_1_accuracy_{name}", 4)
    acc_test = acc
    tuned = study.tune(fc, mkt, cfg, splits["validation"])
    view = tuned.copy()
    view[["asset", "model", "horizon", "side"]] = pd.DataFrame([study.label(k) for k in view["key"]], index=view.index)
    view = view.set_index(["asset", "model", "horizon", "side"])
    rep.text(f"\nThreshold chosen on validation (trade if |forecast| > multiple x {2 * c['base_bp']:g} bp round trip), "
             f"net of {c['base_bp']:g} bp per side")
    rep.table(view[["multiple", "trades", "avg_holding_min", "avg_net_bp", "breakeven_bp", "sharpe", "deployable"]],
              "05_2_validation_tuning", 2)
    n_dep = int(tuned["deployable"].sum())
    rep.text(f"Deployable on validation (net Sharpe >= {cfg['selection']['min_sharpe']} and >= "
             f"{cfg['selection']['min_trades']} trades): {n_dep} of {len(tuned)}")

    rep.section("6. OUT-OF-SAMPLE TEST: EVERY STRATEGY, AFTER COSTS")
    model_strats = {row["key"]: study.model_positions(fc, mkt, cfg, row["key"], row["multiple"]) for _, row in tuned.iterrows()}
    test_tab, nets = study.test_table({**mom_strats, **model_strats}, mkt, cfg, splits["test"])
    rep.text(f"Base cost {c['base_bp']:g} bp per side; Sharpe also shown at {', '.join(f'{s:g}' for s in c['scenarios_bp'])} bp. "
             "breakeven_bp: cost per side at which the strategy stops making money.")
    rep.text("p_hac: H0 mean net daily return = 0 (Holm-adjusted across all strategies in p_hac_holm).")
    rep.text("p_placebo: share of 'same trades on random days' runs that did at least as well.")
    rep.table(test_tab, "06_1_test_all_strategies", 3)
    deployable_keys = [study.label(k) for k in tuned.loc[tuned["deployable"], "key"]]
    trader = []
    for t in mkt.tickers:
        trader.append(("Momentum (long-short)", t, test_tab.loc[(t, "Momentum", "last 30 min", "long-short")]))
        pool = view.loc[t]
        pool = pool[pool["deployable"]] if pool["deployable"].any() else pool[pool["trades"] >= cfg["selection"]["min_trades"]]
        cand = (pool if len(pool) else view.loc[t]).sort_values("sharpe", ascending=False).iloc[0]
        key = (t, *cand.name)
        trader.append((f"Best on validation: {cand.name[0]}, {cand.name[1]}, {cand.name[2]}", t, test_tab.loc[key]))
    trader = pd.DataFrame([{"asset": t, "strategy": n, **row[TRADER_COLS].to_dict()} for n, t, row in trader])
    trader = trader.set_index(["asset", "strategy"])
    rep.text(f"\nWhat a trader would have made on the test period with USD {c['capital']:,} per strategy, at base cost")
    rep.table(trader, "06_2_test_trader_view", 2)
    plots.cost_curves(test_tab, c["scenarios_bp"], figs)
    plots.momentum(hh, {f"{t}": nets[(t, "Momentum", "last 30 min", "long-short")] for t in mkt.tickers}, figs)

    rep.section("7. VOLATILITY: HAR-RV FROM 5-MINUTE DATA VS DAILY GARCH")
    i_fc = int(mkt.dates.searchsorted(pd.Timestamp(cfg["models"]["forecast_start"])))
    rv, vfc = vol.forecasts(mkt, cfg, i_fc)
    for name in ("validation", "test"):
        rep.text(f"\nForecast losses on {name}. QLIKE_vs_GARCH_% < 0: lower loss than GARCH. DM < 0: significantly better.")
        vacc = vol.evaluate(rv, vfc, splits[name])
        rep.table(vacc, f"07_1_vol_accuracy_{name}", 4)
    vacc_test = vacc
    factors = {m: vol.tune_factor(mkt, vfc, rf, cfg, splits["validation"], m) for m in ("HAR", "GARCH")}
    rep.text("\nVolatility-managed exposure, factor chosen on validation: " +
             "; ".join(f"{m}: " + ", ".join(f"{t} {f:g}" for t, f in d.items()) for m, d in factors.items()))
    ta, tb = splits["test"]
    vrets, vcurves = vol.portfolio_returns(mkt, vfc, rf, cfg, splits["test"], factors)
    total = c["capital"] * len(mkt.tickers)
    vsum = pd.DataFrame({n: basic_metrics(eq, total, rf.values[ta:tb]) for n, eq in vcurves.items()}).drop(index="costs")
    rep.text("\nEqual-weight portfolio of the four assets on test (daily rebalancing costs as in the daily project)")
    rep.table(vsum, "07_2_vol_managed_test", 3)
    vtests = sharpe_tests(vrets, rf.values[ta:tb], cfg)
    rep.table(vtests, "07_3_vol_managed_sharpe_tests", 3)
    plots.vol_forecasts(rv, vfc, mkt.tickers[0], splits["test"], figs)
    plots.vol_portfolio(vrets, total, figs / "07_vol_managed_test.png", "Volatility-managed portfolios on test (USD)")

    rep.section("8. ROBUSTNESS: RE-TUNE AND TEST ON CONSECUTIVE WINDOWS")
    rob = None
    if args.no_robustness:
        rep.text("Skipped (--no-robustness).")
    else:
        rob = study.robustness(fc, mkt, vfc, rf, cfg)
        rep.text("Strategy families, equal weight across assets, net Sharpe at base cost per test window")
        rep.table(rob["families"], "08_1_robustness_families", 2)
        rep.text("\nVolatility-managed portfolios: Sharpe (excess of T-bills) per test window")
        rep.table(rob["vol"], "08_2_robustness_vol", 2)
        rep.table(rob["vol_tests"], "08_3_robustness_vol_tests", 3)
        rep.table(rob["vol_factors"], "08_4_robustness_vol_factors", 2, show=False)
        plots.robustness(rob["families"], rob["windows"], figs)

    ctx = dict(cfg=cfg, mkt=mkt, splits=splits, vr=vr, onv=onv, reg=reg, by_year=by_year, acc=acc_test,
               tuned=tuned, test=test_tab, trader=trader, vacc=vacc_test, vsum=vsum, vtests=vtests, rob=rob,
               deployable=deployable_keys)
    (out_dir / "results.md").write_text(results_markdown(ctx, "figures/"), encoding="utf-8")
    if cfg["synthetic"] or cfg["quick"] or rob is None:
        rep.text("\nREADME.md not updated: only a full run on real data (with robustness) publishes results.")
    elif inject_readme(results_markdown(ctx, f"{cfg['output_dir']}/figures/")):
        rep.text("\nREADME.md results section updated.")
    rep.text("\nNot investment advice: historical results of an educational project.")
    rep.text(f"\nTotal time: {(time.time() - t0) / 60:.1f} min. Output: {out_dir}")


def results_markdown(ctx, prefix):
    """Results section of the README; every sentence is computed from the run."""
    cfg, mkt, splits, test = ctx["cfg"], ctx["mkt"], ctx["splits"], ctx["test"]
    c = cfg["costs"]
    ta, tb = splits["test"]
    d0, d1 = mkt.dates[ta].date(), mkt.dates[tb - 1].date()
    vr, onv, reg, acc = ctx["vr"], ctx["onv"], ctx["reg"], ctx["acc"]
    vr5 = vr.xs(5, level="q_minutes")["VR"]
    vr60 = vr.xs(60, level="q_minutes")["VR"]
    lines = [f"_Generated by `python -m intraday` on {date.today()} from {mkt.feed} minute bars. Test period: {d0} to "
             f"{d1}. Base cost {c['base_bp']:g} bp per side; USD {c['capital']:,} per strategy, no leverage, flat "
             "overnight._", "", "**Key results**", ""]
    lines.append(f"- **Random-walk check** (training years): variance ratios of 5- vs 1-minute returns "
                 f"{vr5.min():.2f}-{vr5.max():.2f}, of 60- vs 1-minute returns {vr60.min():.2f}-{vr60.max():.2f} "
                 "(1 = random walk; below 1 = mean reversion, the signature of the bid-ask bounce).")
    lines.append("- **Overnight vs session** (training years, mean log return, % a year): " +
                 ", ".join(f"{t} {row['overnight_%_pa']:.1f} vs {row['intraday_%_pa']:.1f}" for t, row in onv.iterrows()) + ".")
    r1 = reg.xs("r_first", level="predictors")
    lines.append("- **Intraday momentum**: slope of the last half-hour on the first (train) " +
                 ", ".join(f"{t} {row['beta_r_first']:.3f} (t = {row['t_r_first']:.1f})" for t, row in r1.iterrows()) +
                 "; out-of-sample R² on test " + ", ".join(f"{t} {row['R2_oos_test_%']:.2f} %" for t, row in r1.iterrows()) + ".")
    better = acc[(acc["DM_vs_zero"] < 0) & (acc["DM_p"] < 0.05)]
    lines.append(f"- **5- and 30-minute forecasts**: {len(better)} of {len(acc)} model-asset-horizon combinations beat the "
                 f"zero forecast on test (Diebold-Mariano, 5 %); the best out-of-sample R² was {acc['R2_oos_%'].max():.2f} %.")
    sig = test[(test["p_hac_holm"] < 0.05) & (test["ann_return_%"] > 0)]
    be = test["breakeven_bp"].dropna()
    lines.append(f"- **After costs**: {len(sig)} of {len(test)} strategies made significantly positive net returns on test "
                 f"(HAC test, Holm-adjusted, 5 %). Median break-even cost: {be.median():.2f} bp per side; "
                 f"{int((be > c['base_bp']).sum())} strategies break even above the {c['base_bp']:g} bp base cost.")
    dep = ctx["deployable"]
    shown = "; ".join(" · ".join(k) for k in dep[:6]) + (f"; and {len(dep) - 6} more" if len(dep) > 6 else "")
    lines.append(f"- **Validation filter**: {len(dep)} of {len(ctx['tuned'])} model strategies passed the deployment rule "
                 f"(net Sharpe >= {cfg['selection']['min_sharpe']} on validation, >= {cfg['selection']['min_trades']} "
                 "trades)" + (f": {shown}" if dep else "") + ".")
    for m in ("HAR", "log-HAR"):
        q = ctx["vacc"].xs(m, level="model")
        lines.append(f"- **Volatility forecasts**: QLIKE loss of {m} relative to daily GARCH on test: " +
                     ", ".join(f"{t} {row['QLIKE_vs_GARCH_%']:+.0f} % (DM p = {row['DM_p']:.3f})" for t, row in q.iterrows()) + ".")
    vt = ctx["vtests"]
    lines.append("- **Volatility-managed portfolio vs buy & hold on test** (Sharpe in excess of T-bills): " +
                 ", ".join(f"{n} {row['sharpe']:.2f} vs {row['sharpe_bh']:.2f} (Holm p = {row['p_hac_holm']:.2f})"
                           for n, row in vt.iterrows()) + ".")
    rob = ctx["rob"]
    if rob is not None:
        fam = rob["families"]
        pos = fam[(fam["p_hac_holm"] < 0.05) & (fam["stitched"] > 0)]
        lines.append(f"- **Robustness**: re-tuned on {len(rob['windows'])} consecutive windows ({', '.join(rob['windows'])}), "
                     f"{len(pos)} of {len(fam)} strategy families had a significantly positive stitched net return.")
    trader = ctx["trader"].copy()
    trader["trades"] = trader["trades"].astype(int)
    trader.columns = ["Trades", "Per day", "Holding (min)", "Win rate %", "Gross/trade (bp)", "Net/trade (bp)",
                      "Break-even (bp)", "Profit (USD)", "Sharpe"]
    lines += ["", f"**What a trader would have made, {d0} to {d1}** (USD {c['capital']:,} per strategy, "
              f"{c['base_bp']:g} bp per side)", "", md_table(trader), "",
              f"![Net Sharpe ratio as a function of costs]({prefix}05_cost_curves_test.png)", "",
              f"![Volatility forecasts]({prefix}06_volatility_forecasts_test.png)"]
    if rob is not None:
        lines += ["", "**Robustness: strategy families on consecutive test windows** (net Sharpe at base cost)", "",
                  md_table(rob["families"])]
    return "\n".join(lines)
