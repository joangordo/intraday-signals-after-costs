"""Part 3: does learning from many stocks improve the forecasts?

python -m intraday.cross [--synthetic] [--inject-reversal PHI] [--quick] [--download-only]
"""
import argparse
import time
import warnings
from datetime import date

import numpy as np
import pandas as pd
from beatbh.sharpe_tests import holm

from . import panel as pnl
from . import plots
from . import xsection as xs
from .config import ROOT, load_config
from .data import split_days
from .report import Reporter, inject_readme, md_table

CROSS_START, CROSS_END = "<!-- CROSS:START -->", "<!-- CROSS:END -->"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Part 3: pooled learning across stocks.")
    parser.add_argument("--config")
    parser.add_argument("--synthetic", action="store_true", help="simulated stocks (no API key needed)")
    parser.add_argument("--inject-reversal", type=float, default=0.0,
                        help="with --synthetic: plant a cross-sectional 30-minute reversal of this size")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--download-only", action="store_true", help="select the universe and download, then stop")
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    cfg = load_config(args.config, quick=args.quick, synthetic=args.synthetic)
    p, c = cfg["cross"], cfg["costs"]
    out_dir = ROOT / cfg["output_dir"] / "cross"
    rep, t0 = Reporter(out_dir), time.time()
    if cfg["synthetic"] or cfg["quick"]:
        rep.text("SYNTHETIC AND/OR QUICK RUN: results are not published to the README.")

    rep.section("1. UNIVERSE AND DATA")
    if cfg["synthetic"]:
        panel = pnl.synthetic_panel(cfg, args.inject_reversal, cfg["seed"])
        universe = pd.DataFrame({"ticker": panel.tickers})
        n_selected = len(panel.tickers)
    else:
        tickers = pnl.select_universe(cfg)
        rep.text(f"{len(tickers)} stocks: {', '.join(tickers)}")
        rep.text("Downloading minute bars (first run only; about 2 hours for 50 stocks, resumable)...")
        pnl.download_minutes(cfg, tickers)
        if args.download_only:
            rep.text("Download finished.")
            return
        n_selected = len(tickers)
        lost = [t for t in tickers if t not in pnl.available_tickers(cfg, tickers)]
        tickers = [t for t in tickers if t not in lost]
        rep.text(f"Stocks without data at the provider (lost to survivorship): {len(lost)}"
                 + (f" ({', '.join(lost)})" if lost else ""))
        panel = pnl.build_panel(tickers, pnl.disk_loader(cfg), cfg, cfg["data"]["feed"])
        universe = pd.DataFrame({"ticker": panel.tickers})
    universe["days_available_%"] = 100 * panel.avail.mean(axis=1)
    universe["first_day"] = [panel.dates[np.argmax(a)].date() if a.any() else None for a in panel.avail]
    universe["last_day"] = [panel.dates[len(a) - 1 - np.argmax(a[::-1])].date() if a.any() else None for a in panel.avail]
    rep.table(universe.set_index("ticker"), "X0_universe", 1, show=False)
    rep.text(f"Panel: {len(panel.tickers)} stocks, {len(panel.dates)} days ({panel.dates[0].date()} -> "
             f"{panel.dates[-1].date()}); {100 * panel.avail.mean():.1f} % of stock-days available.")
    splits = split_days(panel.dates, cfg)
    for name, (a, b) in splits.items():
        rep.text(f"{name:<11} {panel.dates[a].date()} -> {panel.dates[b - 1].date()}")

    rep.section("2. FEATURES AND TARGET")
    rows = xs.build_rows(panel, cfg)
    rep.text(f"{len(rows.y):,} stock-moments (a decision every {p['decision_step_min']} minutes from 10:00), "
             f"{len(rows.names)} features; target: next {p['horizon_min']}-minute return relative to the other "
             "stocks, divided by the stock's daily volatility.")
    rep.text("Features: " + ", ".join(rows.names))

    rep.section("3. MODELS: EACH STOCK ALONE VS POOLED GROUPS OF STOCKS")
    preds, order, sizes = xs.walk_forward(rows, panel, cfg)
    rep.text(f"Pooled groups (nested, fixed random order): " +
             "; ".join(f"{K}: {', '.join(panel.tickers[i] for i in order[:K][:8])}{'...' if K > 8 else ''}" for K in sizes))
    curves = {}
    for name in ("validation", "test"):
        lc = xs.learning_curve(rows, preds, order, sizes, splits[name])
        curves[name] = lc
        rep.text(f"\nAccuracy on {name} at non-overlapping moments. IC: mean rank correlation across stocks between "
                 "forecast and outcome (IC_t: t-statistic). seen / unseen: stocks inside / outside the pooled group.")
        rep.table(lc, f"X1_learning_curve_{name}", 4)
    big = f"Pooled-{sizes[-1]}"
    comps = pd.DataFrame([xs.compare(rows, preds, f"{big} {k}", f"Single {k}", splits["test"]) for k in ("GBM", "Ridge")] +
                         [xs.compare(rows, preds, f"{big} GBM", f"{big} Ridge", splits["test"])]).set_index("comparison")
    rep.text("\nPaired comparisons on test (positive IC difference / negative MSE difference: the first model is better)")
    rep.table(comps, "X2_pooled_vs_single_test", 4)
    plots.learning_curve(curves["test"], sizes, rep.fig_dir)

    rep.section("4. DOES IT PAY? LONG-SHORT RANKING PORTFOLIO ON TEST")
    k, ta, tb = p["portfolio_k"], *splits["test"]
    test_mask = (rows.day >= ta) & (rows.day < tb)
    rep.text(f"Every {p['horizon_min']} minutes: long the {k} stocks with the best forecast and short the {k} worst "
             f"(half the capital per leg), or long only the {k} best; all positions closed at the end of the session. "
             f"Base cost {p['base_bp']:g} bp per side. p_placebo compares the ranking with random rankings before "
             "costs (random rankings trade more, so after costs the comparison would reward low turnover, not skill).")
    results, nets = [], {}
    candidates = [f"Single GBM", f"{big} GBM", f"{big} Ridge"]
    for i, name in enumerate(candidates):
        cube, ret = xs.score_cube(rows, preds[name], panel, test_mask)
        for side in ("long_short", "long_only"):
            gross, traded = xs.portfolio_daily(xs.weights(cube, k, side), ret)
            active = np.isfinite(cube).any(axis=(0, 2))[ta:tb]
            g, t = gross[ta:tb][active], traded[ta:tb][active]
            s, net = xs.portfolio_stats(g, t, p["base_bp"], c["capital"], c["scenarios_bp"])
            s["p_placebo"] = xs.placebo_pvalue(cube[:, ta:tb][:, active], ret[:, ta:tb][:, active], k, side, 0.0,
                                               g.mean(), cfg["stats"]["placebo_draws"] // 5, cfg["seed"] + i)
            results.append({"model": name, "side": side.replace("_", "-"), **s})
            nets[(name, side)] = pd.Series(net, index=panel.dates[ta:tb][active])
    port = pd.DataFrame(results).set_index(["model", "side"])
    port.insert(port.columns.get_loc("p_hac") + 1, "p_hac_holm", holm(port["p_hac"].values))
    rep.table(port, "X3_portfolio_test", 3)
    plots.cross_portfolio(nets, c["capital"], rep.fig_dir)

    ctx = dict(cfg=cfg, panel=panel, splits=splits, lc=curves["test"], comps=comps, port=port, sizes=sizes,
               n_rows=len(rows.y), n_selected=n_selected)
    (out_dir / "results.md").write_text(results_markdown(ctx, "figures/"), encoding="utf-8")
    if cfg["synthetic"] or cfg["quick"]:
        rep.text("\nREADME.md not updated: only a full run on real data publishes results.")
    elif inject_readme(results_markdown(ctx, f"{cfg['output_dir']}/cross/figures/"), CROSS_START, CROSS_END):
        rep.text("\nREADME.md part 3 results updated.")
    rep.text("\nNot investment advice: historical results of an educational project.")
    rep.text(f"\nTotal time: {(time.time() - t0) / 60:.1f} min. Output: {out_dir}")


def results_markdown(ctx, prefix):
    cfg, panel, splits, lc, comps, port, sizes = (ctx[k] for k in ("cfg", "panel", "splits", "lc", "comps", "port", "sizes"))
    p = cfg["cross"]
    ta, tb = splits["test"]
    big = f"Pooled-{sizes[-1]}"
    g = lc.xs("GBM", level="learner")
    single, pooled = g.loc["Single"], g.loc[big]
    cmp = comps.loc[f"{big} GBM vs Single GBM"]
    lines = [f"_Generated by `python -m intraday.cross` on {date.today()} from {panel.feed} minute bars of "
             f"{len(panel.tickers)} stocks ({ctx['n_selected']} selected, {ctx['n_selected'] - len(panel.tickers)} "
             f"without data; {panel.dates[0].date()} to {panel.dates[-1].date()}); test period "
             f"{panel.dates[ta].date()} to {panel.dates[tb - 1].date()}. Horizon {p['horizon_min']} minutes._", "",
             "**Key results**", "",
             f"- **Does pooling help?** Test information coefficient (rank correlation across stocks between forecast "
             f"and outcome): each stock on its own {single['IC_all']:.4f} (t = {single['IC_t_all']:.1f}); one model "
             f"trained on {sizes[-1]} stocks {pooled['IC_all']:.4f} (t = {pooled['IC_t_all']:.1f}). Difference "
             f"{cmp['IC_difference']:+.4f} (p = {cmp['p_IC_difference']:.3f}); squared-error difference p = "
             f"{cmp['p_MSE_difference']:.3f}.",
             "- **Learning curve** (gradient boosting, test IC on all stocks by number of stocks in training): " +
             ", ".join(f"{int(row['stocks_in_training'])}: {row['IC_all']:.4f}" for _, row in
                       g.sort_values("stocks_in_training").iterrows()) + ".",
             f"- **Out-of-sample R²** of the relative return: single {single['R2_%_all']:.3f} %, pooled "
             f"{pooled['R2_%_all']:.3f} %."]
    unseen = g.dropna(subset=["IC_unseen"])
    if len(unseen):
        lines.append("- **Stocks never seen in training** (pooled groups smaller than the universe): test IC " +
                     ", ".join(f"group of {int(row['stocks_in_training'])}: {row['IC_unseen']:.4f}" for _, row in unseen.iterrows()) + ".")
    pos = port[(port["p_hac_holm"] < 0.05) & (port["ann_return_%"] > 0)]
    lines.append(f"- **Long-short and long-only ranking portfolios** (every {p['horizon_min']} minutes, {p['base_bp']:g} bp "
                 f"per side): {len(pos)} of {len(port)} made significantly positive net returns (HAC, Holm); break-even "
                 f"costs {port['breakeven_bp'].min():.2f} to {port['breakeven_bp'].max():.2f} bp per side.")
    table = port[["ann_return_%", "sharpe", "breakeven_bp", "turnover_per_day", "profit_usd", "p_hac_holm", "p_placebo"]].copy()
    table.columns = ["Net return % a year", "Sharpe", "Break-even (bp)", "Turnover per day", "Profit (USD)",
                     "p (HAC, Holm)", "p (placebo, before costs)"]
    lines += ["", f"**Ranking portfolios on test** (USD {cfg['costs']['capital']:,}, {p['base_bp']:g} bp per side)", "",
              md_table(table), "", f"![Learning curve]({prefix}X1_learning_curve.png)"]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
