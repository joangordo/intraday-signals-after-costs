"""Part 2: holding periods of any length.

python -m intraday.flex [--synthetic] [--inject-trend PHI] [--quick] [--no-robustness]

A. Every combination of look-back and holding period from 1 to 120 minutes,
   four variants, four assets; the best rule on 2016-2022 is tested on 2023-2026,
   and Hansen's SPA test asks whether it beats what searching that many useless
   rules would produce.
B. A learned buy/sell policy: multi-horizon forecasts every minute and a
   decision rule that decides when to buy and when to sell, so holding periods
   take any number of minutes.
"""
import argparse
import time
import warnings
from datetime import date

import numpy as np
import pandas as pd
from beatbh.models import diebold_mariano
from beatbh.sharpe_tests import holm
from scipy import stats

from . import engine, grid, plots, policy
from .config import ROOT, load_config
from .data import N1, build_market, download_alpaca, load_minutes, split_days
from .report import Reporter, inject_readme, md_table
from .spa import spa_test
from .study import window_days
from .synthetic import write_synthetic

FLEX_START, FLEX_END = "<!-- FLEX:START -->", "<!-- FLEX:END -->"
TRADER_COLS = ["trades", "trades_per_day", "median_holding_min", "p10_holding_min", "p90_holding_min", "win_rate_%",
               "avg_gross_bp", "avg_net_bp", "breakeven_bp", "profit_usd", "sharpe"]


def run_strategy(P, mkt, t, days, cfg, placebo=False, seed=0):
    a, b = days
    sub = mkt.slice(a, b)
    c = cfg["costs"]
    s, net = engine.summarize(P[a:b], sub.assets[t], sub.L1, c["base_bp"], c["capital"], c["scenarios_bp"],
                              sub.dates, grid="1min")
    if placebo:
        s["p_placebo"] = engine.placebo_pvalue(P[a:b], sub.assets[t], sub.L1, c["base_bp"],
                                               cfg["stats"]["placebo_draws"], seed, grid="1min")
    return s, net


# --- A. Exhaustive rule grid --------------------------------------------------------
def grid_study(mkt, cfg, splits, rep):
    test = splits["test"]
    disc = (1, test[0])
    windows = [window_days(mkt.dates, w) for w in cfg["robustness"]["windows"]]
    wnames = [f"{mkt.dates[w[1][0]].year}-{mkt.dates[w[1][1] - 1].year}" for w in windows]
    periods = {"discovery": disc, "test": test}
    best_rows, persist_rows, all_rules, strategies, rob_nets = [], [], [], {}, {}
    heat = {}
    for t in mkt.tickers:
        net, rules, be = grid.run_grid(mkt, t, cfg, periods)
        p, oext = grid.paths(mkt.assets[t], mkt.L1)
        for v in grid.VARIANTS:
            x = net[v]
            sh_d, sh_t = grid.sharpe_rows(x[:, disc[0]:disc[1]]), grid.sharpe_rows(x[:, test[0]:test[1]])
            best = int(np.nanargmax(sh_d))
            spa = spa_test(x[:, disc[0]:disc[1]].T, cfg["flex"]["spa_reps"], cfg["flex"]["spa_block_days"],
                           cfg["seed"])
            L, h = rules[best]
            P = grid.rule_positions(p, oext, mkt.L1, L, h, v)
            key = (t, "Grid rule", f"{v}, L={L} h={h}")
            strategies[key] = P
            ok = ~np.isnan(be[v]["discovery"]) & ~np.isnan(be[v]["test"])
            rho_be = stats.spearmanr(be[v]["discovery"][ok], be[v]["test"][ok])[0] if ok.sum() > 10 else np.nan
            best_rows.append({"asset": t, "variant": v, "lookback_min": L, "holding_min": h,
                              "sharpe_discovery": sh_d[best], "p_naive": engine.hac_mean_test(x[best, disc[0]:disc[1]]),
                              "p_spa": spa["p_consistent"], "p_spa_upper": spa["p_upper"],
                              "breakeven_discovery_bp": be[v]["discovery"][best],
                              "sharpe_test": sh_t[best], "breakeven_test_bp": be[v]["test"][best],
                              "rules_better_than_0_%": 100 * np.nanmean(sh_d > 0)})
            persist_rows.append({"asset": t, "variant": v, "spearman_sharpe": stats.spearmanr(
                                     sh_d[~np.isnan(sh_d) & ~np.isnan(sh_t)], sh_t[~np.isnan(sh_d) & ~np.isnan(sh_t)])[0],
                                 "spearman_breakeven": rho_be})
            all_rules.append(pd.DataFrame({"asset": t, "variant": v, "lookback_min": [r[0] for r in rules],
                                           "holding_min": [r[1] for r in rules], "sharpe_discovery": sh_d,
                                           "sharpe_test": sh_t, "breakeven_discovery_bp": be[v]["discovery"],
                                           "breakeven_test_bp": be[v]["test"]}))
            if v == grid.VARIANTS[0]:
                heat[t] = (rules, sh_d, sh_t)
            for (val, tst), name in zip(windows, wnames):   # re-select before each window's test
                sh_w = grid.sharpe_rows(x[:, 1:tst[0]])
                bw = int(np.nanargmax(sh_w))
                rob_nets.setdefault(v, {}).setdefault(name, []).append(
                    pd.Series(x[bw, tst[0]:tst[1]].astype(float), index=mkt.dates[tst[0]:tst[1]]))
        del net
    best = pd.DataFrame(best_rows).set_index(["asset", "variant"])
    best.insert(best.columns.get_loc("p_spa") + 1, "p_spa_holm", holm(best["p_spa"].values))
    rep.text(f"Rules per asset and variant: {len(rules):,} (look-back x holding); total tested: "
             f"{len(rules) * 4 * len(mkt.tickers):,}. Discovery: {mkt.dates[disc[0]].date()} -> "
             f"{mkt.dates[disc[1] - 1].date()}; test: {mkt.dates[test[0]].date()} -> {mkt.dates[test[1] - 1].date()}.")
    rep.text("\nBest rule of each asset and variant on discovery, and the same rule on test (net Sharpe at base cost).")
    rep.text("p_naive: HAC test of the best rule alone, ignoring the search. p_spa: Hansen's SPA test, which accounts")
    rep.text("for having searched every rule (consistent p-value; upper = White's Reality Check), Holm-adjusted.")
    rep.table(best, "A1_grid_best_rules", 3)
    persist = pd.DataFrame(persist_rows).set_index(["asset", "variant"])
    rep.text("\nDoes the ranking of rules persist from discovery to test? Spearman correlation over all rules.")
    rep.text("Sharpe ratios share the cost effect (short holdings always lose more), so the break-even correlation,")
    rep.text("which does not depend on costs, is the informative one.")
    rep.table(persist, "A2_grid_persistence", 3)
    pd.concat(all_rules).to_parquet(rep.tab_dir / "A3_grid_all_rules.parquet", index=False)
    plots.grid_heatmaps(heat, rep.fig_dir)

    rob_rows = []
    for v, by_w in rob_nets.items():
        row = {"variant": v}
        stitched = []
        for name in wnames:
            n = pd.concat(by_w[name], axis=1).mean(axis=1)
            row[name] = np.sqrt(252) * n.mean() / n.std(ddof=1) if n.std() > 0 else np.nan
            stitched.append(n)
        s = pd.concat(stitched)
        row["stitched"] = np.sqrt(252) * s.mean() / s.std(ddof=1) if s.std() > 0 else np.nan
        row["p_hac"] = engine.hac_mean_test(s.values)
        rob_rows.append(row)
    rob = pd.DataFrame(rob_rows).set_index("variant")
    rob["p_hac_holm"] = holm(rob["p_hac"].values)
    return best, persist, strategies, rob, wnames


# --- B. Learned policy --------------------------------------------------------------
def forecast_accuracy(fc, mkt, cfg, days):
    a, b = days
    f = cfg["flex"]
    rows = []
    for t, by_learner in fc.items():
        for j, h in enumerate(f["learn_horizons"]):
            y_all = policy.targets(mkt.assets[t], mkt.L1, h)
            mask = np.zeros_like(y_all, dtype=bool)
            mask[a:b, f["first_decision_minute"]::max(h, 1)] = True    # non-overlapping points
            for name, F in by_learner.items():
                ok = mask & ~np.isnan(F[j]) & ~np.isnan(y_all)
                y, fc_ = y_all[ok], F[j][ok].astype(float)
                if len(y) < 100:
                    continue
                dm, p = diebold_mariano(y - fc_, y)
                rows.append({"asset": t, "horizon_min": h, "learner": name, "n": len(y),
                             "R2_oos_%": 100 * (1 - np.sum((y - fc_) ** 2) / np.sum(y ** 2)),
                             "hit_rate_%": 100 * np.mean(np.sign(fc_) == np.sign(y)), "DM_vs_zero": dm, "DM_p": p})
    return pd.DataFrame(rows).set_index(["asset", "horizon_min", "learner"])


def tune_policy(fc, mkt, cfg, days):
    """Entry/exit thresholds per asset, learner and side, by validation net Sharpe at base cost
    (only settings with enough trades compete)."""
    f, rule = cfg["flex"], cfg["selection"]
    rows = []
    for t, by_learner in fc.items():
        for name, F in by_learner.items():
            for side in f["sides"]:
                runs = []
                for e in f["entry_thresholds_bp"]:
                    for x in f["exit_thresholds_bp"]:
                        P = policy.simulate(F, mkt.L1, f["learn_horizons"], e, x, side, cfg["costs"]["base_bp"],
                                            f["first_decision_minute"])
                        s, _ = run_strategy(P, mkt, t, days, cfg)
                        runs.append((e, x, s))
                eligible = [r for r in runs if r[2]["trades"] >= rule["min_trades"]] or runs[:1]
                e, x, s = max(eligible, key=lambda r: np.nan_to_num(r[2]["sharpe"], nan=-99))
                deployable = np.nan_to_num(s["sharpe"], nan=-99) >= rule["min_sharpe"] and s["trades"] >= rule["min_trades"]
                rows.append({"asset": t, "learner": name, "side": side.replace("_", "-"), "entry_bp": e, "exit_bp": x,
                             "trades": s["trades"], "median_holding_min": s["median_holding_min"],
                             "avg_net_bp": s["avg_net_bp"], "breakeven_bp": s["breakeven_bp"],
                             "sharpe": s["sharpe"], "deployable": deployable})
    return pd.DataFrame(rows)


def policy_positions(fc, mkt, cfg, row):
    f = cfg["flex"]
    return policy.simulate(fc[row["asset"]][row["learner"]], mkt.L1, f["learn_horizons"], row["entry_bp"],
                           row["exit_bp"], row["side"].replace("-", "_"), cfg["costs"]["base_bp"],
                           f["first_decision_minute"])


def policy_robustness(fc, mkt, cfg, wnames):
    nets = {}
    for (val, tst), name in zip([window_days(mkt.dates, w) for w in cfg["robustness"]["windows"]], wnames):
        tuned = tune_policy(fc, mkt, cfg, val)
        for _, row in tuned.iterrows():
            _, n = run_strategy(policy_positions(fc, mkt, cfg, row), mkt, row["asset"], tst, cfg)
            nets.setdefault((row["learner"], row["side"]), {}).setdefault(name, []).append(n)
    rows = []
    for fam, by_w in nets.items():
        row = {"learner": fam[0], "side": fam[1]}
        stitched = []
        for name in wnames:
            n = pd.concat(by_w[name], axis=1).mean(axis=1)
            row[name] = np.sqrt(252) * n.mean() / n.std(ddof=1) if n.std() > 0 else np.nan
            stitched.append(n)
        s = pd.concat(stitched)
        row["stitched"] = np.sqrt(252) * s.mean() / s.std(ddof=1) if s.std() > 0 else np.nan
        row["p_hac"] = engine.hac_mean_test(s.values)
        rows.append(row)
    out = pd.DataFrame(rows).set_index(["learner", "side"])
    out["p_hac_holm"] = holm(out["p_hac"].values)
    return out


# --- Pipeline ----------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description="Holding periods of any length: rule grid and learned policy.")
    parser.add_argument("--config")
    parser.add_argument("--synthetic", action="store_true", help="simulated minute data (no API key needed)")
    parser.add_argument("--inject-trend", type=float, default=0.0,
                        help="with --synthetic: each minute continues the last five by this factor")
    parser.add_argument("--quick", action="store_true", help="coarser grid and settings for a fast check")
    parser.add_argument("--no-robustness", action="store_true")
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    cfg = load_config(args.config, quick=args.quick, synthetic=args.synthetic)
    out_dir = ROOT / cfg["output_dir"] / "flex"
    rep, t0 = Reporter(out_dir), time.time()
    c = cfg["costs"]
    if cfg["synthetic"] or cfg["quick"]:
        rep.text("SYNTHETIC AND/OR QUICK RUN: results are not published to the README.")

    rep.section("1. DATA")
    if cfg["synthetic"]:
        write_synthetic(cfg, trend_phi=args.inject_trend)
        feed = f"synthetic (trend phi = {args.inject_trend})"
    else:
        feed = download_alpaca(cfg)
    mkt = build_market(load_minutes(cfg), cfg, feed)
    splits = split_days(mkt.dates, cfg)
    rep.text(f"Feed: {feed}. Base cost {c['base_bp']:g} bp per side.")

    rep.section("2. A: EVERY LOOK-BACK x HOLDING COMBINATION, WITH A DATA-SNOOPING TEST")
    best, persist, grid_strats, grid_rob, wnames = grid_study(mkt, cfg, splits, rep)

    rep.section("3. B: LEARNED BUY/SELL POLICY (holding period decided minute by minute)")
    rep.text(f"Forecast horizons: {cfg['flex']['learn_horizons']} minutes; learners: {', '.join(policy.LEARNERS)}; "
             f"walk-forward from {cfg['flex']['forecast_start']}, refitted every {cfg['flex']['refit_months']} months.")
    fc = policy.all_forecasts(mkt, cfg)
    acc = forecast_accuracy(fc, mkt, cfg, splits["test"])
    rep.text("\nForecast accuracy on test (non-overlapping points). DM < 0 with DM_p < 0.05: better than zero.")
    rep.table(acc, "B1_forecast_accuracy_test", 4)
    tuned = tune_policy(fc, mkt, cfg, splits["validation"])
    rep.text("\nThresholds chosen on validation, net of base cost")
    rep.table(tuned.set_index(["asset", "learner", "side"]), "B2_policy_validation", 2)
    pol_strats = {(r["asset"], f"Learned ({r['learner']})", r["side"]): policy_positions(fc, mkt, cfg, r)
                  for _, r in tuned.iterrows()}

    rep.section("4. OUT-OF-SAMPLE TEST (2023-2026): BEST GRID RULES AND LEARNED POLICIES")
    rows, nets = [], {}
    for i, (key, P) in enumerate({**grid_strats, **pol_strats}.items()):
        s, n = run_strategy(P, mkt, key[0], splits["test"], cfg, placebo=True, seed=cfg["seed"] + i)
        rows.append({"asset": key[0], "model": key[1], "horizon": "flexible", "side": key[2], **s})
        nets[key] = n
    test = pd.DataFrame(rows).set_index(["asset", "model", "horizon", "side"])
    test.insert(test.columns.get_loc("p_hac") + 1, "p_hac_holm", holm(test["p_hac"].values))
    rep.table(test, "C1_test_all", 3)
    trader = []
    for t in mkt.tickers:
        g = best.loc[t].sort_values("sharpe_discovery", ascending=False).iloc[0]
        gkey = (t, "Grid rule", f"{g.name}, L={int(g['lookback_min'])} h={int(g['holding_min'])}")
        trader.append((t, f"Best grid rule: {g.name}, L={int(g['lookback_min'])}, h={int(g['holding_min'])}",
                       test.loc[(gkey[0], gkey[1], "flexible", gkey[2])]))
        pool = tuned[tuned["asset"] == t]
        pool = pool[pool["deployable"]] if pool["deployable"].any() else pool
        r = pool.sort_values("sharpe", ascending=False).iloc[0]
        trader.append((t, f"Learned policy: {r['learner']}, {r['side']}",
                       test.loc[(t, f"Learned ({r['learner']})", "flexible", r["side"])]))
    trader = pd.DataFrame([{"asset": t, "strategy": n, **row[TRADER_COLS].to_dict()} for t, n, row in trader])
    trader = trader.set_index(["asset", "strategy"])
    rep.text(f"\nWhat a trader would have made on test, USD {c['capital']:,} per strategy, base cost")
    rep.table(trader, "C2_trader_view", 2)
    plots.cost_curves(test, c["scenarios_bp"], rep.fig_dir)
    plots.holding_histograms({k: v for k, v in pol_strats.items()}, tuned, mkt, splits["test"], rep.fig_dir)

    rob = None
    if not args.no_robustness:
        rep.section("5. ROBUSTNESS: RE-SELECT AND TEST ON CONSECUTIVE WINDOWS")
        rep.text("Grid: best rule on all data before each test window. Equal weight across assets, net Sharpe.")
        rep.table(grid_rob, "D1_robustness_grid", 2)
        rob = policy_robustness(fc, mkt, cfg, wnames)
        rep.text("\nLearned policy, thresholds re-tuned on each window's validation years")
        rep.table(rob, "D2_robustness_policy", 2)

    ctx = dict(cfg=cfg, mkt=mkt, splits=splits, best=best, persist=persist, acc=acc, tuned=tuned, test=test,
               trader=trader, grid_rob=grid_rob, rob=rob, n_rules=len(grid.grid_values(cfg["flex"]["lookbacks"])) *
               len(grid.grid_values(cfg["flex"]["holdings"])))
    (out_dir / "results.md").write_text(results_markdown(ctx, "figures/"), encoding="utf-8")
    if cfg["synthetic"] or cfg["quick"] or rob is None:
        rep.text("\nREADME.md not updated: only a full run on real data (with robustness) publishes results.")
    elif inject_readme(results_markdown(ctx, f"{cfg['output_dir']}/flex/figures/"), FLEX_START, FLEX_END):
        rep.text("\nREADME.md part 2 results updated.")
    rep.text("\nNot investment advice: historical results of an educational project.")
    rep.text(f"\nTotal time: {(time.time() - t0) / 60:.1f} min. Output: {out_dir}")


def results_markdown(ctx, prefix):
    cfg, mkt, splits, best, test = ctx["cfg"], ctx["mkt"], ctx["splits"], ctx["best"], ctx["test"]
    c = cfg["costs"]
    ta, tb = splits["test"]
    d0, d1 = mkt.dates[ta].date(), mkt.dates[tb - 1].date()
    n_total = ctx["n_rules"] * 4 * len(mkt.tickers)
    lines = [f"_Generated by `python -m intraday.flex` on {date.today()} from {mkt.feed} minute bars. Rules chosen on "
             f"{mkt.dates[1].date()} to {mkt.dates[ta - 1].date()}, tested on {d0} to {d1}. Base cost {c['base_bp']:g} bp "
             "per side._", "", "**Key results**", ""]
    sig = best[best["p_spa_holm"] < 0.05]
    lines.append(f"- **Every combination**: {n_total:,} rules ({ctx['n_rules']:,} look-back x holding combinations from "
                 f"1 to 120 minutes, 4 variants, {len(mkt.tickers)} assets). The best rule of each asset and variant had a "
                 f"discovery net Sharpe of {best['sharpe_discovery'].min():.2f} to {best['sharpe_discovery'].max():.2f}; "
                 f"after accounting for the search (Hansen's SPA test, Holm-adjusted), {len(sig)} of {len(best)} were "
                 "significant.")
    lines.append(f"- **The same best rules on test**: net Sharpe {best['sharpe_test'].min():.2f} to "
                 f"{best['sharpe_test'].max():.2f} (median {best['sharpe_test'].median():.2f}); break-even cost "
                 f"{best['breakeven_test_bp'].min():.2f} to {best['breakeven_test_bp'].max():.2f} bp per side.")
    lines.append("- **Do the rankings persist?** Spearman correlation of each rule's break-even cost between discovery "
                 f"and test: median {ctx['persist']['spearman_breakeven'].median():.2f} "
                 f"(range {ctx['persist']['spearman_breakeven'].min():.2f} to {ctx['persist']['spearman_breakeven'].max():.2f}).")
    acc = ctx["acc"]
    better = acc[(acc["DM_vs_zero"] < 0) & (acc["DM_p"] < 0.05)]
    lines.append(f"- **Learned policy, forecasts**: {len(better)} of {len(acc)} asset-horizon-learner combinations beat "
                 f"the zero forecast on test (Diebold-Mariano, 5 %); best out-of-sample R² {acc['R2_oos_%'].max():.2f} %.")
    pol = test[test.index.get_level_values("model").str.startswith("Learned")]
    lines.append(f"- **Learned policy, trades**: median holding {pol['median_holding_min'].median():.0f} minutes "
                 f"(10th-90th percentile across policies: {pol['p10_holding_min'].median():.0f} to "
                 f"{pol['p90_holding_min'].median():.0f}); {int(ctx['tuned']['deployable'].sum())} of {len(ctx['tuned'])} "
                 "policies passed the validation filter.")
    pos = test[(test["p_hac_holm"] < 0.05) & (test["ann_return_%"] > 0)]
    lines.append(f"- **After costs on test**: {len(pos)} of {len(test)} strategies (best grid rules and learned "
                 "policies) made significantly positive net returns (HAC test, Holm-adjusted, 5 %).")
    if ctx["rob"] is not None:
        g, r = ctx["grid_rob"], ctx["rob"]
        n_pos = int(((g["p_hac_holm"] < 0.05) & (g["stitched"] > 0)).sum() + ((r["p_hac_holm"] < 0.05) & (r["stitched"] > 0)).sum())
        lines.append(f"- **Robustness**: re-selected before each of {len(g.columns) - 3} consecutive test windows, "
                     f"{n_pos} of {len(g) + len(r)} strategy families had a significantly positive stitched net return.")
    trader = ctx["trader"].copy()
    trader["trades"] = trader["trades"].astype(int)
    trader.columns = ["Trades", "Per day", "Median hold (min)", "P10 hold", "P90 hold", "Win rate %",
                      "Gross/trade (bp)", "Net/trade (bp)", "Break-even (bp)", "Profit (USD)", "Sharpe"]
    lines += ["", f"**What a trader would have made, {d0} to {d1}** (USD {c['capital']:,} per strategy, "
              f"{c['base_bp']:g} bp per side)", "", md_table(trader), "",
              f"![Net Sharpe of every look-back x holding combination, discovery vs test]({prefix}F1_grid_heatmaps.png)",
              "", f"![Holding periods chosen by the learned policy]({prefix}F2_holding_periods.png)"]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
