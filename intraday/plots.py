"""Figures, saved as PNG."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def intraday_profile(prof, tickers, d):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(len(prof))
    for t in tickers:
        ax1.plot(x, prof[(t, "std_bp")], label=t)
        ax2.plot(x, prof[(t, "volume_%")], label=t)
    for ax, title in ((ax1, "Volatility of 5-minute returns (bp)"), (ax2, "Share of daily volume (%)")):
        ax.set_xticks(x[::12], prof.index[::12])
        ax.set_title(title)
        ax.legend(fontsize=8)
    _save(fig, d / "01_intraday_profile_train.png")


def acf_and_vr(acf, vr, d):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.2))
    acf.T.plot.bar(ax=ax1, rot=0)
    ax1.axhline(0, color="grey", lw=0.6)
    ax1.set_title("Autocorrelation of 1-minute returns (train)")
    for t in vr.index.get_level_values(0).unique():
        s = vr.loc[t, "VR"]
        ax2.plot(s.index, s.values, marker="o", label=t)
    ax2.axhline(1, color="grey", lw=0.6, ls="--")
    ax2.set_xlabel("Horizon q (minutes)")
    ax2.set_title("Variance ratio VR(q) vs 1-minute returns (1 = random walk)")
    ax2.legend(fontsize=8)
    _save(fig, d / "02_autocorrelation_variance_ratio_train.png")


def overnight(cum, t, d):
    fig, ax = plt.subplots(figsize=(13, 4.2))
    (100 * cum).plot(ax=ax)
    ax.set_title(f"{t}: cumulative log return earned overnight vs during the session (%)")
    ax.set_xlabel("")
    _save(fig, d / "03_overnight_vs_intraday.png")


def momentum(hh_by_ticker, nets, d):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax = axes[0]
    for t, hh in hh_by_ticker.items():
        h = hh.dropna()
        ax.scatter(1e4 * h["r_first"], 1e4 * h["r_last"], s=2, alpha=0.25, label=t)
    ax.set_xlabel("First half-hour incl. overnight (bp)")
    ax.set_ylabel("Last half-hour (bp)")
    ax.set_title("Intraday momentum: does the start predict the end?")
    ax.legend(fontsize=8, markerscale=4)
    ax = axes[1]
    for name, net in nets.items():
        ax.plot(net.index, 100 * net.cumsum(), label=name)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_title("Long-short momentum, cumulative net return at base cost (%)")
    ax.legend(fontsize=8)
    _save(fig, d / "04_intraday_momentum.png")


def cost_curves(table, scenarios, d, top=8):
    """Net Sharpe ratio on test as a function of the cost per side."""
    cols = [f"sharpe@{s:g}bp" for s in scenarios]
    best = table.sort_values("sharpe@0bp", ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(13, 5))
    for idx, row in best.iterrows():
        ax.plot(scenarios, row[cols].values.astype(float), marker="o", label=" · ".join(map(str, idx)))
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("Cost per side (basis points)")
    ax.set_ylabel("Net Sharpe ratio on test")
    ax.set_title(f"The {top} strategies with the highest gross Sharpe on test: what costs do to them")
    ax.legend(fontsize=7, ncol=2)
    _save(fig, d / "05_cost_curves_test.png")


def vol_forecasts(rv, fc, t, days, d):
    a, b = days
    fig, ax = plt.subplots(figsize=(13, 4.5))
    idx = rv.index[a:b]
    ax.plot(idx, 100 * np.sqrt(252 * rv[t].iloc[a:b]), color="lightgrey", lw=0.8, label="Realized (5-min + overnight)")
    for m in ("HAR", "GARCH"):
        ax.plot(idx, 100 * np.sqrt(252 * fc[m][t].iloc[a:b].astype(float)), lw=1, label=f"{m} forecast")
    ax.set_ylabel("Annualised volatility (%)")
    ax.set_title(f"{t}: next-day volatility, realized vs forecast (test)")
    ax.legend(fontsize=8)
    _save(fig, d / "06_volatility_forecasts_test.png")


def vol_portfolio(rets, capital, path, title, cuts=None):
    fig, ax = plt.subplots(figsize=(13, 4.8))
    for n in rets.columns:
        style = {"lw": 2.0, "color": "black"} if n == "Buy & hold" else {"lw": 1.1}
        ax.plot(rets.index, capital * np.cumprod(1 + rets[n].values), label=n, **style)
    for c in cuts or []:
        ax.axvline(c, color="grey", lw=0.6, ls=":")
    ax.set_title(title)
    ax.set_ylabel("USD")
    ax.legend(fontsize=8)
    _save(fig, path)


def robustness(table, windows, d):
    fig, ax = plt.subplots(figsize=(13, 5))
    width, x = 0.8 / len(table), np.arange(len(windows))
    for i, (idx, row) in enumerate(table.iterrows()):
        ax.bar(x + i * width, row[windows].values.astype(float), width, label=" · ".join(map(str, idx)))
    ax.set_xticks(x + 0.4 - width / 2, windows)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_ylabel("Net Sharpe ratio at base cost")
    ax.set_title("Strategy families (equal weight across assets) on each test window")
    ax.legend(fontsize=6, ncol=4)
    _save(fig, d / "08_robustness_families.png")


def grid_heatmaps(heat, d):
    """Net Sharpe of every look-back x holding combination (momentum long-short)."""
    tickers = list(heat)
    fig, axes = plt.subplots(len(tickers), 2, figsize=(12, 4.2 * len(tickers)), squeeze=False)
    for i, t in enumerate(tickers):
        rules, sh_d, sh_t = heat[t]
        Ls = sorted({r[0] for r in rules})
        Hs = sorted({r[1] for r in rules})
        lim = np.nanpercentile(np.abs(np.r_[sh_d, sh_t]), 98) or 1.0
        for j, (vals, name) in enumerate(((sh_d, "discovery"), (sh_t, "test"))):
            M = np.full((len(Ls), len(Hs)), np.nan)
            for (L, h), v in zip(rules, vals):
                M[Ls.index(L), Hs.index(h)] = v
            ax = axes[i, j]
            im = ax.imshow(M, origin="lower", aspect="auto", cmap="RdBu", vmin=-lim, vmax=lim,
                           extent=[0.5, len(Hs) + 0.5, 0.5, len(Ls) + 0.5])
            ticks = np.linspace(0, len(Hs) - 1, min(len(Hs), 7)).astype(int)
            ax.set_xticks(ticks + 1, [Hs[k] for k in ticks])
            ticks = np.linspace(0, len(Ls) - 1, min(len(Ls), 7)).astype(int)
            ax.set_yticks(ticks + 1, [Ls[k] for k in ticks])
            ax.set_xlabel("Holding period (minutes)")
            ax.set_ylabel("Look-back (minutes)")
            ax.set_title(f"{t}, momentum long-short: net Sharpe on {name}")
            fig.colorbar(im, ax=ax)
    _save(fig, d / "F1_grid_heatmaps.png")


def holding_histograms(strategies, tuned, mkt, days, d):
    """Distribution of holding periods of each asset's best learned policy on test."""
    from .engine import trades

    a, b = days
    sub = mkt.slice(a, b)
    tickers = list(dict.fromkeys(k[0] for k in strategies))
    fig, axes = plt.subplots(int(np.ceil(len(tickers) / 2)), 2, figsize=(13, 3.8 * np.ceil(len(tickers) / 2)), squeeze=False)
    for ax in axes.flat[len(tickers):]:
        ax.set_visible(False)
    for ax, t in zip(axes.flat, tickers):
        pool = tuned[tuned["asset"] == t].sort_values("sharpe", ascending=False).iloc[0]
        key = (t, f"Learned ({pool['learner']})", pool["side"])
        tr = trades(strategies[key][a:b], sub.assets[t], sub.L1, grid="1min")
        if len(tr):
            ax.hist(tr["bars"], bins=np.arange(1, max(tr["bars"].max(), 2) + 2) - 0.5 if tr["bars"].max() <= 120 else 60)
        ax.set_xlabel("Minutes held")
        ax.set_ylabel("Trades")
        ax.set_title(f"{t}: {pool['learner']} {pool['side']}, {len(tr):,} trades on test")
    _save(fig, d / "F2_holding_periods.png")


def learning_curve(lc, sizes, d):
    """Test accuracy as a function of the number of stocks the model learned from."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    for learner, style in (("GBM", "-o"), ("Ridge", "--s")):
        if learner not in lc.index.get_level_values(0):
            continue
        g = lc.xs(learner, level="learner").sort_values("stocks_in_training")
        x = g["stocks_in_training"].values
        ax1.plot(x, g["IC_all"], style, label=f"{learner}: all stocks")
        if "IC_unseen" in g:
            ax1.plot(x, g["IC_unseen"], style, alpha=0.45, label=f"{learner}: stocks not in training")
        ax2.plot(x, g["R2_%_all"], style, label=learner)
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks([1] + list(sizes), [1] + list(sizes))
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_xlabel("Stocks in the training data (1 = each stock on its own)")
        ax.legend(fontsize=8)
    ax1.set_title("Information coefficient on test")
    ax2.set_title("Out-of-sample R² of relative returns on test (%)")
    _save(fig, d / "X1_learning_curve.png")


def cross_portfolio(nets, capital, d):
    fig, ax = plt.subplots(figsize=(13, 4.8))
    for (model, side), net in nets.items():
        ax.plot(net.index, capital * np.cumprod(1 + net.values), label=f"{model}, {side.replace('_', '-')}")
    ax.axhline(capital, color="grey", lw=0.6, ls="--")
    ax.set_title("Ranking portfolios on test, net of costs (USD)")
    ax.legend(fontsize=8)
    _save(fig, d / "X2_portfolios_test.png")
