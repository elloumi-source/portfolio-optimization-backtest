"""Run the full study: backtest of five allocation rules on nine ETFs.

Usage:  python run_backtest.py
Outputs: results/metrics.csv and four figures in results/.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import portfolio as pf

DATA_DIR = "data"
OUT_DIR = "results"
LOOKBACK = 756      # 3 years of daily returns
COST_BPS = 10.0     # 10 bps on traded amount
MAX_W = 0.40        # cap for the optimised strategies

NAMES = {
    "SPY": "US equities", "VGK": "Europe equities", "EEM": "EM equities",
    "TLT": "US Treasuries 20y+", "IEF": "US Treasuries 7-10y",
    "AGG": "US aggregate bonds", "LQD": "US investment grade credit",
    "GLD": "Gold", "VNQ": "US REITs",
}


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    prices = pf.load_prices(DATA_DIR)
    rets = pf.to_returns(prices)
    print(f"Universe: {list(prices.columns)}")
    print(f"Sample: {prices.index[0].date()} -> {prices.index[-1].date()} "
          f"({len(rets)} daily returns)")

    strategies = {
        "Equal weight": (pf.equal_weight, {}),
        "Minimum variance": (pf.min_variance, {"max_weight": MAX_W}),
        "Maximum Sharpe": (pf.max_sharpe, {"max_weight": MAX_W}),
        "Risk parity": (pf.risk_parity, {}),
        "60/40 (SPY/AGG)": (pf.fixed_weights({"SPY": 0.6, "AGG": 0.4}), {}),
        "SPY only": (pf.fixed_weights({"SPY": 1.0}), {}),
    }
    results = {
        name: pf.backtest(rets, rule, LOOKBACK, COST_BPS, kwargs)
        for name, (rule, kwargs) in strategies.items()
    }

    first = min(r["returns"].index[0] for r in results.values())
    last = max(r["returns"].index[-1] for r in results.values())
    print(f"Backtest: {first.date()} -> {last.date()}")

    table = pf.performance_table(results)
    table.to_csv(os.path.join(OUT_DIR, "metrics.csv"))
    pd.set_option("display.width", 200)
    print(table.round(4))

    # ---------------- Figure 1: wealth and drawdowns ----------------
    colors = {
        "Equal weight": "#1f77b4", "Minimum variance": "#2ca02c",
        "Maximum Sharpe": "#d62728", "Risk parity": "#9467bd",
        "60/40 (SPY/AGG)": "#7f7f7f", "SPY only": "#000000",
    }
    fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True,
                           gridspec_kw={"height_ratios": [2, 1]})
    for name, res in results.items():
        wealth = 100 * (1 + res["returns"]).cumprod()
        ls = "--" if name in ("SPY only", "60/40 (SPY/AGG)") else "-"
        ax[0].plot(wealth.index, wealth, label=name, color=colors[name],
                   lw=1.4, ls=ls)
        dd = pf.drawdown_series(res["returns"])
        ax[1].plot(dd.index, 100 * dd, color=colors[name], lw=1.0, ls=ls)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("Value of 100 invested (log scale)")
    ax[0].set_title("Backtest: monthly rebalancing, 10 bps costs, 3-year rolling window")
    ax[0].legend(ncol=3, fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].set_ylabel("Drawdown (%)")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "performance.png"), dpi=150)
    plt.close(fig)

    # ---------------- Figure 2: efficient frontier (in-sample) ----------------
    vols, mus = pf.efficient_frontier(rets)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(100 * vols, 100 * mus, color="#1f77b4", lw=2, label="Long-only frontier")
    mu, cov = pf._stats(rets)
    for i, t in enumerate(rets.columns):
        ax.scatter(100 * np.sqrt(cov[i, i]), 100 * mu[i], color="#444444", zorder=3)
        ax.annotate(t, (100 * np.sqrt(cov[i, i]), 100 * mu[i]),
                    textcoords="offset points", xytext=(5, 4), fontsize=9)
    eq = np.full(len(mu), 1 / len(mu))
    ax.scatter(100 * np.sqrt(eq @ cov @ eq), 100 * (eq @ mu), color="#d62728",
               marker="*", s=160, zorder=4, label="Equal weight")
    ax.set_xlabel("Annualised volatility (%)")
    ax.set_ylabel("Annualised mean return (%)")
    ax.set_title("Efficient frontier, full sample (in-sample, for illustration)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "frontier.png"), dpi=150)
    plt.close(fig)

    # ---------------- Figure 3: weights over time ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for a, name in zip(ax, ["Minimum variance", "Risk parity"]):
        w = results[name]["weights"]
        a.stackplot(w.index, 100 * w.T.values, labels=w.columns, alpha=0.9)
        a.set_title(f"{name}: weights at each rebalancing")
        a.set_ylim(0, 100)
    ax[0].set_ylabel("Weight (%)")
    ax[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "weights.png"), dpi=150)
    plt.close(fig)

    # ---------------- Figure 4: risk contributions at the last date ----------------
    window = rets.iloc[-LOOKBACK:]
    cov_last = window.cov().values * pf.TRADING_DAYS
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.27
    x = np.arange(rets.shape[1])
    for k, name in enumerate(["Equal weight", "Minimum variance", "Risk parity"]):
        w = strategies[name][0](window, **strategies[name][1])
        ax.bar(x + (k - 1) * width, 100 * pf.risk_contributions(w, cov_last),
               width, label=name, color=colors[name])
    ax.set_xticks(x)
    ax.set_xticklabels(rets.columns)
    ax.set_ylabel("Share of portfolio variance (%)")
    ax.set_title("Risk contribution by asset (last 3 years of the sample)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "risk_contributions.png"), dpi=150)
    plt.close(fig)

    # average weights summary
    avg = pd.DataFrame({n: results[n]["weights"].mean()
                        for n in ["Equal weight", "Minimum variance",
                                  "Maximum Sharpe", "Risk parity"]})
    avg.to_csv(os.path.join(OUT_DIR, "average_weights.csv"))
    print("\nAverage weights:")
    print((100 * avg).round(1))


if __name__ == "__main__":
    main()
