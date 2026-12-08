"""Multi-asset portfolio construction and backtesting toolkit.

Allocation rules (long-only, fully invested):
    - equal weight
    - minimum variance
    - maximum Sharpe ratio
    - risk parity (equal risk contribution)

Backtest: rolling-window estimation, monthly rebalancing, proportional
transaction costs. Weights are estimated with data up to the close of the
rebalancing day and applied to the returns of the following days, so the
backtest never uses information from the future.

Risk metrics: annualised return and volatility, Sharpe ratio, maximum
drawdown, historical VaR and CVaR.
"""

from __future__ import annotations

import glob
import os
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_prices(data_dir: str, column: str = "Adj Close") -> pd.DataFrame:
    """Load one CSV per ticker (Date, ..., Adj Close, ...) into a price table.

    Only the dates shared by all tickers are kept.
    """
    frames = {}
    for path in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        ticker = os.path.splitext(os.path.basename(path))[0]
        df = pd.read_csv(path, parse_dates=["Date"]).set_index("Date")
        frames[ticker] = df[column]
    if not frames:
        raise FileNotFoundError(f"No CSV file found in {data_dir}")
    prices = pd.concat(frames, axis=1).sort_index().dropna()
    return prices


def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily simple returns."""
    return prices.pct_change().dropna()


# --------------------------------------------------------------------------
# Allocation rules. Each takes a window of daily returns and returns weights.
# --------------------------------------------------------------------------
def _stats(window: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    mu = window.mean().values * TRADING_DAYS
    cov = window.cov().values * TRADING_DAYS
    return mu, cov


def equal_weight(window: pd.DataFrame, **_) -> np.ndarray:
    n = window.shape[1]
    return np.full(n, 1.0 / n)


def min_variance(window: pd.DataFrame, max_weight: float = 1.0, **_) -> np.ndarray:
    _, cov = _stats(window)
    n = len(cov)
    w0 = np.full(n, 1.0 / n)
    res = minimize(
        lambda w: w @ cov @ w,
        w0,
        jac=lambda w: 2 * cov @ w,
        bounds=[(0.0, max_weight)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        method="SLSQP",
        options={"maxiter": 500, "ftol": 1e-12},
    )
    return _clean(res.x)


def max_sharpe(
    window: pd.DataFrame, max_weight: float = 1.0, risk_free: float = 0.0, **_
) -> np.ndarray:
    mu, cov = _stats(window)
    n = len(mu)
    w0 = np.full(n, 1.0 / n)

    def neg_sharpe(w):
        vol = np.sqrt(w @ cov @ w)
        return -(w @ mu - risk_free) / vol

    res = minimize(
        neg_sharpe,
        w0,
        bounds=[(0.0, max_weight)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        method="SLSQP",
        options={"maxiter": 500, "ftol": 1e-12},
    )
    return _clean(res.x)


def risk_parity(window: pd.DataFrame, **_) -> np.ndarray:
    """Equal risk contribution, solved with the log-barrier formulation.

    Minimise 0.5 w' S w - (1/n) sum(log w), then rescale so weights sum to 1.
    At the optimum every asset contributes the same share of portfolio risk.
    """
    _, cov = _stats(window)
    n = len(cov)
    b = 1.0 / n
    w0 = np.full(n, 1.0 / n)
    res = minimize(
        lambda w: 0.5 * w @ cov @ w - b * np.log(w).sum(),
        w0,
        jac=lambda w: cov @ w - b / w,
        bounds=[(1e-9, None)] * n,
        method="L-BFGS-B",
        options={"maxiter": 1000, "ftol": 1e-14, "gtol": 1e-10},
    )
    w = res.x
    return w / w.sum()


def fixed_weights(weights: dict[str, float]) -> Callable[..., np.ndarray]:
    """Static target allocation, e.g. 60/40, rebalanced at each date."""

    def rule(window: pd.DataFrame, **_) -> np.ndarray:
        w = np.array([weights.get(c, 0.0) for c in window.columns], dtype=float)
        return w / w.sum()

    return rule


def _clean(w: np.ndarray) -> np.ndarray:
    w = np.clip(w, 0.0, None)
    return w / w.sum()


def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Share of total portfolio variance contributed by each asset."""
    marginal = cov @ weights
    contrib = weights * marginal
    return contrib / contrib.sum()


# --------------------------------------------------------------------------
# Backtest
# --------------------------------------------------------------------------
def backtest(
    returns: pd.DataFrame,
    rule: Callable[..., np.ndarray],
    lookback: int = 756,
    cost_bps: float = 10.0,
    rule_kwargs: dict | None = None,
) -> dict:
    """Rolling backtest with monthly rebalancing and transaction costs.

    At the last trading day of each month (once `lookback` days of history are
    available) the rule is fitted on the previous `lookback` daily returns, and
    the new weights are applied from the next trading day. Between rebalancing
    dates weights drift with asset returns. Costs are `cost_bps` basis points
    on the traded amount (sum of absolute weight changes).

    Returns a dict with daily net returns, weights at each rebalancing date,
    and the turnover of each rebalancing.
    """
    rule_kwargs = rule_kwargs or {}
    n_assets = returns.shape[1]
    values = returns.values
    index = returns.index

    month_end = pd.Series(index, index=index).groupby(
        [index.year, index.month]
    ).transform("max")
    is_rebalance = (index == month_end.values)

    port_ret = []
    port_dates = []
    weights_hist = {}
    turnover_hist = {}

    w = None  # current (drifted) weights
    pending_cost = 0.0
    for i in range(len(index)):
        # 1) apply the return of day i with the weights decided earlier
        if w is not None:
            r = values[i]
            gross = float(w @ r)
            net = gross - pending_cost
            pending_cost = 0.0
            port_ret.append(net)
            port_dates.append(index[i])
            w = w * (1.0 + r) / (1.0 + gross)  # drift

        # 2) at the close of a rebalancing day, choose new weights
        if is_rebalance[i] and i + 1 >= lookback:
            window = returns.iloc[i + 1 - lookback : i + 1]
            target = rule(window, **rule_kwargs)
            old = w if w is not None else np.zeros(n_assets)
            traded = np.abs(target - old).sum()
            if w is not None:
                pending_cost = traded * cost_bps / 1e4
            else:
                pending_cost = 0.0  # initial investment: no cost charged
            weights_hist[index[i]] = target
            turnover_hist[index[i]] = traded if w is not None else 0.0
            w = target.copy()

    ret = pd.Series(port_ret, index=port_dates, name="return")
    weights = pd.DataFrame(weights_hist, index=returns.columns).T
    turnover = pd.Series(turnover_hist, name="turnover")
    return {"returns": ret, "weights": weights, "turnover": turnover}


# --------------------------------------------------------------------------
# Risk and performance metrics
# --------------------------------------------------------------------------
def max_drawdown(returns: pd.Series) -> float:
    wealth = (1 + returns).cumprod()
    peak = wealth.cummax()
    return float((wealth / peak - 1).min())


def drawdown_series(returns: pd.Series) -> pd.Series:
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax() - 1


def var_cvar(returns: pd.Series, level: float = 0.95) -> tuple[float, float]:
    """Historical daily VaR and CVaR (expected shortfall), as positive losses."""
    q = returns.quantile(1 - level)
    var = -float(q)
    cvar = -float(returns[returns <= q].mean())
    return var, cvar


def performance_table(
    results: dict[str, dict], risk_free: float = 0.0
) -> pd.DataFrame:
    rows = {}
    for name, res in results.items():
        r = res["returns"]
        n_years = len(r) / TRADING_DAYS
        total = float((1 + r).prod())
        cagr = total ** (1 / n_years) - 1
        vol = float(r.std() * np.sqrt(TRADING_DAYS))
        ann_mean = float(r.mean() * TRADING_DAYS)
        sharpe = (ann_mean - risk_free) / vol
        var, cvar = var_cvar(r, 0.95)
        mdd = max_drawdown(r)
        turnover = res["turnover"].sum() / n_years if len(res["turnover"]) else 0.0
        rows[name] = {
            "Ann. return": cagr,
            "Ann. volatility": vol,
            "Sharpe": sharpe,
            "Max drawdown": mdd,
            "VaR 95% (1d)": var,
            "CVaR 95% (1d)": cvar,
            "Turnover (per year)": turnover,
        }
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------
# Efficient frontier (long-only, full sample)
# --------------------------------------------------------------------------
def efficient_frontier(
    returns: pd.DataFrame, n_points: int = 40
) -> tuple[np.ndarray, np.ndarray]:
    """Long-only efficient frontier computed on the whole sample (in-sample)."""
    mu, cov = _stats(returns)
    n = len(mu)
    targets = np.linspace(mu.min(), mu.max(), n_points)
    vols, rets = [], []
    w0 = np.full(n, 1.0 / n)
    for t in targets:
        res = minimize(
            lambda w: w @ cov @ w,
            w0,
            jac=lambda w: 2 * cov @ w,
            bounds=[(0.0, 1.0)] * n,
            constraints=[
                {"type": "eq", "fun": lambda w: w.sum() - 1.0},
                {"type": "eq", "fun": lambda w, t=t: w @ mu - t},
            ],
            method="SLSQP",
            options={"maxiter": 500, "ftol": 1e-12},
        )
        if res.success:
            vols.append(float(np.sqrt(res.x @ cov @ res.x)))
            rets.append(float(res.x @ mu))
    return np.array(vols), np.array(rets)
