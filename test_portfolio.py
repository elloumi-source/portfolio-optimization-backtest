import numpy as np
import pandas as pd
import pytest

import portfolio as pf


@pytest.fixture
def returns():
    rng = np.random.default_rng(0)
    n, k = 1500, 5
    vols = np.array([0.005, 0.008, 0.012, 0.015, 0.02])
    corr = np.full((k, k), 0.3) + 0.7 * np.eye(k)
    cov = np.outer(vols, vols) * corr
    data = rng.multivariate_normal(np.full(k, 0.0003), cov, size=n)
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame(data, index=idx, columns=list("ABCDE"))


RULES = [pf.equal_weight, pf.min_variance, pf.max_sharpe, pf.risk_parity]


@pytest.mark.parametrize("rule", RULES)
def test_weights_are_long_only_and_fully_invested(rule, returns):
    w = rule(returns)
    assert w.sum() == pytest.approx(1.0, abs=1e-9)
    assert (w >= -1e-12).all()


def test_equal_weight(returns):
    w = pf.equal_weight(returns)
    assert np.allclose(w, 0.2)


def test_min_variance_beats_equal_weight(returns):
    cov = returns.cov().values
    w_mv = pf.min_variance(returns)
    w_eq = pf.equal_weight(returns)
    assert w_mv @ cov @ w_mv < w_eq @ cov @ w_eq


def test_max_weight_cap_is_respected(returns):
    w = pf.min_variance(returns, max_weight=0.3)
    assert w.max() <= 0.3 + 1e-6


def test_risk_parity_equalises_risk_contributions(returns):
    cov = returns.cov().values
    w = pf.risk_parity(returns)
    rc = pf.risk_contributions(w, cov)
    assert np.allclose(rc, 1 / 5, atol=1e-4)


def test_max_drawdown_known_case():
    # +10%, then -50%, then +10%: peak 1.1, trough 0.55 -> -50%
    r = pd.Series([0.10, -0.50, 0.10])
    assert pf.max_drawdown(r) == pytest.approx(-0.5)


def test_var_cvar_known_case():
    r = pd.Series(np.linspace(-0.10, 0.09, 200))
    var, cvar = pf.var_cvar(r, 0.95)
    assert var > 0
    assert cvar >= var


def test_backtest_has_no_lookahead(returns):
    """Changing returns after date T must not change anything before T."""
    cut = returns.index[1200]
    altered = returns.copy()
    altered.loc[altered.index > cut] = altered.loc[altered.index > cut] * 5

    base = pf.backtest(returns, pf.min_variance, lookback=500)
    alt = pf.backtest(altered, pf.min_variance, lookback=500)

    base_before = base["returns"].loc[:cut]
    alt_before = alt["returns"].loc[:cut]
    assert np.allclose(base_before.values, alt_before.values)
    w_base = base["weights"].loc[:cut]
    w_alt = alt["weights"].loc[:cut]
    assert np.allclose(w_base.values, w_alt.values)


def test_costs_reduce_returns(returns):
    free = pf.backtest(returns, pf.min_variance, lookback=500, cost_bps=0)
    paid = pf.backtest(returns, pf.min_variance, lookback=500, cost_bps=50)
    assert (1 + paid["returns"]).prod() < (1 + free["returns"]).prod()


def test_buy_and_hold_single_asset_matches_asset(returns):
    rule = pf.fixed_weights({"A": 1.0})
    res = pf.backtest(returns, rule, lookback=500, cost_bps=0)
    expected = returns["A"].loc[res["returns"].index]
    assert np.allclose(res["returns"].values, expected.values)


def test_performance_table_columns(returns):
    res = {"eq": pf.backtest(returns, pf.equal_weight, lookback=500)}
    table = pf.performance_table(res)
    assert {"Sharpe", "Max drawdown", "CVaR 95% (1d)"} <= set(table.columns)
