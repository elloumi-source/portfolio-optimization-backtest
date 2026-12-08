# portfolio-optimization-backtest

Multi-asset portfolio construction and backtesting in Python, built on public ETF price data only.

The project compares four allocation rules (equal weight, minimum variance, maximum Sharpe, risk parity) against a 60/40 portfolio and a pure US equity position, with a rolling out-of-sample backtest, transaction costs and standard risk measures (volatility, drawdown, VaR, CVaR).

## What it does

- **Allocation rules** (long-only, fully invested): equal weight, minimum variance, maximum Sharpe ratio, risk parity (equal risk contribution)
- **Backtest**: 3-year rolling estimation window, monthly rebalancing, 10 bps cost on the traded amount, weights drifting between rebalancing dates
- **No look-ahead**: weights are estimated with data up to the close of the rebalancing day and applied from the next trading day (checked by a unit test)
- **Risk metrics**: annualised return and volatility, Sharpe ratio, maximum drawdown, historical VaR and CVaR at 95%, turnover
- **Figures**: performance and drawdowns, efficient frontier, weights over time, risk contribution by asset

## Data

Nine US-listed ETFs covering equities, bonds, gold and real estate, daily adjusted close (dividends and splits included), from the Kaggle dataset [Stock Market Dataset](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset) by Oleh Onyshchak (license CC0: Public Domain). The CSV files used are in `data/`.

| Ticker | Asset class |
|---|---|
| SPY | US equities |
| VGK | Europe equities |
| EEM | Emerging markets equities |
| TLT | US Treasuries 20y+ |
| IEF | US Treasuries 7-10y |
| AGG | US aggregate bonds |
| LQD | US investment grade credit |
| GLD | Gold |
| VNQ | US REITs |

Common sample: 10 March 2005 to 1 April 2020. With a 3-year estimation window, the backtest runs from April 2008 to April 2020 and includes the 2008 financial crisis and the March 2020 crash.

## Quick start

```bash
pip install -r requirements.txt
python run_backtest.py     # prints the results, saves figures in results/
pytest                     # runs the tests
```

```python
import portfolio as pf

prices = pf.load_prices("data")
returns = pf.to_returns(prices)
result = pf.backtest(returns, pf.risk_parity, lookback=756, cost_bps=10)
print(pf.performance_table({"Risk parity": result}))
```

## Results

Backtest from April 2008 to April 2020, monthly rebalancing, 10 bps costs, net of costs:

| Strategy | Ann. return | Ann. vol. | Sharpe | Max drawdown | VaR 95% (1d) | CVaR 95% (1d) | Turnover / yr |
|---|---|---|---|---|---|---|---|
| Equal weight | 5.08% | 10.99% | 0.51 | -30.65% | 0.97% | 1.69% | 33% |
| Minimum variance | 5.22% | 4.97% | 1.05 | -13.70% | 0.41% | 0.72% | 34% |
| Maximum Sharpe | 5.48% | 5.97% | 0.92 | -12.04% | 0.56% | 0.89% | 220% |
| Risk parity | 5.16% | 6.43% | 0.81 | -15.46% | 0.55% | 0.94% | 29% |
| 60/40 (SPY/AGG) | 6.40% | 12.29% | 0.57 | -34.18% | 1.08% | 1.94% | 20% |
| SPY only | 7.53% | 20.84% | 0.45 | -51.48% | 1.90% | 3.29% | 0% |

![Performance and drawdowns](results/performance.png)

What the results show:

- **Diversification reduced risk a lot.** Minimum variance, maximum Sharpe and risk parity had a maximum drawdown between about 12% and 15%, against about 51% for the US equity position and about 34% for the 60/40 portfolio. Their daily 95% CVaR was also much lower.
- **It cost return in this period.** US equities (SPY) returned more per year than all diversified portfolios, because US stocks rose strongly after 2009. The Sharpe ratio of the diversified portfolios is higher, but the investor gave up return for it.
- **Equal weight was not a low-risk portfolio.** Its volatility (about 11%) and drawdown (about 31%) were driven by the three equity ETFs and REITs, which together carry most of its risk (see below).
- **Maximum Sharpe traded a lot** (about 220% turnover per year against about 30% for the others), because estimated expected returns are noisy and change the optimum from one month to the next.

![Risk contribution by asset](results/risk_contributions.png)

Equal weight puts 11% of capital in each ETF, but the risk is concentrated in equities and real estate. Risk parity equalises the contribution of each asset to portfolio variance, which requires holding more bonds.

![Weights over time](results/weights.png)

Minimum variance and maximum Sharpe use a 40% cap per asset. Without a cap, minimum variance would put more than 80% in a single bond ETF (AGG on the first estimation window, IEF on the last one).

![Efficient frontier](results/frontier.png)

## Method

- Daily simple returns from adjusted close prices. Expected returns and covariances are sample estimates over the 756 previous trading days, annualised with 252 days.
- **Minimum variance**: minimise portfolio variance, with weights between 0 and 40% and summing to 1 (SLSQP).
- **Maximum Sharpe**: maximise (expected return - risk-free rate) / volatility, with the same constraints. The risk-free rate is set to 0.
- **Risk parity**: solves the equal risk contribution problem with the log-barrier formulation, minimising 0.5 w'Sw - (1/n) sum(log w), then rescaling the weights to sum to 1.
- **Costs**: 10 bps on the sum of absolute weight changes at each rebalancing, deducted from the return of the following day. The initial investment is not charged.
- **Turnover**: sum of absolute weight changes at rebalancing dates, per year.
- **VaR / CVaR**: historical, at 95%, on daily net returns, shown as losses.
- **Sharpe ratio**: annualised mean daily return divided by annualised volatility, with a risk-free rate of 0.

## Limitations

- **US ETFs priced in US dollars.** A euro-based investor would also face currency risk, which is not modelled.
- **A single sample period** of twelve years. The result depends on it: US equities performed unusually well after 2009.
- **Drawdowns are measured from April 2008**, the start of the backtest. The market fall before that date is not included.
- **The efficient frontier is in-sample.** It uses the full sample and is shown for illustration only. The backtest itself is out-of-sample.
- **Estimation error.** Sample means and covariances are noisy, especially expected returns. This is why maximum Sharpe is unstable. No shrinkage or robust estimator is used.
- **Simple cost model.** A flat 10 bps, with no bid-ask spread, market impact or taxes.
- **Data ends on 1 April 2020**, the last date of the source dataset.

This is an educational project and not investment advice.

## Structure

```
portfolio.py          allocation rules, backtest, risk metrics, efficient frontier
run_backtest.py       runs the study and produces the figures
test_portfolio.py     unit tests
data/                 ETF price files (CC0)
results/              metrics and figures
```
