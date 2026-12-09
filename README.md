# Quantitative Evaluation of Derivative-Based Hedging Strategies in the Indian Equity Market

## Project Overview

This research project evaluates the effectiveness of derivative-based hedging strategies in managing downside risk in the Indian equity market.

The study compares NIFTY 50 index futures and protective put options across two underlying portfolios:

- Reliance Industries Ltd. — single-stock portfolio.
- Diversified Equity Portfolio — equally weighted portfolio of seven Indian equities.

The objective is to evaluate how different hedging strategies affect portfolio volatility, Value at Risk (VaR), Expected Shortfall (ES), maximum drawdown, and overall risk-adjusted performance.

## Research Objectives

1. Measure the historical risk characteristics of the selected portfolios.
2. Evaluate minimum-variance and rolling hedge ratios using NIFTY 50 futures.
3. Compare daily and quarterly futures hedging strategies.
4. Assess protective put strategies using ATM, 2% OTM and 5% OTM options.
5. Incorporate transaction costs and slippage into hedging performance.
6. Conduct historical stress testing and Monte Carlo simulations.
7. Compare Gaussian simulation results with historical block bootstrap results.

## Methodology

The research combines historical market data analysis, derivative pricing, portfolio risk measurement and simulation techniques.

### Futures Hedging
- Minimum-variance hedge ratios.
- Rolling hedge ratios using historical covariance and variance.
- Daily and quarterly rebalancing.
- Futures rollover adjustments.
- Transaction cost and slippage sensitivity analysis.

### Protective Put Hedging
- ATM, 2% OTM and 5% OTM protective puts.
- Historical NIFTY option contract data.
- Black–Scholes-based daily option valuation.
- Premium, payoff and transaction cost analysis.
- Implied volatility sensitivity analysis.

### Risk Measurement
- Annualised volatility.
- Maximum drawdown.
- 95% and 99% Value at Risk.
- 95% and 99% Expected Shortfall.
- Cumulative portfolio returns.
- Risk reduction relative to unhedged portfolios.

### Simulation and Stress Testing
- Historical stress-period analysis.
- Gaussian Monte Carlo simulation.
- Historical block bootstrap simulation.
- Block-length sensitivity analysis.

## Key Findings

The empirical comparison indicates that:

- Rolling NIFTY futures hedging provided the strongest overall volatility and downside-risk reduction for the diversified portfolio.
- ATM protective puts reduced maximum drawdown more effectively than futures in the diversified portfolio during the common comparison period.
- More deeply out-of-the-money protective puts did not consistently provide effective risk reduction.
- Transaction costs and hedge rebalancing frequency influence net hedging performance.
- Simulation results depend on the assumptions used to model return distributions.

## Technology Stack

- Python
- Pandas
- NumPy
- Matplotlib
- yfinance
- Excel
- Jupyter Notebook
- Git and GitHub

## Repository Structure

```text
quantitative-hedging-project/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── 01_data_collection.ipynb
│
├── outputs/
│   ├── charts/
│   ├── tables/
│   ├── Final_Comparison.xlsx
│   └── quantitative_hedging_workbook.xlsx
│
├── report/
│   └── Quantitative_Hedging_Research_Report.docx
│
├── src/
│   └── Python research and analysis scripts
│
├── .gitignore
└── README.md
```

## Limitations

- NIFTY 50 index hedging introduces basis risk when hedging individual stocks or diversified portfolios.
- Black–Scholes option valuations rely on simplifying assumptions, including constant implied volatility between observations.
- Historical market behaviour may not represent future market conditions.
- Gaussian simulations do not fully capture fat tails and volatility clustering.
- Transaction costs and slippage are modelled estimates rather than actual broker execution records.

## Research Scope

The analysis uses Indian equity and derivatives market data covering approximately October 2021 to October 2026, subject to strategy-specific data availability and alignment.

The findings are historical and model-dependent, and should not be interpreted as investment recommendations.

## Author

Quantitative Finance and Risk Management Research Project

**Tools:** Python, Excel and GitHub