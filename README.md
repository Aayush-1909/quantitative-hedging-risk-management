# Quantitative Evaluation of Derivative-Based Hedging Strategies in the Indian Equity Market

## Research Report

**Full Research Report:** [Download the Quantitative Hedging Research Report](report/Quantitative_Hedging_Research_Report.docx)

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


## Research Workflow

The research follows a structured quantitative methodology:

1. **Market Data Collection:** Obtain historical daily price data for Reliance Industries, NIFTY 50 and a diversified portfolio of seven Indian equities. Collect historical NIFTY futures and put-option data from NSE archives.

2. **Data Preparation:** Clean and align market data, calculate daily returns, construct the equal-weighted portfolio and prepare continuous near-month futures data.

3. **Baseline Risk Measurement:** Evaluate unhedged portfolios using annualised volatility, Value at Risk (VaR), Expected Shortfall (ES) and maximum drawdown.

4. **Futures Hedging:** Estimate hedge ratios, implement rolling NIFTY futures hedges and evaluate gross and transaction-cost-adjusted performance.

5. **Protective Put Hedging:** Select historical ATM, 2% OTM and 5% OTM put contracts. Model option values and evaluate hedging performance after estimated premiums and transaction costs.

6. **Stress Testing:** Evaluate hedging strategies during historically adverse market periods.

7. **Simulation:** Apply Gaussian Monte Carlo simulation and historical block bootstrap methods to examine potential portfolio risk under simulated market paths.

8. **Comparative Evaluation:** Compare unhedged, futures-hedged and protective-put strategies using common observation periods and consistent risk measures.

9. **Robustness Analysis:** Examine the sensitivity of results to transaction costs, option implied volatility and bootstrap block lengths.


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

## Empirical Results

The final comparison uses 980 common daily observations from 1 November 2022 to 23 October 2026.

### 1. Reliance Industries

| Strategy | Annualised Volatility | Maximum Drawdown | VaR (95%) | ES (95%) |
|---|---:|---:|---:|---:|
| Unhedged | 20.558% | -27.176% | 1.986% | 2.748% |
| Rolling NIFTY Futures (Net) | 16.620% | -21.627% | 1.562% | 2.171% |
| ATM Protective Put (Net) | 19.018% | -24.754% | 1.761% | 2.436% |

### 2. Diversified Equity Portfolio

| Strategy | Annualised Volatility | Maximum Drawdown | VaR (95%) | ES (95%) |
|---|---:|---:|---:|---:|
| Unhedged | 12.124% | -21.446% | 1.241% | 1.712% |
| Rolling NIFTY Futures (Net) | 8.050% | -14.752% | 0.814% | 1.109% |
| ATM Protective Put (Net) | 10.103% | -11.500% | 0.985% | 1.408% |

### Interpretation

- Rolling futures hedging produced the largest reduction in annualised volatility for both portfolios.
- For the diversified portfolio, ATM protective puts produced a smaller maximum drawdown than the futures strategy.
- Futures hedging reduced both volatility and Expected Shortfall, demonstrating its effectiveness in managing portfolio risk.
- Protective puts provided downside protection, but their effectiveness depended on strike selection and option premium costs.

These findings are based on the specified historical sample and modelling assumptions. They do not guarantee future performance.


## Visual Research Results

The following figures summarise key findings from the historical risk analysis and simulation experiments.

### Annualised Volatility Comparison

![Annualised Volatility Comparison](outputs/charts/annualised_volatility_comparison.png)

### Historical Value at Risk (95%)

![Historical VaR Comparison](outputs/charts/historical_var_95_comparison.png)

### Expected Shortfall (95%)

![Historical ES Comparison](outputs/charts/historical_es_95_comparison.png)

### Maximum Drawdown Comparison

![Maximum Drawdown Comparison](outputs/charts/maximum_drawdown_comparison.png)

### Block Bootstrap Analysis

![Block Bootstrap Volatility Comparison](outputs/charts/block_bootstrap_all_strategies_volatility.png)

![Block Bootstrap Expected Shortfall Comparison](outputs/charts/block_bootstrap_all_strategies_es.png)



## Installation and Reproducibility

### Prerequisites

- Python 3.10 or later
- Git
- Jupyter Notebook
- Visual Studio Code (recommended)

### 1. Clone the Repository

```bash
git clone https://github.com/Aayush-1909/quantitative-hedging-risk-management.git
cd quantitative-hedging-risk-management
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Data Sources

The research uses the following data sources:

- Yahoo Finance: Historical daily prices for Reliance Industries, NIFTY 50 and the seven-stock portfolio.
- NSE historical archives: NIFTY index futures and historical put-option contract data.

The repository contains processed datasets and research outputs used in the final analysis. The complete raw NSE options archive is not included because of its size.

To regenerate the full analysis, obtain the required raw market datasets and place them in the corresponding `data/raw/` directories.

### 5. Research Execution Workflow

The project is organised into the following stages:

1. **Data Collection:** Use `notebooks/01_data_collection.ipynb` to download and prepare the underlying market data.
2. **Futures Data Preparation:** Clean historical futures records, select near-month contracts, construct continuous futures data and apply historical lot-size and rollover adjustments.
3. **Futures Hedging:** Execute the relevant scripts in `src/` to calculate daily and quarterly futures hedge positions and returns.
4. **Protective Put Analysis:** Prepare historical options data, select contracts and evaluate protective put strategies.
5. **Risk and Simulation Analysis:** Run the relevant scripts for historical risk measurement, stress testing, Monte Carlo simulation and block bootstrap analysis.
6. **Final Comparison:** Run the final comparison and audit scripts after their required input datasets have been generated.

Individual scripts depend on intermediate datasets produced by earlier stages. They should therefore be executed in the appropriate dependency order rather than run independently.

### 6. Accessing Existing Research Results

Previously generated research outputs are available in the repository:

- `outputs/charts/` – Research visualisations.
- `outputs/tables/` – Empirical results and risk comparisons.
- `outputs/quantitative_hedging_workbook.xlsx` – Consolidated quantitative analysis.
- `report/Quantitative_Hedging_Research_Report.docx` – Full research report.

These files can be inspected without rerunning the complete analysis.

### Reproducibility Note

Some results depend on historical data availability, market contract specifications, modelling assumptions and estimated transaction costs. Re-running data downloads at a later date may produce differences from the archived research results.
