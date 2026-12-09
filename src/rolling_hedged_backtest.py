
# ============================================================
# ROLLING HEDGE RATIO: FUTURES HEDGING BACKTEST
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path

# Project folders
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_FOLDER = PROJECT_ROOT / "data" / "processed"

# Parameters
HEDGE_PERCENTAGE = 0.50

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

daily_data = pd.read_csv(
    PROCESSED_FOLDER / "futures_hedging_aligned_data.csv",
    index_col=0,
    parse_dates=True
)

rolling_ratios = pd.read_csv(
    PROCESSED_FOLDER / "rolling_hedge_ratios.csv",
    index_col=0,
    parse_dates=True
)

futures = pd.read_csv(
    PROCESSED_FOLDER / "nifty_futures_continuous_corrected.csv",
    parse_dates=["Date"]
).set_index("Date")

# ------------------------------------------------------------
# 2. SELECT REQUIRED DATA
# ------------------------------------------------------------

portfolio_data = daily_data[[
    "Reliance",
    "Diversified Portfolio",
    "Reliance Prior-Day Value (₹)",
    "Diversified Portfolio Prior-Day Value (₹)",
    "Reliance Hedged Return",
    "Diversified Portfolio Hedged Return"
]]

futures_data = futures[[
    "Short Futures P&L (₹ per contract)",
    "Prior-Day Futures Contract Notional (₹)"
]]

# Combine all datasets by trading date
data = (
    portfolio_data
    .join(rolling_ratios, how="inner")
    .join(futures_data, how="inner")
)

# Remove observations without a valid rolling hedge ratio
required_columns = [
    "Reliance Rolling Hedge Ratio",
    "Portfolio Rolling Hedge Ratio",
    "Short Futures P&L (₹ per contract)",
    "Prior-Day Futures Contract Notional (₹)"
]

data = data.dropna(subset=required_columns)

# Validate contract notional
if (data["Prior-Day Futures Contract Notional (₹)"] <= 0).any():
    raise ValueError("Invalid futures contract notional found.")

# ------------------------------------------------------------
# 3. CALCULATE ROLLING FUTURES POSITIONS
# ------------------------------------------------------------

# Reliance hedge position
data["Reliance Rolling Hedge Contracts"] = (
    data["Reliance Prior-Day Value (₹)"]
    * data["Reliance Rolling Hedge Ratio"]
    * HEDGE_PERCENTAGE
    / data["Prior-Day Futures Contract Notional (₹)"]
).round().astype(int)

# Diversified portfolio hedge position
data["Portfolio Rolling Hedge Contracts"] = (
    data["Diversified Portfolio Prior-Day Value (₹)"]
    * data["Portfolio Rolling Hedge Ratio"]
    * HEDGE_PERCENTAGE
    / data["Prior-Day Futures Contract Notional (₹)"]
).round().astype(int)

# ------------------------------------------------------------
# 4. CALCULATE FUTURES PROFIT AND LOSS
# ------------------------------------------------------------

data["Reliance Rolling Futures P&L (₹)"] = (
    data["Reliance Rolling Hedge Contracts"]
    * data["Short Futures P&L (₹ per contract)"]
)

data["Portfolio Rolling Futures P&L (₹)"] = (
    data["Portfolio Rolling Hedge Contracts"]
    * data["Short Futures P&L (₹ per contract)"]
)

# ------------------------------------------------------------
# 5. CALCULATE ROLLING HEDGED RETURNS
# ------------------------------------------------------------

data["Reliance Rolling Hedged Return"] = (
    data["Reliance"]
    + data["Reliance Rolling Futures P&L (₹)"]
    / data["Reliance Prior-Day Value (₹)"]
)

data["Portfolio Rolling Hedged Return"] = (
    data["Diversified Portfolio"]
    + data["Portfolio Rolling Futures P&L (₹)"]
    / data["Diversified Portfolio Prior-Day Value (₹)"]
)

# ------------------------------------------------------------
# 6. SAVE RESULTS
# ------------------------------------------------------------

output_file = (
    PROCESSED_FOLDER / "rolling_hedged_backtest.csv"
)

data.to_csv(output_file)

# ------------------------------------------------------------
# 7. DISPLAY RESULTS
# ------------------------------------------------------------

print("\nROLLING HEDGE BACKTEST")
print("=" * 65)

print("Valid observations:", len(data))
print("Start date:", data.index.min().date())
print("End date:", data.index.max().date())

print("\nFirst 10 observations:")

print(data[[
    "Reliance Rolling Hedge Ratio",
    "Reliance Rolling Hedge Contracts",
    "Reliance Rolling Hedged Return",
    "Portfolio Rolling Hedge Ratio",
    "Portfolio Rolling Hedge Contracts",
    "Portfolio Rolling Hedged Return"
]].head(10).round(5))

print("\nAverage futures contracts:")
print(
    data[[
        "Reliance Rolling Hedge Contracts",
        "Portfolio Rolling Hedge Contracts"
    ]].mean().round(2)
)

print("\nResults saved to:")
print(output_file)

# ------------------------------------------------------------
# 8. COMPARE ROLLING HEDGE WITH EXISTING STRATEGIES
# ------------------------------------------------------------

def calculate_risk_metrics(returns):

    returns = returns.dropna()

    annual_volatility = returns.std() * np.sqrt(252)

    wealth = (1 + returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    max_drawdown = drawdown.min()

    var_95 = -returns.quantile(0.05)
    es_95 = -returns[returns <= returns.quantile(0.05)].mean()

    var_99 = -returns.quantile(0.01)
    es_99 = -returns[returns <= returns.quantile(0.01)].mean()

    return {
        "Observations": len(returns),
        "Annualised Volatility": annual_volatility,
        "Maximum Drawdown": max_drawdown,
        "VaR 95%": var_95,
        "ES 95%": es_95,
        "VaR 99%": var_99,
        "ES 99%": es_99
    }


# Compare all strategies over exactly the same dates
strategies = {
    "Reliance Unhedged": data["Reliance"],
    "Reliance Fixed Daily Hedge": data["Reliance Hedged Return"],
    "Reliance Rolling Hedge": data["Reliance Rolling Hedged Return"],

    "Portfolio Unhedged": data["Diversified Portfolio"],
    "Portfolio Fixed Daily Hedge": data["Diversified Portfolio Hedged Return"],
    "Portfolio Rolling Hedge": data["Portfolio Rolling Hedged Return"]
}

risk_results = pd.DataFrame({
    name: calculate_risk_metrics(returns)
    for name, returns in strategies.items()
}).T

# Save risk comparison
risk_results.to_csv(
    PROJECT_ROOT / "outputs" / "tables"
    / "rolling_hedging_risk_comparison.csv"
)

print("\nROLLING HEDGING RISK COMPARISON")
print("=" * 65)
print(risk_results.round(5).to_string())


# ------------------------------------------------------------
# 9. CALCULATE RISK REDUCTION
# ------------------------------------------------------------

comparisons = {
    "Reliance": (
        "Reliance Unhedged",
        "Reliance Fixed Daily Hedge",
        "Reliance Rolling Hedge"
    ),
    "Diversified Portfolio": (
        "Portfolio Unhedged",
        "Portfolio Fixed Daily Hedge",
        "Portfolio Rolling Hedge"
    )
}

metrics = [
    "Annualised Volatility",
    "Maximum Drawdown",
    "VaR 95%",
    "ES 95%",
    "VaR 99%",
    "ES 99%"
]

reduction_results = []

for portfolio, names in comparisons.items():

    unhedged = risk_results.loc[names[0]]

    for strategy_name in names[1:]:

        hedged = risk_results.loc[strategy_name]

        row = {
            "Portfolio": portfolio,
            "Strategy": strategy_name
        }

        for metric in metrics:

            reduction = (
                1 - abs(hedged[metric]) / abs(unhedged[metric])
            ) * 100

            row[f"{metric} Reduction (%)"] = reduction

        reduction_results.append(row)

reduction_df = pd.DataFrame(reduction_results)

reduction_df.to_csv(
    PROJECT_ROOT / "outputs" / "tables"
    / "rolling_hedging_risk_reduction.csv",
    index=False
)

print("\nROLLING HEDGING RISK REDUCTION")
print("=" * 65)
print(reduction_df.round(2).to_string(index=False))

print("\nBoth comparison files have been saved.")
