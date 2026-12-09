
# ============================================================
# RISK ANALYSIS: UNHEDGED VS DAILY VS QUARTERLY FUTURES HEDGE
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path

# Project folders
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_FOLDER = PROJECT_ROOT / "data" / "processed"
OUTPUT_FOLDER = PROJECT_ROOT / "outputs"
TABLE_FOLDER = OUTPUT_FOLDER / "tables"

TABLE_FOLDER.mkdir(parents=True, exist_ok=True)

# Load existing daily and quarterly results
daily_data = pd.read_csv(
    PROCESSED_FOLDER / "futures_hedging_aligned_data.csv",
    index_col=0,
    parse_dates=True
)

quarterly_data = pd.read_csv(
    PROCESSED_FOLDER / "quarterly_hedging_results.csv",
    index_col=0,
    parse_dates=True
)

# Align datasets by date
data = daily_data.join(
    quarterly_data[[
        "Reliance Quarterly Hedged Return",
        "Diversified Portfolio Quarterly Hedged Return"
    ]],
    how="inner"
)
# Define risk calculation function
def calculate_risk_metrics(returns):

    returns = returns.dropna()

    # Annualised volatility
    annualised_volatility = returns.std() * np.sqrt(252)

    # Historical drawdown
    cumulative_returns = (1 + returns).cumprod()
    running_peak = cumulative_returns.cummax()
    drawdowns = cumulative_returns / running_peak - 1
    maximum_drawdown = drawdowns.min()

    # Historical VaR and Expected Shortfall
    var_95 = -returns.quantile(0.05)
    es_95 = -returns[returns <= returns.quantile(0.05)].mean()

    var_99 = -returns.quantile(0.01)
    es_99 = -returns[returns <= returns.quantile(0.01)].mean()

    return {
        "Observations": len(returns),
        "Annualised Volatility": annualised_volatility,
        "Maximum Drawdown": maximum_drawdown,
        "VaR 95%": var_95,
        "ES 95%": es_95,
        "VaR 99%": var_99,
        "ES 99%": es_99
    }


# Define the strategies to compare
strategies = {
    "Nifty 50 Benchmark": data["Nifty 50"],
    "Reliance Unhedged": data["Reliance"],
    "Reliance Daily Hedged": data["Reliance Hedged Return"],
    "Reliance Quarterly Hedged": data["Reliance Quarterly Hedged Return"],

    "Diversified Portfolio Unhedged": data["Diversified Portfolio"],
    "Diversified Portfolio Daily Hedged": data["Diversified Portfolio Hedged Return"],
    "Diversified Portfolio Quarterly Hedged": data["Diversified Portfolio Quarterly Hedged Return"]
}

# Calculate risk metrics
results = []

for strategy_name, returns in strategies.items():

    metrics = calculate_risk_metrics(returns)
    metrics["Strategy"] = strategy_name

    results.append(metrics)

# Create results table
risk_results = pd.DataFrame(results).set_index("Strategy")
# Calculate percentage reduction in risk
risk_metrics = [
    "Annualised Volatility",
    "Maximum Drawdown",
    "VaR 95%",
    "ES 95%",
    "VaR 99%",
    "ES 99%"
]

risk_reduction = []

portfolio_groups = {
    "Reliance": [
        "Reliance Unhedged",
        "Reliance Daily Hedged",
        "Reliance Quarterly Hedged"
    ],
    "Diversified Portfolio": [
        "Diversified Portfolio Unhedged",
        "Diversified Portfolio Daily Hedged",
        "Diversified Portfolio Quarterly Hedged"
    ]
}

for portfolio, strategies_list in portfolio_groups.items():

    unhedged = risk_results.loc[strategies_list[0]]

    for strategy in strategies_list[1:]:

        hedged = risk_results.loc[strategy]

        row = {
            "Portfolio": portfolio,
            "Strategy": strategy
        }

        for metric in risk_metrics:

            reduction = (
                1 - abs(hedged[metric]) / abs(unhedged[metric])
            ) * 100

            row[f"{metric} Reduction (%)"] = reduction

        risk_reduction.append(row)

risk_reduction_df = pd.DataFrame(risk_reduction)

risk_reduction_df.to_csv(
    TABLE_FOLDER / "futures_hedging_risk_reduction.csv",
    index=False
)

print("\nPERCENTAGE REDUCTION IN RISK")
print("=" * 65)
print(risk_reduction_df.round(2).to_string(index=False))

# Save results
risk_results.to_csv(
    TABLE_FOLDER / "futures_hedging_risk_comparison.csv"
)

# Display results
print("\nFUTURES HEDGING RISK COMPARISON")
print("=" * 65)
print(risk_results.round(5))

print("\nResults saved to:")
print(TABLE_FOLDER / "futures_hedging_risk_comparison.csv")
