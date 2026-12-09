
# ============================================================
# NET HEDGING PERFORMANCE ANALYSIS
# Gross returns vs returns after transaction costs and slippage
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path

# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
TABLES = PROJECT_ROOT / "outputs" / "tables"

TABLES.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

backtest = pd.read_csv(
    PROCESSED / "rolling_hedged_backtest.csv",
    parse_dates=["Date"]
).set_index("Date").sort_index()

costs = pd.read_csv(
    PROCESSED / "futures_slippage_daily_results.csv",
    parse_dates=["Date"]
)

# ------------------------------------------------------------
# 3. DEFINE STRATEGY MAPPINGS
# ------------------------------------------------------------

strategies = {
    "Reliance": {
        "unhedged": "Reliance",
        "gross_hedged": "Reliance Rolling Hedged Return",
        "prior_value": "Reliance Prior-Day Value (₹)",
        "cost_strategy": "Reliance Rolling"
    },

    "Diversified Portfolio": {
        "unhedged": "Diversified Portfolio",
        "gross_hedged": "Portfolio Rolling Hedged Return",
        "prior_value": "Diversified Portfolio Prior-Day Value (₹)",
        "cost_strategy": "Portfolio Rolling"
    }
}

# ------------------------------------------------------------
# 4. PERFORMANCE METRICS FUNCTION
# ------------------------------------------------------------

def calculate_metrics(returns):

    returns = returns.dropna()

    annual_volatility = (
        returns.std(ddof=1) * np.sqrt(252)
    )

    wealth = (1 + returns).cumprod()

    running_peak = wealth.cummax()

    drawdown = wealth / running_peak - 1

    max_drawdown = drawdown.min()

    var_95 = -returns.quantile(0.05)
    var_99 = -returns.quantile(0.01)

    es_95 = -returns[returns <= returns.quantile(0.05)].mean()
    es_99 = -returns[returns <= returns.quantile(0.01)].mean()

    cumulative_return = wealth.iloc[-1] - 1

    return {
        "Observations": len(returns),
        "Cumulative Return (%)": cumulative_return * 100,
        "Annualised Volatility (%)": annual_volatility * 100,
        "Maximum Drawdown (%)": max_drawdown * 100,
        "VaR 95 (%)": var_95 * 100,
        "ES 95 (%)": es_95 * 100,
        "VaR 99 (%)": var_99 * 100,
        "ES 99 (%)": es_99 * 100
    }


# ------------------------------------------------------------
# 5. CALCULATE GROSS AND NET RETURNS
# ------------------------------------------------------------

scenario_names = [
    "Low (0.5 bps)",
    "Moderate (1 bp)",
    "High (2 bps)"
]

daily_results = []
summary_results = []

for asset, mapping in strategies.items():

    unhedged = backtest[mapping["unhedged"]]
    gross_hedged = backtest[mapping["gross_hedged"]]
    prior_value = backtest[mapping["prior_value"]]

    # Unhedged performance
    summary_results.append({
        "Asset": asset,
        "Strategy": "Unhedged",
        "Scenario": "No hedge",
        **calculate_metrics(unhedged)
    })

    # Hedged performance before costs
    summary_results.append({
        "Asset": asset,
        "Strategy": "Rolling Hedged",
        "Scenario": "Before costs",
        **calculate_metrics(gross_hedged)
    })

    # --------------------------------------------------------
    # NET PERFORMANCE UNDER EACH SLIPPAGE SCENARIO
    # --------------------------------------------------------

    for scenario in scenario_names:

        selected_costs = costs[
            (costs["Strategy"] == mapping["cost_strategy"])
            & (costs["Slippage Scenario"] == scenario)
        ].copy()

        selected_costs = selected_costs.set_index("Date").sort_index()

        # Align cost data with backtest dates
        aligned = pd.concat(
            [
                gross_hedged.rename("Gross Hedged Return"),
                prior_value.rename("Prior-Day Portfolio Value"),
                selected_costs["All-in Transaction Cost (₹)"]
            ],
            axis=1,
            join="inner"
        ).dropna()

        if len(aligned) != len(backtest):
            raise ValueError(
                f"Date mismatch for {asset}, {scenario}. "
                f"Backtest rows: {len(backtest)}, "
                f"aligned rows: {len(aligned)}"
            )

        # Convert rupee costs into a return deduction
        aligned["Cost as Return"] = (
            aligned["All-in Transaction Cost (₹)"]
            / aligned["Prior-Day Portfolio Value"]
        )

        # Net hedged return
        aligned["Net Hedged Return"] = (
            aligned["Gross Hedged Return"]
            - aligned["Cost as Return"]
        )

        # Save daily results
        daily = pd.DataFrame({
            "Date": aligned.index,
            "Asset": asset,
            "Scenario": scenario,
            "Unhedged Return": unhedged.loc[aligned.index].values,
            "Gross Hedged Return": aligned["Gross Hedged Return"].values,
            "Transaction Cost (₹)": aligned[
                "All-in Transaction Cost (₹)"
            ].values,
            "Cost as Return": aligned["Cost as Return"].values,
            "Net Hedged Return": aligned["Net Hedged Return"].values
        })

        daily_results.append(daily)

        # Performance summary
        summary_results.append({
            "Asset": asset,
            "Strategy": "Rolling Hedged",
            "Scenario": scenario,
            **calculate_metrics(aligned["Net Hedged Return"])
        })


# ------------------------------------------------------------
# 6. COMBINE DAILY RESULTS
# ------------------------------------------------------------

daily_output = pd.concat(
    daily_results,
    ignore_index=True
)

daily_output.to_csv(
    PROCESSED / "net_hedged_daily_returns.csv",
    index=False
)


# ------------------------------------------------------------
# 7. COMBINE PERFORMANCE SUMMARY
# ------------------------------------------------------------

summary = pd.DataFrame(summary_results)

summary.to_csv(
    TABLES / "net_hedging_performance_summary.csv",
    index=False
)


# ------------------------------------------------------------
# 8. DISPLAY RESULTS
# ------------------------------------------------------------

print("\nNET HEDGING PERFORMANCE ANALYSIS")
print("=" * 100)

print(
    summary.round(3).to_string(index=False)
)

print("\nDaily net returns saved to:")
print(PROCESSED / "net_hedged_daily_returns.csv")

print("\nPerformance summary saved to:")
print(TABLES / "net_hedging_performance_summary.csv")

print("\nAnalysis completed successfully.")
