
# ============================================================
# RISK-COST TRADE-OFF ANALYSIS
# Reliance vs Diversified Portfolio
# ============================================================

import pandas as pd
from pathlib import Path

# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
TABLES = PROJECT_ROOT / "outputs" / "tables"

TABLES.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD INPUT DATA
# ------------------------------------------------------------

costs = pd.read_csv(
    PROCESSED / "futures_slippage_daily_results.csv"
)

risk = pd.read_csv(
    TABLES / "net_hedging_risk_reduction.csv"
)

# ------------------------------------------------------------
# 3. MAP ASSETS TO STRATEGIES
# ------------------------------------------------------------

strategy_mapping = {
    "Reliance": "Reliance Rolling",
    "Diversified Portfolio": "Portfolio Rolling"
}

# ------------------------------------------------------------
# 4. CALCULATE TOTAL COSTS
# ------------------------------------------------------------

cost_summary = costs.groupby(
    ["Strategy", "Slippage Scenario", "Slippage (bps)"]
).agg({
    "Total Turnover (₹)": "sum",
    "Total Transaction Cost (₹)": "sum",
    "Slippage (₹)": "sum",
    "All-in Transaction Cost (₹)": "sum"
}).reset_index()

# ------------------------------------------------------------
# 5. COMBINE COST AND RISK REDUCTION DATA
# ------------------------------------------------------------

results = []

for asset, strategy_name in strategy_mapping.items():

    asset_costs = cost_summary[
        cost_summary["Strategy"] == strategy_name
    ]

    asset_risk = risk[
        risk["Asset"] == asset
    ]

    for _, cost_row in asset_costs.iterrows():

        scenario = cost_row["Slippage Scenario"]

        risk_row = asset_risk[
            asset_risk["Scenario"] == scenario
        ]

        if risk_row.empty:
            raise ValueError(
                f"Missing risk data for {asset}, {scenario}"
            )

        risk_row = risk_row.iloc[0]

        volatility_reduction = risk_row[
            "Annualised Volatility (%) Reduction (%)"
        ]

        es95_reduction = risk_row[
            "ES 95 (%) Reduction (%)"
        ]

        es99_reduction = risk_row[
            "ES 99 (%) Reduction (%)"
        ]

        total_cost = cost_row[
            "All-in Transaction Cost (₹)"
        ]

        turnover = cost_row["Total Turnover (₹)"]

        # Cost per percentage point of volatility reduction
        cost_per_volatility_point = (
            total_cost / volatility_reduction
            if volatility_reduction > 0 else float("nan")
        )

        # Cost per percentage point of ES95 reduction
        cost_per_es95_point = (
            total_cost / es95_reduction
            if es95_reduction > 0 else float("nan")
        )

        # All-in cost in basis points of turnover
        cost_bps = (
            total_cost / turnover * 10000
            if turnover > 0 else float("nan")
        )

        results.append({
            "Asset": asset,
            "Strategy": strategy_name,
            "Slippage Scenario": scenario,
            "Slippage (bps)": cost_row["Slippage (bps)"],
            "Total Turnover (₹)": turnover,
            "Statutory and Brokerage Cost (₹)": cost_row[
                "Total Transaction Cost (₹)"
            ],
            "Slippage Cost (₹)": cost_row["Slippage (₹)"],
            "All-in Cost (₹)": total_cost,
            "All-in Cost (bps of Turnover)": cost_bps,
            "Volatility Reduction (%)": volatility_reduction,
            "ES95 Reduction (%)": es95_reduction,
            "ES99 Reduction (%)": es99_reduction,
            "Cost per Volatility Reduction Point (₹)": (
                cost_per_volatility_point
            ),
            "Cost per ES95 Reduction Point (₹)": (
                cost_per_es95_point
            )
        })

# ------------------------------------------------------------
# 6. CREATE FINAL TABLE
# ------------------------------------------------------------

summary = pd.DataFrame(results)

# ------------------------------------------------------------
# 7. SAVE RESULTS
# ------------------------------------------------------------

output_path = TABLES / "risk_cost_tradeoff_summary.csv"

summary.to_csv(output_path, index=False)

# ------------------------------------------------------------
# 8. DISPLAY RESULTS
# ------------------------------------------------------------

print("\nRISK-COST TRADE-OFF ANALYSIS")
print("=" * 110)

print(summary.round(2).to_string(index=False))
print("\nResults saved to:")
print(output_path)

print("\nAnalysis completed successfully.")
