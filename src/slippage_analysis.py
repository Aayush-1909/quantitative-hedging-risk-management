
# ============================================================
# FUTURES SLIPPAGE AND ALL-IN TRANSACTION COST ANALYSIS
# Illustrative slippage sensitivity: 0.5, 1 and 2 basis points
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
# 2. LOAD CORRECTED TRANSACTION COST DATA
# ------------------------------------------------------------

data = pd.read_csv(
    PROCESSED / "futures_daily_transaction_costs.csv",
    parse_dates=["Date"]
)

# ------------------------------------------------------------
# 3. DEFINE SLIPPAGE SCENARIOS
# ------------------------------------------------------------

# Slippage is expressed in basis points per side.
# 1 basis point = 0.01% = 0.0001

slippage_scenarios = {
    "Low (0.5 bps)": 0.5,
    "Moderate (1 bp)": 1.0,
    "High (2 bps)": 2.0
}

# ------------------------------------------------------------
# 4. CALCULATE SLIPPAGE AND ALL-IN COSTS
# ------------------------------------------------------------

all_results = []

for scenario, bps in slippage_scenarios.items():

    result = data.copy()

    # Convert basis points to a decimal rate
    slippage_rate = bps / 10000

    # Slippage applies to both buy and sell turnover
    result["Slippage (₹)"] = (
        result["Total Turnover (₹)"] * slippage_rate
    )

    # Combine statutory and brokerage costs with slippage
    result["All-in Transaction Cost (₹)"] = (
        result["Total Transaction Cost (₹)"]
        + result["Slippage (₹)"]
    )

    result["Slippage Scenario"] = scenario
    result["Slippage (bps)"] = bps

    all_results.append(result)

# Combine all scenarios
scenario_data = pd.concat(
    all_results,
    ignore_index=True
)

# ------------------------------------------------------------
# 5. SAVE DAILY SLIPPAGE RESULTS
# ------------------------------------------------------------

scenario_data.to_csv(
    PROCESSED / "futures_slippage_daily_results.csv",
    index=False
)

# ------------------------------------------------------------
# 6. SUMMARISE RESULTS BY STRATEGY AND SCENARIO
# ------------------------------------------------------------

summary = scenario_data.groupby(
    ["Strategy", "Slippage Scenario", "Slippage (bps)"]
).agg({
    "Total Turnover (₹)": "sum",
    "Total Transaction Cost (₹)": "sum",
    "Slippage (₹)": "sum",
    "All-in Transaction Cost (₹)": "sum"
}).reset_index()

summary["Slippage Cost as % of Turnover"] = (
    summary["Slippage (₹)"]
    / summary["Total Turnover (₹)"] * 100
)

summary["All-in Cost as % of Turnover"] = (
    summary["All-in Transaction Cost (₹)"]
    / summary["Total Turnover (₹)"] * 100
)

# ------------------------------------------------------------
# 7. SAVE SUMMARY
# ------------------------------------------------------------

summary.to_csv(
    TABLES / "futures_slippage_sensitivity_summary.csv",
    index=False
)

# ------------------------------------------------------------
# 8. DISPLAY RESULTS
# ------------------------------------------------------------

print("\nFUTURES SLIPPAGE SENSITIVITY ANALYSIS")
print("=" * 100)

print(summary.round(2).to_string(index=False))

print("\nDaily results saved to:")
print(PROCESSED / "futures_slippage_daily_results.csv")

print("\nSummary saved to:")
print(TABLES / "futures_slippage_sensitivity_summary.csv")
