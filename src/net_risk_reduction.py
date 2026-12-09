
# ============================================================
# NET HEDGING RISK REDUCTION ANALYSIS
# ============================================================

import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES = PROJECT_ROOT / "outputs" / "tables"

# Load performance summary
data = pd.read_csv(
    TABLES / "net_hedging_performance_summary.csv"
)

risk_metrics = [
    "Annualised Volatility (%)",
    "Maximum Drawdown (%)",
    "VaR 95 (%)",
    "ES 95 (%)",
    "VaR 99 (%)",
    "ES 99 (%)"
]

assets = data["Asset"].unique()
results = []

for asset in assets:

    unhedged = data[
        (data["Asset"] == asset)
        & (data["Strategy"] == "Unhedged")
    ].iloc[0]

    scenarios = data[
        (data["Asset"] == asset)
        & (data["Strategy"] == "Rolling Hedged")
        & (data["Scenario"] != "Before costs")
    ]

    for _, hedged in scenarios.iterrows():

        result = {
            "Asset": asset,
            "Scenario": hedged["Scenario"]
        }

        for metric in risk_metrics:

            baseline = abs(unhedged[metric])
            hedged_value = abs(hedged[metric])

            if baseline != 0:
                reduction = (
                    (baseline - hedged_value)
                    / baseline
                ) * 100
            else:
                reduction = float("nan")

            result[f"{metric} Reduction (%)"] = reduction

        results.append(result)

# Create results table
summary = pd.DataFrame(results)

# Save output
output_path = TABLES / "net_hedging_risk_reduction.csv"

summary.to_csv(output_path, index=False)

# Display
print("\nNET HEDGING RISK REDUCTION")
print("=" * 100)

print(summary.round(2).to_string(index=False))

print("\nSaved to:")
print(output_path)
