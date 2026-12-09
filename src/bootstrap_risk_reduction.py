
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "outputs" / "tables" / "block_bootstrap_futures_options_summary.csv"
OUTPUT = ROOT / "outputs" / "tables" / "bootstrap_risk_reduction_comparison.csv"

df = pd.read_csv(INPUT)

portfolio_groups = {
    "Reliance": {
        "baseline": "Reliance Unhedged",
        "strategies": [
            "Reliance Futures Net",
            "Reliance ATM Put Net",
            "Reliance 2% OTM Put Net",
            "Reliance 5% OTM Put Net"
        ]
    },
    "Diversified Portfolio": {
        "baseline": "Portfolio Unhedged",
        "strategies": [
            "Portfolio Futures Net",
            "Diversified Portfolio ATM Put Net",
            "Diversified Portfolio 2% OTM Put Net",
            "Diversified Portfolio 5% OTM Put Net"
        ]
    }
}

risk_metrics = {
    "Annual Return Volatility": "Volatility Reduction (%)",
    "VaR 95%": "VaR Reduction (%)",
    "Expected Shortfall 95%": "ES Reduction (%)",
    "Average Maximum Drawdown": "Drawdown Reduction (%)"
}

results = []

for block_length in sorted(df["Block Length"].unique()):

    block_data = df[df["Block Length"] == block_length]

    for portfolio, group in portfolio_groups.items():

        baseline = block_data[
            block_data["Strategy"] == group["baseline"]
        ]

        if len(baseline) != 1:
            raise ValueError(
                f"Baseline missing or duplicated: {portfolio}, {block_length}"
            )

        baseline = baseline.iloc[0]

        for strategy in group["strategies"]:

            strategy_data = block_data[
                block_data["Strategy"] == strategy
            ]

            if len(strategy_data) != 1:
                raise ValueError(
                    f"Strategy missing or duplicated: {strategy}"
                )

            strategy_data = strategy_data.iloc[0]

            row = {
                "Block Length": block_length,
                "Portfolio": portfolio,
                "Strategy": strategy
            }

            for metric, output_name in risk_metrics.items():

                baseline_risk = abs(float(baseline[metric]))
                hedged_risk = abs(float(strategy_data[metric]))

                if baseline_risk == 0:
                    raise ValueError(f"Zero baseline risk: {metric}")

                reduction = (
                    (baseline_risk - hedged_risk)
                    / baseline_risk
                ) * 100

                row[output_name] = reduction

            results.append(row)

result_df = pd.DataFrame(results)

result_df = result_df.sort_values(
    ["Portfolio", "Block Length", "Strategy"]
).reset_index(drop=True)

if len(result_df) != 24:
    raise ValueError("Expected 24 strategy comparison rows.")

if result_df.isna().any().any():
    raise ValueError("Missing values found.")

if not np.isfinite(
    result_df.select_dtypes(include=[np.number]).to_numpy()
).all():
    raise ValueError("Non-finite values found.")

result_df.to_csv(OUTPUT, index=False)

print("\nRISK REDUCTION COMPARISON (%)")
print("--------------------------------")
print(result_df.round(2).to_string(index=False))

print("\nVALIDATION PASSED")
print("Block lengths:", sorted(result_df["Block Length"].unique()))
print("Portfolios:", result_df["Portfolio"].nunique())
print("Strategies compared:", len(result_df))
print("Saved:", OUTPUT)
