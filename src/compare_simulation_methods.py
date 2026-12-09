
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "outputs" / "tables"

# Load Gaussian Monte Carlo results
mc_risk = pd.read_csv(
    TABLES / "monte_carlo_risk_summary.csv"
)

mc_drawdown = pd.read_csv(
    TABLES / "monte_carlo_drawdown_summary.csv"
)

# Load 20-day block-bootstrap results
bootstrap = pd.read_csv(
    TABLES / "block_bootstrap_futures_options_summary.csv"
)

bootstrap = bootstrap[
    bootstrap["Block Length"] == 20
].copy()

# Match the six common futures strategies
strategy_mapping = {
    "Reliance Unhedged": "Reliance Unhedged",
    "Reliance Hedged Gross": "Reliance Futures Gross",
    "Reliance Hedged Net": "Reliance Futures Net",
    "Portfolio Unhedged": "Portfolio Unhedged",
    "Portfolio Hedged Gross": "Portfolio Futures Gross",
    "Portfolio Hedged Net": "Portfolio Futures Net"
}

results = []

for mc_name, bootstrap_name in strategy_mapping.items():

    mc_row = mc_risk[
        mc_risk["Strategy"] == mc_name
    ]

    mc_dd_row = mc_drawdown[
        mc_drawdown["Strategy"] == mc_name
    ]

    bootstrap_row = bootstrap[
        bootstrap["Strategy"] == bootstrap_name
    ]

    if len(mc_row) != 1 or len(mc_dd_row) != 1:
        raise ValueError(
            f"Missing or duplicate Gaussian result: {mc_name}"
        )

    if len(bootstrap_row) != 1:
        raise ValueError(
            f"Missing or duplicate bootstrap result: {bootstrap_name}"
        )

    mc_row = mc_row.iloc[0]
    mc_dd_row = mc_dd_row.iloc[0]
    bootstrap_row = bootstrap_row.iloc[0]

    metrics = [
        ("Annual Return Volatility",
         "Annual Return Volatility",
         "Volatility"),

        ("VaR 95%",
         "VaR 95%",
         "VaR 95%"),

        ("Expected Shortfall 95%",
         "Expected Shortfall 95%",
         "ES 95%"),

        ("Average Maximum Drawdown",
         "Average Maximum Drawdown",
         "Average Maximum Drawdown")
    ]

    for mc_metric, bootstrap_metric, label in metrics:

        gaussian_value = float(mc_row[mc_metric]) if mc_metric in mc_row.index else float(mc_dd_row[mc_metric])

        bootstrap_value = float(bootstrap_row[bootstrap_metric])

        difference = bootstrap_value - gaussian_value

        results.append({
            "Strategy": mc_name,
            "Risk Metric": label,
            "Gaussian Monte Carlo": gaussian_value,
            "20-Day Block Bootstrap": bootstrap_value,
            "Difference": difference
        })

comparison = pd.DataFrame(results)

comparison.to_csv(
    TABLES / "gaussian_vs_block_bootstrap_comparison.csv",
    index=False
)

if len(comparison) != 24:
    raise ValueError("Expected 24 comparison rows.")

if comparison.isna().any().any():
    raise ValueError("Missing values in comparison.")

if not np.isfinite(
    comparison.select_dtypes(include=[np.number]).to_numpy()
).all():
    raise ValueError("Non-finite comparison values.")

print("\nGAUSSIAN MONTE CARLO VS BLOCK BOOTSTRAP")
print("----------------------------------------")

print(
    comparison.round(5).to_string(index=False)
)

print("\nVALIDATION PASSED")
print("Strategies compared:", comparison["Strategy"].nunique())
print("Risk metrics compared:", comparison["Risk Metric"].nunique())
print("Total comparisons:", len(comparison))
print(
    "Saved:",
    TABLES / "gaussian_vs_block_bootstrap_comparison.csv"
)
