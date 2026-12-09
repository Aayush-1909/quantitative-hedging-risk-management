
# ============================================================
# ROLLING MINIMUM-VARIANCE HEDGE RATIO
# ============================================================

import pandas as pd
from pathlib import Path

# Project folders
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_FOLDER = PROJECT_ROOT / "data" / "processed"

# Load aligned historical returns
data = pd.read_csv(
    PROCESSED_FOLDER / "comparison_daily_returns.csv",
    index_col=0,
    parse_dates=True
)

# Sort observations chronologically
data = data.sort_index()

# Rolling window: 252 trading days (approximately one year)
WINDOW = 252

# Calculate rolling covariance with Nifty 50
reliance_covariance = (
    data["Reliance"]
    .rolling(window=WINDOW)
    .cov(data["Nifty 50"])
)

portfolio_covariance = (
    data["Diversified Portfolio"]
    .rolling(window=WINDOW)
    .cov(data["Nifty 50"])
)

# Calculate rolling variance of Nifty 50
nifty_variance = (
    data["Nifty 50"]
    .rolling(window=WINDOW)
    .var()
)

# Calculate hedge ratios using only previous observations
rolling_results = pd.DataFrame(index=data.index)

rolling_results["Reliance Rolling Hedge Ratio"] = (
    reliance_covariance.shift(1) / nifty_variance.shift(1)
)

rolling_results["Portfolio Rolling Hedge Ratio"] = (
    portfolio_covariance.shift(1) / nifty_variance.shift(1)
)

# Save results
output_file = PROCESSED_FOLDER / "rolling_hedge_ratios.csv"

rolling_results.to_csv(output_file)

# Display results
print("\nROLLING HEDGE RATIO ANALYSIS")
print("=" * 60)

print("\nTotal observations:", len(rolling_results))

print("\nMissing hedge ratios:")
print(rolling_results.isna().sum())

print("\nFirst available rolling hedge ratios:")
print(rolling_results.dropna().head(10).round(4))

print("\nSummary statistics:")
print(rolling_results.describe().round(4))

print("\nResults saved to:")
print(output_file)


import matplotlib.pyplot as plt

# Plot Reliance rolling hedge ratio
plt.figure(figsize=(12, 5))

plt.plot(
    rolling_results.index,
    rolling_results["Reliance Rolling Hedge Ratio"],
    label="Reliance"
)

plt.axhline(
    y=1.1112,
    linestyle="--",
    label="Full-sample hedge ratio"
)

plt.title("Reliance - Rolling Minimum-Variance Hedge Ratio")
plt.xlabel("Date")
plt.ylabel("Hedge Ratio")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    PROJECT_ROOT / "outputs" / "charts" / "reliance_rolling_hedge_ratio.png",
    dpi=300
)

plt.show()


# Plot Diversified Portfolio rolling hedge ratio
plt.figure(figsize=(12, 5))

plt.plot(
    rolling_results.index,
    rolling_results["Portfolio Rolling Hedge Ratio"],
    label="Diversified Portfolio"
)

plt.axhline(
    y=0.8545,
    linestyle="--",
    label="Full-sample hedge ratio"
)

plt.title("Diversified Portfolio - Rolling Minimum-Variance Hedge Ratio")
plt.xlabel("Date")
plt.ylabel("Hedge Ratio")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    PROJECT_ROOT / "outputs" / "charts" / "portfolio_rolling_hedge_ratio.png",
    dpi=300
)

plt.show()
