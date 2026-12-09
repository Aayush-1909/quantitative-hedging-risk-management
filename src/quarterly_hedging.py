
# ==================================================
# QUARTERLY FUTURES HEDGING STRATEGY
# ==================================================

import pandas as pd
import numpy as np
from pathlib import Path

# Project folders
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_FOLDER = PROJECT_ROOT / "data" / "processed"

# Load portfolio data
hedging_data = pd.read_csv(
    PROCESSED_FOLDER / "futures_hedging_aligned_data.csv",
    index_col=0,
    parse_dates=True
)

# Load corrected futures data
futures = pd.read_csv(
    PROCESSED_FOLDER / "nifty_futures_continuous_corrected.csv",
    parse_dates=["Date", "Expiry", "Previous Expiry"]
).set_index("Date")

# Remove previously attached futures columns
columns_to_remove = [
    "Short Futures P&L (₹ per contract)",
    "Prior-Day Futures Contract Notional (₹)",
    "Expiry",
    "Previous Expiry"
]

hedging_data = hedging_data.drop(
    columns=columns_to_remove,
    errors="ignore"
)

# Attach corrected futures information
futures_daily = futures[[
    "Short Futures P&L (₹ per contract)",
    "Prior-Day Futures Contract Notional (₹)",
    "Expiry",
    "Previous Expiry"
]]

hedging_data = hedging_data.join(futures_daily, how="inner")

# Identify quarterly periods and rollover dates
quarters = hedging_data.index.to_period("Q")

rollover = (
    hedging_data["Previous Expiry"].notna()
    & (hedging_data["Expiry"] != hedging_data["Previous Expiry"])
)

# Hedge ratios
hedge_ratios = {
    "Reliance": 1.1112,
    "Diversified Portfolio": 0.8545
}

HEDGE_PERCENTAGE = 0.50

# Calculate quarterly hedge positions
for portfolio, ratio in hedge_ratios.items():

    effective_ratio = ratio * HEDGE_PERCENTAGE

    contract_positions = []
    target_notional = None
    previous_contracts = None

    for i in range(len(hedging_data)):

        quarter_start = (
            i == 0 or quarters[i] != quarters[i - 1]
        )

        previous_day_was_rollover = (
            i > 0 and rollover.iloc[i - 1]
        )

        if quarter_start:
            target_notional = (
                hedging_data[
                    f"{portfolio} Prior-Day Value (₹)"
                ].iloc[i] * effective_ratio
            )

        if quarter_start or previous_day_was_rollover:

            contracts = round(
                target_notional
                / hedging_data[
                    "Prior-Day Futures Contract Notional (₹)"
                ].iloc[i]
            )

        else:
            contracts = previous_contracts

        contract_positions.append(contracts)
        previous_contracts = contracts

    hedging_data[
        f"{portfolio} Quarterly Hedge Contracts"
    ] = contract_positions

    hedging_data[
        f"{portfolio} Quarterly Futures P&L (₹)"
    ] = (
        hedging_data[
            f"{portfolio} Quarterly Hedge Contracts"
        ]
        * hedging_data["Short Futures P&L (₹ per contract)"]
    )

    hedging_data[
        f"{portfolio} Quarterly Hedged Return"
    ] = (
        hedging_data[portfolio]
        + hedging_data[
            f"{portfolio} Quarterly Futures P&L (₹)"
        ] / hedging_data[
            f"{portfolio} Prior-Day Value (₹)"
        ]
    )

# Save results
hedging_data.to_csv(
    PROCESSED_FOLDER / "quarterly_hedging_results.csv"
)

# Display results
print("Observations:", len(hedging_data))
print("Quarterly periods:", quarters.nunique())
print("Futures rollovers:", rollover.sum())

print("\nFirst 10 hedge positions:")
print(hedging_data[[
    "Reliance Quarterly Hedge Contracts",
    "Diversified Portfolio Quarterly Hedge Contracts"
]].head(10))

print("\nQuarterly hedging results saved successfully.")
