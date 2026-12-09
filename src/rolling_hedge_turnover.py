
# ============================================================
# FUTURES HEDGE TURNOVER ANALYSIS
# Fixed Hedge vs Rolling Hedge
# ============================================================

import pandas as pd
from pathlib import Path

# Project folders
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_FOLDER = PROJECT_ROOT / "data" / "processed"
TABLE_FOLDER = PROJECT_ROOT / "outputs" / "tables"

TABLE_FOLDER.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

rolling_data = pd.read_csv(
    PROCESSED_FOLDER / "rolling_hedged_backtest.csv",
    index_col=0,
    parse_dates=True
)

fixed_data = pd.read_csv(
    PROCESSED_FOLDER / "futures_hedging_aligned_data.csv",
    index_col=0,
    parse_dates=True
)

futures = pd.read_csv(
    PROCESSED_FOLDER / "nifty_futures_continuous_corrected.csv",
    parse_dates=["Date", "Expiry", "Previous Expiry"]
).set_index("Date")

# ------------------------------------------------------------
# 2. ALIGN DATA
# ------------------------------------------------------------

positions = rolling_data[[
    "Reliance Rolling Hedge Contracts",
    "Portfolio Rolling Hedge Contracts"
]].join(
    fixed_data[[
        "Reliance Hedge Contracts",
        "Diversified Portfolio Hedge Contracts"
    ]],
    how="inner"
)

positions = positions.join(
    futures[["Expiry", "Previous Expiry"]],
    how="inner"
)

positions = positions.sort_index()

# Identify futures contract rollover dates
positions["Rollover"] = (
    positions["Previous Expiry"].notna()
    & (positions["Expiry"] != positions["Previous Expiry"])
)

# ------------------------------------------------------------
# 3. CALCULATE CONTRACT TURNOVER
# ------------------------------------------------------------

def calculate_turnover(position_series, rollover_series):

    previous_positions = position_series.shift(1)

    # Ordinary trading days: trade the change in position
    trades = (position_series - previous_positions).abs()

    # First observation: count the initial opening position
    trades.iloc[0] = abs(position_series.iloc[0])

    # Rollover: close the old contract and open the new one
    rollover_mask = rollover_series.copy()
    rollover_mask.iloc[0] = False

    trades.loc[rollover_mask] = (
        previous_positions.loc[rollover_mask].abs()
        + position_series.loc[rollover_mask].abs()
    )

    return trades


# Fixed-ratio strategy turnover
positions["Reliance Fixed Contracts Traded"] = calculate_turnover(
    positions["Reliance Hedge Contracts"],
    positions["Rollover"]
)

positions["Portfolio Fixed Contracts Traded"] = calculate_turnover(
    positions["Diversified Portfolio Hedge Contracts"],
    positions["Rollover"]
)

# Rolling-ratio strategy turnover
positions["Reliance Rolling Contracts Traded"] = calculate_turnover(
    positions["Reliance Rolling Hedge Contracts"],
    positions["Rollover"]
)

positions["Portfolio Rolling Contracts Traded"] = calculate_turnover(
    positions["Portfolio Rolling Hedge Contracts"],
    positions["Rollover"]
)

# ------------------------------------------------------------
# 4. SAVE DAILY TURNOVER DATA
# ------------------------------------------------------------

daily_output = PROCESSED_FOLDER / "rolling_hedge_daily_turnover.csv"

positions.to_csv(daily_output)

# ------------------------------------------------------------
# 5. SUMMARISE TURNOVER
# ------------------------------------------------------------

strategy_columns = {
    "Reliance Fixed Hedge": (
        "Reliance Hedge Contracts",
        "Reliance Fixed Contracts Traded"
    ),
    "Reliance Rolling Hedge": (
        "Reliance Rolling Hedge Contracts",
        "Reliance Rolling Contracts Traded"
    ),
    "Portfolio Fixed Hedge": (
        "Diversified Portfolio Hedge Contracts",
        "Portfolio Fixed Contracts Traded"
    ),
    "Portfolio Rolling Hedge": (
        "Portfolio Rolling Hedge Contracts",
        "Portfolio Rolling Contracts Traded"
    )
}

summary = []

for strategy, (position_col, trades_col) in strategy_columns.items():

    position_series = positions[position_col]
    trades_series = positions[trades_col]

    # Exclude rollovers when counting ordinary position changes
    ordinary_changes = (
        position_series.ne(position_series.shift(1))
        & ~positions["Rollover"]
    )
    ordinary_changes.iloc[0] = False

    summary.append({
        "Strategy": strategy,
        "Observations": len(positions),
        "Total Contracts Traded": trades_series.sum(),
        "Average Contracts Traded per Day": trades_series.mean(),
        "Days with Position Changes": ordinary_changes.sum(),
        "Rollover Days": positions["Rollover"].sum(),
        "Maximum Contracts Traded in One Day": trades_series.max()
    })

summary_df = pd.DataFrame(summary).set_index("Strategy")

summary_output = TABLE_FOLDER / "rolling_hedge_turnover_summary.csv"

summary_df.to_csv(summary_output)

# ------------------------------------------------------------
# 6. DISPLAY RESULTS
# ------------------------------------------------------------

print("\nFUTURES HEDGE TURNOVER ANALYSIS")
print("=" * 70)

print("\nRollover days:", positions["Rollover"].sum())

print("\nTurnover summary:")
print(summary_df.round(2).to_string())

print("\nDaily turnover saved to:")
print(daily_output)

print("\nTurnover summary saved to:")
print(summary_output)
