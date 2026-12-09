
# ============================================================
# FUTURES TRANSACTION COST ANALYSIS
# Zerodha-based illustrative cost model
# Rollover turnover uses old and new contract notionals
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

turnover = pd.read_csv(
    PROCESSED / "rolling_hedge_daily_turnover.csv",
    index_col=0,
    parse_dates=True
)

turnover.index.name = "Date"
turnover["Previous Expiry"] = pd.to_datetime(
    turnover["Previous Expiry"]
)

continuous = pd.read_csv(
    PROCESSED / "nifty_futures_continuous_corrected.csv",
    parse_dates=["Date"]
).set_index("Date")

cleaned = pd.read_csv(
    PROCESSED / "nifty_futures_cleaned.csv",
    parse_dates=["Date", "Expiry"]
)

# Current contract information
data = turnover.join(
    continuous[
        [
            "Futures Contract Notional (₹)",
            "Old Contract Lot Size",
            "Lot Size"
        ]
    ],
    how="inner"
).sort_index()

# ------------------------------------------------------------
# 3. MATCH OLD CONTRACT SETTLEMENT PRICES
# ------------------------------------------------------------

old_contract_records = cleaned[
    ["Date", "Expiry", "Settle Price"]
].rename(
    columns={
        "Expiry": "Previous Expiry",
        "Settle Price": "Old Contract Settle Price"
    }
)

data = (
    data.reset_index()
    .merge(
        old_contract_records,
        on=["Date", "Previous Expiry"],
        how="left",
        validate="many_to_one"
    )
    .set_index("Date")
    .sort_index()
)

# Calculate old contract notional
data["Old Contract Notional (₹)"] = (
    data["Old Contract Settle Price"]
    * data["Old Contract Lot Size"]
)

rollover = data["Rollover"].fillna(False).astype(bool)

# Verify that every rollover has old contract information
missing_old_data = data.loc[
    rollover,
    "Old Contract Notional (₹)"
].isna()

if missing_old_data.any():
    raise ValueError(
        "Missing old contract notional on rollover dates:\n"
        + str(data.index[rollover][missing_old_data].tolist())
    )

print("Rollover dates:", int(rollover.sum()))
print(
    "Rollover dates with old contract notionals:",
    int(data.loc[rollover, "Old Contract Notional (₹)"].notna().sum())
)

# ------------------------------------------------------------
# 4. HISTORICAL CHARGE RATES
# ------------------------------------------------------------

def get_charge_rates(date):

    if date < pd.Timestamp("2024-04-01"):
        return {
            "STT": 0.000125,
            "Exchange": 0.0000190
        }

    elif date < pd.Timestamp("2024-10-01"):
        return {
            "STT": 0.000125,
            "Exchange": 0.0000188
        }

    elif date < pd.Timestamp("2026-04-01"):
        return {
            "STT": 0.0002,
            "Exchange": 0.0000173
        }

    else:
        return {
            "STT": 0.0005,
            "Exchange": 0.0000183
        }


# ------------------------------------------------------------
# 5. STRATEGY DEFINITIONS
# ------------------------------------------------------------

strategy_columns = {
    "Reliance Fixed": (
        "Reliance Hedge Contracts",
        "Reliance Fixed Contracts Traded"
    ),
    "Reliance Rolling": (
        "Reliance Rolling Hedge Contracts",
        "Reliance Rolling Contracts Traded"
    ),
    "Portfolio Fixed": (
        "Diversified Portfolio Hedge Contracts",
        "Portfolio Fixed Contracts Traded"
    ),
    "Portfolio Rolling": (
        "Portfolio Rolling Hedge Contracts",
        "Portfolio Rolling Contracts Traded"
    )
}

all_results = []

# ------------------------------------------------------------
# 6. CALCULATE TRANSACTION COSTS
# ------------------------------------------------------------

for strategy, (position_col, traded_col) in strategy_columns.items():

    position = data[position_col]

    previous_position = position.shift(1)

    # Identify normal buy and sell quantities
    buy_contracts = (-position.diff()).clip(lower=0)
    sell_contracts = position.diff().clip(lower=0)

    # Initial opening position: sell futures
    buy_contracts.iloc[0] = 0
    sell_contracts.iloc[0] = abs(position.iloc[0])

    # On rollover:
    # Buy to close the old short position
    # Sell to open the new short position

    buy_contracts.loc[rollover] = (
        previous_position.loc[rollover].abs()
    )

    sell_contracts.loc[rollover] = (
        position.loc[rollover].abs()
    )

    # --------------------------------------------------------
    # TURNOVER CALCULATION
    # --------------------------------------------------------

    current_notional = data["Futures Contract Notional (₹)"]
    old_notional = data["Old Contract Notional (₹)"]

    # Normal daily transactions use current contract notional
    buy_turnover = buy_contracts * current_notional
    sell_turnover = sell_contracts * current_notional

    # Correct rollover turnover:
    # Closing transaction uses old contract notional
    buy_turnover.loc[rollover] = (
        buy_contracts.loc[rollover]
        * old_notional.loc[rollover]
    )

    # Opening transaction uses new contract notional
    sell_turnover.loc[rollover] = (
        sell_contracts.loc[rollover]
        * current_notional.loc[rollover]
    )

    total_turnover = buy_turnover + sell_turnover

    # --------------------------------------------------------
    # BROKERAGE
    # --------------------------------------------------------

    buy_order_count = (buy_turnover > 0).astype(int)
    sell_order_count = (sell_turnover > 0).astype(int)

    buy_brokerage = np.minimum(
        20 * buy_order_count,
        buy_turnover * 0.0003
    )

    sell_brokerage = np.minimum(
        20 * sell_order_count,
        sell_turnover * 0.0003
    )

    brokerage = buy_brokerage + sell_brokerage

    # --------------------------------------------------------
    # STATUTORY CHARGES
    # --------------------------------------------------------

    rates = pd.DataFrame(
        [get_charge_rates(date) for date in data.index],
        index=data.index
    )

    # STT on sell-side turnover
    stt = sell_turnover * rates["STT"]

    # Exchange transaction charges
    exchange_charges = total_turnover * rates["Exchange"]

    # SEBI charge: ₹10 per crore
    sebi_charges = total_turnover * 0.000001

    # Stamp duty: 0.002% on buy-side turnover
    stamp_duty = buy_turnover * 0.00002

    # GST: 18% on brokerage, exchange and SEBI charges
    gst = (
        brokerage
        + exchange_charges
        + sebi_charges
    ) * 0.18

    # Total transaction cost
    total_cost = (
        brokerage
        + stt
        + exchange_charges
        + sebi_charges
        + stamp_duty
        + gst
    )

    # --------------------------------------------------------
    # STORE STRATEGY RESULTS
    # --------------------------------------------------------

    result = pd.DataFrame({
        "Strategy": strategy,
        "Buy Contracts": buy_contracts,
        "Sell Contracts": sell_contracts,
        "Buy Turnover (₹)": buy_turnover,
        "Sell Turnover (₹)": sell_turnover,
        "Total Turnover (₹)": total_turnover,
        "Brokerage (₹)": brokerage,
        "STT (₹)": stt,
        "Exchange Charges (₹)": exchange_charges,
        "SEBI Charges (₹)": sebi_charges,
        "Stamp Duty (₹)": stamp_duty,
        "GST (₹)": gst,
        "Total Transaction Cost (₹)": total_cost
    }, index=data.index)

    all_results.append(result)


# ------------------------------------------------------------
# 7. COMBINE AND SAVE DAILY COSTS
# ------------------------------------------------------------

daily_costs = pd.concat(all_results)

daily_costs.to_csv(
    PROCESSED / "futures_daily_transaction_costs.csv"
)

# ------------------------------------------------------------
# 8. SUMMARY BY STRATEGY
# ------------------------------------------------------------

summary = daily_costs.groupby("Strategy").agg({
    "Buy Turnover (₹)": "sum",
    "Sell Turnover (₹)": "sum",
    "Total Turnover (₹)": "sum",
    "Brokerage (₹)": "sum",
    "STT (₹)": "sum",
    "Exchange Charges (₹)": "sum",
    "SEBI Charges (₹)": "sum",
    "Stamp Duty (₹)": "sum",
    "GST (₹)": "sum",
    "Total Transaction Cost (₹)": "sum"
})

summary["Cost as % of Turnover"] = (
    summary["Total Transaction Cost (₹)"]
    / summary["Total Turnover (₹)"] * 100
)

summary.to_csv(
    TABLES / "futures_transaction_cost_summary.csv"
)

# ------------------------------------------------------------
# 9. DISPLAY RESULTS
# ------------------------------------------------------------

print("\nFUTURES TRANSACTION COST SUMMARY")
print("=" * 85)

print(summary.round(2).to_string())

print("\nDaily cost data saved to:")
print(PROCESSED / "futures_daily_transaction_costs.csv")

print("\nSummary saved to:")
print(TABLES / "futures_transaction_cost_summary.csv")
