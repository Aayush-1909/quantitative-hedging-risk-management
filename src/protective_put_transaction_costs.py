
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "data/processed/protective_put_portfolio_positions.csv"

OUTPUT_FILE = ROOT / "data/processed/protective_put_positions_with_costs.csv"

SUMMARY_FILE = ROOT / "outputs/tables/protective_put_transaction_cost_summary.csv"

MONTHLY_FILE = ROOT / "outputs/tables/protective_put_monthly_transaction_costs.csv"

BROKERAGE = 20.0
GST = 0.18
STAMP_RATE = 0.00003
SEBI_RATE = 0.000001

STT_OLD = 0.00125
STT_NEW = 0.0015

MINIMUM_START = pd.Timestamp("2021-01-01")
MINIMUM_END = pd.Timestamp("2024-10-01")
MONTHLY_MINIMUM = 2500.0
MONTHLY_THRESHOLD = 30_000_000.0


def exchange_rates(date):

    if date < pd.Timestamp("2023-04-01"):
        return 53.0, 0.01 / 10_000_000

    if date < pd.Timestamp("2024-04-01"):
        return 50.0, 50.0 / 10_000_000

    if date < pd.Timestamp("2024-10-01"):
        return 49.5, 50.0 / 10_000_000

    if date < pd.Timestamp("2026-03-01"):
        return 35.03, 0.50 / 100_000

    # From 1 March 2026, use the combined rate.
    return 35.53, 0.0


def calculate_position_costs(row):

    date = row["Trade_Date"]
    expiry = row["Expiry"]

    premium = float(row["Premium_Cost"])
    payoff = float(row["Expiry_Payoff"])
    strike = float(row["Strike"])
    lot = int(row["Lot_Size"])
    contracts = int(row["Contracts"])

    if contracts <= 0 or premium <= 0:
        return pd.Series({
            "Brokerage": 0.0,
            "NSE_Base_Charge": 0.0,
            "IPFT": 0.0,
            "SEBI_Purchase": 0.0,
            "Stamp_Duty": 0.0,
            "GST": 0.0,
            "STT_Exercise": 0.0,
            "SEBI_Exercise": 0.0
        })

    rate_per_lakh, ipft_rate = exchange_rates(date)

    brokerage = BROKERAGE

    nse_charge = premium * rate_per_lakh / 100_000

    ipft = premium * ipft_rate

    sebi_purchase = premium * SEBI_RATE

    stamp_duty = premium * STAMP_RATE

    gst_base = (
        brokerage
        + nse_charge
        + ipft
        + sebi_purchase
    )

    gst = gst_base * GST

    if payoff > 0:

        stt_rate = (
            STT_NEW
            if expiry >= pd.Timestamp("2026-04-01")
            else STT_OLD
        )

        stt_exercise = payoff * stt_rate

        exercise_notional = strike * lot * contracts

        sebi_exercise = exercise_notional * SEBI_RATE

    else:
        stt_exercise = 0.0
        sebi_exercise = 0.0

    return pd.Series({
        "Brokerage": brokerage,
        "NSE_Base_Charge": nse_charge,
        "IPFT": ipft,
        "SEBI_Purchase": sebi_purchase,
        "Stamp_Duty": stamp_duty,
        "GST": gst,
        "STT_Exercise": stt_exercise,
        "SEBI_Exercise": sebi_exercise
    })


def main():

    print("\nLOADING VALIDATED POSITIONS...")

    df = pd.read_csv(INPUT_FILE)

    df["Trade_Date"] = pd.to_datetime(
        df["Trade_Date"]
    ).dt.normalize()

    df["Expiry"] = pd.to_datetime(
        df["Expiry"]
    ).dt.normalize()

    for col in [
        "Contracts", "Premium_Cost",
        "Expiry_Payoff", "Strike", "Lot_Size"
    ]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        ).fillna(0)

    df["Entry_Month"] = (
        df["Trade_Date"].dt.to_period("M").astype(str)
    )

    print("Position records:", len(df))

    # -------------------------------------------------
    # INDIVIDUAL POSITION COST COMPONENTS
    # -------------------------------------------------

    print("\nCALCULATING COST COMPONENTS...")

    components = df.apply(
        calculate_position_costs, axis=1
    )

    df = pd.concat(
        [df.reset_index(drop=True),
         components.reset_index(drop=True)],
        axis=1
    )

    component_columns = [
        "Brokerage",
        "NSE_Base_Charge",
        "IPFT",
        "SEBI_Purchase",
        "Stamp_Duty",
        "GST",
        "STT_Exercise",
        "SEBI_Exercise"
    ]

    df["Base_Transaction_Cost"] = (
        df[component_columns].sum(axis=1)
    )

    df["Gross_Trade_Net_PnL"] = (
        df["Expiry_Payoff"] - df["Premium_Cost"]
    )

    df["Base_Net_PnL"] = (
        df["Gross_Trade_Net_PnL"]
        - df["Base_Transaction_Cost"]
    )

    # -------------------------------------------------
    # MONTHLY EXCHANGE MINIMUM SENSITIVITY
    # -------------------------------------------------

    monthly = (
        df.groupby(
            ["Portfolio", "Strategy", "Entry_Month"],
            as_index=False
        )
        .agg(
            Monthly_Premium=("Premium_Cost", "sum"),
            Base_NSE_Charge=("NSE_Base_Charge", "sum"),
            Earliest_Entry=("Trade_Date", "min")
        )
    )

    monthly["Conservative_NSE_Charge"] = (
        monthly["Base_NSE_Charge"]
    )

    for i, row in monthly.iterrows():

        date = row["Earliest_Entry"]
        turnover = row["Monthly_Premium"]

        if (
            MINIMUM_START <= date < MINIMUM_END
            and turnover <= MONTHLY_THRESHOLD
            and turnover > 0
        ):
            monthly.loc[
                i, "Conservative_NSE_Charge"
            ] = max(
                MONTHLY_MINIMUM,
                row["Base_NSE_Charge"]
            )

    monthly["Additional_Minimum_Charge"] = (
        monthly["Conservative_NSE_Charge"]
        - monthly["Base_NSE_Charge"]
    )

    # Allocate monthly adjustment to position rows
    # in proportion to their premium turnover.
    adjustment_map = monthly.set_index(
        ["Portfolio", "Strategy", "Entry_Month"]
    )["Additional_Minimum_Charge"]

    group_keys = list(zip(
        df["Portfolio"],
        df["Strategy"],
        df["Entry_Month"]
    ))

    df["Additional_Minimum_Charge"] = [
        adjustment_map.get(key, 0.0)
        * premium / monthly.loc[
            (
                (monthly["Portfolio"] == key[0])
                & (monthly["Strategy"] == key[1])
                & (monthly["Entry_Month"] == key[2])
            ),
            "Monthly_Premium"
        ].iloc[0]
        if premium > 0 else 0.0
        for key, premium in zip(group_keys, df["Premium_Cost"])
    ]

    df["Conservative_Transaction_Cost"] = (
        df["Base_Transaction_Cost"]
        + df["Additional_Minimum_Charge"]
    )

    df["Conservative_Net_PnL"] = (
        df["Gross_Trade_Net_PnL"]
        - df["Conservative_Transaction_Cost"]
    )

    # -------------------------------------------------
    # SUMMARY
    # -------------------------------------------------

    summary = (
        df.groupby(
            ["Portfolio", "Strategy"],
            as_index=False
        )
        .agg(
            Entries=("Trade_Date", "count"),
            Contracts=("Contracts", "sum"),
            Premium_Paid=("Premium_Cost", "sum"),
            Expiry_Payoff=("Expiry_Payoff", "sum"),
            Gross_Net_PnL=("Gross_Trade_Net_PnL", "sum"),
            Base_Cost=("Base_Transaction_Cost", "sum"),
            Base_Net_PnL=("Base_Net_PnL", "sum"),
            Conservative_Cost=(
                "Conservative_Transaction_Cost", "sum"
            ),
            Conservative_Net_PnL=(
                "Conservative_Net_PnL", "sum"
            )
        )
    )

    summary["Base_Cost_Percent_Premium"] = (
        summary["Base_Cost"]
        / summary["Premium_Paid"] * 100
    )

    summary["Conservative_Cost_Percent_Premium"] = (
        summary["Conservative_Cost"]
        / summary["Premium_Paid"] * 100
    )

    summary["Base_Return_On_Premium_Percent"] = (
        summary["Base_Net_PnL"]
        / summary["Premium_Paid"] * 100
    )

    summary["Conservative_Return_On_Premium_Percent"] = (
        summary["Conservative_Net_PnL"]
        / summary["Premium_Paid"] * 100
    )

    # -------------------------------------------------
    # SAVE
    # -------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    SUMMARY_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(OUTPUT_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)
    monthly.to_csv(MONTHLY_FILE, index=False)

    print("\n" + "=" * 80)
    print("PROTECTIVE PUT COST SENSITIVITY")
    print("=" * 80)

    print(
        summary.round(2).to_string(index=False)
    )

    print("\nTOTAL MONTHLY MINIMUM ADJUSTMENT:")
    print(
        round(
            monthly["Additional_Minimum_Charge"].sum(),
            2
        )
    )

    print("\nMONTHLY MINIMUM MONTHS:")
    print(
        int(
            (monthly["Additional_Minimum_Charge"] > 0).sum()
        )
    )

    print("\nFILES SAVED:")
    print(OUTPUT_FILE)
    print(SUMMARY_FILE)
    print(MONTHLY_FILE)

    print("\nCOST SENSITIVITY COMPLETED.")


if __name__ == "__main__":
    main()
