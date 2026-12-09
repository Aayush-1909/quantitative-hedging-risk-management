from pathlib import Path
import pandas as pd
import numpy as np


# ---------------------------------------------------------
# FILE PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

OPTIONS_FILE = ROOT / "data/processed/protective_put_selected_contracts_with_lot_sizes.csv"
RETURNS_FILE = ROOT / "data/processed/comparison_daily_returns.csv"
RAW_FILE = ROOT / "data/raw/reliance_nifty50_raw.csv"

OUTPUT_TRADES = ROOT / "data/processed/protective_put_monthly_trades.csv"
OUTPUT_CASHFLOWS = ROOT / "data/processed/protective_put_monthly_cashflows.csv"
OUTPUT_SUMMARY = ROOT / "outputs/tables/protective_put_monthly_summary.csv"
OUTPUT_EXCLUDED = ROOT / "outputs/tables/protective_put_monthly_excluded.csv"


# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

REBALANCE_INTERVAL = 21

STRATEGIES = ["ATM", "2% OTM", "5% OTM"]


# ---------------------------------------------------------
# LOAD NIFTY SPOT PRICES
# ---------------------------------------------------------

def load_nifty_spot_prices():

    raw = pd.read_csv(RAW_FILE, header=None)

    spot = raw.iloc[3:, [0, 10]].copy()
    spot.columns = ["Date", "Nifty_Spot"]

    spot["Date"] = pd.to_datetime(
        spot["Date"], errors="coerce"
    ).dt.normalize()

    spot["Nifty_Spot"] = pd.to_numeric(
        spot["Nifty_Spot"], errors="coerce"
    )

    spot = spot.dropna(subset=["Date", "Nifty_Spot"])

    spot = spot.drop_duplicates(
        subset=["Date"], keep="last"
    )

    return spot.set_index("Date")["Nifty_Spot"]


# ---------------------------------------------------------
# MAIN BACKTEST
# ---------------------------------------------------------

def main():

    print("\nLOADING DATA...")

    options = pd.read_csv(OPTIONS_FILE)
    returns = pd.read_csv(RETURNS_FILE)

    options["Trade_Date"] = pd.to_datetime(
        options["Trade_Date"]
    ).dt.normalize()

    options["Expiry"] = pd.to_datetime(
        options["Expiry"]
    ).dt.normalize()

    returns["Date"] = pd.to_datetime(
        returns["Date"]
    ).dt.normalize()

    spot_prices = load_nifty_spot_prices()

    print("Options records:", len(options))
    print("Return observations:", len(returns))
    print("NIFTY spot observations:", len(spot_prices))

    # -----------------------------------------------------
    # MONTHLY ENTRY DATES
    # -----------------------------------------------------

    trading_dates = sorted(returns["Date"].dropna().unique())

    entry_dates = trading_dates[::REBALANCE_INTERVAL]

    print("\nMONTHLY ENTRY SCHEDULE")
    print("Trading-day interval:", REBALANCE_INTERVAL)
    print("Number of entry dates:", len(entry_dates))
    print("First entry:", entry_dates[0])
    print("Last entry:", entry_dates[-1])

    # -----------------------------------------------------
    # SELECT CONTRACTS
    # -----------------------------------------------------

    trades = []
    excluded = []

    for entry_date in entry_dates:

        for strategy in STRATEGIES:

            candidates = options[
                (options["Trade_Date"] == entry_date)
                & (options["Strategy"] == strategy)
            ].copy()

            if candidates.empty:
                excluded.append({
                    "Trade_Date": entry_date,
                    "Strategy": strategy,
                    "Reason": "No selected option contract"
                })
                continue

            # There should be one selected contract per strategy/date.
            contract = candidates.iloc[0]

            strike = float(contract["Strike"])
            premium = float(contract["Close"])
            lot_size = int(contract["Lot_Size"])
            expiry = contract["Expiry"]

            # Validate entry data.
            if (
                pd.isna(premium)
                or premium <= 0
                or pd.isna(lot_size)
                or lot_size <= 0
                or pd.isna(strike)
            ):
                excluded.append({
                    "Trade_Date": entry_date,
                    "Strategy": strategy,
                    "Reason": "Invalid premium, strike or lot size"
                })
                continue

            if expiry not in spot_prices.index:
                excluded.append({
                    "Trade_Date": entry_date,
                    "Strategy": strategy,
                    "Reason": "Expiry spot price unavailable"
                })
                continue

            expiry_spot = float(spot_prices.loc[expiry])

            # Premium paid to purchase one option contract.
            premium_cost = premium * lot_size

            # European index put payoff at expiry.
            payoff_per_unit = max(strike - expiry_spot, 0)

            total_payoff = payoff_per_unit * lot_size

            net_pnl = total_payoff - premium_cost

            trades.append({
                "Trade_Date": entry_date,
                "Expiry": expiry,
                "Strategy": strategy,
                "Strike": strike,
                "Entry_Spot": float(contract["Spot_Price"]),
                "Expiry_Spot": expiry_spot,
                "Days_To_Expiry": int(contract["Days_To_Expiry"]),
                "Premium_Per_Unit": premium,
                "Lot_Size": lot_size,
                "Premium_Cost": premium_cost,
                "Expiry_Payoff_Per_Unit": payoff_per_unit,
                "Total_Expiry_Payoff": total_payoff,
                "Net_PnL": net_pnl,
                "Return_On_Premium": net_pnl / premium_cost
            })

    trades_df = pd.DataFrame(trades)
    excluded_df = pd.DataFrame(excluded)

    if trades_df.empty:
        raise ValueError("No valid monthly option trades were selected.")

    # -----------------------------------------------------
    # DAILY CASH FLOW SERIES
    # -----------------------------------------------------

    all_dates = pd.DatetimeIndex(trading_dates)

    cashflow_rows = []

    for strategy in STRATEGIES:

        strategy_trades = trades_df[
            trades_df["Strategy"] == strategy
        ]

        daily_cashflow = pd.Series(
            0.0, index=all_dates
        )

        for _, trade in strategy_trades.iterrows():

            entry_date = trade["Trade_Date"]
            expiry_date = trade["Expiry"]

            daily_cashflow.loc[entry_date] -= trade["Premium_Cost"]
            daily_cashflow.loc[expiry_date] += trade["Total_Expiry_Payoff"]

        cumulative_cashflow = daily_cashflow.cumsum()

        for date in all_dates:

            cashflow_rows.append({
                "Date": date,
                "Strategy": strategy,
                "Net_Cash_Flow": daily_cashflow.loc[date],
                "Cumulative_Net_Cash_Flow": cumulative_cashflow.loc[date]
            })

    cashflows_df = pd.DataFrame(cashflow_rows)

    # -----------------------------------------------------
    # SUMMARY STATISTICS
    # -----------------------------------------------------

    summary_rows = []

    for strategy in STRATEGIES:

        group = trades_df[
            trades_df["Strategy"] == strategy
        ]

        if group.empty:
            continue

        total_premium = group["Premium_Cost"].sum()
        total_payoff = group["Total_Expiry_Payoff"].sum()
        total_net_pnl = group["Net_PnL"].sum()

        profitable = (group["Net_PnL"] > 0).sum()
        losing = (group["Net_PnL"] < 0).sum()

        summary_rows.append({

            "Strategy": strategy,

            "Number_of_Trades": len(group),

            "Total_Premium_Cost": total_premium,

            "Total_Expiry_Payoff": total_payoff,

            "Total_Net_PnL": total_net_pnl,

            "Net_Return_On_Total_Premium": (
                total_net_pnl / total_premium
                if total_premium > 0 else np.nan
            ),

            "Average_Premium_Per_Contract": (
                group["Premium_Cost"].mean()
            ),

            "Average_Net_PnL_Per_Trade": (
                group["Net_PnL"].mean()
            ),

            "Profitable_Trades": profitable,

            "Losing_Trades": losing,

            "Win_Rate_Percent": (
                profitable / len(group) * 100
            ),

            "Average_Days_To_Expiry": (
                group["Days_To_Expiry"].mean()
            )
        })

    summary_df = pd.DataFrame(summary_rows)

    # -----------------------------------------------------
    # SAVE OUTPUTS
    # -----------------------------------------------------

    OUTPUT_TRADES.parent.mkdir(
        parents=True, exist_ok=True
    )

    OUTPUT_SUMMARY.parent.mkdir(
        parents=True, exist_ok=True
    )

    trades_df.to_csv(OUTPUT_TRADES, index=False)
    cashflows_df.to_csv(OUTPUT_CASHFLOWS, index=False)
    summary_df.to_csv(OUTPUT_SUMMARY, index=False)
    excluded_df.to_csv(OUTPUT_EXCLUDED, index=False)

    # -----------------------------------------------------
    # DISPLAY RESULTS
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("MONTHLY PROTECTIVE PUT BACKTEST COMPLETED")
    print("=" * 65)

    print("\nSUMMARY RESULTS:\n")

    print(summary_df.round(4).to_string(index=False))

    print("\nTOTAL VALID TRADES:", len(trades_df))
    print("EXCLUDED ENTRIES:", len(excluded_df))

    print("\nSAVED FILES:")
    print(OUTPUT_TRADES)
    print(OUTPUT_CASHFLOWS)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_EXCLUDED)

    print("\nBACKTEST COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()