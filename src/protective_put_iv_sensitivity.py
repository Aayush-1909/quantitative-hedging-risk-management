
from pathlib import Path
import math
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

POSITIONS_FILE = (
    ROOT / "data/processed/protective_put_portfolio_positions.csv"
)
FUTURES_FILE = (
    ROOT / "data/processed/rolling_hedged_backtest.csv"
)
SPOT_FILE = ROOT / "data/raw/reliance_nifty50_raw.csv"
BASE_DAILY_FILE = (
    ROOT / "data/processed/protective_put_portfolio_daily.csv"
)

OUTPUT_DIR = ROOT / "outputs/tables"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DAILY_OUT = OUTPUT_DIR / "protective_put_iv_sensitivity_daily.csv"
SUMMARY_OUT = OUTPUT_DIR / "protective_put_iv_sensitivity_summary.csv"
RECON_OUT = OUTPUT_DIR / "protective_put_iv_sensitivity_reconciliation.csv"

RATE = 0.06
DIVIDEND = 0.01
TRADING_DAYS = 252

SCENARIOS = {
    "Low IV (80%)": 0.80,
    "Base IV (100%)": 1.00,
    "High IV (120%)": 1.20,
}


def cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def put_price(spot, strike, time_years, volatility):

    if time_years <= 0:
        return max(strike - spot, 0.0)

    if volatility <= 0:
        return max(
            strike * math.exp(-RATE * time_years)
            - spot * math.exp(-DIVIDEND * time_years),
            0.0,
        )

    d1 = (
        math.log(spot / strike)
        + (RATE - DIVIDEND + 0.5 * volatility**2) * time_years
    ) / (volatility * math.sqrt(time_years))

    d2 = d1 - volatility * math.sqrt(time_years)

    return (
        strike * math.exp(-RATE * time_years) * cdf(-d2)
        - spot * math.exp(-DIVIDEND * time_years) * cdf(-d1)
    )


def load_spot():

    raw = pd.read_csv(SPOT_FILE, header=None)

    data = raw.iloc[3:, [0, 10]].copy()
    data.columns = ["Date", "Spot"]

    data["Date"] = pd.to_datetime(
        data["Date"], errors="coerce"
    ).dt.normalize()

    data["Spot"] = pd.to_numeric(
        data["Spot"], errors="coerce"
    )

    data = data.dropna()
    data = data.drop_duplicates("Date", keep="last")

    return data.set_index("Date")["Spot"].to_dict()


def risk_metrics(returns):

    r = pd.Series(returns).dropna()

    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1

    q95 = r.quantile(0.05)
    q99 = r.quantile(0.01)

    return {
        "Cumulative_Return_Percent": (wealth.iloc[-1] - 1) * 100,
        "Annualised_Volatility_Percent": (
            r.std() * np.sqrt(TRADING_DAYS) * 100
        ),
        "Maximum_Drawdown_Percent": drawdown.min() * 100,
        "VaR_95_Percent": -q95 * 100,
        "ES_95_Percent": -r[r <= q95].mean() * 100,
        "VaR_99_Percent": -q99 * 100,
        "ES_99_Percent": -r[r <= q99].mean() * 100,
    }


def main():

    print("LOADING DATA...")

    positions = pd.read_csv(POSITIONS_FILE)
    backtest = pd.read_csv(FUTURES_FILE)
    base_daily = pd.read_csv(BASE_DAILY_FILE)

    for frame, column in [
        (positions, "Trade_Date"),
        (positions, "Expiry"),
        (backtest, "Date"),
        (base_daily, "Date"),
    ]:
        frame[column] = pd.to_datetime(
            frame[column]
        ).dt.normalize()

    positions["Expiry"] = pd.to_datetime(
        positions["Expiry"]
    ).dt.normalize()

    positions["Contracts"] = pd.to_numeric(
        positions["Contracts"], errors="coerce"
    ).fillna(0).astype(int)

    positions["Implied_Volatility"] = pd.to_numeric(
        positions["Implied_Volatility"], errors="coerce"
    )

    positions["Strike"] = pd.to_numeric(
        positions["Strike"], errors="coerce"
    )

    positions["Lot_Size"] = pd.to_numeric(
        positions["Lot_Size"], errors="coerce"
    )

    backtest = backtest.dropna(
        subset=[
            "Reliance Rolling Hedge Ratio",
            "Portfolio Rolling Hedge Ratio",
        ]
    ).sort_values("Date").reset_index(drop=True)

    spot_map = load_spot()

    portfolio_configs = {
        "Reliance": {
            "return": "Reliance",
            "value": "Reliance Prior-Day Value (₹)",
        },
        "Diversified Portfolio": {
            "return": "Diversified Portfolio",
            "value": "Diversified Portfolio Prior-Day Value (₹)",
        },
    }

    daily_rows = []
    reconciliation_rows = []

    print("Positions:", len(positions))
    print("Backtest dates:", len(backtest))

    for portfolio, config in portfolio_configs.items():

        base = backtest[
            ["Date", config["return"], config["value"]]
        ].copy()

        base = base.sort_values("Date").reset_index(drop=True)

        portfolio_positions = positions[
            positions["Portfolio"] == portfolio
        ].copy()

        for strategy in ["ATM", "2% OTM", "5% OTM"]:

            trades = portfolio_positions[
                portfolio_positions["Strategy"] == strategy
            ].copy()

            trades = trades[
                (trades["Contracts"] > 0)
                & trades["Implied_Volatility"].notna()
            ].sort_values("Trade_Date")

            if trades.empty:
                continue

            print("\nProcessing:", portfolio, "-", strategy)

            for scenario_name, iv_multiplier in SCENARIOS.items():

                option_pnl = pd.Series(
                    0.0, index=base["Date"]
                )

                positions_live = []

                trades_by_date = {
                    date: group
                    for date, group in trades.groupby("Trade_Date")
                }

                for date in base["Date"]:

                    if date not in spot_map:
                        continue

                    current_spot = float(spot_map[date])

                    # Remove positions that expired before this date.
                    positions_live = [
                        p for p in positions_live
                        if p["expiry"] >= date
                    ]

                    # Open positions on their scheduled entry dates.
                    for _, trade in trades_by_date.get(
                        date, pd.DataFrame()
                    ).iterrows():

                        premium_cost = float(trade["Premium_Cost"])

                        option_pnl.loc[date] -= premium_cost

                        positions_live.append({
                            "entry": date,
                            "expiry": trade["Expiry"],
                            "strike": float(trade["Strike"]),
                            "lot": int(trade["Lot_Size"]),
                            "contracts": int(trade["Contracts"]),
                            "iv": (
                                float(trade["Implied_Volatility"])
                                * iv_multiplier
                            ),
                            "last_value": 0.0,
                        })

                    # Mark-to-market all live positions.
                    for position in positions_live:

                        if date <= position["entry"]:
                            continue

                        remaining_days = (
                            position["expiry"] - date
                        ).days

                        if remaining_days <= 0:

                            current_value = max(
                                position["strike"] - current_spot,
                                0.0,
                            )

                        else:

                            current_value = put_price(
                                current_spot,
                                position["strike"],
                                remaining_days / 365.0,
                                position["iv"],
                            )

                        value_change = (
                            current_value - position["last_value"]
                        )

                        option_pnl.loc[date] += (
                            value_change
                            * position["lot"]
                            * position["contracts"]
                        )

                        position["last_value"] = current_value

                # Calculate the hedged portfolio return.
                underlying_pnl = (
                    base[config["value"]]
                    * base[config["return"]]
                )

                hedged_return = (
                    underlying_pnl.values + option_pnl.values
                ) / base[config["value"]].values

                for i, date in enumerate(base["Date"]):

                    daily_rows.append({
                        "Date": date,
                        "Portfolio": portfolio,
                        "Strategy": strategy,
                        "IV_Scenario": scenario_name,
                        "IV_Multiplier": iv_multiplier,
                        "Unhedged_Return": base[config["return"]].iloc[i],
                        "Option_PnL": option_pnl.iloc[i],
                        "Hedged_Return": hedged_return[i],
                    })

                # Reconciliation against original base-case P&L.
                if scenario_name == "Base IV (100%)":

                    original = base_daily[
                        (base_daily["Portfolio"] == portfolio)
                        & (base_daily["Strategy"] == strategy)
                    ][["Date", "Option_PnL"]]

                    comparison = pd.DataFrame({
                        "Date": base["Date"],
                        "Recalculated_Option_PnL": option_pnl.values,
                    }).merge(original, on="Date", how="inner")

                    difference = (
                        comparison["Recalculated_Option_PnL"]
                        - comparison["Option_PnL"]
                    )

                    max_difference = difference.abs().max()

                    reconciliation_rows.append({
                        "Portfolio": portfolio,
                        "Strategy": strategy,
                        "Maximum_Daily_PnL_Difference": max_difference,
                        "Total_PnL_Difference": difference.sum(),
                    })

    daily = pd.DataFrame(daily_rows)
    reconciliation = pd.DataFrame(reconciliation_rows)

    if daily.empty:
        raise ValueError("No sensitivity results were generated.")

    # Check that the reconstructed base scenario matches the original.
    if (
        not reconciliation.empty
        and (reconciliation["Maximum_Daily_PnL_Difference"] > 1.0).any()
    ):
        reconciliation.to_csv(RECON_OUT, index=False)
        raise ValueError(
            "Base-case daily P&L does not match the original backtest. "
            "Inspect the reconciliation file before interpreting sensitivity."
        )

    summary_rows = []

    for (portfolio, strategy, scenario), group in daily.groupby(
        ["Portfolio", "Strategy", "IV_Scenario"]
    ):

        metrics = risk_metrics(
            group.sort_values("Date")["Hedged_Return"]
        )

        summary_rows.append({
            "Portfolio": portfolio,
            "Strategy": strategy,
            "IV_Scenario": scenario,
            "IV_Multiplier": SCENARIOS[scenario],
            **metrics,
        })

    summary = pd.DataFrame(summary_rows)

    daily.to_csv(DAILY_OUT, index=False)
    summary.to_csv(SUMMARY_OUT, index=False)
    reconciliation.to_csv(RECON_OUT, index=False)

    print("\nBASE CASE RECONCILIATION")
    print(reconciliation.round(6).to_string(index=False))

    print("\nIV SENSITIVITY SUMMARY")
    print(summary.round(4).to_string(index=False))

    print("\nOUTPUT FILES:")
    print(DAILY_OUT)
    print(SUMMARY_OUT)
    print(RECON_OUT)

    print("\nSENSITIVITY ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
