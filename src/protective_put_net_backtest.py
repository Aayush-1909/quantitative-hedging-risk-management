
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

POSITIONS_FILE = (
    ROOT / "data/processed/"
    "protective_put_positions_with_costs.csv"
)

GROSS_DAILY_FILE = (
    ROOT / "data/processed/"
    "protective_put_portfolio_daily.csv"
)

FUTURES_FILE = (
    ROOT / "data/processed/"
    "rolling_hedged_backtest.csv"
)

DAILY_OUTPUT = (
    ROOT / "data/processed/"
    "protective_put_net_daily_returns.csv"
)

COST_OUTPUT = (
    ROOT / "data/processed/"
    "protective_put_daily_cost_allocation.csv"
)

SUMMARY_OUTPUT = (
    ROOT / "outputs/tables/"
    "protective_put_net_risk_summary.csv"
)

TRADING_DAYS = 252

PORTFOLIO_VALUE_COLUMNS = {
    "Reliance": "Reliance Prior-Day Value (₹)",
    "Diversified Portfolio": "Diversified Portfolio Prior-Day Value (₹)"
}


def risk_metrics(returns):

    r = pd.Series(returns).dropna()

    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1

    q95 = r.quantile(0.05)
    q99 = r.quantile(0.01)

    return {
        "Cumulative_Return_Percent": (
            (wealth.iloc[-1] - 1) * 100
        ),
        "Annualised_Volatility_Percent": (
            r.std() * np.sqrt(TRADING_DAYS) * 100
        ),
        "Maximum_Drawdown_Percent": (
            drawdown.min() * 100
        ),
        "VaR_95_Percent": -q95 * 100,
        "ES_95_Percent": -r[r <= q95].mean() * 100,
        "VaR_99_Percent": -q99 * 100,
        "ES_99_Percent": -r[r <= q99].mean() * 100
    }


def main():

    print("\nLOADING BACKTEST AND COST DATA...")

    positions = pd.read_csv(POSITIONS_FILE)
    gross = pd.read_csv(GROSS_DAILY_FILE)
    futures = pd.read_csv(FUTURES_FILE)

    for df, column in [
        (positions, "Trade_Date"),
        (positions, "Expiry"),
        (gross, "Date"),
        (futures, "Date")
    ]:
        df[column] = pd.to_datetime(
            df[column]
        ).dt.normalize()

    print("Position records:", len(positions))
    print("Gross daily records:", len(gross))

    # ------------------------------------------------
    # 1. SEPARATE ENTRY COSTS AND EXPIRY COSTS
    # ------------------------------------------------

    entry_columns = [
        "Brokerage",
        "NSE_Base_Charge",
        "IPFT",
        "SEBI_Purchase",
        "Stamp_Duty",
        "GST"
    ]

    required_columns = entry_columns + [
        "STT_Exercise",
        "SEBI_Exercise",
        "Additional_Minimum_Charge"
    ]

    missing_columns = [
        c for c in required_columns
        if c not in positions.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing columns in positions cost file: "
            + str(missing_columns)
        )

    positions["Base_Entry_Cost"] = (
        positions[entry_columns].sum(axis=1)
    )

    positions["Conservative_Entry_Cost"] = (
        positions["Base_Entry_Cost"]
        + positions["Additional_Minimum_Charge"]
    )

    positions["Expiry_Cost"] = (
        positions["STT_Exercise"]
        + positions["SEBI_Exercise"]
    )

    # ------------------------------------------------
    # 2. AGGREGATE COSTS BY ACTUAL CASH-FLOW DATE
    # ------------------------------------------------

    entry_costs = (
        positions.groupby(
            ["Portfolio", "Strategy", "Trade_Date"],
            as_index=False
        )
        .agg(
            Base_Entry_Cost=("Base_Entry_Cost", "sum"),
            Conservative_Entry_Cost=(
                "Conservative_Entry_Cost", "sum"
            )
        )
        .rename(columns={"Trade_Date": "Date"})
    )

    expiry_costs = (
        positions.groupby(
            ["Portfolio", "Strategy", "Expiry"],
            as_index=False
        )
        .agg(
            Expiry_Cost=("Expiry_Cost", "sum")
        )
        .rename(columns={"Expiry": "Date"})
    )

    costs = entry_costs.merge(
        expiry_costs,
        on=["Portfolio", "Strategy", "Date"],
        how="outer"
    )

    cost_columns = [
        "Base_Entry_Cost",
        "Conservative_Entry_Cost",
        "Expiry_Cost"
    ]

    costs[cost_columns] = (
        costs[cost_columns].fillna(0)
    )

    costs["Base_Total_Cost"] = (
        costs["Base_Entry_Cost"]
        + costs["Expiry_Cost"]
    )

    costs["Conservative_Total_Cost"] = (
        costs["Conservative_Entry_Cost"]
        + costs["Expiry_Cost"]
    )

    # ------------------------------------------------
    # 3. MERGE WITH GROSS DAILY RETURNS
    # ------------------------------------------------

    gross["Date"] = pd.to_datetime(
        gross["Date"]
    ).dt.normalize()

    futures["Date"] = pd.to_datetime(
        futures["Date"]
    ).dt.normalize()

    value_lookup = futures[
        ["Date"]
        + list(PORTFOLIO_VALUE_COLUMNS.values())
    ].drop_duplicates("Date")

    daily = gross.merge(
        value_lookup,
        on="Date",
        how="left",
        validate="many_to_one"
    )

    daily = daily.merge(
        costs,
        on=["Portfolio", "Strategy", "Date"],
        how="left",
        validate="one_to_one"
    )

    daily[cost_columns + [
        "Base_Total_Cost",
        "Conservative_Total_Cost"
    ]] = daily[
        cost_columns + [
            "Base_Total_Cost",
            "Conservative_Total_Cost"
        ]
    ].fillna(0)

    # ------------------------------------------------
    # 4. CHECK CASH-FLOW DATE COVERAGE
    # ------------------------------------------------

    available_dates = set(daily["Date"])

    cost_dates = set(
        costs.loc[
            costs["Base_Total_Cost"].gt(0)
            | costs["Conservative_Total_Cost"].gt(0),
            "Date"
        ]
    )

    missing_dates = cost_dates - available_dates

    if missing_dates:
        raise ValueError(
            "Some cost dates are outside the daily backtest: "
            + str(sorted(missing_dates)[:10])
        )

    # ------------------------------------------------
    # 5. CALCULATE NET DAILY RETURNS
    # ------------------------------------------------

    daily["Prior_Day_Portfolio_Value"] = np.nan

    for portfolio, value_column in (
        PORTFOLIO_VALUE_COLUMNS.items()
    ):

        mask = daily["Portfolio"] == portfolio

        daily.loc[
            mask, "Prior_Day_Portfolio_Value"
        ] = daily.loc[mask, value_column]

    if daily["Prior_Day_Portfolio_Value"].isna().any():
        raise ValueError(
            "Missing prior-day portfolio values."
        )

    if (
        daily["Prior_Day_Portfolio_Value"] <= 0
    ).any():
        raise ValueError(
            "Non-positive prior-day portfolio value found."
        )

    daily["Base_Cost_Return"] = (
        daily["Base_Total_Cost"]
        / daily["Prior_Day_Portfolio_Value"]
    )

    daily["Conservative_Cost_Return"] = (
        daily["Conservative_Total_Cost"]
        / daily["Prior_Day_Portfolio_Value"]
    )

    daily["Base_Net_Return"] = (
        daily["Hedged_Return"]
        - daily["Base_Cost_Return"]
    )

    daily["Conservative_Net_Return"] = (
        daily["Hedged_Return"]
        - daily["Conservative_Cost_Return"]
    )

    # ------------------------------------------------
    # 6. VALIDATION OF TOTAL COSTS
    # ------------------------------------------------

    print("\nTRANSACTION COST RECONCILIATION:")

    for portfolio in daily["Portfolio"].unique():

        for strategy in daily["Strategy"].unique():

            mask = (
                (daily["Portfolio"] == portfolio)
                & (daily["Strategy"] == strategy)
            )

            position_mask = (
                (positions["Portfolio"] == portfolio)
                & (positions["Strategy"] == strategy)
            )

            daily_base_cost = daily.loc[
                mask, "Base_Total_Cost"
            ].sum()

            position_base_cost = (
                positions.loc[
                    position_mask, "Base_Entry_Cost"
                ].sum()
                + positions.loc[
                    position_mask, "Expiry_Cost"
                ].sum()
            )

            daily_conservative_cost = daily.loc[
                mask, "Conservative_Total_Cost"
            ].sum()

            position_conservative_cost = (
                positions.loc[
                    position_mask, "Conservative_Entry_Cost"
                ].sum()
                + positions.loc[
                    position_mask, "Expiry_Cost"
                ].sum()
            )

            print(
                portfolio, "|", strategy,
                "| Base difference:",
                round(daily_base_cost - position_base_cost, 6),
                "| Conservative difference:",
                round(
                    daily_conservative_cost
                    - position_conservative_cost, 6
                )
            )

            if (
                abs(daily_base_cost - position_base_cost) > 0.01
                or abs(
                    daily_conservative_cost
                    - position_conservative_cost
                ) > 0.01
            ):
                raise ValueError(
                    "Daily transaction costs do not reconcile."
                )

    # ------------------------------------------------
    # 7. RISK SUMMARY
    # ------------------------------------------------

    summary_rows = []

    for (portfolio, strategy), group in daily.groupby(
        ["Portfolio", "Strategy"]
    ):

        group = group.sort_values("Date")

        unhedged = risk_metrics(
            group["Unhedged_Return"]
        )

        gross_metrics = risk_metrics(
            group["Hedged_Return"]
        )

        base_metrics = risk_metrics(
            group["Base_Net_Return"]
        )

        conservative_metrics = risk_metrics(
            group["Conservative_Net_Return"]
        )

        summary_rows.append({

            "Portfolio": portfolio,
            "Strategy": strategy,
            "Observations": len(group),

            "Unhedged_Cumulative_Return_Percent": (
                unhedged["Cumulative_Return_Percent"]
            ),

            "Gross_Hedged_Cumulative_Return_Percent": (
                gross_metrics["Cumulative_Return_Percent"]
            ),

            "Base_Net_Cumulative_Return_Percent": (
                base_metrics["Cumulative_Return_Percent"]
            ),

            "Conservative_Net_Cumulative_Return_Percent": (
                conservative_metrics["Cumulative_Return_Percent"]
            ),

            "Unhedged_Volatility_Percent": (
                unhedged["Annualised_Volatility_Percent"]
            ),

            "Gross_Hedged_Volatility_Percent": (
                gross_metrics["Annualised_Volatility_Percent"]
            ),

            "Base_Net_Volatility_Percent": (
                base_metrics["Annualised_Volatility_Percent"]
            ),

            "Conservative_Net_Volatility_Percent": (
                conservative_metrics["Annualised_Volatility_Percent"]
            ),

            "Base_Net_Volatility_Reduction_Percent": (
                (
                    unhedged["Annualised_Volatility_Percent"]
                    - base_metrics["Annualised_Volatility_Percent"]
                )
                / unhedged["Annualised_Volatility_Percent"]
                * 100
            ),

            "Conservative_Net_Volatility_Reduction_Percent": (
                (
                    unhedged["Annualised_Volatility_Percent"]
                    - conservative_metrics[
                        "Annualised_Volatility_Percent"
                    ]
                )
                / unhedged["Annualised_Volatility_Percent"]
                * 100
            ),

            "Unhedged_Max_Drawdown_Percent": (
                unhedged["Maximum_Drawdown_Percent"]
            ),

            "Gross_Hedged_Max_Drawdown_Percent": (
                gross_metrics["Maximum_Drawdown_Percent"]
            ),

            "Base_Net_Max_Drawdown_Percent": (
                base_metrics["Maximum_Drawdown_Percent"]
            ),

            "Conservative_Net_Max_Drawdown_Percent": (
                conservative_metrics["Maximum_Drawdown_Percent"]
            ),

            "Unhedged_VaR95_Percent": (
                unhedged["VaR_95_Percent"]
            ),

            "Base_Net_VaR95_Percent": (
                base_metrics["VaR_95_Percent"]
            ),

            "Conservative_Net_VaR95_Percent": (
                conservative_metrics["VaR_95_Percent"]
            ),

            "Unhedged_ES95_Percent": (
                unhedged["ES_95_Percent"]
            ),

            "Base_Net_ES95_Percent": (
                base_metrics["ES_95_Percent"]
            ),

            "Conservative_Net_ES95_Percent": (
                conservative_metrics["ES_95_Percent"]
            ),

            "Unhedged_VaR99_Percent": (
                unhedged["VaR_99_Percent"]
            ),

            "Base_Net_VaR99_Percent": (
                base_metrics["VaR_99_Percent"]
            ),

            "Conservative_Net_VaR99_Percent": (
                conservative_metrics["VaR_99_Percent"]
            ),

            "Unhedged_ES99_Percent": (
                unhedged["ES_99_Percent"]
            ),

            "Base_Net_ES99_Percent": (
                base_metrics["ES_99_Percent"]
            ),

            "Conservative_Net_ES99_Percent": (
                conservative_metrics["ES_99_Percent"]
            ),

            "Base_Total_Transaction_Cost": (
                group["Base_Total_Cost"].sum()
            ),

            "Conservative_Total_Transaction_Cost": (
                group["Conservative_Total_Cost"].sum()
            )
        })

    summary = pd.DataFrame(summary_rows)

    # ------------------------------------------------
    # 8. SAVE RESULTS
    # ------------------------------------------------

    DAILY_OUTPUT.parent.mkdir(
        parents=True, exist_ok=True
    )

    SUMMARY_OUTPUT.parent.mkdir(
        parents=True, exist_ok=True
    )

    daily.to_csv(DAILY_OUTPUT, index=False)
    costs.to_csv(COST_OUTPUT, index=False)
    summary.to_csv(SUMMARY_OUTPUT, index=False)

    print("\n" + "=" * 85)
    print("PROTECTIVE PUT NET BACKTEST RESULTS")
    print("=" * 85)

    display_columns = [
        "Portfolio",
        "Strategy",
        "Unhedged_Volatility_Percent",
        "Gross_Hedged_Volatility_Percent",
        "Base_Net_Volatility_Percent",
        "Conservative_Net_Volatility_Percent",
        "Base_Net_Volatility_Reduction_Percent",
        "Conservative_Net_Volatility_Reduction_Percent"
    ]

    print(
        summary[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print("\nOUTPUT FILES:")
    print(DAILY_OUTPUT)
    print(COST_OUTPUT)
    print(SUMMARY_OUTPUT)

    print("\nNET PROTECTIVE-PUT BACKTEST COMPLETED.")


if __name__ == "__main__":
    main()
