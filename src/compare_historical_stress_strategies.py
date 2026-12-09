
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

STRESS_FILE = ROOT / "outputs" / "tables" / "historical_stress_periods.csv"
DAILY_FILE = ROOT / "data" / "processed" / "final_futures_options_daily_comparison.csv"

OUTPUT_DIR = ROOT / "outputs" / "tables"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULT_FILE = OUTPUT_DIR / "final_historical_stress_comparison.csv"
SUMMARY_FILE = OUTPUT_DIR / "historical_stress_strategy_summary.csv"
EXCLUDED_FILE = OUTPUT_DIR / "historical_stress_coverage_report.csv"


def main():
    print("Loading stress periods and strategy returns...")

    stress = pd.read_csv(STRESS_FILE)
    daily = pd.read_csv(DAILY_FILE)

    stress["Start_Date"] = pd.to_datetime(stress["Start_Date"])
    stress["End_Date"] = pd.to_datetime(stress["End_Date"])
    daily["Date"] = pd.to_datetime(daily["Date"])

    daily["Daily_Return"] = pd.to_numeric(
        daily["Daily_Return"], errors="coerce"
    )

    required_stress = {
        "Window_Trading_Days",
        "Start_Date",
        "End_Date",
        "Nifty_Cumulative_Return",
    }

    required_daily = {
        "Date",
        "Portfolio",
        "Strategy",
        "Method",
        "Cost_Scenario",
        "Daily_Return",
    }

    if not required_stress.issubset(stress.columns):
        raise ValueError("Stress-period file is missing required columns.")

    if not required_daily.issubset(daily.columns):
        raise ValueError("Daily comparison file is missing required columns.")

    daily = daily.dropna(subset=["Date", "Daily_Return"])

    if daily.duplicated(
        subset=["Date", "Portfolio", "Strategy", "Method", "Cost_Scenario"]
    ).any():
        raise ValueError("Duplicate daily strategy observations found.")

    results = []
    coverage = []

    group_columns = [
        "Portfolio",
        "Strategy",
        "Method",
        "Cost_Scenario",
    ]

    print(f"Daily observations: {len(daily):,}")
    print(f"Stress windows: {len(stress)}")

    for _, window in stress.iterrows():

        start = window["Start_Date"]
        end = window["End_Date"]
        expected_days = int(window["Window_Trading_Days"])

        period = daily[
            (daily["Date"] >= start) &
            (daily["Date"] <= end)
        ].copy()

        available_dates = period["Date"].nunique()

        status = (
            "Full coverage"
            if available_dates == expected_days
            else "Partial coverage"
        )

        coverage.append({
            "Window_Trading_Days": expected_days,
            "Start_Date": start.date(),
            "End_Date": end.date(),
            "Expected_Trading_Days": expected_days,
            "Available_Backtest_Days": available_dates,
            "Coverage_Status": status,
        })

        if period.empty:
            print(f"Skipping window with no backtest data: {start.date()} to {end.date()}")
            continue

        # Calculate compounded return for every portfolio and strategy.
        for keys, group in period.groupby(group_columns):

            portfolio, strategy, method, cost_scenario = keys

            group = group.sort_values("Date")
            compounded_return = (1 + group["Daily_Return"]).prod() - 1

            results.append({
                "Window_Trading_Days": expected_days,
                "Start_Date": start.date(),
                "End_Date": end.date(),
                "Portfolio": portfolio,
                "Strategy": strategy,
                "Method": method,
                "Cost_Scenario": cost_scenario,
                "Observed_Trading_Days": group["Date"].nunique(),
                "Coverage_Status": status,
                "Nifty_Cumulative_Return": window["Nifty_Cumulative_Return"],
                "Strategy_Cumulative_Return": compounded_return,
            })

    result = pd.DataFrame(results)
    coverage_df = pd.DataFrame(coverage)

    if result.empty:
        raise ValueError("No stress-period results could be calculated.")

    # Compare each hedge with its corresponding unhedged portfolio.
    baseline = result[
        result["Strategy"].str.lower() == "unhedged"
    ][[
        "Window_Trading_Days",
        "Start_Date",
        "End_Date",
        "Portfolio",
        "Strategy_Cumulative_Return",
    ]].rename(columns={
        "Strategy_Cumulative_Return": "Unhedged_Cumulative_Return"
    })

    result = result.merge(
        baseline,
        on=["Window_Trading_Days", "Start_Date", "End_Date", "Portfolio"],
        how="left",
        validate="many_to_one",
    )

    result["Protection_vs_Unhedged_pp"] = (
        result["Strategy_Cumulative_Return"]
        - result["Unhedged_Cumulative_Return"]
    ) * 100

    result["Strategy_Cumulative_Return_pct"] = (
        result["Strategy_Cumulative_Return"] * 100
    )

    result["Unhedged_Cumulative_Return_pct"] = (
        result["Unhedged_Cumulative_Return"] * 100
    )

    result["Nifty_Cumulative_Return_pct"] = (
        result["Nifty_Cumulative_Return"] * 100
    )

    result["Protection_vs_Unhedged_pp"] = result[
        "Protection_vs_Unhedged_pp"
    ].round(4)

    result = result.sort_values([
        "Portfolio",
        "Window_Trading_Days",
        "Start_Date",
        "Method",
        "Strategy",
        "Cost_Scenario",
    ])

    # Descriptive average across the available stress windows.
    summary = (
        result.groupby(
            ["Portfolio", "Strategy", "Method", "Cost_Scenario"],
            dropna=False,
        )
        .agg(
            Stress_Windows=("Start_Date", "count"),
            Average_Stress_Return_pct=(
                "Strategy_Cumulative_Return_pct", "mean"
            ),
            Worst_Stress_Return_pct=(
                "Strategy_Cumulative_Return_pct", "min"
            ),
            Average_Protection_pp=(
                "Protection_vs_Unhedged_pp", "mean"
            ),
            Best_Protection_pp=(
                "Protection_vs_Unhedged_pp", "max"
            ),
            Worst_Protection_pp=(
                "Protection_vs_Unhedged_pp", "min"
            ),
        )
        .reset_index()
    )

    numeric_columns = summary.select_dtypes(include="number").columns
    summary[numeric_columns] = summary[numeric_columns].round(4)

    result.to_csv(RESULT_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)
    coverage_df.to_csv(EXCLUDED_FILE, index=False)

    print("\nHISTORICAL STRESS TEST COMPLETED")
    print("--------------------------------")
    print(f"Stress windows processed: {result[['Start_Date', 'End_Date']].drop_duplicates().shape[0]}")
    print(f"Strategy results: {len(result)}")

    print("\nCOVERAGE REPORT")
    print(coverage_df.to_string(index=False))

    print("\nSTRATEGY SUMMARY")
    print(summary.to_string(index=False))

    print("\nFILES CREATED:")
    print(RESULT_FILE)
    print(SUMMARY_FILE)
    print(EXCLUDED_FILE)


if __name__ == "__main__":
    main()
