
import pandas as pd
from pathlib import Path

# ============================================================
# 1. FILE PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

STRESS_FILE = ROOT / "outputs" / "tables" / "historical_stress_periods.csv"
BACKTEST_FILE = ROOT / "data" / "processed" / "rolling_hedged_backtest.csv"
NET_FILE = ROOT / "data" / "processed" / "net_hedged_daily_returns.csv"
COMPARISON_FILE = ROOT / "data" / "processed" / "comparison_daily_returns.csv"

OUTPUT_FILE = ROOT / "outputs" / "tables" / "historical_stress_test_results.csv"
EXCLUDED_FILE = ROOT / "outputs" / "tables" / "historical_stress_excluded_periods.csv"

# ============================================================
# 2. LOAD DATA
# ============================================================

stress = pd.read_csv(STRESS_FILE)
backtest = pd.read_csv(BACKTEST_FILE)
net = pd.read_csv(NET_FILE)
comparison = pd.read_csv(COMPARISON_FILE)

# Convert date columns
for df in [backtest, net, comparison]:
    df["Date"] = pd.to_datetime(df["Date"])

stress["Start_Date"] = pd.to_datetime(stress["Start_Date"])
stress["End_Date"] = pd.to_datetime(stress["End_Date"])

# ============================================================
# 3. PREPARE NET HEDGED RETURNS
# ============================================================

net = net[
    net["Scenario"] == "Moderate (1 bp)"
].copy()

reliance_net = net[
    net["Asset"] == "Reliance"
][["Date", "Net Hedged Return"]].rename(
    columns={"Net Hedged Return": "Reliance Hedged Net"}
)

portfolio_net = net[
    net["Asset"] == "Diversified Portfolio"
][["Date", "Net Hedged Return"]].rename(
    columns={"Net Hedged Return": "Portfolio Hedged Net"}
)

# ============================================================
# 4. PREPARE UNHEDGED AND GROSS HEDGED RETURNS
# ============================================================

data = backtest[
    [
        "Date",
        "Reliance",
        "Diversified Portfolio",
        "Reliance Rolling Hedged Return",
        "Portfolio Rolling Hedged Return"
    ]
].copy()

data = data.rename(columns={
    "Reliance": "Reliance Unhedged",
    "Diversified Portfolio": "Portfolio Unhedged",
    "Reliance Rolling Hedged Return": "Reliance Hedged Gross",
    "Portfolio Rolling Hedged Return": "Portfolio Hedged Gross"
})

# ============================================================
# 5. MERGE NET RETURNS
# ============================================================

data = data.merge(
    reliance_net,
    on="Date",
    how="left",
    validate="one_to_one"
)

data = data.merge(
    portfolio_net,
    on="Date",
    how="left",
    validate="one_to_one"
)

# Add Nifty 50 returns
nifty = comparison[["Date", "Nifty 50"]].copy()

data = data.merge(
    nifty,
    on="Date",
    how="left",
    validate="one_to_one"
)

# ============================================================
# 6. DEFINE STRATEGIES
# ============================================================

strategy_columns = [
    "Reliance Unhedged",
    "Reliance Hedged Gross",
    "Reliance Hedged Net",
    "Portfolio Unhedged",
    "Portfolio Hedged Gross",
    "Portfolio Hedged Net"
]

# ============================================================
# 7. CALCULATE STRESS-PERIOD PERFORMANCE
# ============================================================

results = []
excluded = []

for _, period in stress.iterrows():

    start = period["Start_Date"]
    end = period["End_Date"]
    window = int(period["Window_Trading_Days"])

    period_data = data[
        (data["Date"] >= start) &
        (data["Date"] <= end)
    ].copy()

    # Check whether the entire stress period is available
    if len(period_data) != window:
        excluded.append({
            "Window_Trading_Days": window,
            "Start_Date": start.date(),
            "End_Date": end.date(),
            "Available_Observations": len(period_data),
            "Reason": "Incomplete backtest coverage"
        })
        continue

    # Check for missing strategy or Nifty returns
    required_columns = strategy_columns + ["Nifty 50"]

    if period_data[required_columns].isna().any().any():
        excluded.append({
            "Window_Trading_Days": window,
            "Start_Date": start.date(),
            "End_Date": end.date(),
            "Available_Observations": len(period_data),
            "Reason": "Missing strategy or Nifty return data"
        })
        continue

    # Calculate compounded cumulative returns
    result = {
        "Window_Trading_Days": window,
        "Start_Date": start.date(),
        "End_Date": end.date(),
        "Nifty 50 Return": (
            (1 + period_data["Nifty 50"]).prod() - 1
        )
    }

    for column in strategy_columns:
        result[column] = (
            (1 + period_data[column]).prod() - 1
        )

    results.append(result)

# ============================================================
# 8. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)
excluded_df = pd.DataFrame(excluded)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

results_df.to_csv(OUTPUT_FILE, index=False)
excluded_df.to_csv(EXCLUDED_FILE, index=False)

# ============================================================
# 9. DISPLAY RESULTS
# ============================================================

print("\nHISTORICAL STRESS TEST RESULTS")
print("=" * 110)

if not results_df.empty:

    display_df = results_df.copy()

    percentage_columns = ["Nifty 50 Return"] + strategy_columns

    for column in percentage_columns:
        display_df[column] = display_df[column].map(
            lambda value: f"{value:.2%}"
        )

    print(display_df.to_string(index=False))

else:
    print("No complete stress periods could be evaluated.")

# ============================================================
# 10. DISPLAY EXCLUDED PERIODS
# ============================================================

print("\nEXCLUDED STRESS PERIODS")
print("=" * 90)

if not excluded_df.empty:
    print(excluded_df.to_string(index=False))
else:
    print("No periods excluded.")

# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\nSUMMARY")
print("-" * 50)
print("Stress periods identified:", len(stress))
print("Periods successfully evaluated:", len(results_df))
print("Periods excluded:", len(excluded_df))

print("\nOutput files:")
print(OUTPUT_FILE)
print(EXCLUDED_FILE)

print("\nHistorical stress testing completed.")
