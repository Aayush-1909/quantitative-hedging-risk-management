
import pandas as pd
import numpy as np
from pathlib import Path

# =====================================================
# 1. LOAD HISTORICAL DAILY RETURNS
# =====================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "data" / "processed" / "comparison_daily_returns.csv"
OUTPUT_FILE = ROOT / "outputs" / "tables" / "historical_stress_periods.csv"

df = pd.read_csv(INPUT_FILE)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# =====================================================
# 2. CALCULATE ROLLING MARKET RETURNS
# =====================================================

for window in [20, 60]:
    df[f"Nifty_{window}D_Return"] = (
        (1 + df["Nifty 50"])
        .rolling(window)
        .apply(np.prod, raw=True)
        - 1
    )

# =====================================================
# 3. IDENTIFY FIVE WORST PERIODS
# =====================================================

stress_periods = []

for window in [20, 60]:

    column = f"Nifty_{window}D_Return"

    worst_periods = (
        df.dropna(subset=[column])
        .nsmallest(5, column)
    )

    for _, row in worst_periods.iterrows():

        end_index = df.index[df["Date"] == row["Date"]][0]
        start_index = end_index - window + 1

        stress_periods.append({
            "Window_Trading_Days": window,
            "Start_Date": df.loc[start_index, "Date"],
            "End_Date": row["Date"],
            "Nifty_Cumulative_Return": row[column],
            "Reliance_Cumulative_Return": (
                (1 + df.loc[start_index:end_index, "Reliance"]).prod() - 1
            ),
            "Portfolio_Cumulative_Return": (
                (1 + df.loc[start_index:end_index, "Diversified Portfolio"]).prod() - 1
            )
        })

# =====================================================
# 4. SAVE RESULTS
# =====================================================

results = pd.DataFrame(stress_periods)

results = results.sort_values(
    by="Nifty_Cumulative_Return"
).reset_index(drop=True)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
results.to_csv(OUTPUT_FILE, index=False)

# =====================================================
# 5. DISPLAY RESULTS
# =====================================================

print("\nHISTORICAL MARKET STRESS PERIODS")
print("=" * 75)

print(
    results.to_string(
        index=False,
        formatters={
            "Nifty_Cumulative_Return": "{:.2%}".format,
            "Reliance_Cumulative_Return": "{:.2%}".format,
            "Portfolio_Cumulative_Return": "{:.2%}".format
        }
    )
)

print("\nTotal stress periods identified:", len(results))
print("\nSaved to:", OUTPUT_FILE)
