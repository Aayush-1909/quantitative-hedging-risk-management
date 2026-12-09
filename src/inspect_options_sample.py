
import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "options_sample"
    / "BhavCopy_NSE_FO_0_0_0_20261023_F_0000.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "options_sample_put_candidates.csv"
)

# Read options data
df = pd.read_csv(INPUT_FILE)

# Convert required columns
df["TradDt"] = pd.to_datetime(df["TradDt"], errors="coerce")
df["XpryDt"] = pd.to_datetime(df["XpryDt"], errors="coerce")

numeric_columns = [
    "StrkPric",
    "UndrlygPric",
    "ClsPric",
    "SttlmPric",
    "TtlTradgVol"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Filter NIFTY put options with actual trading volume
puts = df[
    (df["TckrSymb"] == "NIFTY") &
    (df["OptnTp"] == "PE") &
    (df["TtlTradgVol"] > 0)
].copy()

# Identify trading date and underlying spot price
trade_date = puts["TradDt"].dropna().iloc[0]
spot_price = puts["UndrlygPric"].dropna().iloc[0]

# Calculate days remaining until expiry
puts["Days_To_Expiry"] = (
    puts["XpryDt"] - trade_date
).dt.days

# Find available expiries between 25 and 40 days
eligible_expiries = puts[
    puts["Days_To_Expiry"].between(25, 40)
]["XpryDt"].dropna().unique()

if len(eligible_expiries) == 0:
    raise ValueError(
        "No traded NIFTY put expiry found between 25 and 40 days."
    )

# Select expiry closest to 30 calendar days
selected_expiry = min(
    eligible_expiries,
    key=lambda expiry: abs(
        (pd.Timestamp(expiry) - trade_date).days - 30
    )
)

# Keep contracts belonging to the selected expiry
selected_puts = puts[
    puts["XpryDt"] == selected_expiry
].copy()

# Define target strikes
targets = {
    "ATM": spot_price,
    "2% OTM": spot_price * 0.98,
    "5% OTM": spot_price * 0.95
}

results = []

# Select the closest traded strike for each target
for strategy, target_strike in targets.items():

    candidates = selected_puts.copy()

    candidates["Strike_Difference"] = (
        candidates["StrkPric"] - target_strike
    ).abs()

    candidates = candidates.sort_values(
        ["Strike_Difference", "TtlTradgVol"],
        ascending=[True, False]
    )

    best = candidates.iloc[0]

    results.append({
        "Strategy": strategy,
        "Trade_Date": trade_date.date(),
        "Spot_Price": spot_price,
        "Expiry": selected_expiry,
        "Days_To_Expiry": best["Days_To_Expiry"],
        "Target_Strike": target_strike,
        "Actual_Strike": best["StrkPric"],
        "Closing_Premium": best["ClsPric"],
        "Settlement_Premium": best["SttlmPric"],
        "Trading_Volume": best["TtlTradgVol"],
        "Open_Interest": best["OpnIntrst"]
    })

# Create output table
result_df = pd.DataFrame(results)

# Save results
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
result_df.to_csv(OUTPUT_FILE, index=False)

# Display results
print("\nOPTIONS SAMPLE SELECTION")
print("------------------------")
print(f"Trading date: {trade_date.date()}")
print(f"NIFTY spot price: {spot_price}")
print(f"Selected expiry: {pd.Timestamp(selected_expiry).date()}")
print(
    f"Days to expiry: "
    f"{(pd.Timestamp(selected_expiry) - trade_date).days}"
)

print("\nSELECTED PUT OPTIONS")
print(result_df.to_string(index=False))

print(f"\nSaved results to: {OUTPUT_FILE}")
