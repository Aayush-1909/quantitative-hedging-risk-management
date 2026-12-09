
from pathlib import Path
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "outputs" / "tables"
PROCESSED = ROOT / "data" / "processed"
WORKBOOK = ROOT / "outputs" / "quantitative_hedging_workbook.xlsx"

required_files = {
    "Final futures-options comparison":
        TABLES / "final_futures_options_comparison.csv",

    "Daily futures-options returns":
        PROCESSED / "final_futures_options_daily_comparison.csv",

    "Historical stress comparison":
        TABLES / "final_historical_stress_comparison.csv",

    "Monte Carlo risk summary":
        TABLES / "monte_carlo_risk_summary.csv",

    "Block-bootstrap comparison":
        TABLES / "block_bootstrap_futures_options_summary.csv",

    "Block-length sensitivity":
        TABLES / "block_length_sensitivity.csv",

    "Bootstrap risk reduction":
        TABLES / "bootstrap_risk_reduction_comparison.csv",

    "Gaussian vs bootstrap":
        TABLES / "gaussian_vs_block_bootstrap_comparison.csv",

    "Options IV sensitivity":
        TABLES / "protective_put_iv_sensitivity_summary.csv",

    "Options net risk":
        TABLES / "protective_put_net_risk_summary.csv",

    "Futures cost analysis":
        TABLES / "risk_cost_tradeoff_summary.csv",

    "Options transaction costs":
        TABLES / "protective_put_transaction_cost_summary.csv",

    "Options historical master":
        PROCESSED / "nifty_put_options_full_history_with_lot_sizes.csv",

    "Futures historical dataset":
        PROCESSED / "nifty_futures_continuous_corrected.csv",

    "Portfolio daily returns":
        PROCESSED / "comparison_daily_returns.csv"
}

print("\nFINAL PROJECT AUDIT")
print("=" * 65)

missing = []

for name, path in required_files.items():
    if path.exists():
        print(f"[OK] {name}")
    else:
        print(f"[MISSING] {name}: {path}")
        missing.append(name)

print("\nDATASET VALIDATION")
print("-" * 65)

if (PROCESSED / "final_futures_options_daily_comparison.csv").exists():

    daily = pd.read_csv(
        PROCESSED / "final_futures_options_daily_comparison.csv"
    )

    daily["Date"] = pd.to_datetime(daily["Date"])

    print("Daily comparison shape:", daily.shape)
    print("Unique dates:", daily["Date"].nunique())
    print("Date range:",
          daily["Date"].min().date(),
          "to",
          daily["Date"].max().date())

    print("Portfolios:", daily["Portfolio"].nunique())
    print("Strategies:", daily["Strategy"].nunique())

    duplicate_rows = daily.duplicated(
        subset=["Date", "Portfolio", "Strategy",
                "Method", "Cost_Scenario"]
    ).sum()

    print("Duplicate strategy-date rows:", duplicate_rows)

    if duplicate_rows != 0:
        raise ValueError("Duplicate daily comparison rows found.")

    if daily["Daily_Return"].isna().any():
        raise ValueError("Missing daily returns found.")

    print("[OK] Daily comparison validation")

print("\nFINAL COMPARISON VALIDATION")
print("-" * 65)

comparison_path = TABLES / "final_futures_options_comparison.csv"

if comparison_path.exists():

    comparison = pd.read_csv(comparison_path)

    print("Shape:", comparison.shape)
    print("Columns:", comparison.columns.tolist())

    for col in ["Portfolio", "Strategy", "Cost_Scenario"]:
        if col in comparison.columns:
            print(f"\n{col}:")
            print(comparison[col].value_counts().to_string())

    print("\nFirst five rows:")
    print(comparison.head().to_string(index=False))

print("\nSIMULATION VALIDATION")
print("-" * 65)

for filename in [
    "monte_carlo_risk_summary.csv",
    "block_bootstrap_futures_options_summary.csv",
    "block_length_sensitivity.csv",
    "gaussian_vs_block_bootstrap_comparison.csv"
]:

    path = TABLES / filename

    if path.exists():

        df = pd.read_csv(path)

        print(
            f"{filename}: "
            f"{len(df)} rows, {len(df.columns)} columns"
        )

print("\nSTRESS TEST VALIDATION")
print("-" * 65)

stress_path = TABLES / "final_historical_stress_comparison.csv"

if stress_path.exists():

    stress = pd.read_csv(stress_path)

    print("Stress comparison shape:", stress.shape)
    print("Columns:", stress.columns.tolist())

    if "Start_Date" in stress.columns:
        print("Stress periods:", stress["Start_Date"].nunique())

print("\nOPTIONS VALIDATION")
print("-" * 65)

options_path = (
    PROCESSED / "nifty_put_options_full_history_with_lot_sizes.csv"
)

if options_path.exists():

    options = pd.read_csv(options_path)

    print("Historical put dataset shape:", options.shape)
    print("Columns:", options.columns.tolist())

    if "Trade_Date" in options.columns:
        print(
            "Trading date range:",
            options["Trade_Date"].min(),
            "to",
            options["Trade_Date"].max()
        )

print("\nEXCEL WORKBOOK VALIDATION")
print("-" * 65)

if WORKBOOK.exists():

    wb = load_workbook(WORKBOOK, read_only=True)

    print("Workbook:", WORKBOOK.name)
    print("Worksheet count:", len(wb.sheetnames))

    for sheet in wb.sheetnames:
        print("-", sheet)

    if "Final Comparison" not in wb.sheetnames:
        raise ValueError("Final Comparison worksheet missing.")

    print("[OK] Final Comparison worksheet exists.")

else:
    missing.append("Excel workbook")

print("\nAUDIT RESULT")
print("=" * 65)

if missing:
    print("AUDIT INCOMPLETE")
    print("Missing items:")
    for item in missing:
        print("-", item)
else:
    print("All required project files are present.")

print("\nAudit completed.")
