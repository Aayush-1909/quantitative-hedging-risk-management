
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parent.parent

TABLES = ROOT / "outputs" / "tables"
WORKBOOK = ROOT / "outputs" / "quantitative_hedging_workbook.xlsx"

if not WORKBOOK.exists():
    raise FileNotFoundError(
        f"Existing workbook not found: {WORKBOOK}"
    )

files = {
    "Final Comparison": "final_futures_options_comparison.csv",
    "Stress Comparison": "final_historical_stress_comparison.csv",
    "Stress Summary": "historical_stress_strategy_summary.csv",
    "Monte Carlo Risk": "monte_carlo_risk_summary.csv",
    "Monte Carlo DD": "monte_carlo_drawdown_summary.csv",
    "Bootstrap Results": "block_bootstrap_futures_options_summary.csv",
    "Block Sensitivity": "block_length_sensitivity.csv",
    "Risk Reduction": "bootstrap_risk_reduction_comparison.csv",
    "Simulation Comparison": "gaussian_vs_block_bootstrap_comparison.csv",
    "Options IV Sensitivity": "protective_put_iv_sensitivity_summary.csv",
    "Options Net Risk": "protective_put_net_risk_summary.csv",
    "Hedge Cost Analysis": "risk_cost_tradeoff_summary.csv",
    "Options Cost Summary": "protective_put_transaction_cost_summary.csv"
}

wb = load_workbook(WORKBOOK)

added = []
missing = []

for sheet_name, filename in files.items():

    file_path = TABLES / filename

    if not file_path.exists():
        missing.append(filename)
        continue

    df = pd.read_csv(file_path)

    if sheet_name in wb.sheetnames:
        del wb[sheet_name]

    ws = wb.create_sheet(sheet_name)

    for col_num, column_name in enumerate(df.columns, start=1):

        cell = ws.cell(
            row=1,
            column=col_num,
            value=str(column_name)
        )

        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill(
            fill_type="solid",
            fgColor="1F4E78"
        )

        cell.alignment = Alignment(
            horizontal="center",
            vertical="center",
            wrap_text=True
        )

    for row_num, row in enumerate(
        df.itertuples(index=False, name=None),
        start=2
    ):

        for col_num, value in enumerate(row, start=1):

            if pd.isna(value):
                value = None
            elif isinstance(value, np.generic):
                value = value.item()

            ws.cell(
                row=row_num,
                column=col_num,
                value=value
            )

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    for col_num, column_name in enumerate(df.columns, start=1):

        values = [len(str(column_name))]

        values.extend(
            len(str(value))
            for value in df[column_name].dropna().head(100)
        )

        width = min(max(values) + 2, 38)

        ws.column_dimensions[
            get_column_letter(col_num)
        ].width = max(width, 12)

    ws.row_dimensions[1].height = 32

    added.append({
        "Sheet": sheet_name,
        "Rows": len(df),
        "Columns": len(df.columns)
    })

wb.save(WORKBOOK)

check = load_workbook(WORKBOOK, read_only=True)

print("\nFINAL WORKBOOK UPDATE")
print("------------------------------")

for item in added:
    print(
        f"{item['Sheet']}: "
        f"{item['Rows']} rows, "
        f"{item['Columns']} columns"
    )

print("\nOriginal and new worksheet names:")

for sheet in check.sheetnames:
    print("-", sheet)

print("\nNew sheets added:", len(added))
print("Missing source files:", len(missing))

if missing:
    print("\nMissing files:")
    for filename in missing:
        print("-", filename)

if len(added) == 0:
    raise ValueError("No analysis sheets were added.")

print("\nWorkbook saved and verified:")
print(WORKBOOK)
