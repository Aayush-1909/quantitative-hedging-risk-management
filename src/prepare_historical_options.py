
import pandas as pd
import numpy as np
import zipfile
import re
from pathlib import Path

# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

ARCHIVE_FOLDER = ROOT / "data" / "raw" / "options_bhavcopy"
RAW_PRICE_FILE = ROOT / "data" / "raw" / "reliance_nifty50_raw.csv"

OUTPUT_FOLDER = ROOT / "data" / "processed"
TABLE_FOLDER = ROOT / "outputs" / "tables"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
TABLE_FOLDER.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_FOLDER / "nifty_put_options_full_history.csv"
QUALITY_FILE = TABLE_FOLDER / "options_processing_quality_report.csv"
FAILED_FILE = TABLE_FOLDER / "options_processing_failed_archives.csv"
DAILY_FILE = TABLE_FOLDER / "options_daily_record_counts.csv"


# ============================================================
# 2. LOAD NIFTY 50 SPOT PRICES
# ============================================================

def load_nifty_spot_prices():

    raw = pd.read_csv(
        RAW_PRICE_FILE,
        header=None,
        low_memory=False
    )

    spot = raw.iloc[3:, [0, 10]].copy()
    spot.columns = ["Trade_Date", "Spot_Price"]

    spot["Trade_Date"] = pd.to_datetime(
        spot["Trade_Date"],
        errors="coerce"
    )

    spot["Spot_Price"] = pd.to_numeric(
        spot["Spot_Price"],
        errors="coerce"
    )

    spot = spot.dropna(
        subset=["Trade_Date", "Spot_Price"]
    )

    spot = spot[spot["Spot_Price"] > 0]

    spot = spot.drop_duplicates(
        subset=["Trade_Date"],
        keep="last"
    )

    return spot.set_index("Trade_Date")["Spot_Price"].to_dict()


spot_prices = load_nifty_spot_prices()

print("Nifty 50 spot-price dates loaded:", len(spot_prices))


# ============================================================
# 3. COMMON HELPER FUNCTIONS
# ============================================================

def to_numeric(series):
    return pd.to_numeric(series, errors="coerce")


def empty_options():
    return pd.DataFrame()


# ============================================================
# 4. CLASSIC NSE BHAVCOPY FORMAT
# ============================================================

def process_classic(df, trade_date):

    required = [
        "INSTRUMENT",
        "SYMBOL",
        "EXPIRY_DT",
        "STRIKE_PR",
        "OPTION_TYP",
        "CLOSE",
        "CONTRACTS"
    ]

    if not all(column in df.columns for column in required):
        raise ValueError("Classic NSE columns not recognised.")

    options = df[
        (df["INSTRUMENT"].astype(str).str.strip() == "OPTIDX") &
        (df["SYMBOL"].astype(str).str.strip() == "NIFTY") &
        (df["OPTION_TYP"].astype(str).str.strip() == "PE")
    ].copy()

    if options.empty:
        return empty_options()

    # IMPORTANT FIX: preserve the source row index.
    result = pd.DataFrame(index=options.index)

    result["Trade_Date"] = trade_date

    result["Expiry"] = pd.to_datetime(
        options["EXPIRY_DT"],
        format="%d-%b-%Y",
        errors="coerce"
    )

    result["Strike"] = to_numeric(options["STRIKE_PR"])
    result["Option_Type"] = "PE"

    result["Spot_Price"] = spot_prices.get(
        trade_date,
        np.nan
    )

    for source, target in [
        ("OPEN", "Open"),
        ("HIGH", "High"),
        ("LOW", "Low"),
        ("CLOSE", "Close"),
        ("SETTLE_PR", "Settlement"),
        ("CONTRACTS", "Volume"),
        ("OPEN_INT", "Open_Interest")
    ]:

        if source in options.columns:
            result[target] = to_numeric(options[source])
        else:
            result[target] = np.nan

    result["Lot_Size"] = np.nan
    result["Source_Format"] = "Classic"
    result["Volume_Unit"] = "Number of contracts"

    return result


# ============================================================
# 5. LEGACY NSE CONTRACT_D FORMAT
# ============================================================

def process_legacy(df, trade_date):

    required = [
        "CONTRACT_D",
        "TRADED_QUA",
        "CLOSE_PRIC",
        "UNDRLNG_ST",
        "OPEN_PRICE",
        "HIGH_PRICE",
        "LOW_PRICE",
        "SETTLEMENT",
        "OI_NO_CON"
    ]

    if not all(column in df.columns for column in required):
        raise ValueError("Legacy NSE columns not recognised.")

    contracts = df["CONTRACT_D"].astype(str).str.strip()

    options = df[
        contracts.str.startswith("OPTIDXNIFTY") &
        contracts.str.contains("PE", case=False, na=False)
    ].copy()

    if options.empty:
        return empty_options()

    contract_names = options["CONTRACT_D"].astype(str).str.strip()

    pattern = r"OPTIDXNIFTY(\d{2})-([A-Z]{3})-(\d{4})PE(\d+)"

    details = contract_names.str.extract(pattern)

    # IMPORTANT FIX: preserve the source row index.
    result = pd.DataFrame(index=options.index)

    result["Trade_Date"] = trade_date

    result["Expiry"] = pd.to_datetime(
        details[0] + "-" + details[1] + "-" + details[2],
        format="%d-%b-%Y",
        errors="coerce"
    )

    result["Strike"] = to_numeric(details[3])
    result["Option_Type"] = "PE"
    result["Spot_Price"] = to_numeric(options["UNDRLNG_ST"])

    for source, target in [
        ("OPEN_PRICE", "Open"),
        ("HIGH_PRICE", "High"),
        ("LOW_PRICE", "Low"),
        ("CLOSE_PRIC", "Close"),
        ("SETTLEMENT", "Settlement"),
        ("TRADED_QUA", "Volume"),
        ("OI_NO_CON", "Open_Interest")
    ]:

        result[target] = to_numeric(options[source])

    result["Lot_Size"] = np.nan
    result["Source_Format"] = "Legacy"
    result["Volume_Unit"] = "Legacy TRADED_QUA"

    return result


# ============================================================
# 6. UDIFF NSE FORMAT
# ============================================================

def process_udiff(df):

    required = [
        "TradDt",
        "TckrSymb",
        "OptnTp",
        "XpryDt",
        "StrkPric",
        "UndrlygPric",
        "ClsPric",
        "TtlTradgVol"
    ]

    if not all(column in df.columns for column in required):
        raise ValueError("UDiFF NSE columns not recognised.")

    options = df[
        (df["TckrSymb"].astype(str).str.strip() == "NIFTY") &
        (df["OptnTp"].astype(str).str.strip() == "PE")
    ].copy()

    if options.empty:
        return empty_options()

    result = pd.DataFrame(index=options.index)

    result["Trade_Date"] = pd.to_datetime(
        options["TradDt"],
        errors="coerce"
    )

    result["Expiry"] = pd.to_datetime(
        options["XpryDt"],
        errors="coerce"
    )

    result["Strike"] = to_numeric(options["StrkPric"])
    result["Option_Type"] = "PE"
    result["Spot_Price"] = to_numeric(options["UndrlygPric"])

    for source, target in [
        ("OpnPric", "Open"),
        ("HghPric", "High"),
        ("LwPric", "Low"),
        ("ClsPric", "Close"),
        ("SttlmPric", "Settlement"),
        ("TtlTradgVol", "Volume"),
        ("OpnIntrst", "Open_Interest"),
        ("NewBrdLotQty", "Lot_Size")
    ]:

        if source in options.columns:
            result[target] = to_numeric(options[source])
        else:
            result[target] = np.nan

    result["Source_Format"] = "UDiFF"
    result["Volume_Unit"] = "NSE reported trading volume"

    return result


# ============================================================
# 7. DETERMINE TRADE DATE FROM ARCHIVE NAME
# ============================================================

def get_archive_date(filename):

    match = re.fullmatch(
        r"(\d{8})",
        Path(filename).stem
    )

    if not match:
        raise ValueError("Archive filename date not recognised.")

    return pd.to_datetime(
        match.group(1),
        format="%Y%m%d",
        errors="raise"
    )


# ============================================================
# 8. FIND AND PROCESS ALL ARCHIVES
# ============================================================

archives = sorted(ARCHIVE_FOLDER.glob("*.zip"))

print("\n" + "=" * 75)
print("FULL HISTORICAL NIFTY PUT OPTIONS PROCESSING")
print("=" * 75)

print("Archives found:", len(archives))

if not archives:
    raise FileNotFoundError("No ZIP archives found.")

all_options = []
quality_records = []
failed_records = []

for number, archive_path in enumerate(archives, start=1):

    try:

        trade_date = get_archive_date(archive_path.name)

        with zipfile.ZipFile(archive_path, "r") as archive:

            csv_files = [
                name for name in archive.namelist()
                if name.lower().endswith(".csv")
            ]

            if not csv_files:
                raise ValueError("No CSV found inside ZIP archive.")

            with archive.open(csv_files[0]) as file:
                df = pd.read_csv(
                    file,
                    low_memory=False
                )

        columns = set(df.columns)

        if {
            "TradDt", "TckrSymb", "OptnTp"
        }.issubset(columns):

            cleaned = process_udiff(df)

        elif {
            "INSTRUMENT", "SYMBOL", "EXPIRY_DT",
            "STRIKE_PR", "OPTION_TYP"
        }.issubset(columns):

            cleaned = process_classic(df, trade_date)

        elif "CONTRACT_D" in columns:

            cleaned = process_legacy(df, trade_date)

        else:

            raise ValueError(
                "Unrecognised NSE options file format. "
                + str(list(df.columns)[:12])
            )

        if not cleaned.empty:

            cleaned = cleaned[
                (cleaned["Volume"] > 0) &
                (cleaned["Close"] > 0) &
                (cleaned["Strike"] > 0) &
                (cleaned["Spot_Price"] > 0)
            ].copy()

            cleaned = cleaned.dropna(
                subset=[
                    "Trade_Date",
                    "Expiry",
                    "Strike",
                    "Spot_Price",
                    "Close",
                    "Volume"
                ]
            )

            cleaned["Days_To_Expiry"] = (
                cleaned["Expiry"] - cleaned["Trade_Date"]
            ).dt.days

            cleaned["Moneyness"] = (
                cleaned["Strike"] / cleaned["Spot_Price"]
            )

            cleaned["Archive_File"] = archive_path.name

            cleaned = cleaned[
                cleaned["Days_To_Expiry"] > 0
            ].copy()

            if not cleaned.empty:
                all_options.append(cleaned)

        record_count = len(cleaned)

        source_format = (
            cleaned["Source_Format"].iloc[0]
            if not cleaned.empty
            else "No traded NIFTY puts"
        )

        quality_records.append({
            "Archive": archive_path.name,
            "Trade_Date": trade_date,
            "Status": "Processed",
            "Source_Format": source_format,
            "NIFTY_PE_Records": record_count
        })

    except Exception as error:

        failed_records.append({
            "Archive": archive_path.name,
            "Error": str(error)
        })

        quality_records.append({
            "Archive": archive_path.name,
            "Trade_Date": None,
            "Status": "Failed",
            "Source_Format": "Unknown",
            "NIFTY_PE_Records": 0
        })

    if number % 25 == 0 or number == len(archives):

        print(
            f"[{number}/{len(archives)}] "
            f"Processed | "
            f"Successful: {len(quality_records) - len(failed_records)} | "
            f"Failed: {len(failed_records)}"
        )


# ============================================================
# 9. COMBINE THE OPTIONS DATA
# ============================================================

if not all_options:

    raise ValueError(
        "No valid NIFTY put options extracted. "
        "Check the archive processing report."
    )

combined = pd.concat(
    all_options,
    ignore_index=True
)

combined = combined.drop_duplicates().copy()

combined = combined.sort_values(
    ["Trade_Date", "Expiry", "Strike"]
).reset_index(drop=True)


# ============================================================
# 10. FINAL DATA QUALITY VALIDATION
# ============================================================

combined["Days_To_Expiry"] = (
    combined["Expiry"] - combined["Trade_Date"]
).dt.days

combined["Moneyness"] = (
    combined["Strike"] / combined["Spot_Price"]
)

combined.to_csv(
    OUTPUT_FILE,
    index=False
)

quality_df = pd.DataFrame(quality_records)
failed_df = pd.DataFrame(failed_records)

quality_df.to_csv(
    QUALITY_FILE,
    index=False
)

failed_df.to_csv(
    FAILED_FILE,
    index=False
)

daily_counts = (
    combined.groupby("Trade_Date")
    .agg(
        Contracts=("Strike", "count"),
        Unique_Expiries=("Expiry", "nunique"),
        Average_Volume=("Volume", "mean")
    )
    .reset_index()
)

daily_counts.to_csv(
    DAILY_FILE,
    index=False
)


# ============================================================
# 11. DISPLAY FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("OPTIONS PROCESSING SUMMARY")
print("=" * 75)

print("\nARCHIVES")
print("-" * 75)

print("Archives found:", len(archives))
print("Successfully processed:", len(quality_df) - len(failed_df))
print("Failed archives:", len(failed_df))

print("\nOPTIONS RECORDS")
print("-" * 75)

print("Total valid NIFTY put records:", len(combined))

print(
    combined["Source_Format"]
    .value_counts()
    .to_string()
)

print("\nDATE COVERAGE")
print("-" * 75)

print("First trade date:", combined["Trade_Date"].min())
print("Last trade date:", combined["Trade_Date"].max())
print("Unique trading dates:", combined["Trade_Date"].nunique())

print("\nDATA QUALITY")
print("-" * 75)

for column in [
    "Trade_Date",
    "Expiry",
    "Strike",
    "Spot_Price",
    "Close",
    "Volume"
]:

    print(
        f"Missing {column}:",
        combined[column].isna().sum()
    )

print(
    "Non-positive volumes:",
    (combined["Volume"] <= 0).sum()
)

print(
    "Non-positive premiums:",
    (combined["Close"] <= 0).sum()
)

print(
    "Duplicate rows:",
    combined.duplicated().sum()
)

print("\nFORMAT SUMMARY")
print("-" * 75)

print(
    combined.groupby("Source_Format").agg(
        Records=("Strike", "count"),
        Trading_Dates=("Trade_Date", "nunique"),
        Average_Volume=("Volume", "mean")
    ).to_string()
)

print("\nOUTPUT FILES")
print("-" * 75)

print("Full dataset:", OUTPUT_FILE)
print("Quality report:", QUALITY_FILE)
print("Failed archives:", FAILED_FILE)
print("Daily counts:", DAILY_FILE)

print("\nPROCESSING COMPLETED")
