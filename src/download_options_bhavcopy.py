
from pathlib import Path
from datetime import date
import io
import time
import zipfile

import pandas as pd
import requests


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "options_bhavcopy"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRADING_DATES_FILE = (
    PROJECT_ROOT / "data" / "raw" / "reliance_nifty50_raw.csv"
)

START_DATE = date(2021, 10, 25)
END_DATE = date(2026, 10, 23)

DELAY_SECONDS = 0.3
MAX_RETRIES = 2

BASE_URLS = [
    "https://archives.nseindia.com",
    "https://nsearchives.nseindia.com",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}


# --------------------------------------------------
# LOAD ACTUAL MARKET TRADING DATES
# --------------------------------------------------

def load_trading_dates():

    df = pd.read_csv(TRADING_DATES_FILE)

    date_column = next(
        (
            col for col in df.columns
            if col.strip().lower() in ["date", "datetime", "timestamp"]
        ),
        None
    )

    if date_column is None:
        date_column = df.columns[0]

    dates = pd.to_datetime(
        df[date_column],
        errors="coerce"
    ).dropna().dt.date

    dates = sorted({
        d for d in dates
        if START_DATE <= d <= END_DATE
    })

    if not dates:
        raise ValueError(
            "No trading dates found. Check the raw data file."
        )

    return dates


# --------------------------------------------------
# BUILD NSE ARCHIVE URL
# --------------------------------------------------

def build_url(trading_date, base_url):

    if trading_date < date(2024, 7, 8):

        year = trading_date.strftime("%Y")
        month = trading_date.strftime("%b").upper()
        day = trading_date.strftime("%d")

        filename = (
            f"fo{day}{month}{year}bhav.csv.zip"
        )

        return (
            f"{base_url}/content/historical/"
            f"DERIVATIVES/{year}/{month}/{filename}"
        )

    date_string = trading_date.strftime("%Y%m%d")

    filename = (
        f"BhavCopy_NSE_FO_0_0_0_"
        f"{date_string}_F_0000.csv.zip"
    )

    return f"{base_url}/content/fo/{filename}"


# --------------------------------------------------
# VALIDATE ZIP CONTENT
# --------------------------------------------------

def validate_zip(content):

    with zipfile.ZipFile(io.BytesIO(content), "r") as archive:

        if archive.testzip() is not None:
            raise ValueError("ZIP archive failed integrity check.")

        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if not csv_files:
            raise ValueError("No CSV file inside ZIP.")

        with archive.open(csv_files[0]) as file:
            header = file.readline().decode(
                "utf-8-sig",
                errors="replace"
            )

        if not header.strip():
            raise ValueError("CSV header is empty.")

        return csv_files[0], header.strip()


# --------------------------------------------------
# DOWNLOAD ONE DATE
# --------------------------------------------------

def download_file(session, trading_date):

    filename = trading_date.strftime("%Y%m%d") + ".zip"
    output_path = OUTPUT_DIR / filename

    if output_path.exists():

        try:
            with zipfile.ZipFile(output_path, "r") as archive:
                if archive.testzip() is None:
                    return "EXISTS"
        except zipfile.BadZipFile:
            pass

        output_path.unlink()

    for attempt in range(1, MAX_RETRIES + 1):

        for base_url in BASE_URLS:

            url = build_url(trading_date, base_url)

            try:

                response = session.get(
                    url,
                    timeout=45
                )

                if response.status_code == 404:
                    continue

                response.raise_for_status()

                csv_name, header = validate_zip(
                    response.content
                )

                output_path.write_bytes(
                    response.content
                )

                return "DOWNLOADED"

            except requests.RequestException as error:

                print(
                    f"\nRequest error on {trading_date}: {error}"
                )

            except (zipfile.BadZipFile, ValueError) as error:

                print(
                    f"\nInvalid archive on {trading_date}: {error}"
                )

        if attempt < MAX_RETRIES:
            time.sleep(3 * attempt)

    return "FAILED"


# --------------------------------------------------
# MAIN DOWNLOAD PROCESS
# --------------------------------------------------

def main():

    trading_dates = load_trading_dates()

    session = requests.Session()
    session.headers.update(HEADERS)

    total = len(trading_dates)

    downloaded = 0
    existing = 0
    failed = []

    print("NSE HISTORICAL OPTIONS DATA DOWNLOADER")
    print("--------------------------------------")
    print(f"Start date: {START_DATE}")
    print(f"End date:   {END_DATE}")
    print(f"Trading dates to check: {total}")
    print("--------------------------------------")

    for index, trading_date in enumerate(
        trading_dates, start=1
    ):

        status = download_file(
            session,
            trading_date
        )

        if status == "DOWNLOADED":
            downloaded += 1

        elif status == "EXISTS":
            existing += 1

        else:
            failed.append(trading_date)

        print(
            f"[{index}/{total}] "
            f"{trading_date} : {status} "
            f"| Downloaded: {downloaded} "
            f"| Existing: {existing} "
            f"| Failed: {len(failed)}",
            flush=True
        )

        time.sleep(DELAY_SECONDS)

    print("\n--------------------------------------")
    print("DOWNLOAD SUMMARY")
    print("--------------------------------------")
    print(f"Trading dates checked: {total}")
    print(f"New downloads: {downloaded}")
    print(f"Already available: {existing}")
    print(f"Failed dates: {len(failed)}")

    if failed:

        failed_file = (
            OUTPUT_DIR / "failed_download_dates.txt"
        )

        failed_file.write_text(
            "\n".join(str(d) for d in failed),
            encoding="utf-8"
        )

        print(f"Failed dates saved to: {failed_file}")

    print(f"\nArchive folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
