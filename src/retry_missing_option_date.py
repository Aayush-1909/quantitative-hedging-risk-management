
import requests
import zipfile
from io import BytesIO
from pathlib import Path

# Date that failed during the original download
date = "20260115"

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "raw" / "options_bhavcopy"
OUTPUT_FILE = OUTPUT_DIR / f"{date}.zip"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

filename = f"BhavCopy_NSE_FO_0_0_0_{date}_F_0000.csv.zip"

urls = [
    f"https://archives.nseindia.com/content/fo/{filename}",
    f"https://nsearchives.nseindia.com/content/fo/{filename}"
]

headers = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/"
}

print("Retrying NSE options archive for 15 January 2026...")

for url in urls:
    try:
        print("\nTrying:", url)

        response = requests.get(
            url,
            headers=headers,
            timeout=30
        )

        print("HTTP status:", response.status_code)

        if response.status_code != 200:
            continue

        # Validate that the response is a readable ZIP archive
        with zipfile.ZipFile(BytesIO(response.content)) as archive:
            bad_file = archive.testzip()

            if bad_file is not None:
                print("ZIP validation failed:", bad_file)
                continue

        # Save only after successful validation
        OUTPUT_FILE.write_bytes(response.content)

        print("\nSUCCESS: Archive downloaded and validated.")
        print("Saved to:", OUTPUT_FILE)
        break

    except Exception as error:
        print("Attempt failed:", error)

else:
    print("\nThe archive could not be retrieved from either NSE host.")
    print("Do not create a substitute file. Record this date as unavailable.")
