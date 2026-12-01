# download_etf_data.py
# Downloads daily bars for 20 industry ETFs from Tushare Pro.
# The API token is read from the environment variable TUSHARE_TOKEN and is
# never stored in this file. See README.md for setup instructions.
import os
import sys
import time
from pathlib import Path

import pandas as pd
import tushare as ts

TOKEN = os.getenv("TUSHARE_TOKEN")

START_DATE = "20200101"
END_DATE = "20261231"

ETF_LIST = {
    # Financials
    "512800.SH": "Banks ETF",
    "512880.SH": "Securities ETF",
    "512070.SH": "Insurance ETF",
    "512200.SH": "Real Estate ETF",
    # Consumer
    "159928.SZ": "Consumer ETF",
    "159996.SZ": "Appliances ETF",
    # Healthcare
    "512010.SH": "Healthcare ETF",
    # Technology
    "515000.SH": "Technology ETF",
    "512760.SH": "Chips ETF",
    "515880.SH": "Communication ETF",
    "512980.SH": "Media ETF",
    # New energy and manufacturing
    "516160.SH": "New Energy ETF",
    "516110.SH": "Autos ETF",
    "512660.SH": "Defense ETF",
    "516950.SH": "Infrastructure ETF",
    # Cyclical resources
    "512400.SH": "Nonferrous Metals ETF",
    "515220.SH": "Coal ETF",
    "159870.SZ": "Chemicals ETF",
    "515210.SH": "Steel ETF",
    # Utilities
    "159611.SZ": "Utilities ETF",
}

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PANEL_PATH = ROOT / "data" / "etf_panel_long.csv"


def download_one(pro, ts_code: str, name: str) -> pd.DataFrame:
    """Download daily bars for one ETF; return an empty DataFrame on failure."""
    for attempt in range(3):
        try:
            df = pro.fund_daily(
                ts_code=ts_code,
                start_date=START_DATE,
                end_date=END_DATE,
            )
            if df is None or df.empty:
                print(f"[WARN] {ts_code} {name}: empty response")
                return pd.DataFrame()

            df = df.sort_values("trade_date").reset_index(drop=True)
            df["trade_date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d")
            df["ts_code"] = ts_code
            df["name"] = name
            return df

        except Exception as e:
            msg = str(e)
            print(f"[ERROR] {ts_code} {name} attempt {attempt + 1}: {msg}")
            if "\u6743\u9650" in msg or "permission" in msg.lower():
                print("  -> fund_daily may require more Tushare points; check your account permissions.")
                return pd.DataFrame()
            time.sleep(2)

    return pd.DataFrame()


def main():
    if not TOKEN:
        sys.exit(
            "TUSHARE_TOKEN is not set.\n"
            "Windows (PowerShell):  $env:TUSHARE_TOKEN=\"your_token\"\n"
            "macOS / Linux:         export TUSHARE_TOKEN=your_token\n"
            "Then run this script again."
        )

    ts.set_token(TOKEN)
    pro = ts.pro_api()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    failed = []

    for ts_code, name in ETF_LIST.items():
        csv_path = RAW_DIR / f"{ts_code.replace('.', '_')}.csv"

        # Resume: read the existing file instead of re-requesting the same data
        if csv_path.exists():
            print(f"[SKIP] {ts_code} {name}: {csv_path}")
            frames.append(pd.read_csv(csv_path, parse_dates=["trade_date"]))
            continue

        print(f"[GET ] {ts_code} {name}")
        df = download_one(pro, ts_code, name)

        if df.empty:
            failed.append((ts_code, name))
        else:
            df.to_csv(csv_path, index=False)
            frames.append(df)
            print(f"       saved {len(df)} rows -> {csv_path}")

        time.sleep(0.4)  # avoid hitting the API rate limit

    if frames:
        panel = pd.concat(frames, ignore_index=True)
        panel.to_csv(PANEL_PATH, index=False)
        print(f"\nMerged panel saved to {PANEL_PATH} ({len(panel)} rows)")
    else:
        print("\nNo data was downloaded successfully.")

    if failed:
        print("\nThe following ETFs failed to download; check permissions or codes:")
        for code, name in failed:
            print(f"  {code} {name}")


if __name__ == "__main__":
    main()