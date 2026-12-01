# download_index.py
# Downloads daily bars for five A-share benchmark indices from Tushare Pro.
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

INDEX_LIST = {
    "000300.SH": "CSI 300",
    "000905.SH": "CSI 500",
    "000001.SH": "SSE Composite",
    "399006.SZ": "ChiNext",
    "000688.SH": "STAR 50",
}

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "data" / "index"


def main() -> None:
    """Download index bars, or reuse CSV files that are already on disk."""
    if not TOKEN:
        sys.exit("TUSHARE_TOKEN is not set. Export it in your shell before running this script.")

    ts.set_token(TOKEN)
    pro = ts.pro_api()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    frames = []
    for code, name in INDEX_LIST.items():
        path = OUT_DIR / f"{code.replace('.', '_')}.csv"
        if path.exists():
            print(f"[SKIP] {code} {name}")
            frames.append(pd.read_csv(path, parse_dates=["trade_date"]))
            continue
        print(f"[GET ] {code} {name}")
        df = pro.index_daily(ts_code=code, start_date=START_DATE, end_date=END_DATE)
        if df is None or df.empty:
            print(f"[WARN] {code} empty")
            continue
        df = df.sort_values("trade_date").reset_index(drop=True)
        df["trade_date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d")
        df["ts_code"] = code
        df["name"] = name
        df.to_csv(path, index=False)
        frames.append(df)
        time.sleep(0.4)

    if frames:
        panel = pd.concat(frames, ignore_index=True)
        panel_path = ROOT / "data" / "index_panel_long.csv"
        panel.to_csv(panel_path, index=False)
        print(f"Saved {panel_path}, {len(panel)} rows")


if __name__ == "__main__":
    main()