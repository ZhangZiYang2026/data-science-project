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
    "000300.SH": "沪深300",
    "000905.SH": "中证500",
    "000001.SH": "上证指数",
    "399006.SZ": "创业板指",
    "000688.SH": "科创50",
}

OUT_DIR = Path("data/index")
OUT_DIR.mkdir(parents=True, exist_ok=True)

if not TOKEN:
    sys.exit("TUSHARE_TOKEN is not set. Export it in your shell before running this script.")

ts.set_token(TOKEN)
pro = ts.pro_api()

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
    panel.to_csv("data/index_panel_long.csv", index=False)
    print(f"Saved data/index_panel_long.csv, {len(panel)} rows")