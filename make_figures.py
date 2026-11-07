"""make_figures.py

Generates the static figures referenced by README.md and the portfolio page.
Figures are built from the split-adjusted price panel produced by cleaning.py.

Usage:
    python make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cleaning as cl

OUT_DIR = Path(__file__).resolve().parent / "images"
OUT_DIR.mkdir(exist_ok=True)

plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BENCHMARK = "000300.SH"
FEATURED = [
    "512800.SH",
    "512880.SH",
    "515000.SH",
    "512760.SH",
    "516160.SH",
    "515220.SH",
    "512010.SH",
    "159928.SZ",
    "512400.SH",
    "159996.SZ",
]


def main() -> None:
    close = cl.load_etf_close()
    index_close = cl.load_index_close()
    common = close.index.intersection(index_close.index)
    close, index_close = close.loc[common], index_close.loc[common]

    returns = cl.daily_returns(close)
    mkt = cl.daily_returns(index_close)[BENCHMARK]
    names = (
        close.columns.to_series().map(
            pd.read_csv(cl.DATA_DIR / "etf_panel_long.csv")
            .drop_duplicates("ts_code")
            .set_index("ts_code")["name"]
        )
    )

    # ---- Figure 1: cumulative performance vs. CSI 300 -------------------
    cum = (1.0 + returns.fillna(0.0)).cumprod()
    mkt_cum = (1.0 + mkt.fillna(0.0)).cumprod()

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for code in FEATURED:
        if code in cum.columns:
            ax.plot(cum.index, cum[code], lw=1.0, alpha=0.75, label=names[code])
    ax.plot(mkt_cum.index, mkt_cum, color="black", lw=2.2, ls="--", label="沪深300")
    ax.axhline(1.0, color="grey", lw=0.8, alpha=0.6)
    ax.set_title("行业ETF累计净值 vs 沪深300（拆分修正后，区间首日 = 1）", fontsize=13)
    ax.set_ylabel("累计净值")
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_cumulative_performance.png", dpi=150)
    plt.close(fig)

    # ---- Figure 2: risk-return map --------------------------------------
    ann = cl.annualised_return(returns) * 100
    vol = cl.annualised_vol(returns) * 100

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.scatter(vol, ann, s=55, color="#2e6b8f", alpha=0.85, zorder=3)
    for code in close.columns:
        ax.annotate(names[code], (vol[code], ann[code]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    mkt_vol = mkt.std() * np.sqrt(252) * 100
    mkt_ann = ((1.0 + mkt.dropna()).prod() ** (252 / mkt.notna().sum()) - 1.0) * 100
    ax.scatter([mkt_vol], [mkt_ann], s=140, marker="*", color="#c0392b", zorder=4, label="沪深300")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title("行业ETF风险-收益分布（2020-01 至 2026-11，年化）", fontsize=13)
    ax.set_xlabel("年化波动率 (%)")
    ax.set_ylabel("年化收益率 (%)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_risk_return_map.png", dpi=150)
    plt.close(fig)

    print(f"Saved 2 figures -> {OUT_DIR}")


if __name__ == "__main__":
    main()
