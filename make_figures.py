"""make_figures.py

Static figures used by README.md.

    images/fig1_cumulative_performance.png  cumulative value of the ETFs discussed in the findings
    images/fig2_risk_return_map.png         full-sample annualised risk and return

Both figures are computed from the split-adjusted prices in cleaning.py.
They do not read the derived CAPM or GARCH tables.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cleaning as cl

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "images"
BENCHMARK = "000300.SH"

# English labels for the course figures. The downloaded files keep the
# original Chinese fund names; those names remain in the CSV outputs.
ENGLISH_NAME = {
    "512800.SH": "Banks",
    "512880.SH": "Brokers",
    "512070.SH": "Insurers",
    "512200.SH": "Real estate",
    "159928.SZ": "Consumer",
    "159996.SZ": "Appliances",
    "512010.SH": "Healthcare",
    "515000.SH": "Technology",
    "512760.SH": "Semiconductors",
    "515880.SH": "Communication",
    "512980.SH": "Media",
    "516160.SH": "New energy",
    "516110.SH": "Autos",
    "512660.SH": "Defense",
    "516950.SH": "Infrastructure",
    "512400.SH": "Metals",
    "515220.SH": "Coal",
    "159870.SZ": "Chemicals",
    "515210.SH": "Steel",
    "159611.SZ": "Utilities",
}

# These series are the ones named in the written findings.
FEATURED = [
    "512800.SH",
    "159611.SZ",
    "515220.SH",
    "515880.SH",
    "512760.SH",
    "515000.SH",
    "516160.SH",
    "512200.SH",
]


def growth_of_one(price: pd.DataFrame) -> pd.DataFrame:
    """Start each series at 1 on its own first observed price.

    Days before the listing stay missing. They are not filled with zero,
    so a late-listed ETF is not drawn as a flat line at 1.
    """
    growth = pd.DataFrame(index=price.index, columns=price.columns, dtype=float)
    for column in price.columns:
        observed = price[column].dropna()
        if len(observed) < 2:
            continue
        simple_return = observed.pct_change()
        simple_return.iloc[0] = 0.0
        growth.loc[observed.index, column] = (1.0 + simple_return).cumprod()
    return growth


def separate_labels(x_values, y_values, min_dx=3.6, min_dy=2.6, steps=250):
    """Move label anchors apart when two labels would occupy the same spot.

    The scatter points stay where the data put them. Only the text moves.
    Separation is mostly vertical because the crowded labels sit in a
    narrow band of volatility.
    """
    points = np.column_stack([np.asarray(x_values, dtype=float), np.asarray(y_values, dtype=float)])
    anchors = points.copy()
    for _ in range(steps):
        for i in range(len(points)):
            shift = np.zeros(2)
            for j in range(len(points)):
                if i == j:
                    continue
                gap = points[i] - points[j]
                if abs(gap[0]) >= min_dx or abs(gap[1]) >= min_dy:
                    continue
                if abs(gap[0]) < 1e-9 and abs(gap[1]) < 1e-9:
                    gap = np.array([0.2, 1.0 if i > j else -1.0])
                direction_x = np.sign(gap[0]) or (1 if i > j else -1)
                direction_y = np.sign(gap[1]) or (1 if i % 2 == 0 else -1)
                overlap_y = min_dy - abs(gap[1])
                shift += np.array([direction_x * 0.04, direction_y * (0.15 + 0.25 * overlap_y)])
            shift = np.clip(shift, -0.8, 0.8)
            points[i] += shift
            points[i] += 0.03 * (anchors[i] - points[i])
    return points


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    close = cl.load_etf_close()
    index_close = cl.load_index_close()
    common = close.index.intersection(index_close.index)
    close = close.loc[common]
    index_close = index_close.loc[common]
    returns = cl.daily_returns(close)
    market = cl.daily_returns(index_close)[BENCHMARK]

    growth = growth_of_one(close)
    market_growth = growth_of_one(index_close[[BENCHMARK]])[BENCHMARK]

    figure, axis = plt.subplots(figsize=(11, 6.2))
    for code in FEATURED:
        axis.plot(growth.index, growth[code], lw=1.4, label=ENGLISH_NAME[code])
    axis.plot(market_growth.index, market_growth, color="black", lw=2.2, ls="--", label="CSI 300")
    axis.axhline(1.0, color="grey", lw=0.7, alpha=0.7)
    axis.set_title("Cumulative value of selected industry ETFs versus CSI 300")
    axis.set_xlabel("Date")
    axis.set_ylabel("Growth of 1 CNY")
    axis.set_xlim(growth.index.min(), growth.index.max())
    axis.grid(alpha=0.25)
    axis.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    figure.text(
        0.01,
        0.01,
        "Split-adjusted closes. Each line starts at 1 on its first observed price. Source: Tushare Pro.",
        fontsize=8,
        color="#444444",
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(OUT_DIR / "fig1_cumulative_performance.png", dpi=150)
    plt.close(figure)

    annualised_return = cl.annualised_return(returns) * 100
    annualised_volatility = cl.annualised_vol(returns) * 100
    market_return = float(cl.annualised_return(market.to_frame()).iloc[0] * 100)
    market_volatility = float(cl.annualised_vol(market.to_frame()).iloc[0] * 100)

    figure, axis = plt.subplots(figsize=(11, 7.2))
    axis.scatter(
        annualised_volatility,
        annualised_return,
        s=42,
        color="#1f4e79",
        zorder=3,
    )
    label_xy = separate_labels(annualised_volatility.to_numpy(), annualised_return.to_numpy())
    for index, code in enumerate(close.columns):
        point = (annualised_volatility[code], annualised_return[code])
        text_at = label_xy[index]
        if abs(text_at[0] - point[0]) > 0.4 or abs(text_at[1] - point[1]) > 0.35:
            axis.annotate(
                "",
                xy=point,
                xytext=text_at,
                arrowprops={"arrowstyle": "-", "color": "#b0b7c3", "lw": 0.6},
                zorder=2,
            )
        axis.text(
            text_at[0],
            text_at[1],
            ENGLISH_NAME[code],
            fontsize=8,
            ha="center",
            va="center",
            zorder=4,
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.9},
        )
    axis.scatter(
        [market_volatility],
        [market_return],
        s=160,
        marker="*",
        color="#c0392b",
        zorder=5,
        label="CSI 300",
    )
    axis.axhline(0, color="grey", lw=0.8)
    axis.set_title("Annualised risk and return, January 2020 to November 2026")
    axis.set_xlabel("Annualised volatility (%)")
    axis.set_ylabel("Annualised return (%)")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, loc="upper left")
    x_pad = 1.8
    y_pad = 1.6
    axis.set_xlim(annualised_volatility.min() - x_pad, max(annualised_volatility.max(), market_volatility) + x_pad)
    axis.set_ylim(min(annualised_return.min(), market_return) - y_pad, annualised_return.max() + y_pad)
    figure.text(
        0.01,
        0.01,
        "Geometric annualised return from daily simple returns. Split-adjusted closes. Source: Tushare Pro.",
        fontsize=8,
        color="#444444",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(OUT_DIR / "fig2_risk_return_map.png", dpi=150)
    plt.close(figure)
    print(f"Saved {OUT_DIR / 'fig1_cumulative_performance.png'}")
    print(f"Saved {OUT_DIR / 'fig2_risk_return_map.png'}")


if __name__ == "__main__":
    main()
