"""analysis.py

Descriptive statistics for the 20 industry ETFs.

CAPM, cointegration and GARCH are estimated in econometrics.py.
This script only uses the split-adjusted prices from cleaning.py.

It writes two derived tables and does not modify the raw price files:
    data/performance_summary.csv
    data/latest_status.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

import cleaning as cl

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
BENCHMARK = "000300.SH"


def etf_names() -> pd.Series:
    """Chinese names stored with the downloaded ETF panel."""
    panel = pd.read_csv(DATA_DIR / "etf_panel_long.csv")
    return panel.drop_duplicates("ts_code").set_index("ts_code")["name"]


def main() -> None:
    close = cl.load_etf_close()
    index_close = cl.load_index_close()
    close, index_close = close.align(index_close, join="inner", axis=0)
    amount = cl.load_etf_amount().reindex(close.index)

    returns = cl.daily_returns(close)
    market = cl.daily_returns(index_close)[BENCHMARK]
    names = etf_names()

    # Cumulative value starts at 1 on the first observed price of each ETF.
    # Dividing by the market cumulative value gives relative strength.
    cumulative = (1.0 + returns).cumprod()
    market_cumulative = (1.0 + market).cumprod()
    relative_strength = cumulative.div(market_cumulative, axis=0)

    momentum_20 = close / close.shift(20) - 1.0
    momentum_60 = close / close.shift(60) - 1.0
    momentum_120 = close / close.shift(120) - 1.0
    market_momentum_20 = index_close[BENCHMARK] / index_close[BENCHMARK].shift(20) - 1.0

    volatility_20 = returns.rolling(20).std() * np.sqrt(252)
    volatility_60 = returns.rolling(60).std() * np.sqrt(252)
    market_volatility_20 = market.rolling(20).std() * np.sqrt(252)
    drawdown = cumulative / cumulative.cummax() - 1.0
    beta_60 = cl.rolling_beta(returns, market, window=60)
    correlation_60 = returns.rolling(60).corr(market)

    # Terciles of the CSI 300 20-day volatility rank. This is a description
    # of the sample, not a forecast of the next regime.
    market_vol_rank = market_volatility_20.rank(pct=True)
    regime = pd.cut(
        market_vol_rank,
        bins=[0, 0.33, 0.67, 1.0],
        labels=["Low Vol", "Mid Vol", "High Vol"],
        include_lowest=True,
    )

    annualised_return = cl.annualised_return(returns)
    annualised_volatility = cl.annualised_vol(returns)
    # No risk-free rate is subtracted. The ratio is only a sample description.
    sharpe_rf0 = annualised_return / annualised_volatility
    maximum_drawdown = cl.max_drawdown(returns)
    beta_covariance = returns.apply(lambda column: column.cov(market) / market.var())

    summary = pd.DataFrame(
        {
            "name": names,
            "observations": returns.notna().sum().astype(int),
            "annualised_return": annualised_return,
            "annualised_volatility": annualised_volatility,
            "sharpe_rf0": sharpe_rf0,
            "max_drawdown": maximum_drawdown,
            "beta_cov": beta_covariance,
        }
    ).reset_index(names="ts_code")
    summary = summary.sort_values("annualised_return", ascending=False)
    summary_path = DATA_DIR / "performance_summary.csv"
    summary.to_csv(summary_path, index=False)

    # fund_daily amount is in thousand CNY. Dividing by 1e5 converts it to
    # 100 million CNY, which is the unit used in the dashboard.
    amount_yi = amount / 1e5
    total_amount_yi = amount_yi.sum(axis=1)
    amount_ratio = amount_yi.div(amount_yi.rolling(20).mean())

    latest = pd.DataFrame(
        {
            "name": names,
            "close": close.iloc[-1],
            "ret_today_pct": returns.iloc[-1] * 100,
            "mom20_pct": momentum_20.iloc[-1] * 100,
            "mom60_pct": momentum_60.iloc[-1] * 100,
            "mom120_pct": momentum_120.iloc[-1] * 100,
            "excess20_pct": (momentum_20.iloc[-1] - market_momentum_20.iloc[-1]) * 100,
            "vol20_pct": volatility_20.iloc[-1] * 100,
            "vol60_pct": volatility_60.iloc[-1] * 100,
            "beta60": beta_60.iloc[-1],
            "corr60": correlation_60.iloc[-1],
            "drawdown_pct": drawdown.iloc[-1] * 100,
            "amount_yi": amount_yi.iloc[-1],
            "amount_ratio": amount_ratio.iloc[-1],
            "regime": str(regime.iloc[-1]),
        }
    ).reset_index(names="ts_code")
    latest_path = DATA_DIR / "latest_status.csv"
    latest.to_csv(latest_path, index=False)

    last_date = close.index.max().date()
    print(f"Saved {summary_path}")
    print(f"Saved {latest_path}")
    print(
        f"Sample {close.index.min().date()} to {last_date}, "
        f"{len(close)} common dates, {close.shape[1]} ETFs"
    )
    print(f"Latest aggregate turnover: {total_amount_yi.iloc[-1]:.2f} (100M CNY)")
    print(f"Relative-strength panel: {relative_strength.shape[0]} rows")


if __name__ == "__main__":
    main()
