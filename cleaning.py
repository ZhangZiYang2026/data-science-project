"""cleaning.py

Shared data-loading and cleaning helpers for the industry ETF project.

Two data issues are handled here:

1. Split / dividend jumps in raw close prices.
   Tushare's ``fund_daily`` returns *unadjusted* closing prices, so share
   splits and large distributions create artificial one-day jumps (for
   example 159928.SZ shows -74.5% on 2021-06-25 and 516160.SH shows +221%
   on 2024-09-18). Because A-share ETFs have a +/-10% daily price limit,
   any single-day move beyond ``SPLIT_THRESHOLD`` is treated as a corporate
   action rather than a return, and earlier prices are back-adjusted by the
   observed ratio so that the series becomes continuous.

2. Different listing dates across ETFs.
   Several ETFs (e.g. 159611.SZ, 516950.SH) only listed in 2021-2022, so the
   panel has leading gaps. Returns are computed with
   ``pct_change(fill_method=None)`` and gaps stay NaN instead of being
   silently forward-filled into a fake multi-day return.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

# A-share ETFs are limited to +/-10% per day; anything larger is a corporate action.
SPLIT_THRESHOLD = 0.25


def _load_panel(path: Path) -> pd.DataFrame:
    long = pd.read_csv(path, parse_dates=["trade_date"])
    return long.pivot(index="trade_date", columns="ts_code", values="close").sort_index()


def splice_adjust(price: pd.DataFrame, threshold: float = SPLIT_THRESHOLD) -> pd.DataFrame:
    """Back-adjust a price panel so split / distribution jumps disappear."""
    adjusted = price.copy()
    for col in adjusted.columns:
        series = adjusted[col].dropna()
        if series.empty:
            continue
        daily = series / series.shift(1) - 1.0
        events = daily[daily.abs() > threshold]
        if events.empty:
            continue
        factor = pd.Series(1.0, index=series.index)
        for event_date, distorted_return in events.items():
            factor.loc[series.index < event_date] *= 1.0 + distorted_return
        adjusted.loc[series.index, col] = series * factor
    return adjusted


def load_etf_close(path: Path | None = None) -> pd.DataFrame:
    """Split-adjusted closing prices for the 20 industry ETFs."""
    return splice_adjust(_load_panel(path or DATA_DIR / "etf_panel_long.csv"))


def load_index_close(path: Path | None = None) -> pd.DataFrame:
    """Split-adjusted closing prices for the five benchmark indices."""
    return splice_adjust(_load_panel(path or DATA_DIR / "index_panel_long.csv"))


def load_etf_amount(path: Path | None = None) -> pd.DataFrame:
    """Daily turnover (thousand CNY) for the 20 industry ETFs."""
    long = pd.read_csv(path or DATA_DIR / "etf_panel_long.csv", parse_dates=["trade_date"])
    return long.pivot(index="trade_date", columns="ts_code", values="amount").sort_index()


def load_etf_pctchg(path: Path | None = None) -> pd.DataFrame:
    """Daily percentage change as reported by the data vendor (for cross-checks)."""
    long = pd.read_csv(path or DATA_DIR / "etf_panel_long.csv", parse_dates=["trade_date"])
    return long.pivot(index="trade_date", columns="ts_code", values="pct_chg").sort_index()


def daily_returns(price: pd.DataFrame) -> pd.DataFrame:
    """Simple returns that never bridge a data gap."""
    return price / price.shift(1) - 1.0


def rolling_beta(returns: pd.DataFrame, market: pd.Series, window: int = 60) -> pd.DataFrame:
    """Rolling beta = rolling covariance / rolling variance of the market.

    The variance uses the same window as the covariance. Using the full-sample
    variance instead would multiply every beta by one constant and would not
    be a 60-day beta.
    """
    market = market.reindex(returns.index)
    covariance = returns.rolling(window).cov(market)
    variance = market.rolling(window).var()
    return covariance.div(variance, axis=0)


def annualised_return(returns: pd.DataFrame, periods: int = 252) -> pd.Series:
    """Geometric annualised return, computed per column on available observations."""
    counts = returns.notna().sum()
    growth = (1.0 + returns).prod(min_count=1)
    return growth ** (periods / counts.replace(0, np.nan)) - 1.0


def annualised_vol(returns: pd.DataFrame, periods: int = 252) -> pd.Series:
    return returns.std() * np.sqrt(periods)


def max_drawdown(returns: pd.DataFrame) -> pd.Series:
    wealth = (1.0 + returns).cumprod()
    peak = wealth.cummax()
    return (wealth / peak - 1.0).min()


def describe_split_events(price: pd.DataFrame, threshold: float = SPLIT_THRESHOLD) -> pd.DataFrame:
    """List the jumps that ``splice_adjust`` treats as corporate actions."""
    rows = []
    for col in price.columns:
        daily = price[col].dropna()
        daily = daily / daily.shift(1) - 1.0
        for event_date, value in daily[daily.abs() > threshold].items():
            rows.append({"ts_code": col, "trade_date": event_date, "raw_return": value})
    return pd.DataFrame(rows).sort_values("trade_date").reset_index(drop=True)
