import numpy as np
import pandas as pd

import cleaning as cl


def load_etf_close():
    """Split-adjusted ETF closing prices (see cleaning.py)."""
    return cl.load_etf_close()


def load_index_close():
    """Split-adjusted benchmark index closing prices (see cleaning.py)."""
    return cl.load_index_close()

close = load_etf_close()
index_close = load_index_close()

# 对齐日期
close, index_close = close.align(index_close, join="inner", axis=0)

returns = cl.daily_returns(close)
mkt = cl.daily_returns(index_close)["000300.SH"]

cum = (1 + returns).cumprod()
mkt_cum = (1 + mkt).cumprod()

# 1. 相对强弱（相对沪深300的累计净值比）
relative_strength = cum.div(mkt_cum, axis=0)

# 2. 动量
mom20 = close / close.shift(20) - 1
mom60 = close / close.shift(60) - 1
mom120 = close / close.shift(120) - 1

# 3. 波动率
vol20 = returns.rolling(20).std() * np.sqrt(252)
vol60 = returns.rolling(60).std() * np.sqrt(252)
mkt_vol20 = mkt.rolling(20).std() * np.sqrt(252)

# 4. 回撤
drawdown = cum / cum.cummax() - 1

# 5. 滚动 beta（60日）
cov = returns.rolling(60).cov(mkt)
var = mkt.rolling(60).var()
beta60 = cov.div(var, axis=0)

# 6. 与大盘的滚动相关性
corr60 = returns.rolling(60).corr(mkt)

# 7. 市场波动状态：按沪深300 20日波动率的历史分位分三档
mkt_vol_pct = mkt_vol20.rank(pct=True)
regime = pd.cut(
    mkt_vol_pct,
    bins=[0, 0.33, 0.67, 1.0],
    labels=["Low Vol", "Mid Vol", "High Vol"],
    include_lowest=True,
)

# 8. 全样本风险收益指标
ann_ret = (1 + returns).prod() ** (252 / len(returns)) - 1
ann_vol = returns.std() * np.sqrt(252)
sharpe = ann_ret / ann_vol
max_dd = drawdown.min()
calmar = ann_ret / max_dd.abs()
beta_full = returns.apply(lambda x: x.cov(mkt) / mkt.var())