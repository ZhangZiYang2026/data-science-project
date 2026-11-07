# econometrics.py
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, coint
from arch import arch_model
from pathlib import Path

import cleaning as cl

# 读取数据（已做拆分/分红修正，见 cleaning.py）
close = cl.load_etf_close()

idx_close = cl.load_index_close()

common_dates = close.index.intersection(idx_close.index)
close = close.loc[common_dates]
idx_close = idx_close.loc[common_dates]

returns = cl.daily_returns(close).dropna(how="all")
mkt = cl.daily_returns(idx_close)["000300.SH"].reindex(returns.index)

print("1. 平稳性检验 (ADF & KPSS)...")
stationarity_results = []
for col in list(close.columns)[:3]:  # 为了节省时间，只跑前3个示例，可以取消切片跑全部
    # 价格序列
    adf_p = adfuller(close[col].dropna(), autolag="AIC")[1]
    kpss_p = kpss(close[col].dropna(), regression="c", nlags="auto")[1]
    stationarity_results.append({"series": f"{col}_price", "adf_p": adf_p, "kpss_p": kpss_p})

    # 收益率序列
    adf_p = adfuller(returns[col].dropna(), autolag="AIC")[1]
    kpss_p = kpss(returns[col].dropna(), regression="c", nlags="auto")[1]
    stationarity_results.append({"series": f"{col}_return", "adf_p": adf_p, "kpss_p": kpss_p})
pd.DataFrame(stationarity_results).to_csv("data/stationarity_tests.csv", index=False)

print("2. CAPM 回归 + 协整检验...")
capm_data = []
coint_data = []
for col in close.columns:
    y = returns[col].dropna()
    x = sm.add_constant(mkt.reindex(y.index))

    # CAPM 回归 (HAC)
    model = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    alpha_annual = model.params["const"] * 252
    alpha_p = model.pvalues["const"]
    beta = model.params.iloc[1]
    beta_p = model.pvalues.iloc[1]

    # 协整检验 (与沪深300对数价格)
    s1 = np.log(close[col]).dropna()
    s2 = np.log(idx_close["000300.SH"]).reindex(s1.index).dropna()
    s1, s2 = s1.align(s2, join="inner")
    coint_p = coint(s1, s2)[1]

    capm_data.append({"code": col, "capm_beta": beta, "capm_alpha": alpha_annual, "alpha_p": alpha_p})
    coint_data.append({"code": col, "coint_p": coint_p})

pd.DataFrame(capm_data).to_csv("data/capm_results.csv", index=False)
pd.DataFrame(coint_data).to_csv("data/cointegration_results.csv", index=False)

print("3. GARCH 波动率建模...")
garch_vol = pd.DataFrame(index=returns.index)
# 对沪深300跑 GARCH(1,1)
mkt_r = mkt.dropna() * 100
res = arch_model(mkt_r, vol="Garch", p=1, q=1, dist="t").fit(disp="off")
garch_vol["000300.SH"] = res.conditional_volatility / 100 * np.sqrt(252)

for col in close.columns:
    r = returns[col].dropna() * 100
    try:
        res = arch_model(r, vol="Garch", p=1, q=1, dist="t").fit(disp="off")
        garch_vol[col] = res.conditional_volatility / 100 * np.sqrt(252)
    except Exception:
        pass
garch_vol.to_csv("data/garch_vol.csv")

print("计量分析完成，结果已保存到 data/ 目录。")