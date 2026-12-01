"""econometrics.py

Stationarity tests, CAPM, Engle-Granger cointegration and GARCH(1,1).

Prices are the split-adjusted series from cleaning.py. Raw files are not
changed. Derived tables written here:

    data/stationarity_tests.csv
    data/capm_results.csv
    data/cointegration_results.csv
    data/garch_vol.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from statsmodels.tsa.stattools import adfuller, coint, kpss

import cleaning as cl

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
BENCHMARK = "000300.SH"


def _pvalues(series: pd.Series) -> tuple[float, float]:
    """ADF and KPSS p-values for one series.

    statsmodels censors KPSS p-values at 0.01 and 0.10. A printed warning
    from statsmodels means the value is a bound, not an exact probability.
    """
    observed = series.dropna()
    adf_p = adfuller(observed, autolag="AIC")[1]
    kpss_p = kpss(observed, regression="c", nlags="auto")[1]
    return float(adf_p), float(kpss_p)


def main() -> None:
    close = cl.load_etf_close()
    index_close = cl.load_index_close()
    common_dates = close.index.intersection(index_close.index)
    close = close.loc[common_dates]
    index_close = index_close.loc[common_dates]

    returns = cl.daily_returns(close).dropna(how="all")
    market = cl.daily_returns(index_close)[BENCHMARK].reindex(returns.index)

    print("1. Stationarity tests (ADF and KPSS) for every ETF...")
    stationarity_rows = []
    for code in close.columns:
        price_adf, price_kpss = _pvalues(close[code])
        return_adf, return_kpss = _pvalues(returns[code])
        stationarity_rows.append({"series": f"{code}_price", "adf_p": price_adf, "kpss_p": price_kpss})
        stationarity_rows.append({"series": f"{code}_return", "adf_p": return_adf, "kpss_p": return_kpss})
    pd.DataFrame(stationarity_rows).to_csv(DATA_DIR / "stationarity_tests.csv", index=False)

    print("2. CAPM with HAC standard errors, and Engle-Granger cointegration...")
    capm_rows = []
    coint_rows = []
    for code in close.columns:
        etf_return = returns[code].dropna()
        design = sm.add_constant(market.reindex(etf_return.index))
        valid = design.notna().all(axis=1)
        # Alpha is the daily intercept. Multiplying by 252 reports it on an
        # annual scale. The p-value still refers to that daily intercept.
        model = sm.OLS(etf_return[valid], design[valid]).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        alpha_annual = float(model.params["const"] * 252)
        alpha_p = float(model.pvalues["const"])
        beta = float(model.params.iloc[1])
        beta_p = float(model.pvalues.iloc[1])

        log_etf = np.log(close[code]).dropna()
        log_market = np.log(index_close[BENCHMARK]).reindex(log_etf.index).dropna()
        log_etf, log_market = log_etf.align(log_market, join="inner")
        coint_p = float(coint(log_etf, log_market)[1])

        capm_rows.append(
            {
                "code": code,
                "capm_beta": beta,
                "capm_beta_p": beta_p,
                "capm_alpha": alpha_annual,
                "alpha_p": alpha_p,
                "observations": int(valid.sum()),
            }
        )
        coint_rows.append({"code": code, "coint_p": coint_p})

    pd.DataFrame(capm_rows).to_csv(DATA_DIR / "capm_results.csv", index=False)
    pd.DataFrame(coint_rows).to_csv(DATA_DIR / "cointegration_results.csv", index=False)

    print("3. GARCH(1,1) with Student-t innovations...")
    garch_vol = pd.DataFrame(index=returns.index)
    skipped = []

    def fit_garch(simple_return: pd.Series) -> pd.Series:
        # arch expects returns in percent. The stored series is an annualised
        # conditional volatility in decimal form, comparable to rolling vol.
        percent = simple_return.dropna() * 100.0
        result = arch_model(percent, vol="Garch", p=1, q=1, dist="t").fit(disp="off")
        annualised = result.conditional_volatility / 100.0 * np.sqrt(252)
        return annualised

    try:
        garch_vol[BENCHMARK] = fit_garch(market)
    except Exception as exc:
        skipped.append((BENCHMARK, str(exc)))
        print(f"GARCH skipped {BENCHMARK}: {exc}")

    for code in close.columns:
        try:
            garch_vol[code] = fit_garch(returns[code])
        except Exception as exc:
            skipped.append((code, str(exc)))
            print(f"GARCH skipped {code}: {exc}")

    garch_vol.to_csv(DATA_DIR / "garch_vol.csv")
    if skipped:
        print(f"GARCH finished with {len(skipped)} failed series.")
    else:
        print("GARCH finished for CSI 300 and every ETF.")
    print(f"Derived tables saved in {DATA_DIR}")


if __name__ == "__main__":
    main()
