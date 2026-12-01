# Industry ETF Rotation and Risk

## 1. Project Title

Industry ETF Rotation and Risk: market exposure of 20 A-share sector ETFs relative to the CSI 300, January 2020 to November 2026.

## 2. Project Overview

This repository is the data-science project for CISC7204. It follows one question from data collection through cleaning, description, regression and a static pair of figures. An interactive dashboard is built from the same adjusted prices.

The study uses daily bars for 20 industry ETFs and five broad A-share indices. After aligning calendars, the panel has 1,658 common trading days, from 2 January 2020 to 6 November 2026. Prices are adjusted for splits and large distributions before any return is calculated. CAPM betas, Engle–Granger tests and GARCH(1,1) volatilities are written to `data/` so the numbers in this file can be traced to a script.

The results describe this sample. They are not a trading strategy and they are not investment advice.

## 3. Research Question

How do A-share industry ETFs differ from the CSI 300 in market exposure (CAPM beta), intercept (alpha), volatility and recent turnover, and which sectors led or lagged in annualised return over the full sample?

The question is answered for the 20 ETFs listed in `download_etf_data.py`, using the CSI 300 (`000300.SH`) as the market portfolio. It is not a test of a tradable rotation rule.

## 4. Dataset Source and License

**Source.** Daily bars come from [Tushare Pro](https://tushare.pro), operated by Beijing Woyuan Data Technology Co., Ltd. ETF bars use the `fund_daily` endpoint. Index bars use `index_daily`. The API catalogue is [https://tushare.pro/document/2](https://tushare.pro/document/2). The token is read from the environment variable `TUSHARE_TOKEN` and is not stored in the code.

**What was downloaded.** Twenty industry ETFs (banks, brokers, insurers, real estate, consumer, appliances, healthcare, technology, semiconductors, communication, media, new energy, autos, defense, infrastructure, metals, coal, chemicals, steel and utilities) and five indices (CSI 300, CSI 500, Shanghai Composite, ChiNext and STAR 50). Fields include trade date, OHLC prices, change, percent change, volume and amount. ETF `amount` is in thousand CNY, which is Tushare’s unit for `fund_daily`.

**License, checked against the vendor text.** This dataset is not released under an open licence such as MIT, CC BY or the Open Database Licence. The governing text is the [Tushare Data Service Agreement](https://tushare.pro/document/1?doc_id=405). Section 2(2)(5) of that agreement grants a personal, non-transferable, non-commercial, revocable, time-limited and non-exclusive licence, and states that the service may be used only for non-commercial purposes and only for personal viewing. Section 2(2)(6) prohibits giving the account to anyone else by transfer, rental, lending, sharing or sale. Section 1(3) says that university teachers and students can receive a free point allocation after identity confirmation.

The agreement does not grant a right to redistribute the downloaded files. The CSV files under `data/` are already in this workspace so the calculations can be repeated locally. They are not offered as an open dataset. A reader who wants the same fields should download them with their own Tushare account:

```powershell
$env:TUSHARE_TOKEN="your_token_here"
python download_etf_data.py
python download_index.py
```

Those scripts skip files that are already on disk. They were not called during the reproduction test recorded in `PROJECT_IMPROVEMENT_REPORT.md`, because the local files were already present and no new download was required.

## 5. Methods and Tools

| Step | Script | Method |
|---|---|---|
| Download | `download_etf_data.py`, `download_index.py` | Tushare Pro `fund_daily` and `index_daily` |
| Cleaning | `cleaning.py` | Split adjustment and gap-safe simple returns |
| Description | `analysis.py` | Momentum, rolling volatility, drawdown, 60-day beta, volatility terciles |
| Econometrics | `econometrics.py` | ADF, KPSS, CAPM with HAC standard errors, Engle–Granger, GARCH(1,1)-t |
| Figures | `make_figures.py` | Two matplotlib figures |
| Dashboard | `build_dashboard.py` | One self-contained HTML file; Plotly is loaded in the browser |

Python packages used by the scripts are listed in `requirements.txt`. The dashboard does not import Plotly in Python.

CAPM is an OLS regression of each ETF’s daily simple return on a constant and the CSI 300 daily simple return. Covariance is HAC (Newey–West, 5 lags). The stored alpha equals the daily intercept multiplied by 252. The p-value is the p-value of the daily intercept, not a separate test of the annualised number. Beta in `capm_results.csv` is the slope from that regression.

The 60-day beta used in `analysis.py` and the dashboard is rolling covariance divided by the market variance over the same 60 days. It is not an OLS slope with an intercept, and it is not a confidence interval.

## 6. Data Cleaning and Preparation

Tushare `fund_daily` closes are unadjusted. A split or a large distribution can create a one-day move that is larger than the ordinary A-share ETF limit of about 10 percent. `cleaning.py` treats any one-day simple return beyond ±25 percent as a corporate action and multiplies earlier prices by `1 + that return`, which removes the jump from the return series. Running `cleaning.describe_split_events` on the raw ETF panel finds **12** such days. Two examples are 159928.SZ on 25 June 2021 (−74.5 percent) and 516160.SH on 18 September 2024 (+221.3 percent).

ETFs that listed after January 2020 have leading gaps. Utilities (`159611.SZ`) have no price on 489 trading days of the common calendar. Returns use `price / price.shift(1) - 1`. Missing prices stay missing. They are not forward-filled into a multi-day return.

Index closes go through the same function. No index in this sample produced a ±25 percent jump.

## 7. Exploratory Data Analysis

`analysis.py` writes `data/performance_summary.csv` and `data/latest_status.csv`. Annualised return is the geometric return from each ETF’s own non-missing daily returns, using 252 as the number of sessions in a year. Annualised volatility is the standard deviation of those daily returns multiplied by the square root of 252.

Over the full sample the highest annualised returns are coal (+14.13 percent), communication (+13.23 percent) and semiconductors (+12.59 percent). The lowest are real estate (−11.27 percent) and new energy (−6.93 percent). Banks returned +6.50 percent with the lowest volatility in the ETF panel, 18.18 percent. With a zero risk-free rate, the highest return-to-volatility ratio is coal (0.44), then banks (0.36). Banks therefore have the lowest volatility, not the highest ratio.

The same script records 20-, 60- and 120-day momentum, 20- and 60-day volatility, drawdown, 60-day beta, 60-day correlation with the CSI 300, and a three-level market-volatility regime. The regime is the tercile of the CSI 300’s 20-day volatility rank inside this sample.

On 6 November 2026 the 20 ETFs together traded **104.73 × 10^8 CNY** (104.73 x 10^8 CNY, about 10.47 billion CNY). The dashboard converts thousand CNY to 100 million CNY with `amount / 1e5`.

`econometrics.py` runs ADF and KPSS on all 20 price series and all 20 return series. Eighteen price series do not reject a unit root by ADF at the 5 percent level, while every price series has a KPSS p-value below 0.05. Every return series rejects a unit root by ADF, and no return series has a KPSS p-value below 0.05. statsmodels censors KPSS p-values at the edge of its table (0.01 or 0.10), and it printed that warning during the run. Engle–Granger tests of log prices against log CSI 300 reject the no-cointegration null at 5 percent for 2 of 20 ETFs: defense (`512660.SH`, p = 0.026) and infrastructure (`516950.SH`, p = 0.030). Those two series are also the only prices that reject a unit root by ADF. GARCH(1,1) with Student-t innovations fitted for the CSI 300 and for every ETF. The volatility file starts on 3 January 2020, the first day with a return, and is missing only where an ETF was not yet listed. No series was skipped.

## 8. Key Findings

These figures come from `python analysis.py` and `python econometrics.py` on the split-adjusted panel. The full tables are `data/performance_summary.csv` and `data/capm_results.csv`.

1. **Market exposure lines up with the usual sector split.** Full-sample CAPM betas against the CSI 300 are 0.50 for banks and 0.54 for utilities, against 1.28 for technology, 1.28 for communication and 1.31 for semiconductors. All 20 slopes have HAC p-values far below 0.05.
2. **No ETF has a significant intercept in this sample.** After HAC standard errors, 0 of 20 daily intercepts have p < 0.05. The smallest p-value is 0.108 (communication). Annualised alphas in the CSV can look large because they are the daily intercept times 252; that scaling does not create significance.
3. **The banking ETF’s sign depends on the split adjustment.** On raw closes its geometric annualised return is −4.06 percent. After the adjustment for the 7 July 2025 jump of −49.7 percent, the same calculation gives **+6.50 percent** a year and **18.18 percent** annualised volatility, the lowest volatility of the 20 ETFs.
4. **Full-sample winners and laggards are coal, communication and semiconductors versus real estate and new energy.** From January 2020 to November 2026 the annualised returns are +14.13, +13.23 and +12.59 percent for the first group, and −11.27 and −6.93 percent for the second. These are full-sample numbers. They are not the annualised returns of 2024–2026 alone.
5. **Latest turnover is 104.73 × 10^8 CNY.** That is the sum of the 20 ETFs on 6 November 2026, expressed in 100 million CNY units. It is not 104.7 billion CNY.

## 9. Visualizations

Both figures are written by `make_figures.py` from the same adjusted prices as the tables. Each selected line in Figure 1 starts at 1 on that series’ first observed price. Days before listing are left blank.

![Cumulative value of selected industry ETFs versus the CSI 300](images/fig1_cumulative_performance.png)

Figure 1 supports findings 3 and 4: coal spends much of the sample above the other lines, communication and semiconductors rise sharply toward the end, and real estate finishes below 1. The CSI 300 is the dashed black line.

![Annualised risk and return, January 2020 to November 2026](images/fig2_risk_return_map.png)

Figure 2 supports findings 1 and 4. Banks and utilities sit at the left, with low volatility. Coal, communication and semiconductors sit at the upper right. Real estate is the lowest point. The red star is the CSI 300.

The interactive page `dashboard/index.html` repeats the adjusted prices, turnover, GARCH volatility, regime bars, 60-day beta, correlations and the CAPM table. Its axis titles use the same units as the scripts: dates, turnover in 100 million CNY, annualised percent, average daily return in percent, and beta.

## 10. Limitations

- The ±25 percent rule is a heuristic. A distribution smaller than 25 percent is left unadjusted. A genuine move larger than 25 percent would be treated as a corporate action. The 12 detected jumps are far outside the normal daily limit, but the rule is not an official adjustment factor from the exchange.
- The ETF list is today’s list. Funds that listed after 2020 enter the panel late, so early cross-sectional comparisons do not include them. Utilities are missing 489 price days.
- KPSS p-values are censored by the statsmodels lookup table. A reported value of 0.01 or 0.10 is a bound.
- CAPM alpha is 252 times the daily intercept. It is not a compounded annual return. Beta estimates assume the CSI 300 is the relevant market portfolio.
- The 60-day beta has no intercept and no standard error. The dashboard does not draw a confidence band.
- The zero-rate return-to-volatility ratio ignores the risk-free rate, trading costs and dividends that the price adjustment may have removed.
- Momentum and turnover are descriptive. There is no walk-forward backtest.
- GARCH(1,1)-t is one volatility model. A failed fit would be printed and omitted; none failed in the run that produced `data/garch_vol.csv`.
- Two log-price series reject no-cointegration at 5 percent. That is a sample result for those two ETFs, not evidence of a hedge that survives costs.
- The vendor does not guarantee that the feed is complete or timely, and the licence does not authorise redistribution. Results describe this A-share industry sample only.

## 11. Installation Instructions

Use Python 3.10 or newer. The commands below were checked with the package floors in `requirements.txt`. On this machine the successful run used Anaconda: pandas 2.2.2, numpy 1.26.4, statsmodels 0.14.2, matplotlib 3.9.2 and arch 8.0.0.

```powershell
cd <path-to-this-repository>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

A new virtual environment could not be finished on the computer used for this write-up: `pip install` stopped with `OSError: [Errno 28] No space left on device` because drive C: had almost no free space. The analysis itself was then run with the Anaconda interpreter named above. If `pip install` fails for the same reason, free disk space and repeat the install, or use an existing environment that already satisfies `requirements.txt`.

No API token is required for the steps in the next section when the files in `data/` are already present.

## 12. Reproducing the Analysis

From the repository root, with the environment activated:

```powershell
python econometrics.py
python analysis.py
python make_figures.py
python build_dashboard.py
```

`econometrics.py` rewrites `data/stationarity_tests.csv`, `data/capm_results.csv`, `data/cointegration_results.csv` and `data/garch_vol.csv`. `analysis.py` rewrites `data/performance_summary.csv` and `data/latest_status.csv`. `make_figures.py` writes `images/figure_1.png` and `images/figure_2.png`. `build_dashboard.py` writes `dashboard/index.html`. None of these commands modifies `data/raw/`, `data/index/` or the long panel files.

There is no Jupyter notebook. The four commands above are the analysis, in an order that lets the dashboard read the new regression and GARCH files. `analysis.py` and `make_figures.py` do not need the regression output and can be run before `econometrics.py`.

Optional refresh from Tushare, only with your own token and only if you intend to replace the local files:

```powershell
$env:TUSHARE_TOKEN="your_token_here"
python download_etf_data.py
python download_index.py
```

Open `dashboard/index.html` in a browser. The page loads Plotly from `cdn.plot.ly`, so the charts need a network connection. The two PNG files do not.
