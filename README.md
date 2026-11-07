# Industry ETF Rotation & Risk Dashboard (CISC7204 Data Science Portfolio Project)

An end-to-end data science project that studies **how Chinese industry-sector ETFs
behave relative to the CSI 300 benchmark across different market-volatility
regimes**, covering data acquisition, cleaning, econometric modelling and an
interactive dashboard.

**Research question:** *How do A-share industry ETFs differ in market exposure
(beta), idiosyncratic performance (alpha), volatility and money-flow behaviour
relative to the CSI 300 index, and does sector rotation show up in turnover and
momentum across volatility regimes?*

The final deliverable is a single-page interactive dashboard
(`dashboard/index.html`) plus reproducible analysis code.

---

## 1. Data source and permissions

| Item | Detail |
|---|---|
| Vendor | [Tushare Pro](https://tushare.pro) (`fund_daily`, `index_daily`) |
| Universe | 20 A-share industry ETFs (banks, securities, chips, coal, ...) |
| Benchmark | CSI 300 (`000300.SH`) plus 4 other broad indices |
| Sample | 2020-01-02 to 2026-11-06, 1,658 common trading days |
| Access | Free/points-based Tushare account; personal research use per Tushare's service terms |

The API token is **never stored in this repository**. All download scripts read
it from the `TUSHARE_TOKEN` environment variable:

```bash
# macOS / Linux
export TUSHARE_TOKEN=your_token_here
# Windows PowerShell
$env:TUSHARE_TOKEN="your_token_here"
```

No passwords, personal data or restricted datasets are included. The processed
CSV files under `data/` contain only public market prices.

## 2. Repository structure

```
├── README.md                 <- this file
├── requirements.txt          <- Python dependencies
├── .gitignore                <- excludes secrets, IDE files, caches
├── download_etf_data.py      <- 01. fetch 20 industry ETFs (Tushare Pro)
├── download_index.py         <- 02. fetch 5 benchmark indices
├── cleaning.py               <- 03. shared loader + split adjustment
├── econometrics.py           <- 04. ADF/KPSS, CAPM, cointegration, GARCH
├── analysis.py               <- 05. momentum / vol / drawdown / rolling beta
├── build_dashboard.py        <- 06. render dashboard/index.html
├── make_figures.py           <- 07. static figures for README & portfolio
├── images/                   <- static figures (PNG)
├── data/                     <- raw + processed CSV panels
└── dashboard/index.html      <- interactive dashboard (Plotly, single file)
```

## 3. How to reproduce

```bash
# 1) environment (Python 3.12 tested)
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2) optional: refresh raw data (needs TUSHARE_TOKEN; data/ already committed)
python download_etf_data.py
python download_index.py

# 3) full pipeline
python econometrics.py      # writes data/*results*.csv, data/garch_vol.csv
python make_figures.py      # writes images/*.png
python build_dashboard.py   # writes dashboard/index.html
```

`dashboard/index.html` is fully self-contained (Plotly loaded from CDN), so it
can also be opened directly in a browser or hosted on GitHub Pages.

## 4. Methodology and tools

- **Data cleaning** (`cleaning.py`): Tushare `fund_daily` closes are
  *unadjusted*, so share splits create artificial jumps. Any single-day move
  beyond ±25% (impossible under the ±10% ETF price limit) is treated as a
  corporate action and earlier prices are back-adjusted by the observed ratio
  (12 events detected, e.g. 159928.SZ -74.5% on 2021-06-25). Returns are
  computed without forward-filling, so pre-listing gaps never become fake
  returns.
- **Indicators** (`analysis.py`): 20/60/120-day momentum, annualised rolling
  volatility, drawdown, 60-day rolling beta and correlation vs CSI 300, and a
  market-volatility regime classifier (terciles of CSI 300 20-day vol).
- **Econometrics** (`econometrics.py`): ADF & KPSS stationarity tests, CAPM
  regressions with HAC (Newey-West) standard errors, Engle-Granger
  cointegration tests against log CSI 300, and GARCH(1,1) with Student-t
  innovations for conditional volatility.
- **Dashboard** (`build_dashboard.py`): single-file Plotly dashboard —
  cumulative performance, relative strength, turnover, vol vs GARCH,
  regime-conditional returns, rolling beta, correlation and monthly-return
  heatmaps, sortable CAPM/GARCH table.

## 5. Key findings (2020-01 to 2026-11, split-adjusted)

1. **Market exposure sorts sectors as expected.** CAPM betas vs CSI 300 range
   from 0.50 (banks) and 0.54 (utilities) to 1.28 (communication / tech) and
   1.31 (chips). Defensive sectors carry roughly half the market's risk;
   tech sectors amplify it by ~30%.
2. **No free lunch at the sector level.** After HAC correction, **0 of 20
   ETFs** show a statistically significant annualised alpha (all p > 0.05) —
   sector ETF returns are overwhelmingly explained by market exposure.
3. **Adjustment changes conclusions.** On raw unadjusted prices the banking
   ETF shows a *negative* annualised return (-4.1%) purely because of a 2025
   split; after correction it earns **+6.5% p.a.** with the *lowest* vol of
   all sector ETFs (18.2%), the best risk-adjusted profile in the sample.
4. **2024-2026 sector rotation is visible.** Coal (+14.1% p.a.), communication
   (+13.2%) and chips (+12.6%) lead; real estate (-11.3%) and new energy
   (-6.9%) lag. The 20-day momentum leaders rotate quickly during the 2024-09
   and 2025-2026 rallies (dashboard: regime panel).
5. **Turnover is regime-dependent.** Aggregate ETF turnover (104.7bn CNY on the
   latest day) mean-reverts around its 20-day average, and regime-conditional
   average returns show high-vol days concentrate the largest sector
   dispersion.

## 6. Data quality and known limitations

- **Corporate-action detection is heuristic.** The ±25% rule catches splits and
  large distributions but may miss small distributions (<25% price impact),
  which are left unadjusted.
- **Survivorship / listing bias.** The 20-ETF list is today's lineup; ETFs that
  listed after 2020 (e.g. power ETF missing 489 trading days) simply start
  later, so cross-sectional comparisons over 2020-2021 exclude them.
- **Stationarity tests are illustrative.** `econometrics.py` runs ADF/KPSS on
  the first three ETFs only (remove the `[:3]` slice to run all).
- **GARCH fitting is best-effort.** Series that fail to converge are silently
  skipped (`try/except`), leaving gaps in `garch_vol.csv`.
- **No transaction costs.** Momentum/turnover signals are descriptive, not a
  backtest of a tradable strategy.
- **Conclusions describe this sample** of A-share industry ETFs and may not
  generalise to other markets or periods.

## 7. Status

Completed (v1.0). Planned improvements: automatic adjustment via Tushare's
adjustment factors instead of the heuristic rule, a walk-forward rotation
backtest with costs, and unit tests for `cleaning.py`.
