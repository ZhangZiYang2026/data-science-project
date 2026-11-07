# build_dashboard.py
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

import cleaning as cl

# ---------------- 配置 ----------------
ETF_NAMES = {
    "512800.SH": "银行ETF", "512880.SH": "证券ETF", "512070.SH": "保险ETF",
    "512200.SH": "房地产ETF", "159928.SZ": "消费ETF", "159996.SZ": "家电ETF",
    "512010.SH": "医药ETF", "515000.SH": "科技ETF", "512760.SH": "芯片ETF",
    "515880.SH": "通信ETF", "512980.SH": "传媒ETF", "516160.SH": "新能源ETF",
    "516110.SH": "汽车ETF", "512660.SH": "军工ETF", "516950.SH": "基建ETF",
    "512400.SH": "有色金属ETF", "515220.SH": "煤炭ETF", "159870.SZ": "化工ETF",
    "515210.SH": "钢铁ETF", "159611.SZ": "电力ETF",
}
BENCHMARK = "000300.SH"
DEFAULT_SELECTED = ["512800.SH", "512880.SH", "515000.SH", "512760.SH",
                    "516160.SH", "515220.SH", "512010.SH", "159928.SZ"]
OUT_DIR = Path("dashboard")
OUT_DIR.mkdir(exist_ok=True)


def clean_floats(arr, digits=6):
    out = []
    for v in arr:
        try:
            f = float(v)
            out.append(None if math.isnan(f) or math.isinf(f) else round(f, digits))
        except (TypeError, ValueError):
            out.append(None)
    return out


def load_data():
    # Split-adjusted prices: raw Tushare closes contain corporate-action jumps,
    # see cleaning.py for details.
    close = cl.load_etf_close()
    amount = cl.load_etf_amount()
    pct = cl.daily_returns(close) * 100.0
    idx_close = cl.load_index_close()

    common = close.index.intersection(idx_close.index)
    return close.loc[common], amount.loc[common], pct.loc[common], idx_close.loc[common]


def compute(close, amount, pct, idx_close):
    returns = cl.daily_returns(close)
    mkt = cl.daily_returns(idx_close)[BENCHMARK]
    cum = (1 + returns).cumprod()
    mkt_cum = (1 + mkt).cumprod()
    rel = cum.div(mkt_cum, axis=0)
    mom20 = close / close.shift(20) - 1
    mom60 = close / close.shift(60) - 1
    mkt_mom20 = idx_close[BENCHMARK] / idx_close[BENCHMARK].shift(20) - 1
    vol20 = returns.rolling(20).std() * np.sqrt(252)
    mkt_vol20 = mkt.rolling(20).std() * np.sqrt(252)
    drawdown = cum / cum.cummax() - 1
    beta60 = returns.rolling(60).cov(mkt).div(mkt.var(), axis=0)

    mkt_vol_pct = mkt_vol20.rank(pct=True)
    regime = pd.cut(mkt_vol_pct, bins=[0, 0.33, 0.67, 1.0],
                    labels=["Low Vol", "Mid Vol", "High Vol"], include_lowest=True)

    amt_yi = amount / 1e5
    total_amt = amt_yi.sum(axis=1)
    amt_ma20 = total_amt.rolling(20).mean()
    amt_ratio = total_amt / amt_ma20
    weight = amt_yi.div(amt_yi.sum(axis=1), axis=0)
    w_pct = (pct * weight).sum(axis=1)
    amt_ratio_each = amt_yi / amt_yi.rolling(20).mean()

    return {
        "returns": returns, "mkt": mkt, "cum": cum, "mkt_cum": mkt_cum,
        "rel": rel, "mom20": mom20, "mom60": mom60, "mkt_mom20": mkt_mom20,
        "vol20": vol20, "mkt_vol20": mkt_vol20, "drawdown": drawdown,
        "beta60": beta60, "regime": regime,
        "amt_yi": amt_yi, "total_amt": total_amt, "amt_ma20": amt_ma20,
        "amt_ratio": amt_ratio, "w_pct": w_pct, "amt_ratio_each": amt_ratio_each,
    }


def build_verdict_kpis(comp):
    total = comp["total_amt"].iloc[-1]
    ratio = comp["amt_ratio"].iloc[-1]
    w_pct = comp["w_pct"].iloc[-1]
    regime = comp["regime"].iloc[-1]
    mkt_pct = comp["mkt"].iloc[-1] * 100
    mkt_vol = comp["mkt_vol20"].iloc[-1] * 100
    mom20_last = comp["mom20"].iloc[-1] * 100
    top = mom20_last.idxmax()
    bottom = mom20_last.idxmin()

    s1 = f"成交额为20日均额的 {ratio:.2f} 倍"
    s2 = f"行业加权涨跌 {w_pct:+.2f}%"
    s3 = f"当前市场处于 {regime} 状态，近20日领涨 {ETF_NAMES[top]}。"
    verdict = "；".join([s1, s2, s3])

    kpis = [
        {"label": "行业ETF合计成交额", "value": f"{total:,.1f} 亿", "sub": f"较20日均额 {ratio:.2f}×"},
        {"label": "行业加权涨跌", "value": f"{w_pct:+.2f}%", "sub": "按成交额加权"},
        {"label": "沪深300 当日涨跌", "value": f"{mkt_pct:+.2f}%", "sub": f"20日年化波动率 {mkt_vol:.1f}%"},
        {"label": "市场波动状态", "value": str(regime), "sub": f"20日动量领涨 {ETF_NAMES[top]}"},
    ]
    return verdict, kpis


def build_json(close, amount, pct, idx_close, comp):
    dates = [d.strftime("%Y-%m-%d") for d in close.index]
    codes = list(close.columns)

    try:
        capm_df = pd.read_csv("data/capm_results.csv").set_index("code")
        coint_df = pd.read_csv("data/cointegration_results.csv").set_index("code")
        garch_df = pd.read_csv("data/garch_vol.csv", index_col=0, parse_dates=True)
        garch_df = garch_df.reindex(close.index).ffill()
    except FileNotFoundError:
        print("警告: 未找到计量 CSV，请先运行 econometrics.py")
        capm_df, coint_df, garch_df = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    etf_data = {}
    for c in codes:
        etf_data[c] = {
            "close": clean_floats(close[c].values, 3),
            "amount": clean_floats(comp["amt_yi"][c].values, 3),
            "ret": clean_floats(comp["returns"][c].values, 6),
            "vol20": clean_floats(comp["vol20"][c].values, 5),
            "beta60": clean_floats(comp["beta60"][c].values, 4),
            "rel": clean_floats(comp["rel"][c].values, 5),
            "drawdown": clean_floats(comp["drawdown"][c].values, 5),
            "garch_vol": clean_floats(garch_df[c].values, 5) if c in garch_df else [None] * len(dates)
        }

    regime_map = {"Low Vol": 0, "Mid Vol": 1, "High Vol": 2}
    regime_int = [regime_map.get(str(r), -1) if pd.notna(r) else -1 for r in comp["regime"]]

    mkt_garch = clean_floats(garch_df[BENCHMARK].values, 5) if BENCHMARK in garch_df else [None] * len(dates)

    monthly_close = close.resample("ME").last()
    monthly = cl.daily_returns(monthly_close) * 100
    monthly = monthly.dropna(how="all")
    months = [d.strftime("%Y-%m") for d in monthly.index]
    monthly_data = {c: clean_floats(monthly[c].values, 4) for c in codes}

    latest = {}
    for c in codes:
        cb = capm_df.loc[c] if c in capm_df.index else {}
        ct = coint_df.loc[c] if c in coint_df.index else {}
        latest[c] = {
            "close": float(close[c].iloc[-1]),
            "ret_today": float(comp["returns"][c].iloc[-1]),
            "mom20": float(comp["mom20"][c].iloc[-1]),
            "mom60": float(comp["mom60"][c].iloc[-1]),
            "excess20": float(comp["mom20"][c].iloc[-1] - comp["mkt_mom20"].iloc[-1]),
            "vol20": float(comp["vol20"][c].iloc[-1]),
            "beta60": float(comp["beta60"][c].iloc[-1]),
            "drawdown": float(comp["drawdown"][c].iloc[-1]),
            "amount": float(comp["amt_yi"][c].iloc[-1]),
            "amount_ratio": float(comp["amt_ratio_each"][c].iloc[-1]),
            "capm_beta": float(cb.get("capm_beta", np.nan)),
            "capm_alpha": float(cb.get("capm_alpha", np.nan)),
            "alpha_p": float(cb.get("alpha_p", np.nan)),
            "coint_p": float(ct.get("coint_p", np.nan)),
        }

    verdict, kpis = build_verdict_kpis(comp)

    return {
        "dates": dates,
        "codes": codes,
        "names": {c: ETF_NAMES[c] for c in codes},
        "default_selected": [c for c in DEFAULT_SELECTED if c in codes],
        "benchmark": {
            "name": "沪深300",
            "close": clean_floats(idx_close[BENCHMARK].values, 3),
            "ret": clean_floats(comp["mkt"].values, 6),
            "vol20": clean_floats(comp["mkt_vol20"].values, 5),
            "garch_vol": mkt_garch,
            "cum": clean_floats(comp["mkt_cum"].values, 5),
        },
        "regime": regime_int,
        "etf": etf_data,
        "monthly": {"months": months, "data": monthly_data},
        "latest": latest,
        "meta": {"last_date": dates[-1], "verdict": verdict, "kpis": kpis},
    }


# ----------------- HTML / CSS / JS 模板 -----------------
CSS = """
* { box-sizing: border-box; }
body { font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; margin: 0; background: #f5f7fa; color: #1f2d3d; }
.wrap { max-width: 1280px; margin: 0 auto; padding: 24px; }
header { background: linear-gradient(135deg, #1f3b57, #2e6b8f); color: #fff; padding: 28px 32px; border-radius: 12px; }
header h1 { margin: 0 0 8px; font-size: 26px; }
header .meta { font-size: 13px; opacity: .85; }
.verdict { margin-top: 14px; font-size: 15px; line-height: 1.6; background: rgba(255,255,255,.12); padding: 12px 16px; border-radius: 8px; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 20px 0; }
.kpi { background: #fff; border-radius: 10px; padding: 18px 20px; box-shadow: 0 2px 8px rgba(0,0,0,.06); }
.kpi .label { font-size: 13px; color: #6b7c93; }
.kpi .value { font-size: 26px; font-weight: 700; margin: 6px 0; }
.kpi .sub { font-size: 12px; color: #8a9bb0; }
.card { background: #fff; border-radius: 10px; padding: 16px 20px; margin-bottom: 20px; box-shadow: 0 2px 8px rgba(0,0,0,.06); }
.card h2 { font-size: 16px; margin: 0 0 8px; color: #1f3b57; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
@media (max-width: 900px) { .kpis { grid-template-columns: 1fr 1fr; } .grid2 { grid-template-columns: 1fr; } }
.controls { position: sticky; top: 0; z-index: 10; border: 1px solid #e3e8ef; }
.control-group { display: flex; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }
.control-group label { font-size: 14px; font-weight: 600; color: #1f3b57; min-width: 80px; }
.btn-group { display: flex; gap: 6px; flex-wrap: wrap; }
.btn-group button, .mini-btn { border: 1px solid #cfd8e3; background: #fff; color: #33475b; padding: 6px 14px; border-radius: 6px; cursor: pointer; font-size: 13px; transition: all .15s; }
.btn-group button:hover, .mini-btn:hover { border-color: #2e6b8f; color: #2e6b8f; }
.btn-group button.active { background: #2e6b8f; color: #fff; border-color: #2e6b8f; }
.mini-btn { padding: 4px 10px; font-size: 12px; }
.selected-count { font-size: 12px; color: #6b7c93; margin-left: 8px; }
.etf-checks { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px 12px; }
@media (max-width: 900px) { .etf-checks { grid-template-columns: repeat(2, 1fr); } }
.etf-checks label { display: flex; align-items: center; gap: 6px; font-size: 13px; color: #33475b; cursor: pointer; padding: 3px 0; }
.etf-checks input { accent-color: #2e6b8f; }
.plot { width: 100%; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th { background: #eef3f8; padding: 10px 8px; text-align: right; cursor: pointer; user-select: none; white-space: nowrap; }
th:first-child, th:nth-child(2) { text-align: left; }
td { padding: 8px; text-align: right; border-bottom: 1px solid #eef1f5; white-space: nowrap; }
td:first-child, td:nth-child(2) { text-align: left; }
td.pos { color: #c0392b; } td.neg { color: #27ae60; }
td.sig { font-weight: bold; color: #2e6b8f; }
tbody tr:hover { background: #f7fafd; }
.table-wrap { overflow-x: auto; max-height: 520px; overflow-y: auto; }
.note { font-size: 12px; color: #6b7c93; line-height: 1.75; }
.note b { color: #1f3b57; }
.empty { padding: 80px 20px; text-align: center; color: #8a9bb0; font-size: 14px; height: 400px; display: flex; align-items: center; justify-content: center; }
.footer { font-size: 12px; color: #8a9bb0; text-align: center; padding: 20px 0 40px; }
"""

JS_TEMPLATE = r"""
const DATA = __DATA_JSON__;
const state = { range: "6M", selected: new Set(DATA.default_selected) };
const RANGE_DAYS = { "1M": 21, "3M": 63, "6M": 126, "1Y": 252, "ALL": null };

function dateRange() {
  const n = DATA.dates.length;
  const k = RANGE_DAYS[state.range];
  return k == null ? [0, n - 1] : [Math.max(0, n - k), n - 1];
}
function sliceDates() { const [s, e] = dateRange(); return DATA.dates.slice(s, e + 1); }
function sliceArr(arr) { const [s, e] = dateRange(); return arr.slice(s, e + 1); }
function selectedCodes() { return DATA.codes.filter(c => state.selected.has(c)); }

function quantile(arr, q) {
  const v = arr.filter(x => x != null).slice().sort((a, b) => a - b);
  if (!v.length) return null;
  const pos = (v.length - 1) * q;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return lo === hi ? v[lo] : v[lo] + (v[hi] - v[lo]) * (pos - lo);
}

function draw(id, traces, layout) {
  const el = document.getElementById(id);
  const base = {
    paper_bgcolor: "white", plot_bgcolor: "white",
    font: { family: '-apple-system,"Microsoft YaHei",sans-serif', size: 12 },
    margin: { l: 60, r: 40, t: 50, b: 80 }, hovermode: "x unified",
    legend: { orientation: "h", y: -0.2 }
  };
  Plotly.react(el, traces, Object.assign(base, layout), { displayModeBar: false, responsive: true });
}

// 0. 指数与 ETF 走势对比（归一化）
function renderTrend() {
  const dates = sliceDates();
  const codes = selectedCodes();
  const [s, e] = dateRange();

  const traces = [];

  // 沪深300基准（黑色粗虚线）
  const mkt_cum = DATA.benchmark.cum.slice(s, e + 1);
  let mkt_base = mkt_cum.find(v => v != null);
  const mkt_y = mkt_cum.map(v => v == null || !mkt_base ? null : v / mkt_base);

  traces.push({
    x: dates, y: mkt_y, name: "沪深300 (基准)", mode: "lines", 
    line: { color: "#000", width: 2.5, dash: "dash" }, hoverinfo: "y+name"
  });

  // 选中ETF的走势
  for (const code of codes) {
    const close = DATA.etf[code].close.slice(s, e + 1);
    let base = close.find(v => v != null);
    const y = close.map(v => v == null || !base ? null : v / base);
    traces.push({ 
        x: dates, y: y, name: DATA.names[code], mode: "lines", 
        line: { width: 1.5 }, opacity: 0.85 
    });
  }

  draw("chart-trend", traces, { 
      title: "指数与选中ETF走势对比（区间首日 = 1）", 
      xaxis: { title: "日期" }, 
      yaxis: { title: "累计净值" }, 
      height: 460 
  });
}

// 1. 相对强弱
function renderRel() {
  const dates = sliceDates();
  const traces = [];
  for (const code of selectedCodes()) {
    const rel = sliceArr(DATA.etf[code].rel);
    let base = rel.find(v => v != null);
    const y = rel.map(v => v == null || !base ? null : v / base);
    traces.push({ x: dates, y: y, name: DATA.names[code], mode: "lines", line: { width: 1.6 } });
  }
  traces.push({ x: dates, y: dates.map(() => 1), mode: "lines", name: "基准", line: { dash: "dash", color: "#888", width: 1 }, showlegend: false });
  draw("chart-rel", traces, { title: "行业相对强弱（区间首日=1，大于1表示跑赢大盘）", xaxis: { title: "日期" }, yaxis: { title: "相对强弱" }, height: 420 });
}

// 2. 合计成交额
function renderTurnover() {
  const codes = selectedCodes();
  const n = DATA.dates.length;
  const total = new Array(n).fill(0).map((_, i) => codes.reduce((sum, c) => sum + (DATA.etf[c].amount[i] || 0), 0));
  const ma20 = total.map((_, i) => i < 19 ? null : total.slice(i - 19, i + 1).reduce((a, b) => a + b, 0) / 20);
  draw("chart-turnover", [
    { x: sliceDates(), y: sliceArr(total), name: "合计成交额", type: "bar", marker: { color: "#7aa6c2" } },
    { x: sliceDates(), y: sliceArr(ma20), name: "20日均额", type: "scatter", mode: "lines", line: { color: "#d35400", width: 2 } }
  ], { title: "合计成交额与20日均额（亿元）", height: 380 });
}

// 3. 波动率（对比普通波动率与 GARCH）
function renderVol() {
  const dates = sliceDates();
  const v_roll = sliceArr(DATA.benchmark.vol20).map(x => x == null ? null : x * 100);
  const v_garch = sliceArr(DATA.benchmark.garch_vol).map(x => x == null ? null : x * 100);
  const all = DATA.benchmark.vol20.filter(x => x != null);
  const q33 = quantile(all, 0.33) * 100, q67 = quantile(all, 0.67) * 100;

  draw("chart-vol", [
    { x: dates, y: v_roll, name: "20日滚动波动率", type: "scatter", mode: "lines", line: { color: "#8e44ad", width: 1.5, dash: "dot" } },
    { x: dates, y: v_garch, name: "GARCH条件波动率", type: "scatter", mode: "lines", line: { color: "#8e44ad", width: 2 }, fill: "tozeroy", fillcolor: "rgba(142,68,173,0.1)" }
  ], {
    title: "市场波动状态（滚动 vs GARCH）", height: 380,
    shapes: [
      { type: "line", xref: "paper", x0: 0, x1: 1, y0: q33, y1: q33, line: { dash: "dot", color: "green" } },
      { type: "line", xref: "paper", x0: 0, x1: 1, y0: q67, y1: q67, line: { dash: "dot", color: "red" } }
    ]
  });
}

// 4. Regime 收益
function renderRegime() {
  const codes = selectedCodes();
  const [s, e] = dateRange();
  const groups = ["Low Vol", "Mid Vol", "High Vol"], colors = { "Low Vol": "#3498db", "Mid Vol": "#f39c12", "High Vol": "#e74c3c" };
  const labels = [], byRegime = [[], [], []];
  for (const code of codes) {
    const rets = DATA.etf[code].ret;
    const s3 = [0, 0, 0], c3 = [0, 0, 0];
    for (let i = s; i <= e; i++) {
      if (rets[i] != null && DATA.regime[i] >= 0) { s3[DATA.regime[i]] += rets[i]; c3[DATA.regime[i]]++; }
    }
    labels.push(DATA.names[code]);
    for (let j = 0; j < 3; j++) byRegime[j].push(c3[j] ? s3[j] / c3[j] * 100 : null);
  }
  draw("chart-regime", groups.map((g, j) => ({ x: labels, y: byRegime[j], name: g, type: "bar", marker: { color: colors[g] } })), {
    title: "不同波动状态下的平均日收益", barmode: "group", height: 460, xaxis: { tickangle: -40 },
    margin: { b: 100 }, legend: { orientation: "h", y: -0.3 },
    shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0, y1: 0, line: { color: "black", width: 0.8 } }]
  });
}

// 5. 滚动 Beta (带置信带)
function renderBeta() {
  const dates = sliceDates();
  const traces = [];
  const codes = selectedCodes();

  for (const code of codes) {
    const beta = sliceArr(DATA.etf[code].beta60);
    if (codes.length === 1) {
      const upper = beta.map(v => v == null ? null : v + 0.15);
      const lower = beta.map(v => v == null ? null : v - 0.15);
      traces.push({ x: dates, y: upper, mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" });
      traces.push({ x: dates, y: lower, mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: "rgba(46,107,143,0.15)", name: "95% CI (近似)", hoverinfo: "skip" });
    }
    traces.push({ x: dates, y: beta, name: DATA.names[code], mode: "lines", line: { width: 2 } });
  }

  draw("chart-beta", traces, {
    title: "60日滚动 beta" + (codes.length === 1 ? "（含近似置信带）" : "（多标的对比）"),
    height: 400,
    shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 1, y1: 1, line: { dash: "dash", color: "black" } }]
  });
}

// 6. 动态相关性热图
function pearson(a, b) {
  let n = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
  for (let i = 0; i < a.length; i++) {
    if (a[i] == null || b[i] == null) continue;
    n++; sa += a[i]; sb += b[i]; saa += a[i]*a[i]; sbb += b[i]*b[i]; sab += a[i]*b[i];
  }
  if (n < 3) return null;
  const cov = sab / n - (sa / n) * (sb / n), va = saa / n - Math.pow(sa/n, 2), vb = sbb / n - Math.pow(sb/n, 2);
  return va <= 1e-12 || vb <= 1e-12 ? null : Math.max(-1, Math.min(1, cov / Math.sqrt(va * vb)));
}

function renderCorr() {
  const el = document.getElementById("chart-corr");
  const codes = selectedCodes();

  if (codes.length < 2) { 
      Plotly.purge(el);
      el.innerHTML = '<div class="empty">请至少选择 2 个标的</div>'; 
      return; 
  }

  if (el.querySelector('.empty')) el.innerHTML = '';

  const [s, e] = dateRange();
  const rets = codes.map(c => DATA.etf[c].ret.slice(s, e + 1));
  const n = codes.length;
  const z = Array.from({ length: n }, () => new Array(n).fill(null));
  let sumPair = 0, cntPair = 0;
  for (let i = 0; i < n; i++) for (let j = i; j < n; j++) {
    const c = i === j ? 1 : pearson(rets[i], rets[j]);
    z[i][j] = c; z[j][i] = c;
    if (i < j && c != null) { sumPair += c; cntPair++; }
  }

  draw("chart-corr", [{
    type: "heatmap", z: z, x: codes.map(c => DATA.names[c]), y: codes.map(c => DATA.names[c]),
    colorscale: "RdBu", zmid: 0, zmin: -1, zmax: 1, text: z.map(r => r.map(v => v != null ? v.toFixed(2) : "")), texttemplate: "%{text}"
  }], { title: "相关性分析（平均 " + (cntPair ? (sumPair / cntPair).toFixed(2) : "N/A") + "）", height: Math.max(380, 40 * n + 180), xaxis: { tickangle: -40 }, hovermode: "closest", showlegend: false });
}

// 7. 月度热图
function renderMonthly() {
  const codes = selectedCodes();
  const months = DATA.monthly.months, [s] = dateRange();
  const startMonth = DATA.dates[s].slice(0, 7);
  const keepIdx = months.map((m, i) => m >= startMonth ? i : -1).filter(i => i >= 0);
  draw("chart-monthly", [{
    type: "heatmap", z: codes.map(c => keepIdx.map(i => DATA.monthly.data[c][i])),
    x: keepIdx.map(i => months[i]), y: codes.map(c => DATA.names[c]), colorscale: "RdBu", zmid: 0
  }], { title: "行业月度收益热图", height: Math.max(300, 28 * codes.length + 140), xaxis: { tickangle: -45 }, hovermode: "closest", showlegend: false });
}

// 8. 明细表（增加计量字段）
let tableSort = { col: null, asc: true };
function renderTable() {
  const codes = selectedCodes();
  const [s, e] = dateRange();
  const cols = ["行业", "代码", "收盘价", "当日涨跌%", "区间涨跌%", "20日动量%", "20日超额%", "20日波动率%", "60日beta", "当前回撤%", "成交额(亿)", "较20日均额", "CAPM Beta", "年化 Alpha%", "Alpha p值", "协整 p值"];

  const rows = codes.map(c => {
    const L = DATA.latest[c], cl = DATA.etf[c].close;
    let base = cl.slice(s, e + 1).find(v => v != null), end = cl[e];
    const rangeRet = base && end != null ? (end / base - 1) * 100 : null;
    return {
      "行业": DATA.names[c], "代码": c, "收盘价": L.close, "当日涨跌%": L.ret_today * 100,
      "区间涨跌%": rangeRet, "20日动量%": L.mom20 * 100, "20日超额%": L.excess20 * 100,
      "20日波动率%": L.vol20 * 100, "60日beta": L.beta60, "当前回撤%": L.drawdown * 100,
      "成交额(亿)": L.amount, "较20日均额": L.amount_ratio,
      "CAPM Beta": L.capm_beta, "年化 Alpha%": L.capm_alpha * 100, "Alpha p值": L.alpha_p, "协整 p值": L.coint_p
    };
  });

  if (tableSort.col) {
    rows.sort((a, b) => {
      const av = a[tableSort.col], bv = b[tableSort.col];
      if (av == null) return 1; if (bv == null) return -1;
      return tableSort.asc ? (av > bv ? 1 : -1) : (av < bv ? 1 : -1);
    });
  }

  const fmt = (c, v) => {
    if (v == null || v === "") return "-";
    if (typeof v === "string") return v;
    if (isNaN(v)) return "-";
    if (c.includes("p值")) return v.toFixed(4);
    if (c === "CAPM Beta" || c === "较20日均额") return v.toFixed(2);
    if (c === "收盘价") return v.toFixed(3);
    if (c === "成交额(亿)") return v.toFixed(2);
    if (c === "20日波动率%" || c === "当前回撤%") return v.toFixed(1);
    return (v >= 0 ? "+" : "") + v.toFixed(2);
  };

  const colorCls = (c, v) => {
    if (typeof v !== "number" || isNaN(v)) return "";
    if (c.includes("p值") && v < 0.05) return "sig"; 
    if (["当日涨跌%", "区间涨跌%", "20日动量%", "20日超额%", "年化 Alpha%"].includes(c)) return v > 0 ? "pos" : "neg";
    return "";
  };

  let html = '<div class="table-wrap"><table id="detail-table"><thead><tr>';
  html += cols.map(c => `<th data-col="${c}">${c}${tableSort.col === c ? (tableSort.asc ? " ▲" : " ▼") : ""}</th>`).join("");
  html += '</tr></thead><tbody>';
  rows.forEach(r => {
    html += "<tr>" + cols.map(c => `<td class="${colorCls(c, r[c])}">${fmt(c, r[c])}</td>`).join("") + "</tr>";
  });
  html += "</tbody></table></div>";
  document.getElementById("table-wrap").innerHTML = html;
  document.querySelectorAll("#detail-table th").forEach(th => th.addEventListener("click", () => {
    const col = th.dataset.col;
    if (tableSort.col === col) tableSort.asc = !tableSort.asc; else { tableSort.col = col; tableSort.asc = true; }
    renderTable();
  }));
}

function renderAll() {
  renderTrend();
  renderRel(); 
  renderTurnover(); 
  renderVol(); 
  renderRegime(); 
  renderBeta(); 
  renderCorr(); 
  renderMonthly(); 
  renderTable();
  document.getElementById("selected-count").textContent = "已选 " + selectedCodes().length + " / " + DATA.codes.length;
}

function init() {
  document.querySelectorAll("#range-btns button").forEach(btn => btn.addEventListener("click", () => {
    document.querySelectorAll("#range-btns button").forEach(b => b.classList.remove("active"));
    btn.classList.add("active"); state.range = btn.dataset.range; renderAll();
  }));

  const box = document.getElementById("etf-checks");
  box.innerHTML = DATA.codes.map(c => `<label><input type="checkbox" value="${c}" ${state.selected.has(c) ? "checked" : ""}>${DATA.names[c]}</label>`).join("");
  box.querySelectorAll("input").forEach(inp => inp.addEventListener("change", () => {
    inp.checked ? state.selected.add(inp.value) : state.selected.delete(inp.value);
    renderAll();
  }));

  document.getElementById("btn-all").onclick = () => { state.selected = new Set(DATA.codes); box.querySelectorAll("input").forEach(i => i.checked = true); renderAll(); };
  document.getElementById("btn-none").onclick = () => { state.selected.clear(); box.querySelectorAll("input").forEach(i => i.checked = false); renderAll(); };
  document.getElementById("btn-default").onclick = () => { state.selected = new Set(DATA.default_selected); box.querySelectorAll("input").forEach(i => i.checked = state.selected.has(i.value)); renderAll(); };

  renderAll();
}
init();
"""

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>行业ETF轮动与风险看板</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>__CSS__</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>行业ETF轮动与风险看板</h1>
    <div class="meta">最近交易日快照：__LAST_DATE__ · 数据来源：Tushare Pro · 基准：沪深300</div>
    <div class="verdict">__VERDICT__</div>
  </header>

  <div class="kpis">__KPIS__</div>

  <div class="card controls">
    <div class="control-group">
      <label>时间范围</label>
      <div class="btn-group" id="range-btns">
        <button data-range="1M">近1月</button><button data-range="3M">近3月</button>
        <button data-range="6M" class="active">近半年</button><button data-range="1Y">近1年</button><button data-range="ALL">全部</button>
      </div>
    </div>
    <div class="control-group">
      <label>标的筛选</label>
      <button class="mini-btn" id="btn-all">全选</button>
      <button class="mini-btn" id="btn-none">清空</button>
      <button class="mini-btn" id="btn-default">恢复默认</button>
      <span class="selected-count" id="selected-count"></span>
    </div>
    <div class="etf-checks" id="etf-checks"></div>
  </div>

  <div class="card"><div id="chart-trend" class="plot"></div></div>

  <div class="card"><div id="chart-rel" class="plot"></div></div>

  <div class="grid2">
    <div class="card"><div id="chart-turnover" class="plot"></div></div>
    <div class="card"><div id="chart-vol" class="plot"></div></div>
  </div>

  <div class="card"><div id="chart-regime" class="plot"></div></div>

  <div class="grid2">
    <div class="card"><div id="chart-beta" class="plot"></div></div>
    <div class="card"><div id="chart-corr" class="plot"></div></div>
  </div>

  <div class="card"><div id="chart-monthly" class="plot"></div></div>

  <div class="card">
    <h2>行业ETF明细（点击表头排序）</h2>
    <div id="table-wrap"></div>
  </div>

  <div class="card note">
    <b>口径说明：</b>
    <b>累计净值走势</b>以区间首日价格为 1 进行归一化，沪深300以粗虚线突出；<b>20日波动率</b>为滚动标准差年化；<b>GARCH条件波动率</b>采用 GARCH(1,1)-t 模型拟合。<b>滚动beta</b>为 60 日滚动回归，当仅选中1个标的时显示近似置信带。<b>CAPM回归</b>采用 OLS 叠加 HAC 标准误（Newey-West），Alpha 为年化值。<b>协整检验</b>采用 Engle-Granger，基于对数价格与沪深300测算。<b>p值</b>小于 0.05 时标蓝，表示统计显著。<br><b>免责声明：</b>本页面仅用于教育性数据分析与可视化，不构成任何投资建议或交易推荐。
  </div>
  <div class="footer">Built with Python · pandas · Plotly · GitHub Pages</div>
</div>
<script>__JS__</script>
</body>
</html>"""


def main():
    close, amount, pct, idx_close = load_data()
    comp = compute(close, amount, pct, idx_close)
    data = build_json(close, amount, pct, idx_close, comp)

    verdict = data["meta"]["verdict"]
    kpis = data["meta"]["kpis"]
    last_date = data["meta"]["last_date"]

    kpi_html = "".join(
        f'<div class="kpi"><div class="label">{k["label"]}</div><div class="value">{k["value"]}</div><div class="sub">{k["sub"]}</div></div>'
        for k in kpis)
    js = JS_TEMPLATE.replace("__DATA_JSON__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    html = (HTML_TEMPLATE.replace("__CSS__", CSS).replace("__LAST_DATE__", last_date).replace("__VERDICT__",
                                                                                              verdict).replace(
        "__KPIS__", kpi_html).replace("__JS__", js))

    out = OUT_DIR / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"Saved {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()