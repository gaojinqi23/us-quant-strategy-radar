import time
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="美股机构级多因子顶底量化系统 v2", page_icon="🏛️", layout="wide")

DEFAULT_UNIVERSE = {
    "SPY": ("标普500 ETF", -0.065),
    "QQQ": ("纳指100 ETF", -0.090),
    "NVDA": ("英伟达", -0.200),
    "GOOGL": ("谷歌", -0.200),
    "TSM": ("台积电", -0.220),
    "MSFT": ("微软", -0.200),
    "AAPL": ("苹果", -0.220),
    "AMZN": ("亚马逊", -0.220),
    "META": ("Meta", -0.250),
    "TSLA": ("特斯拉", -0.300),
    "UNH": ("联合健康", -0.300),
    "BRK-B": ("伯克希尔", -0.150),
}

@st.cache_data(ttl=300)
def fetch_yahoo(symbol: str, range_str: str = "2y"):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    r = requests.get(url, params={"range": range_str, "interval": "1d"}, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({
        "Date": pd.to_datetime(res["timestamp"], unit="s").tz_localize(None).normalize(),
        "Open": q["open"], "High": q["high"], "Low": q["low"], "Close": q["close"], "Volume": q["volume"]
    }).dropna().set_index("Date")
    return df

def calc_volume_poc(df: pd.DataFrame, lookback: int = 180, bins: int = 24):
    sub = df.tail(lookback)
    if len(sub) < 20 or sub["Volume"].sum() <= 0:
        return None, None
    p = sub["Close"].values
    v = sub["Volume"].values
    edges = np.linspace(p.min(), p.max(), bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    vb = np.bincount(idx, weights=v, minlength=bins)
    top_b = int(np.argmax(vb))
    return round(float(edges[top_b]), 2), round(float(edges[top_b + 1]), 2)

def compute_institutional_factors(df: pd.DataFrame, spy_df: pd.DataFrame, vix_series: pd.Series, tnx_series: pd.Series):
    out = df.copy()
    c, h, l, v = out["Close"], out["High"], out["Low"], out["Volume"]

    out["MA20"] = c.rolling(20).mean()
    out["MA50"] = c.rolling(50).mean()
    out["MA200"] = c.rolling(200, min_periods=50).mean()
    out["STD60"] = c.rolling(60, min_periods=20).std()
    out["ZScore_60"] = (c - c.rolling(60, min_periods=20).mean()) / out["STD60"].replace(0, np.nan)
    out["Ann_Vol_20"] = c.pct_change().rolling(20).std() * np.sqrt(252)

    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    out["ATR14"] = tr.rolling(14).mean()

    out["High_52W"] = h.rolling(252, min_periods=20).max()
    out["Low_52W"] = l.rolling(252, min_periods=20).min()
    out["Drawdown_52W"] = (c - out["High_52W"]) / out["High_52W"]
    rng_52 = (out["High_52W"] - out["Low_52W"]).replace(0, np.nan)
    out["Fib_618"] = out["High_52W"] - 0.618 * rng_52
    out["Fib_786"] = out["High_52W"] - 0.786 * rng_52

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    out["RSI14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))

    tp = (h + l + c) / 3.0
    mf = tp * v
    pos_mf = mf.where(tp > tp.shift(1), 0.0).rolling(14).sum()
    neg_mf = mf.where(tp < tp.shift(1), 0.0).rolling(14).sum().replace(0, np.nan)
    out["MFI14"] = 100 - 100 / (1 + pos_mf / neg_mf)

    out["Vol_Ratio"] = v / v.rolling(20).mean().replace(0, np.nan)
    out["Capitulation"] = (out["Vol_Ratio"] >= 1.6) & (c.pct_change() <= -0.025)

    m_fast = c.ewm(span=6, adjust=False).mean() - c.ewm(span=13, adjust=False).mean()
    out["MACD_Fast_Hist"] = m_fast - m_fast.ewm(span=5, adjust=False).mean()
    m_slow = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    out["MACD_Slow"] = m_slow
    out["MACD_Slow_Hist"] = m_slow - m_slow.ewm(span=9, adjust=False).mean()

    spy_c = spy_df["Close"].reindex(out.index).ffill()
    out["RS_60D"] = (c / c.shift(60) - 1) - (spy_c / spy_c.shift(60) - 1)

    vix_aligned = vix_series.reindex(out.index).ffill()
    tnx_aligned = tnx_series.reindex(out.index).ffill()
    tnx_chg_20 = tnx_aligned - tnx_aligned.shift(20)

    dd = out["Drawdown_52W"].fillna(0)
    z = out["ZScore_60"].fillna(0)
    rsi = out["RSI14"].fillna(50)
    mfi = out["MFI14"].fillna(50)
    hf = out["MACD_Fast_Hist"].fillna(0)
    hf_p = hf.shift(1).fillna(0)
    hs = out["MACD_Slow_Hist"].fillna(0)
    hs_p = hs.shift(1).fillna(0)

    b_sc = (
        np.select([dd <= -0.25, dd <= -0.15, dd <= -0.09, dd <= -0.065], [24, 17, 11, 6], 0)
        + np.select([z <= -2.2, z <= -1.5, z <= -1.0], [18, 12, 6], 0)
        + np.select([vix_aligned >= 45, vix_aligned >= 35, vix_aligned >= 28, vix_aligned >= 22], [18, 14, 9, 4], 0)
        + np.where(c <= out["Fib_786"], 12, np.where(c <= out["Fib_618"], 8, 0))
        + np.where((rsi <= 32) | (mfi <= 25), 12, np.where((rsi <= 40) | (mfi <= 35), 6, 0))
        + np.where((hf > 0) & (hf_p <= 0) & (dd <= -0.10), 10, np.where((hs > hs_p) & (dd <= -0.12), 6, 0))
        + np.where(out["Capitulation"], 6, 0)
    )
    t_sc = (
        np.select([dd >= -0.015, dd >= -0.04], [22, 12], 0)
        + np.select([z >= 2.2, z >= 1.6], [18, 10], 0)
        + np.select([vix_aligned <= 13.5, vix_aligned <= 16.0], [15, 8], 0)
        + np.where((rsi >= 72) | (mfi >= 78), 16, np.where((rsi >= 65) | (mfi >= 70), 9, 0))
        + np.where((dd >= -0.05) & (hs < 0), 12, np.where((dd >= -0.04) & (hf < 0), 7, 0))
        + np.where((tnx_chg_20 >= 0.35) & (dd >= -0.05), 10, 0)
    )
    out["Bottom_Score"] = np.clip(b_sc, 0, 100)
    out["Top_Score"] = np.clip(t_sc, 0, 100)
    return out

st.title("🏛️ 美股机构级多因子顶底量化系统 v2")
st.caption("升级维度：Z-Score 波动率自适应 · ^TNX 美债利率宏观因子 · MFI 量价资金流 · POC 筹码密集区 · 风险平价权重 · 2 年真实信号胜率回测")

with st.sidebar:
    st.header("⚙️ 监控池与自定义标的")
    if st.button("🔄 刷新实时美股与宏观数据"):
        st.cache_data.clear()
    custom_raw = st.text_input("自定义追加美股代码 (逗号分隔)", value="AVGO, AMD, LLY")
    selected = st.multiselect("核心监控标的", list(DEFAULT_UNIVERSE.keys()), default=list(DEFAULT_UNIVERSE.keys()))
    extra_syms = [s.strip().upper() for s in custom_raw.split(",") if s.strip() and s.strip().upper() not in selected]
    all_syms = selected + extra_syms

try:
    with st.spinner("正在拉取美股、VIX 恐慌指数与 10 年期美债收益率 (^TNX)..."):
        vix_df = fetch_yahoo("^VIX")
        tnx_df = fetch_yahoo("^TNX")
        spy_df = fetch_yahoo("SPY")
        vix_now = float(vix_df["Close"].iloc[-1])
        tnx_now = float(tnx_df["Close"].iloc[-1])
        tnx_20d = float(tnx_now - tnx_df["Close"].iloc[-21]) if len(tnx_df) > 21 else 0.0
        dt_str = spy_df.index[-1].strftime("%Y-%m-%d")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("最新美股交易日", dt_str)
    c2.metric("CBOE VIX 恐慌指数", f"{vix_now:.2f}")
    c3.metric("10Y 美债收益率 (^TNX)", f"{tnx_now:.2f}%", f"{tnx_20d:+.2f}% (20日)")
    macro_msg = "🟢 流动性中性" if (vix_now < 25 and tnx_20d < 0.3) else ("🔴 高波动/利率压制" if tnx_20d >= 0.3 else "🟡 恐慌升温(关注底部)")
    c4.metric("宏观风险状态", macro_msg)

    rows = []
    ind_cache = {}
    for sym in all_syms:
        try:
            df = spy_df if sym == "SPY" else fetch_yahoo(sym)
            ind = compute_institutional_factors(df, spy_df, vix_df["Close"], tnx_df["Close"])
            ind_cache[sym] = ind
            r, p_r = ind.iloc[-1], ind.iloc[-2]
            name, fdd = DEFAULT_UNIVERSE.get(sym, (sym, -0.20))
            poc_lo, poc_hi = calc_volume_poc(df)
            poc_str = f"{poc_lo}~{poc_hi}" if poc_lo else "-"
            f_cur, f_prev = float(r["MACD_Fast_Hist"]), float(p_r["MACD_Fast_Hist"])
            s_cur, s_prev = float(r["MACD_Slow_Hist"]), float(p_r["MACD_Slow_Hist"])
            f_st = "快线金叉!" if f_cur > 0 >= f_prev else ("红柱" if f_cur > 0 else ("收敛" if f_cur > f_prev else "放大"))
            s_st = "金叉!" if s_cur > 0 >= s_prev else ("红柱" if s_cur > 0 else ("收敛" if s_cur > s_prev else "下行"))
            b_s, t_s = float(r["Bottom_Score"]), float(r["Top_Score"])
            vol = float(r["Ann_Vol_20"]) if pd.notna(r["Ann_Vol_20"]) else 0.30

            if b_s >= 55 or (r["Drawdown_52W"] <= fdd and f_cur > 0):
                sig = "🟢 强底部信号"
            elif r["Drawdown_52W"] <= fdd or r["ZScore_60"] <= -1.8:
                sig = "🟡 左侧低吸区"
            elif t_s >= 55 or (r["Drawdown_52W"] >= -0.02 and r["RSI14"] >= 65):
                sig = "🔴 顶部预警"
            else:
                sig = "⚪ 中性观望"

            rows.append({
                "标的": sym, "名称": name, "现价($)": round(float(r["Close"]), 2),
                "52W回撤": f"{r['Drawdown_52W']:.1%}", "Z-Score": round(float(r["ZScore_60"]), 2),
                "RSI": round(float(r["RSI14"]), 1), "MFI资金流": round(float(r["MFI14"]), 1),
                "MACD(6,13,5)": f_st, "MACD(12,26,9)": s_st,
                "底分": int(b_s), "顶分": int(t_s),
                "筹码密集POC": poc_str, "Fib78.6": round(float(r["Fib_786"]), 1),
                "年化波动": f"{vol:.0%}", "_inv_vol": 1.0 / max(0.10, vol),
                "实时信号": sig
            })
            time.sleep(0.05)
        except Exception as e:
            st.warning(f"{sym} 拉取失败: {e}")

    res_df = pd.DataFrame(rows)
    if not res_df.empty:
        res_df["风险平价权重"] = (res_df["_inv_vol"] / res_df["_inv_vol"].sum()).map(lambda x: f"{x:.1%}")
        res_df = res_df.drop(columns=["_inv_vol"])

    tab1, tab2, tab3 = st.tabs(["📊 机构多因子顶底雷达", "📈 个股量价结构与双MACD图", "🧪 2年真实数据信号胜率实验室"])
    with tab1:
        st.dataframe(res_df, use_container_width=True, hide_index=True)

    with tab2:
        t_sym = st.selectbox("选择标的查看机构级技术结构", list(ind_cache.keys()))
        sub = ind_cache[t_sym].tail(180)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
        ax1.plot(sub.index, sub["Close"], color="#0F172A", lw=1.6, label="Close")
        ax1.plot(sub.index, sub["MA50"], color="#2563EB", lw=1.0, ls="--", label="MA50")
        ax1.plot(sub.index, sub["MA200"], color="#D97706", lw=1.0, ls=":", label="MA200")
        ax1.axhline(float(sub["Fib_618"].iloc[-1]), color="#0F766E", ls=":", lw=1.1, label="Fib 61.8%")
        ax1.axhline(float(sub["Fib_786"].iloc[-1]), color="#DC2626", ls=":", lw=1.1, label="Fib 78.6%")
        ax1.set_title(f"{t_sym} 价格、均线与斐波那契防守位")
        ax1.legend(loc="upper left", fontsize=8); ax1.grid(alpha=0.25)

        colors = ["#0F766E" if v >= 0 else "#DC2626" for v in sub["MACD_Fast_Hist"].fillna(0)]
        ax2.bar(sub.index, sub["MACD_Fast_Hist"].fillna(0), color=colors, alpha=0.6, label="MACD(6,13,5) Hist")
        ax2.plot(sub.index, sub["MACD_Slow_Hist"].fillna(0), color="#1D4ED8", lw=1.2, label="MACD(12,26,9) Hist")
        ax2.axhline(0, color="#64748B", lw=0.8)
        ax2.legend(loc="upper left", fontsize=8); ax2.grid(alpha=0.25)
        st.pyplot(fig)

    with tab3:
        st.markdown("基于 **Yahoo Finance 过去 2 年真实日线数据**，检验本模型发出 `Bottom_Score ≥ 50`（底部）与 `Top_Score ≥ 50`（顶部）后未来 10/20/60 交易日的真实胜率：")
        bt_rows = []
        for sym, ind in ind_cache.items():
            tmp = ind.copy()
            tmp["Fwd10"] = tmp["Close"].shift(-10) / tmp["Close"] - 1
            tmp["Fwd20"] = tmp["Close"].shift(-20) / tmp["Close"] - 1
            tmp["Fwd60"] = tmp["Close"].shift(-60) / tmp["Close"] - 1
            bot = tmp[tmp["Bottom_Score"] >= 50].dropna(subset=["Fwd20"])
            top = tmp[tmp["Top_Score"] >= 50].dropna(subset=["Fwd20"])
            bt_rows.append({
                "标的": sym,
                "底部信号次数": len(bot),
                "底后20日胜率": f"{(bot['Fwd20']>0).mean():.0%}" if len(bot) else "-",
                "底后20日均收益": f"{bot['Fwd20'].mean():+.1%}" if len(bot) else "-",
                "底后60日均收益": f"{bot['Fwd60'].dropna().mean():+.1%}" if len(bot['Fwd60'].dropna()) else "-",
                "顶部预警次数": len(top),
                "顶后20日均收益": f"{top['Fwd20'].mean():+.1%}" if len(top) else "-",
            })
        st.dataframe(pd.DataFrame(bt_rows), use_container_width=True, hide_index=True)

except Exception as e:
    st.error(f"系统运行异常: {e}")
