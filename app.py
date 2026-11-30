import time
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="美股量化顶底与双MACD信号雷达", page_icon="📈", layout="wide")

UNIVERSE = {
    "SPY": ("标普500 ETF", -0.065, -0.028),
    "QQQ": ("纳指100 ETF", -0.090, -0.035),
    "NVDA": ("英伟达", -0.200, -0.050),
    "GOOGL": ("谷歌", -0.200, -0.050),
    "TSM": ("台积电", -0.220, -0.050),
    "MSFT": ("微软", -0.200, -0.045),
    "AAPL": ("苹果", -0.220, -0.050),
    "AMZN": ("亚马逊", -0.220, -0.050),
    "META": ("Meta", -0.250, -0.050),
    "TSLA": ("特斯拉", -0.300, -0.070),
    "UNH": ("联合健康", -0.300, -0.050),
    "BRK-B": ("伯克希尔", -0.150, -0.040),
}

@st.cache_data(ttl=300)
def fetch_yahoo(symbol: str):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    r = requests.get(url, params={"range": "2y", "interval": "1d"}, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({
        "Date": pd.to_datetime(res["timestamp"], unit="s").tz_localize(None).normalize(),
        "High": q["high"], "Low": q["low"], "Close": q["close"], "Volume": q["volume"]
    }).dropna().set_index("Date")
    return df

def analyze_symbol(df: pd.DataFrame, vix_val: float, first_dd: float):
    c = df["Close"]
    h52 = df["High"].rolling(252, min_periods=20).max().iloc[-1]
    l52 = df["Low"].rolling(252, min_periods=20).min().iloc[-1]
    p = float(c.iloc[-1])
    dd = (p - h52) / h52
    fib618 = h52 - 0.618 * (h52 - l52)
    fib786 = h52 - 0.786 * (h52 - l52)
    ma200 = float(c.rolling(200, min_periods=50).mean().iloc[-1])
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rsi = float((100 - 100 / (1 + gain / loss.replace(0, np.nan))).iloc[-1])
    h_fast = c.ewm(span=6, adjust=False).mean() - c.ewm(span=13, adjust=False).mean()
    hf_hist = h_fast - h_fast.ewm(span=5, adjust=False).mean()
    h_slow = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hs_hist = h_slow - h_slow.ewm(span=9, adjust=False).mean()
    f_cur, f_prev = float(hf_hist.iloc[-1]), float(hf_hist.iloc[-2])
    s_cur, s_prev = float(hs_hist.iloc[-1]), float(hs_hist.iloc[-2])
    f_st = "快线金叉!" if f_cur > 0 >= f_prev else ("多头红柱" if f_cur > 0 else ("绿柱收敛" if f_cur > f_prev else "空头放大"))
    s_st = "金叉确认" if s_cur > 0 >= s_prev else ("多头红柱" if s_cur > 0 else ("绿柱收敛" if s_cur > f_prev else "空头下行"))
    b_sc = (26 if dd <= -0.25 else 18 if dd <= -0.15 else 12 if dd <= -0.09 else 7 if dd <= -0.065 else 0)
    b_sc += (22 if vix_val >= 50 else 16 if vix_val >= 40 else 10 if vix_val >= 30 else 5 if vix_val >= 23 else 0)
    b_sc += (12 if p <= fib786 else 8 if p <= fib618 else 0) + (6 if p <= ma200 * 1.02 else 0) + (11 if rsi <= 30 else 6 if rsi <= 38 else 0)
    b_sc += (12 if (f_cur > 0 and dd <= -0.10) else 6 if s_cur > s_prev else 0)
    t_sc = (24 if dd >= -0.015 else 14 if dd >= -0.04 else 0) + (16 if rsi >= 75 else 10 if rsi >= 68 else 0)
    t_sc += (18 if vix_val <= 13 else 10 if vix_val <= 15.5 else 0) + (10 if dd >= -0.05 and s_cur < 0 else 0)
    if dd <= first_dd and (f_cur > 0 or s_cur > s_prev):
        sig = "🟢 强底部买点 (左侧+MACD共振)"
    elif dd <= first_dd:
        sig = "🟡 左侧低吸区 (分批接)"
    elif t_sc >= 50 or (dd >= -0.02 and rsi >= 65):
        sig = "🔴 顶部预警 (严禁追高/2-3-3-2减)"
    else:
        sig = "⚪ 观望等待"
    return {
        "现价($)": round(p, 2), "52W回撤": f"{dd:.1%}", "RSI(14)": round(rsi, 1),
        "MACD(6,13,5)": f_st, "MACD(12,26,9)": s_st,
        "底分": min(100, b_sc), "顶分": min(100, t_sc),
        "Fib61.8": round(fib618, 2), "Fib78.6": round(fib786, 2), "52W高阻力": round(h52, 2), "信号": sig
    }

st.title("📈 美股量化顶底与双 MACD 信号雷达")
st.caption("策略内核：金字塔买入 · 倒金字塔 2-3-3-2 减仓 · VIX 分级 · MACD(6,13,5)/(12,26,9) 双共振")
if st.button("🔄 刷新实时美股行情"):
    st.cache_data.clear()

try:
    vix_df = fetch_yahoo("^VIX")
    vix_val = float(vix_df["Close"].iloc[-1])
    dt = vix_df.index[-1].strftime("%Y-%m-%d")
    c1, c2 = st.columns(2)
    c1.metric("最新美股交易日", dt)
    c2.metric("CBOE VIX 恐慌指数", f"{vix_val:.2f}")
    rows = []
    for sym, (name, fdd, _) in UNIVERSE.items():
        df = fetch_yahoo(sym)
        info = analyze_symbol(df, vix_val, fdd)
        rows.append({"标的": sym, "名称": name, **info})
        time.sleep(0.08)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
except Exception as e:
    st.error(f"拉取实时行情失败: {e}")
