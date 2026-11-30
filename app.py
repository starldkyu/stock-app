import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
# 모바일 화면 최적화 설정
st.set_page_config(page_title="AI 퀀트 모니터", page_icon="📈", layout="centered")
st.title("📈 AI 주식 전략 모니터")
st.caption("이동평균선(20·60·120) + RSI(14) 분할 익절 전략")
# 1. 종목 및 투자금 설정 (모바일 터치 편의성)
PRESETS = {
    "삼성전자 (005930.KS)": "005930.KS",
    "SK하이닉스 (000660.KS)": "000660.KS",
    "엔비디아 (NVDA)": "NVDA",
    "테슬라 (TSLA)": "TSLA",
    "S&P500 ETF (SPY)": "SPY",
    "직접 입력": "CUSTOM"
}

selected_label = st.selectbox("종목 선택", list(PRESETS.keys()))
if PRESETS[selected_label] == "CUSTOM":
    ticker = st.text_input("티커 입력 (국내: 6자리.KS / 미국: 영문티커)", value="005930.KS").strip().upper()
else:
    ticker = PRESETS[selected_label]

col_opt1, col_opt2 = st.columns(2)
with col_opt1:
    start_date = st.selectbox("조회 시작일", ["2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01"], index=0)
with col_opt2:
    initial_capital = st.number_input("초기 투자금 (원/$)", min_value=1000, value=10000000, step=1000000)


@st.cache_data(ttl=1800)
def load_data(symbol: str, start: str) -> pd.DataFrame:
    df = yf.download(symbol, start=start, interval="1d", auto_adjust=True, progress=False)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA60"] = df["Close"].rolling(60).mean()
    df["SMA120"] = df["Close"].rolling(120).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI14"] = 100 - (100 / (1 + rs))

    df = df.dropna().copy()

    conditions = [
        (df["Close"] > df["SMA60"]) & (df["SMA20"] > df["SMA60"]),
        (df["Close"] < df["SMA60"]) & (df["SMA20"] < df["SMA60"]),
    ]
    df["Regime"] = np.select(conditions, ["A (상승)", "C (하락)"], default="B (박스권)")
    return df
def run_backtest(df: pd.DataFrame, capital: float):
    buy_fee = 0.00015
    sell_fee = 0.00215

    cash = float(capital)
    shares = 0
    avg_price = 0.0
    tp1_done = False
    entry_regime = ""
    entry_idx = 0
    cooldown = 0

    equity_curve = []
    logs = []

    for i, (date, row) in enumerate(df.iterrows()):
        close_p = float(row["Close"])
        high_p = float(row["High"])
        low_p = float(row["Low"])
        sma20 = float(row["SMA20"])
        sma60 = float(row["SMA60"])
        rsi = float(row["RSI14"])
        regime = row["Regime"]
        date_str = date.strftime("%Y-%m-%d")

        if shares > 0:
            # 1) -5% 고정 손절
            if low_p <= avg_price * 0.95:
                sell_p = avg_price * 0.95
                pnl = (sell_p - avg_price) / avg_price * 100
                cash += shares * sell_p * (1 - sell_fee)
                logs.append([date_str, "STOP_LOSS", regime, round(sell_p, 2), shares, round(rsi, 1), f"{pnl:.2f}%", "-5% 손절"])
                shares = 0
                tp1_done = False
                cooldown = 5

            # 2) 1차 목표가 익절 (A국면 +7%, B국면 +5%)
            elif not tp1_done:
                target_mult = 1.07 if regime.startswith("A") else 1.05
                if high_p >= avg_price * target_mult:
                    sell_qty = max(1, shares // 2)
                    sell_p = avg_price * target_mult
                    pnl = (sell_p - avg_price) / avg_price * 100
                    cash += sell_qty * sell_p * (1 - sell_fee)
                    shares -= sell_qty
                    tp1_done = True
                    logs.append([date_str, "TP_1", regime, round(sell_p, 2), sell_qty, round(rsi, 1), f"+{pnl:.2f}%", "1차 분할 익절"])

            # 3) 2차 추세 이탈 익절 (20일선 종가 이탈)
            elif tp1_done and close_p < sma20:
                pnl = (close_p - avg_price) / avg_price * 100
                cash += shares * close_p * (1 - sell_fee)
                logs.append([date_str, "TP_2_TRAIL", regime, round(close_p, 2), shares, round(rsi, 1), f"{pnl:+.2f}%", "20일선 이탈 전량 익절"])
                shares = 0
                tp1_done = False

            # 4) 20거래일 시간 손절
            elif (i - entry_idx) >= 20 and close_p < avg_price:
                pnl = (close_p - avg_price) / avg_price * 100
                cash += shares * close_p * (1 - sell_fee)
                logs.append([date_str, "TIME_STOP", regime, round(close_p, 2), shares, round(rsi, 1), f"{pnl:.2f}%", "보유기간 초과 정리"])
                shares = 0
                tp1_done = False

        else:
            if cooldown > 0:
                cooldown -= 1
            else:
                buy_reason = ""
                if regime.startswith("A") and rsi <= 40 and close_p >= sma60:
                    buy_reason = "상승장 눌림목 (RSI≤40)"
                elif regime.startswith("B") and rsi <= 30:
                    buy_reason = "박스권 과매도 (RSI≤30)"

                if buy_reason:
                    qty = int(cash // (close_p * (1 + buy_fee)))
                    if qty > 0:
                        cost = qty * close_p * (1 + buy_fee)
                        cash -= cost
                        shares = qty
                        avg_price = close_p
                        tp1_done = False
                        entry_regime = regime
                        entry_idx = i
                        logs.append([date_str, "BUY_1", regime, round(close_p, 2), qty, round(rsi, 1), "-", buy_reason])

        total_val = cash + shares * close_p
        equity_curve.append(total_val)
    df["Strategy_Value"] = equity_curve
    peak = df["Strategy_Value"].cummax()
    mdd = ((df["Strategy_Value"] - peak) / peak * 100).min()
    logs_df = pd.DataFrame(logs, columns=["날짜", "신호", "국면", "체결가", "수량", "RSI", "수익률", "사유"])
    return df, logs_df, shares, avg_price, mdd
if st.button("🔍 최신 데이터로 분석 실행", use_container_width=True, type="primary"):
    with st.spinner("주가 데이터를 불러오는 중..."):
        data = load_data(ticker, start_date)
    if data.empty or len(data) < 10:
        st.error("데이터를 불러올 수 없습니다. 종목 코드(예: 005930.KS 또는 NVDA)를 확인해 주세요.")
    else:
        res_df, signals_df, cur_shares, cur_avg, mdd = run_backtest(data, initial_capital)
        latest = res_df.iloc[-1]
        latest_date = res_df.index[-1].strftime("%Y-%m-%d")
        final_val = res_df["Strategy_Value"].iloc[-1]
        strat_ret = (final_val - initial_capital) / initial_capital * 100
        bh_ret = (latest["Close"] - res_df["Close"].iloc[0]) / res_df["Close"].iloc[0] * 100
        sells = signals_df[signals_df["신호"] != "BUY_1"]
        wins = sells[sells["수익률"].str.startswith("+")]
        win_rate = (len(wins) / len(sells) * 100) if len(sells) > 0 else 0.0
        # 현재 장 마감 상태 배너
        st.subheader(f"📌 장 마감 기준 상태 ({latest_date})")
        if cur_shares > 0:
            cur_pnl = (latest["Close"] - cur_avg) / cur_avg * 100
            st.success(f"**보유 중** ({cur_shares}주 | 평균단가: {cur_avg:,.2f} | 평가손익: {cur_pnl:+.2f}%)")
        else:
            st.info("**미보유 (현금 100% 관망 중)** — 매수 신호 대기 상태")
        # 핵심 지표 4칸 요약
        m1, m2 = st.columns(2)
        m1.metric("현재 종가", f"{latest['Close']:,.2f}", f"국면: {latest['Regime']}")
        m2.metric("RSI(14) 지표", f"{latest['RSI14']:.1f}", "과매도 기준 ≤ 30~40")
        m3, m4 = st.columns(2)
        m3.metric("전략 누적 수익률", f"{strat_ret:+.2f}%", f"단순보유: {bh_ret:+.2f}%")
        m4.metric("승률 / 최대낙폭", f"{win_rate:.0f}% ({len(sells)}건)", f"MDD: {mdd:.2f}%")
        # 주가 및 이동평균선 차트
        st.subheader("📊 주가 및 이동평균선 추이")
        st.line_chart(res_df[["Close", "SMA20", "SMA60", "SMA120"]])
        # 매매 신호 내역 표
        st.subheader("📋 발생한 매매 신호 내역")
        if signals_df.empty:
            st.write("해당 기간 동안 발생한 매매 신호가 없습니다.")
        else:
            st.dataframe(signals_df, use_container_width=True, hide_index=True)
