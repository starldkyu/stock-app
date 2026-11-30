import os
import requests
import yfinance as yf
import pandas as pd
import numpy as np

# 감시할 종목 목록 (원하는 종목 추가/수정 가능)
WATCHLIST = {
    "삼성전자": "005930.KS",
    "SK하이닉스": "000660.KS",
    "엔비디아": "NVDA",
    "테슬라": "TSLA",
    "S&P500 ETF": "SPY",
}


def analyze_stock(name: str, symbol: str) -> str:
    df = yf.download(symbol, period="1y", interval="1d", auto_adjust=True, progress=False)
    if df.empty or len(df) < 125:
        return f"• {name} ({symbol}): 데이터 조회 실패"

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
    df = df.dropna()

    latest = df.iloc[-1]
    prev = df.iloc[-2]
    close_p = float(latest["Close"])
    sma20 = float(latest["SMA20"])
    sma60 = float(latest["SMA60"])
    rsi = float(latest["RSI14"])
    date_str = df.index[-1].strftime("%Y-%m-%d")

    if close_p > sma60 and sma20 > sma60:
        regime = "A(상승)"
    elif close_p < sma60 and sma20 < sma60:
        regime = "C(하락)"
    else:
        regime = "B(박스권)"

    if regime == "A(상승)" and rsi <= 40 and close_p >= sma60:
        signal = "🟢 [매수 신호] 상승장 눌림목 (RSI≤40)"
    elif regime == "B(박스권)" and rsi <= 30:
        signal = "🟢 [매수 신호] 박스권 과매도 (RSI≤30)"
    elif close_p < sma20 and float(prev["Close"]) >= float(prev["SMA20"]):
        signal = "🔴 [매도 참고] 20일 이동평균선 이탈"
    elif rsi >= 70:
        signal = "🟠 [익절 참고] RSI 과매수 구간 (RSI≥70)"
    else:
        signal = "⚪ 관망 (특이 신호 없음)"

    return (
        f"▶ {name} ({symbol}) | 기준일: {date_str}\n"
        f"  종가: {close_p:,.2f} | 국면: {regime} | RSI: {rsi:.1f}\n"
        f"  판단: {signal}"
    )


def send_telegram(message: str):
    token = os.environ.get("TELEGRAM_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise ValueError("TELEGRAM_TOKEN 또는 TELEGRAM_CHAT_ID 환경변수가 설정되지 않았습니다.")

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(url, json={"chat_id": chat_id, "text": message}, timeout=15)
    resp.raise_for_status()


if __name__ == "__main__":
    lines = ["📈 [AI 주식 전략 일일 알림 리포트]\n"]
    for stock_name, ticker in WATCHLIST.items():
        lines.append(analyze_stock(stock_name, ticker))
        lines.append("")

    report_text = "\n".join(lines).strip()
    print(report_text)
    send_telegram(report_text)
