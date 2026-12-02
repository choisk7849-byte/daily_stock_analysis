#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rule-based Korean stock screening candidates, delivered to Telegram.

Runs as an optional step after the daily analysis. It uses no LLM: Yahoo Finance
supplies the KOSPI/KOSDAQ universe and daily bars, fixed technical conditions pick
candidates, and reference lines are computed from indicators (moving average,
60-day high, ATR). The output is a screening list, not a buy/sell recommendation.

Environment: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, optional TELEGRAM_MESSAGE_THREAD_ID.
Usage: python scripts/daily_kr_screen.py [--dry-run] [--top N]
"""

from __future__ import annotations

import importlib.util
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import pandas as pd

_BRIEF_SPEC = importlib.util.spec_from_file_location(
    "daily_news_brief", Path(__file__).with_name("daily_news_brief.py")
)
_brief = importlib.util.module_from_spec(_BRIEF_SPEC)
_BRIEF_SPEC.loader.exec_module(_brief)

TOP_N = 3
UNIVERSE_SIZE = 100
MIN_MARKET_CAP_KRW = 1e12
MIN_ROWS = 61
MIN_SCORE = 4
MIN_SCORE_FILL = 2  # 강한 신호가 TOP_N 에 못 미칠 때 채워 넣는 최소 점수(약한 신호로 표시)
MAX_SCORE = 6
RSI_OVERHEATED = 75

DISCLAIMER = (
    "※ 정해진 기술적 조건으로 거른 스크리닝 결과이며 투자 권유나 매수·매도 추천이 아닙니다.\n"
    "※ 가격은 지표로 계산한 참고선이고 미래 가격을 예측하지 않습니다. 투자 판단과 책임은 본인에게 있어요."
)


def fetch_universe(size: int) -> List[Dict[str, str]]:
    """Large KOSPI/KOSDAQ common stocks by market cap. Preferred shares are skipped (code not ending in 0)."""
    import yfinance as yf

    query = yf.EquityQuery(
        "and",
        [
            yf.EquityQuery("is-in", ["exchange", "KSC", "KOE"]),
            yf.EquityQuery("gt", ["intradaymarketcap", MIN_MARKET_CAP_KRW]),
        ],
    )
    result = yf.screen(query, sortField="intradaymarketcap", sortAsc=False, size=min(size * 2, 250))
    universe: List[Dict[str, str]] = []
    for quote in result.get("quotes", []):
        symbol = str(quote.get("symbol", ""))
        code = symbol.split(".")[0]
        if len(code) == 6 and code.endswith("0") and symbol.endswith((".KS", ".KQ")):
            universe.append({"symbol": symbol, "name": str(quote.get("shortName") or symbol)})
        if len(universe) >= size:
            break
    return universe


def fetch_history(symbols: List[str]) -> Dict[str, pd.DataFrame]:
    import yfinance as yf

    data = yf.download(
        symbols, period="6mo", interval="1d", group_by="ticker", auto_adjust=False, progress=False, threads=True
    )
    history: Dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        try:
            frame = data[symbol][["Close", "High", "Low", "Volume"]].dropna()
        except (KeyError, TypeError):
            continue
        history[symbol] = frame
    return history


def compute_indicators(frame: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Indicators from the last completed daily bar. Returns None when there is not enough data."""
    if frame is None or len(frame) < MIN_ROWS:
        return None
    close, high, low, volume = frame["Close"], frame["High"], frame["Low"], frame["Volume"]
    ma5, ma20, ma60 = (close.rolling(n).mean() for n in (5, 20, 60))
    avg_volume = volume.iloc[-21:-1].mean()
    if not avg_volume or pd.isna(avg_volume):
        return None

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = float(100 - 100 / (1 + gain.iloc[-1] / loss.iloc[-1])) if loss.iloc[-1] else 100.0

    prev_close = close.shift(1)
    true_range = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = float(true_range.iloc[-14:].mean())

    last = float(close.iloc[-1])
    crossed_ma20 = any(
        close.iloc[-i] > ma20.iloc[-i] and close.iloc[-i - 1] <= ma20.iloc[-i - 1] for i in (1, 2, 3)
    )
    return {
        "close": last,
        "ma5": float(ma5.iloc[-1]),
        "ma20": float(ma20.iloc[-1]),
        "ma60": float(ma60.iloc[-1]),
        "volume": float(volume.iloc[-1]),
        "volume_ratio": float(volume.iloc[-1] / avg_volume),
        "high20_prev": float(high.iloc[-21:-1].max()),
        "high60": float(high.iloc[-60:].max()),
        "low20": float(low.iloc[-20:].min()),
        "rsi": rsi,
        "atr": atr,
        "crossed_ma20": bool(crossed_ma20),
    }


def score_stock(ind: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Score 0-6. Returns None for excluded stocks (below the 60-day average, overheated, no trading)."""
    if ind["volume"] <= 0 or ind["close"] < ind["ma60"] or ind["rsi"] > RSI_OVERHEATED:
        return None
    score, reasons = 0, []
    if ind["ma5"] > ind["ma20"] > ind["ma60"]:
        score += 2
        reasons.append("정배열(5·20·60일선)")
    if ind["close"] > ind["high20_prev"]:
        score += 2
        reasons.append("20일 고점 돌파")
    elif ind["crossed_ma20"]:
        score += 1
        reasons.append("20일선 상향 돌파")
    if ind["volume_ratio"] >= 1.5:
        score += 1
        reasons.append(f"거래량 평균의 {ind['volume_ratio']:.1f}배")
    if 50 <= ind["rsi"] <= 70:
        score += 1
        reasons.append(f"RSI {ind['rsi']:.0f}")
    return {"score": score, "reasons": reasons}


def build_levels(ind: Dict[str, Any]) -> Dict[str, float]:
    """Reference lines from indicators. They are not price forecasts."""
    close, atr = ind["close"], ind["atr"]
    # Nearest line below the close among the 5/20-day averages and the 20-day low.
    below = [value for value in (ind["ma5"], ind["ma20"], ind["low20"]) if value < close]
    support = max(below) if below else close - atr
    resistance = ind["high60"] if ind["high60"] > close * 1.01 else close + 2 * atr
    return {
        "close": close,
        "support": support,
        "resistance": resistance,
        # Always below the support line so the order is stop < support < close < resistance.
        "stop": max(min(close - 2 * atr, support - 0.5 * atr), 0.0),
    }


def select_candidates(
    universe: List[Dict[str, str]], history: Dict[str, pd.DataFrame], top_n: int
) -> List[Dict[str, Any]]:
    picks: List[Dict[str, Any]] = []
    for item in universe:
        ind = compute_indicators(history.get(item["symbol"]))
        if ind is None:
            continue
        scored = score_stock(ind)
        if scored is None or scored["score"] < MIN_SCORE_FILL:
            continue
        picks.append(
            {
                "strong": scored["score"] >= MIN_SCORE,
                "symbol": item["symbol"],
                "name": item["name"],
                "score": scored["score"],
                "reasons": scored["reasons"],
                "volume_ratio": ind["volume_ratio"],
                "levels": build_levels(ind),
            }
        )
    picks.sort(key=lambda p: (-p["score"], -p["volume_ratio"]))
    # 강한 신호 우선, 모자라면 약한 신호로 TOP_N 까지 채운다(점수순 정렬이라 강한 신호가 항상 앞)
    return picks[:top_n]


def _won(value: float) -> str:
    return f"{value:,.0f}"


def format_message(picks: List[Dict[str, Any]], now: datetime, universe_size: int) -> str:
    header = f"📊 기술적 스크리닝 후보 ({now:%m/%d %H:%M} KST, 최근 종가 기준)"
    scope = f"코스피·코스닥 시가총액 1조원 이상 보통주 {universe_size}개 중 조건 점수 상위"
    if not picks:
        return f"{header}\n{scope}\n\n오늘은 조건을 충족한 후보가 없어요.\n\n{DISCLAIMER}"
    blocks = []
    for index, pick in enumerate(picks, 1):
        lv = pick["levels"]
        blocks.append(
            "\n".join(
                [
                    f"{index}. {pick['name']}({pick['symbol']}) · 점수 {pick['score']}/{MAX_SCORE}"
                    + ("" if pick.get("strong", True) else " · 약한 신호(참고)"),
                    f"   조건: {', '.join(pick['reasons'])}",
                    f"   💰 종가 {_won(lv['close'])}",
                    f"   🛡 지지선 {_won(lv['support'])}",
                    f"   🎯 저항선 {_won(lv['resistance'])}",
                    f"   🛑 이탈 기준 {_won(lv['stop'])}",
                ]
            )
        )
    return f"{header}\n{scope}\n\n" + "\n\n".join(blocks) + f"\n\n{DISCLAIMER}"


def main() -> int:
    dry_run = "--dry-run" in sys.argv
    top_n = TOP_N
    if "--top" in sys.argv:
        top_n = int(sys.argv[sys.argv.index("--top") + 1])
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    thread_id = os.getenv("TELEGRAM_MESSAGE_THREAD_ID", "").strip() or None
    if not dry_run and not (token and chat_id):
        print("[screen] missing env: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID", file=sys.stderr)
        return 1

    universe = fetch_universe(UNIVERSE_SIZE)
    if not universe:
        print("[screen] empty universe", file=sys.stderr)
        return 1
    history = fetch_history([item["symbol"] for item in universe])
    if not history:
        print("[screen] no price history", file=sys.stderr)
        return 1

    now = datetime.now(ZoneInfo("Asia/Seoul"))
    picks = select_candidates(universe, history, top_n)
    message = format_message(picks, now, len(history))
    if dry_run:
        print(message)
        return 0
    ok = _brief.send_telegram(token, chat_id, message, thread_id)
    print(f"[screen] {len(picks)} candidate(s), sent: {'ok' if ok else 'failed'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
