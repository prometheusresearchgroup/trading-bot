"""
QQQ / Nasdaq-100 Indicator
Data source: Yahoo Finance via yfinance (free)
Timeframe: short + long

QQQ tracks the Nasdaq-100 (top 100 non-financial NASDAQ stocks).
Crypto, especially SOL and ETH, correlates strongly with tech sentiment.
When QQQ trends strongly, risk appetite for crypto typically follows.

Signals computed:
  - QQQ 5/20/50 day trend strength
  - Momentum: Rate of change (ROC)
  - Relative strength vs SPY (QQQ outperforming = tech risk-on = crypto bullish)
"""

import asyncio
import numpy as np
import yfinance as yf
from .base import IndicatorResult, neutral_result, clamp


def fetch_closes(ticker: str, period: str) -> list[float]:
    try:
        data = yf.download(ticker, period=period, progress=False, auto_adjust=True)
        if data.empty:
            return []
        # yfinance 1.x uses multi-level columns; squeeze reduces to Series for single ticker
        return data["Close"].squeeze().dropna().tolist()
    except Exception:
        return []


def rate_of_change(prices: list[float], period: int) -> float:
    """ROC = (current - n periods ago) / n periods ago * 100"""
    if len(prices) <= period:
        return 0.0
    return (prices[-1] - prices[-period - 1]) / prices[-period - 1] * 100


def ma_stack_score(prices: list[float]) -> float:
    """
    Bullish stack: price > 5MA > 20MA > 50MA → 1.0
    Bearish stack: price < 5MA < 20MA < 50MA → 0.0
    """
    if len(prices) < 50:
        return 0.5
    ma5 = np.mean(prices[-5:])
    ma20 = np.mean(prices[-20:])
    ma50 = np.mean(prices[-50:])
    current = prices[-1]

    bull_conditions = [
        current > ma5,
        ma5 > ma20,
        ma20 > ma50,
    ]
    bear_conditions = [
        current < ma5,
        ma5 < ma20,
        ma20 < ma50,
    ]

    bull_count = sum(bull_conditions)
    bear_count = sum(bear_conditions)

    if bull_count == 3:
        return 0.85
    elif bull_count == 2:
        return 0.65
    elif bear_count == 3:
        return 0.15
    elif bear_count == 2:
        return 0.35
    else:
        return 0.50


async def fetch() -> IndicatorResult:
    NAME = "qqq"
    raw = {}
    scores = []
    weights = []

    loop = asyncio.get_running_loop()

    qqq_closes = await loop.run_in_executor(None, fetch_closes, "QQQ", "3mo")
    spy_closes = await loop.run_in_executor(None, fetch_closes, "SPY", "1mo")

    if not qqq_closes or len(qqq_closes) < 20:
        return neutral_result(NAME, "both", "QQQ data unavailable")

    raw["qqq_price"] = round(qqq_closes[-1], 2)

    # --- MA Stack ---
    stack = ma_stack_score(qqq_closes)
    raw["qqq_ma_stack_score"] = round(stack, 3)
    scores.append(stack)
    weights.append(0.40)

    # --- Short-term ROC (5-day momentum) ---
    roc5 = rate_of_change(qqq_closes, 5)
    raw["qqq_roc_5d_pct"] = round(roc5, 3)
    roc5_score = clamp(0.5 + roc5 / 10)   # ±5% → full range
    scores.append(roc5_score)
    weights.append(0.30)

    # --- QQQ vs SPY relative strength ---
    if spy_closes and len(spy_closes) >= 10 and len(qqq_closes) >= 10:
        qqq_change = (qqq_closes[-1] - qqq_closes[-10]) / qqq_closes[-10]
        spy_change = (spy_closes[-1] - spy_closes[-10]) / spy_closes[-10]
        rs = qqq_change - spy_change  # Positive = QQQ outperforming
        rs_score = clamp(0.5 + rs * 10)
        raw["qqq_vs_spy_rs_10d"] = round(rs, 4)
        scores.append(rs_score)
        weights.append(0.30)

    # --- 20-day trend ---
    if len(qqq_closes) >= 20:
        roc20 = rate_of_change(qqq_closes, 20)
        raw["qqq_roc_20d_pct"] = round(roc20, 3)

    total_weight = sum(weights)
    final_score = sum(s * w for s, w in zip(scores, weights)) / total_weight
    confidence = min(1.0, len(scores) / 3 * 0.85 + 0.1)

    return IndicatorResult(
        name=NAME,
        score=clamp(final_score),
        confidence=confidence,
        timeframe="both",
        raw_data=raw
    )
