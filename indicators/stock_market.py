"""
Stock Market Indicator
Data source: Yahoo Finance via yfinance (free)
Timeframe: long

Signals computed:
  - S&P 500 (SPY) trend — risk-on / risk-off
  - VIX level — fear gauge (high VIX = fear = often crypto sell-off)
  - Gold (GLD) vs SPY divergence — flight-to-safety signal
  - 20-day vs 50-day SPY trend

Crypto correlation with equities is high during risk-off events.
Rising VIX > 20 historically precedes crypto drawdowns.
VIX > 30 can signal capitulation bottom (contrarian bullish).
"""

import asyncio
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf
from .base import IndicatorResult, neutral_result, clamp


def fetch_ticker_closes(ticker: str, period: str = "3mo") -> list[float]:
    try:
        data = yf.download(ticker, period=period, progress=False, auto_adjust=True)
        if data.empty:
            return []
        # yfinance 1.x uses multi-level columns; squeeze reduces to Series for single ticker
        closes = data["Close"].squeeze()
        return closes.dropna().tolist()
    except Exception:
        return []


def trend_score(prices: list[float], short_window: int = 20, long_window: int = 50) -> float:
    """Score based on short MA vs long MA direction."""
    if len(prices) < long_window:
        return 0.5
    short_ma = np.mean(prices[-short_window:])
    long_ma = np.mean(prices[-long_window:])
    diff_pct = (short_ma - long_ma) / long_ma
    return clamp(0.5 + diff_pct * 10)   # ±5% moves the score 0→1


def score_vix(vix_level: float) -> float:
    """
    VIX interpretation for crypto:
    < 15: Very low fear, risk-on = bullish crypto
    15-20: Normal, neutral
    20-28: Elevated fear, caution
    28-35: High fear, likely crypto selling
    > 35: Extreme fear / capitulation = contrarian bullish (buy zone historically)
    """
    if vix_level < 15:
        return 0.75
    elif vix_level < 20:
        return 0.60
    elif vix_level < 28:
        return 0.45
    elif vix_level < 35:
        return 0.25
    else:
        # Extreme fear — often a bottom signal
        return 0.65


async def fetch() -> IndicatorResult:
    NAME = "stock_market"
    raw = {}
    scores = []
    weights = []

    loop = asyncio.get_running_loop()

    # Run yfinance calls in thread pool (yfinance is synchronous)
    spy_closes = await loop.run_in_executor(None, fetch_ticker_closes, "SPY", "3mo")
    vix_closes = await loop.run_in_executor(None, fetch_ticker_closes, "^VIX", "1mo")
    gld_closes = await loop.run_in_executor(None, fetch_ticker_closes, "GLD", "1mo")

    # --- S&P 500 Trend ---
    if len(spy_closes) >= 50:
        spy_score = trend_score(spy_closes)
        raw["spy_price"] = round(spy_closes[-1], 2)
        raw["spy_20d_change_pct"] = round((spy_closes[-1] - spy_closes[-21]) / spy_closes[-21] * 100, 2)
        raw["spy_trend_score"] = round(spy_score, 3)
        scores.append(spy_score)
        weights.append(0.40)

    # --- VIX ---
    if vix_closes:
        vix_now = vix_closes[-1]
        vix_score = score_vix(vix_now)
        raw["vix_level"] = round(vix_now, 2)
        raw["vix_score"] = round(vix_score, 3)
        scores.append(vix_score)
        weights.append(0.40)

    # --- Gold vs SPY divergence ---
    # If gold rising and SPY falling = flight to safety = risk-off = bearish crypto
    if gld_closes and len(gld_closes) >= 10 and len(spy_closes) >= 10:
        gld_change = (gld_closes[-1] - gld_closes[-10]) / gld_closes[-10]
        spy_change = (spy_closes[-1] - spy_closes[-10]) / spy_closes[-10]
        divergence = spy_change - gld_change  # Positive = risk-on, negative = risk-off
        safety_score = clamp(0.5 + divergence * 5)
        raw["gld_spy_divergence"] = round(divergence, 4)
        raw["safety_score"] = round(safety_score, 3)
        scores.append(safety_score)
        weights.append(0.20)

    if not scores:
        return neutral_result(NAME, "long", "Yahoo Finance fetch failed")

    total_weight = sum(weights)
    final_score = sum(s * w for s, w in zip(scores, weights)) / total_weight
    confidence = min(1.0, len(scores) / 3 * 0.85 + 0.1)

    return IndicatorResult(
        name=NAME,
        score=clamp(final_score),
        confidence=confidence,
        timeframe="long",
        raw_data=raw
    )
