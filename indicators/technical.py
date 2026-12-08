"""
Technical Analysis Indicator
Data source: CoinGecko (free tier)
Timeframe: short + long

Signals computed:
  - RSI (14-period): overbought/oversold
  - MACD (12/26/9): momentum direction
  - Bollinger Bands (20/2): price position within bands
  - SMA crossover (50/200): trend direction
  - Volume trend: increasing/decreasing on moves

Score: 0.0 (max bearish) → 1.0 (max bullish)
"""

import os
import asyncio
import aiohttp
import numpy as np
from datetime import datetime
from typing import Optional
from dotenv import load_dotenv
from .base import IndicatorResult, neutral_result, clamp

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

COINGECKO_BASE = "https://api.coingecko.com/api/v3"
COINGECKO_API_KEY = os.getenv("COINGECKO_API_KEY", "")

# --- Math helpers ---

def rsi(prices: list[float], period: int = 14) -> Optional[float]:
    if len(prices) < period + 1:
        return None
    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])
    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def ema(prices: list[float], period: int) -> list[float]:
    k = 2 / (period + 1)
    result = [prices[0]]
    for p in prices[1:]:
        result.append(p * k + result[-1] * (1 - k))
    return result


def macd(prices: list[float]):
    if len(prices) < 26:
        return None, None, None
    ema12 = ema(prices, 12)
    ema26 = ema(prices, 26)
    macd_line = [e12 - e26 for e12, e26 in zip(ema12, ema26)]
    signal_line = ema(macd_line[25:], 9)
    histogram = [m - s for m, s in zip(macd_line[25:], signal_line)]
    return macd_line[-1], signal_line[-1], histogram[-1]


def bollinger_position(prices: list[float], period: int = 20, std_dev: float = 2.0) -> Optional[float]:
    """Returns 0.0 (at lower band) to 1.0 (at upper band), 0.5 = at middle."""
    if len(prices) < period:
        return None
    window = prices[-period:]
    mid = np.mean(window)
    std = np.std(window)
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    current = prices[-1]
    if upper == lower:
        return 0.5
    pos = (current - lower) / (upper - lower)
    return clamp(pos)


def sma_crossover_score(prices: list[float]) -> Optional[float]:
    """1.0 if 50 SMA > 200 SMA (bullish), 0.0 if below (bearish)."""
    if len(prices) < 200:
        return None
    sma50 = np.mean(prices[-50:])
    sma200 = np.mean(prices[-200:])
    diff_pct = (sma50 - sma200) / sma200
    # Smooth: >2% above = fully bullish, >2% below = fully bearish
    return clamp(0.5 + (diff_pct / 0.04))


def volume_trend_score(volumes: list[float], prices: list[float], window: int = 7) -> float:
    """Bullish if high volume on up days, bearish if high volume on down days."""
    if len(volumes) < window + 1 or len(prices) < window + 1:
        return 0.5
    up_vol, down_vol = 0.0, 0.0
    for i in range(-window, 0):
        if prices[i] > prices[i - 1]:
            up_vol += volumes[i]
        else:
            down_vol += volumes[i]
    total = up_vol + down_vol
    if total == 0:
        return 0.5
    return clamp(up_vol / total)


# --- API fetch ---

async def fetch_ohlcv(coin_id: str, days: int = 200, session: aiohttp.ClientSession = None) -> dict:
    url = f"{COINGECKO_BASE}/coins/{coin_id}/market_chart"
    params = {"vs_currency": "usd", "days": days, "interval": "daily"}
    headers = {}
    if COINGECKO_API_KEY:
        headers["x-cg-pro-api-key"] = COINGECKO_API_KEY

    close_session = False
    if session is None:
        session = aiohttp.ClientSession()
        close_session = True

    try:
        async with session.get(url, params=params, headers=headers, timeout=aiohttp.ClientTimeout(total=15)) as resp:
            if resp.status == 200:
                return await resp.json()
            return {}
    except Exception:
        return {}
    finally:
        if close_session:
            await session.close()


# --- Main indicator ---

async def fetch(coin_id: str = "solana") -> IndicatorResult:
    NAME = "technical"

    data = await fetch_ohlcv(coin_id, days=200)
    if not data or "prices" not in data:
        return neutral_result(NAME, "both", "CoinGecko fetch failed")

    prices = [p[1] for p in data["prices"]]
    volumes = [v[1] for v in data.get("total_volumes", [])]

    if len(prices) < 30:
        return neutral_result(NAME, "both", "Insufficient price history")

    scores = []
    weights = []
    raw = {}

    # --- RSI ---
    rsi_val = rsi(prices)
    if rsi_val is not None:
        raw["rsi"] = round(rsi_val, 2)
        if rsi_val <= 30:
            rsi_score = clamp(0.85 + (30 - rsi_val) / 30 * 0.15)   # Oversold = bullish
        elif rsi_val >= 70:
            rsi_score = clamp(0.15 - (rsi_val - 70) / 30 * 0.15)   # Overbought = bearish
        else:
            rsi_score = clamp(0.5 + (50 - rsi_val) / 50 * 0.35)    # Linear between extremes
        scores.append(rsi_score)
        weights.append(0.30)

    # --- MACD ---
    macd_val, signal_val, histogram_val = macd(prices)
    if macd_val is not None:
        raw["macd"] = round(macd_val, 4)
        raw["macd_signal"] = round(signal_val, 4)
        raw["macd_histogram"] = round(histogram_val, 4)
        # Positive histogram = bullish momentum
        price_scale = prices[-1] if prices[-1] > 0 else 1
        norm_hist = histogram_val / (price_scale * 0.02)  # Normalize relative to price
        macd_score = clamp(0.5 + norm_hist * 0.4)
        scores.append(macd_score)
        weights.append(0.25)

    # --- Bollinger Bands ---
    bb_pos = bollinger_position(prices)
    if bb_pos is not None:
        raw["bollinger_position"] = round(bb_pos, 3)
        # Near lower band = oversold = bullish; near upper = overbought = bearish
        bb_score = clamp(1.0 - bb_pos)   # Invert: low position in band = bullish
        # Soften extremes — price below band is a buy signal not a crisis
        if bb_pos < 0.1:
            bb_score = 0.80
        elif bb_pos > 0.9:
            bb_score = 0.20
        scores.append(bb_score)
        weights.append(0.20)

    # --- SMA Crossover ---
    sma_score = sma_crossover_score(prices)
    if sma_score is not None:
        raw["sma_50_200_crossover"] = round(sma_score, 3)
        scores.append(sma_score)
        weights.append(0.15)

    # --- Volume Trend ---
    if volumes:
        vol_score = volume_trend_score(volumes, prices)
        raw["volume_trend"] = round(vol_score, 3)
        scores.append(vol_score)
        weights.append(0.10)

    if not scores:
        return neutral_result(NAME, "both", "No technical signals computed")

    # Weighted average
    total_weight = sum(weights)
    final_score = sum(s * w for s, w in zip(scores, weights)) / total_weight
    confidence = min(1.0, len(scores) / 5 * 0.9 + 0.1)

    # Short-term: RSI + MACD + BB dominate (already weighted appropriately)
    # Long-term: SMA crossover dominates — we report "both" and let the engine weight by fund
    raw["price_current"] = round(prices[-1], 4)
    raw["price_7d_change_pct"] = round((prices[-1] - prices[-8]) / prices[-8] * 100, 2) if len(prices) >= 8 else None

    return IndicatorResult(
        name=NAME,
        score=clamp(final_score),
        confidence=confidence,
        timeframe="both",
        raw_data=raw
    )
