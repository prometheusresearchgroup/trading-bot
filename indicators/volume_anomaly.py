"""
Volume Anomaly Indicator
Detects abnormal volume spikes that precede large directional moves.

Volume anomaly was identified as the #1 lead indicator (SNR 19.6) in backtesting.
Replaces the disabled exchange_flows slot.

Data source: Binance spot klines (SOLUSDT, 1h candles, 7 days).

Scoring logic:
  - Compute rolling 168-hour (7-day) mean and std of volume
  - Z-score = (current_volume - mean) / std
  - High volume + bullish candle → bullish (smart money accumulating)
  - High volume + bearish candle → bearish (smart money distributing)
  - Normal volume → neutral
  - Extreme spikes (z > 4) → contrarian (exhaustion / capitulation)
"""

import asyncio
import logging
import statistics
from datetime import datetime

import aiohttp

from .base import IndicatorResult, neutral_result, clamp

logger = logging.getLogger(__name__)

BINANCE_SPOT = "https://api.binance.com"
SYMBOL = "SOLUSDT"


async def _get(session: aiohttp.ClientSession, url: str, params: dict = None):
    try:
        async with session.get(url, params=params,
                               timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status == 200:
                return await resp.json()
            return []
    except Exception:
        return []


async def fetch() -> IndicatorResult:
    """Fetch volume data and compute anomaly score."""
    try:
        async with aiohttp.ClientSession() as session:
            # 168 hourly candles = 7 days
            klines = await _get(session, f"{BINANCE_SPOT}/api/v3/klines", {
                "symbol": SYMBOL,
                "interval": "1h",
                "limit": 168,
            })

        if not klines or len(klines) < 24:
            return neutral_result("volume_anomaly", "both", "Insufficient kline data")

        # Parse volumes and price changes
        volumes = []
        candle_directions = []  # +1 bullish, -1 bearish
        for k in klines:
            vol = float(k[5])         # Quote asset volume (USDT)
            o = float(k[1])           # Open
            c = float(k[4])           # Close
            volumes.append(vol)
            candle_directions.append(1 if c >= o else -1)

        # Current candle (last)
        current_vol = volumes[-1]
        current_dir = candle_directions[-1]

        # Rolling stats (exclude current candle)
        history = volumes[:-1]
        mean_vol = statistics.mean(history)
        std_vol = statistics.stdev(history) if len(history) > 1 else 1.0

        if std_vol < 1.0:
            std_vol = 1.0  # Prevent division by near-zero

        z_score = (current_vol - mean_vol) / std_vol

        # Recent trend: average direction of last 4 candles (including current)
        recent_dirs = candle_directions[-4:]
        trend_bias = sum(recent_dirs) / len(recent_dirs)  # -1 to +1

        # Score computation
        if z_score > 4.0:
            # Extreme spike → contrarian (exhaustion / capitulation)
            if current_dir > 0:
                score = 0.35  # Exhaustion after buying frenzy → mildly bearish
            else:
                score = 0.65  # Capitulation after selling → mildly bullish
            confidence = 0.70
        elif z_score > 2.5:
            # Strong anomaly → directional signal
            if current_dir > 0:
                score = 0.78  # Strong buying volume → bullish
            else:
                score = 0.22  # Strong selling volume → bearish
            confidence = 0.75
        elif z_score > 1.5:
            # Moderate anomaly → weaker directional signal
            if current_dir > 0:
                score = 0.65
            else:
                score = 0.35
            confidence = 0.60
        elif z_score > 0.5:
            # Slight above average — blend with trend
            score = clamp(0.5 + trend_bias * 0.1)
            confidence = 0.40
        else:
            # Normal or below-average volume — no signal
            score = 0.50
            confidence = 0.25

        # Multi-candle confirmation: if last 3 candles all have z > 1.0 in same direction,
        # boost confidence (sustained volume = stronger signal)
        recent_vols = volumes[-3:]
        recent_z = [(v - mean_vol) / std_vol for v in recent_vols]
        recent_dirs_3 = candle_directions[-3:]
        if all(z > 1.0 for z in recent_z) and len(set(recent_dirs_3)) == 1:
            confidence = min(1.0, confidence + 0.15)

        # Percentile rank of current volume
        sorted_vols = sorted(history)
        rank = sum(1 for v in sorted_vols if v <= current_vol) / len(sorted_vols)

        raw_data = {
            "current_volume_usd": round(current_vol, 0),
            "mean_7d_volume_usd": round(mean_vol, 0),
            "z_score": round(z_score, 3),
            "percentile_rank": round(rank, 3),
            "candle_direction": "bullish" if current_dir > 0 else "bearish",
            "trend_bias_4h": round(trend_bias, 2),
            "sustained_volume": all(z > 1.0 for z in recent_z),
        }

        return IndicatorResult(
            name="volume_anomaly",
            score=score,
            confidence=confidence,
            timeframe="both",
            raw_data=raw_data,
        )

    except Exception as e:
        logger.error("volume_anomaly error: %s", e)
        return neutral_result("volume_anomaly", "both", f"Error: {str(e)[:80]}")
