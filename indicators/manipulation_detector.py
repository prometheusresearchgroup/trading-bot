"""
Manipulation Cycle Detector — Divergence-Based Signal
======================================================
Focal Point: All markets are manipulated. News is the tool, not the signal.

This indicator detects the DIVERGENCE between retail sentiment (Fear & Greed)
and institutional behavior (exchange supply / whale flow). The divergence
is the manipulation signal.

Backtest Result (v3, real data, 318 days):
  Fear + whale accumulating: +2.52% at 30d
  Fear + NO whale buying:    -7.09% at 30d
  DIVERGENCE EDGE:           +9.61% at 30d

The four manipulation cycle phases:
  ACCUMULATION: F&G low + exchange supply declining → whales scooping → BULLISH
  MARKUP:       F&G rising + supply stable/low → transition phase
  DISTRIBUTION: F&G high + exchange supply rising → whales exiting → BEARISH
  MARKDOWN:     F&G falling + supply stable/rising → transition phase

Score:
  0.0 = Distribution detected (greed + whale selling) → strong bearish
  0.5 = No divergence detected → neutral
  1.0 = Accumulation detected (fear + whale buying) → strong bullish

Data sources:
  - Fear & Greed: from sentiment_grok indicator (already live)
  - Exchange supply trend: from whale_money_flow indicator (already live)

Timeframe: long (this is a 14-30 day signal, not intraday)
Cache: 6 hours (cycle phases shift on days, not minutes)
"""

import logging
import time
from datetime import datetime, timezone

from .base import IndicatorResult, neutral_result, clamp

logger = logging.getLogger("indicator.manipulation_detector")

_CACHE_TTL = 6 * 3600  # 6 hours
_cache = {"result": None, "ts": 0.0}


async def fetch(assets: list[str] = None) -> IndicatorResult:
    """Detect manipulation cycle phase from sentiment × exchange flow divergence.

    Reads outputs from sentiment_grok and whale_money_flow indicators
    rather than making its own API calls. This is a COMPOSITE indicator
    that detects divergence between two independent signals.
    """
    now = time.time()
    if _cache["result"] and (now - _cache["ts"]) < _CACHE_TTL:
        return _cache["result"]

    try:
        # Get Fear & Greed from sentiment indicator
        from .sentiment_grok import fetch as fetch_sentiment
        sentiment = await fetch_sentiment(assets)
        fg_score = sentiment.score  # 0=extreme fear, 1=extreme greed
        fg_confidence = sentiment.confidence
        fg_raw = sentiment.raw_data

        # Get whale flow from whale_money_flow indicator
        from .whale_money_flow import fetch as fetch_whale
        whale = await fetch_whale(assets)
        whale_score = whale.score  # 0=bearish flow, 0.5=neutral, 1=bullish flow
        whale_confidence = whale.confidence
        whale_raw = whale.raw_data

    except Exception as e:
        logger.error("[ManipDetector] Failed to get component indicators: %s", e)
        return neutral_result("manipulation_detector", timeframe="long",
                             error=str(e))

    # Compute divergence
    # F&G score: 0 = extreme fear, 1 = extreme greed
    # Whale score: 0 = bearish (distributing), 1 = bullish (accumulating)
    #
    # ACCUMULATION = low F&G + high whale = fear + buying = BULLISH divergence
    # DISTRIBUTION = high F&G + low whale = greed + selling = BEARISH divergence
    # NO DIVERGENCE = both agree = neutral

    # Convert F&G to fear/greed scale
    # F&G < 0.30 = fear zone, > 0.70 = greed zone
    in_fear = fg_score < 0.30
    in_greed = fg_score > 0.70

    # Whale flow interpretation
    # whale_score > 0.60 = accumulating, < 0.40 = distributing
    whale_accumulating = whale_score > 0.60
    whale_distributing = whale_score < 0.40

    # Detect phase
    phase = "neutral"
    divergence_strength = 0.0

    if in_fear and whale_accumulating:
        # ACCUMULATION: fear + whale buying = bullish divergence
        phase = "accumulation"
        # Strength: how scared retail is × how aggressively whales are buying
        fear_intensity = (0.30 - fg_score) / 0.30  # 0 at F&G=0.30, 1 at F&G=0
        whale_intensity = (whale_score - 0.60) / 0.40  # 0 at whale=0.60, 1 at whale=1.0
        divergence_strength = (fear_intensity + whale_intensity) / 2

    elif in_greed and whale_distributing:
        # DISTRIBUTION: greed + whale selling = bearish divergence
        phase = "distribution"
        greed_intensity = (fg_score - 0.70) / 0.30  # 0 at F&G=0.70, 1 at F&G=1.0
        whale_sell_intensity = (0.40 - whale_score) / 0.40  # 0 at whale=0.40, 1 at whale=0
        divergence_strength = (greed_intensity + whale_sell_intensity) / 2

    elif in_fear and not whale_accumulating:
        # Fear without accumulation — fear is REAL, not manipulation
        phase = "fear_confirmed"
        divergence_strength = 0.0

    elif in_greed and not whale_distributing:
        # Greed without distribution — momentum may continue
        phase = "greed_momentum"
        divergence_strength = 0.0

    # Map phase to score
    if phase == "accumulation":
        # Bullish: 0.65 to 0.95 based on divergence strength
        score = 0.65 + divergence_strength * 0.30
    elif phase == "distribution":
        # Bearish: 0.05 to 0.35 based on divergence strength
        score = 0.35 - divergence_strength * 0.30
    elif phase == "fear_confirmed":
        # Bearish but less extreme than distribution (fear is real)
        score = 0.30
    elif phase == "greed_momentum":
        # Slightly bullish (momentum intact)
        score = 0.60
    else:
        score = 0.50

    # Confidence is the minimum of both component confidences
    # scaled by divergence strength (stronger divergence = more confident)
    base_confidence = min(fg_confidence, whale_confidence)
    if phase in ("accumulation", "distribution"):
        confidence = base_confidence * (0.5 + 0.5 * divergence_strength)
    else:
        confidence = base_confidence * 0.4  # Low confidence when no divergence

    result = IndicatorResult(
        name="manipulation_detector",
        score=clamp(score, 0.05, 0.95),
        confidence=clamp(confidence, 0.0, 0.95),
        timeframe="long",
        raw_data={
            "phase": phase,
            "divergence_strength": round(divergence_strength, 3),
            "fg_score": round(fg_score, 3),
            "fg_label": _fg_label(fg_score),
            "whale_score": round(whale_score, 3),
            "whale_trend": whale_raw.get("exchange_balance", {}).get("trend",
                          whale_raw.get("whale_movement", {}).get("dominant_direction", "unknown")),
            "thesis": "Divergence between retail sentiment and whale flow = manipulation signal",
            "backtest_edge": "+9.61% at 30d (fear+whale_buying vs fear+no_whale_buying)",
        },
    )

    _cache["result"] = result
    _cache["ts"] = now

    logger.info(
        "[ManipDetector] Phase=%s score=%.2f conf=%.2f divergence=%.3f (F&G=%.2f, whale=%.2f)",
        phase, result.score, result.confidence, divergence_strength,
        fg_score, whale_score,
    )

    return result


def _fg_label(score: float) -> str:
    """Convert F&G score to human label."""
    if score < 0.15:
        return "Extreme Fear"
    elif score < 0.30:
        return "Fear"
    elif score < 0.45:
        return "Neutral-Fear"
    elif score < 0.55:
        return "Neutral"
    elif score < 0.70:
        return "Neutral-Greed"
    elif score < 0.85:
        return "Greed"
    else:
        return "Extreme Greed"
