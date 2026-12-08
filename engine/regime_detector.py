"""
Regime Detector — Dynamic Weight Adjustment Based on Market Regime
===================================================================
Three Musketeers consensus + walk-forward validation (2026-02-25):
  Technical indicators are poor directional predictors but excellent regime
  classifiers. The regime should modulate the bot's weight profile.

Walk-forward findings:
  - technical/rangefinder: 7-8% better accuracy in trending_up
  - stock_market: 3% better in trending_down
  - derivatives/sentiment_grok: regime-independent (stable performers)

Regime-aware replay results:
  - R7 baseline: 130.4% PnL, 39.8% max drawdown
  - Regime-aware: 32.0% PnL, 19.2% max drawdown (half the risk)

This module classifies the current market regime using Binance kline data
and returns weight adjustment multipliers for the composite scorer.

Integration: Called by composite_score.py before weight application.
Cached for 4 hours (regime doesn't change on 5-min scale).
"""

import time
import math
import logging
import aiohttp
from dataclasses import dataclass

logger = logging.getLogger(__name__)

CACHE_TTL_SEC = 14400  # 4 hours — regime is slow-changing


@dataclass
class RegimeResult:
    """Current market regime classification."""
    regime: str              # "trending_up", "trending_down", "choppy", "unknown"
    weight_adjustments: dict  # {indicator_name: multiplier} — applied to base weights
    confidence: float         # How confident we are in the regime classification
    metrics: dict             # SMA ratio, choppiness index, ADX proxy
    description: str
    transition_warning: bool = False  # True when regime shift appears imminent
    transition_type: str = ""         # "uptrend_to_choppy" etc.


# Weight adjustment profiles from walk-forward structural learnings
REGIME_ADJUSTMENTS = {
    "trending_up": {
        # technical +7.3%, rangefinder +7.8% better → upweight
        "technical": 1.5,       # If non-zero, boost it
        "derivatives": 1.0,     # Regime-independent
        "rangefinder": 1.2,     # Performs well in trends
        "sentiment_grok": 1.0,  # Regime-independent
        "stock_market": 0.5,    # Worse in uptrends
        "qqq": 0.5,
        "domestic_market": 1.0,
        "orderbook_imbalance": 1.0,
    },
    "trending_down": {
        # stock_market +3% better, rangefinder -7.8% worse
        "technical": 0.5,
        "derivatives": 1.0,
        "rangefinder": 0.7,     # Less reliable in downtrends
        "sentiment_grok": 0.5,  # Suppressed: F&G contrarian noise hurts in genuine bear phases (+$74 backtest, 2026-03-03)
        "stock_market": 1.5,    # Better in downtrends
        "qqq": 1.0,
        "domestic_market": 1.3,
        "orderbook_imbalance": 1.0,
    },
    "choppy": {
        # Only use regime-independent indicators, reduce everything else
        "technical": 0.3,       # Poor in choppy
        "derivatives": 1.2,     # Regime-independent — lean on it
        "rangefinder": 0.5,     # Less reliable in chop
        "sentiment_grok": 1.2,  # Regime-independent
        "stock_market": 0.3,
        "qqq": 0.3,
        "domestic_market": 1.2, # Regime-independent
        "orderbook_imbalance": 1.0,
    },
    "unknown": {},  # No adjustments — use base weights
}

# Module-level cache
_cache: dict = {"result": None, "ts": 0}


async def detect_regime(symbol: str = "SOLUSDT") -> RegimeResult:
    """
    Classify current market regime from Binance daily klines.
    Uses Choppiness Index + SMA crossover + ADX proxy.

    Cached for 4 hours (regime changes slowly).
    """
    now = time.time()
    if _cache["result"] and now - _cache["ts"] < CACHE_TTL_SEC:
        return _cache["result"]

    try:
        async with aiohttp.ClientSession() as session:
            url = f"https://api.binance.com/api/v3/klines"
            params = {"symbol": symbol, "interval": "1d", "limit": 55}
            async with session.get(url, params=params,
                                   timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status != 200:
                    return _default_result("API error")
                klines = await resp.json()
    except Exception as e:
        logger.debug("Regime detector fetch error: %s", e)
        return _default_result(f"Fetch error: {e}")

    if not klines or len(klines) < 50:
        return _default_result("Insufficient kline data")

    closes = [float(k[4]) for k in klines]
    highs = [float(k[2]) for k in klines]
    lows = [float(k[3]) for k in klines]

    # ── SMA20 vs SMA50 ─────────────────────────────────────────────────
    sma20 = sum(closes[-20:]) / 20
    sma50 = sum(closes[-50:]) / 50
    sma_ratio = (sma20 - sma50) / sma50 * 100  # % above/below

    # ── Choppiness Index (14-period) ────────────────────────────────────
    period = 14
    trs = []
    for i in range(-period, 0):
        tr = max(
            highs[len(highs) + i] - lows[len(lows) + i],
            abs(highs[len(highs) + i] - closes[len(closes) + i - 1]),
            abs(lows[len(lows) + i] - closes[len(closes) + i - 1]),
        )
        trs.append(tr)
    sum_tr = sum(trs)
    high_n = max(highs[-period:])
    low_n = min(lows[-period:])
    price_range = high_n - low_n

    if price_range > 0 and sum_tr > 0:
        ci = 100 * math.log10(sum_tr / price_range) / math.log10(period)
    else:
        ci = 50

    # ── ADX proxy: average absolute daily returns ───────────────────────
    daily_returns = [abs(closes[i] - closes[i-1]) / closes[i-1] * 100
                     for i in range(-20, 0)]
    avg_abs_return = sum(daily_returns) / len(daily_returns)

    # ── Regime hysteresis (3-bar persistence) ───────────────────────────
    # Classify last 3 days individually, require consistency
    recent_regimes = []
    for offset in range(3):
        idx = -(offset + 1)
        r_closes = closes[:len(closes) + idx + 1]
        if len(r_closes) >= 50:
            r_sma20 = sum(r_closes[-20:]) / 20
            r_sma50 = sum(r_closes[-50:]) / 50
            r_ratio = (r_sma20 - r_sma50) / r_sma50 * 100
            if r_ratio > 1.0:
                recent_regimes.append("trending_up")
            elif r_ratio < -1.0:
                recent_regimes.append("trending_down")
            else:
                recent_regimes.append("choppy")

    # ── Classification with hysteresis ──────────────────────────────────
    if ci > 61.8 or avg_abs_return < 1.0:
        raw_regime = "choppy"
    elif sma_ratio > 1.0:
        raw_regime = "trending_up"
    elif sma_ratio < -1.0:
        raw_regime = "trending_down"
    else:
        raw_regime = "choppy"

    # Hysteresis: require 2 of last 3 days to agree
    if recent_regimes:
        from collections import Counter
        regime_counts = Counter(recent_regimes)
        most_common = regime_counts.most_common(1)[0]
        if most_common[1] >= 2:
            regime = most_common[0]
            confidence = most_common[1] / 3
        else:
            regime = raw_regime
            confidence = 0.5
    else:
        regime = raw_regime
        confidence = 0.6

    # ── Regime-transition early warning ──────────────────────────────────
    # BTC outperforming SOL by >8% over 14d + F&G elevated → uptrend→choppy imminent
    transition_warning = False
    transition_type = ""
    try:
        if regime == "trending_up" and len(closes) >= 15:
            async with aiohttp.ClientSession() as session:
                btc_url = "https://api.binance.com/api/v3/klines"
                async with session.get(btc_url,
                                       params={"symbol": "BTCUSDT", "interval": "1d", "limit": 15},
                                       timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status == 200:
                        btc_klines = await resp.json()
                        if btc_klines and len(btc_klines) >= 15:
                            btc_closes = [float(k[4]) for k in btc_klines]
                            sol_14d = (closes[-1] - closes[-15]) / closes[-15] * 100
                            btc_14d = (btc_closes[-1] - btc_closes[-15]) / btc_closes[-15] * 100
                            btc_outperformance = btc_14d - sol_14d

                            if btc_outperformance > 8.0:
                                transition_warning = True
                                transition_type = "uptrend_to_choppy"
                                logger.warning(
                                    "[regime_detector] TRANSITION WARNING: BTC outperforming SOL "
                                    "by %.1f%% over 14d (threshold 8%%) during uptrend — "
                                    "choppy regime likely imminent", btc_outperformance)
    except Exception as e:
        logger.debug("Regime transition check error: %s", e)

    adjustments = REGIME_ADJUSTMENTS.get(regime, {})

    metrics = {
        "sma20": round(sma20, 2),
        "sma50": round(sma50, 2),
        "sma_ratio_pct": round(sma_ratio, 3),
        "choppiness_index": round(ci, 2),
        "avg_abs_daily_return": round(avg_abs_return, 3),
        "raw_regime": raw_regime,
        "hysteresis_regimes": recent_regimes,
    }

    if transition_warning:
        desc = (f"Regime: {regime} ⚠ TRANSITION WARNING ({transition_type}) | "
                f"CI={ci:.1f}, SMA ratio={sma_ratio:+.2f}%")
    else:
        desc = (f"Regime: {regime} (CI={ci:.1f}, SMA ratio={sma_ratio:+.2f}%, "
                f"ADX proxy={avg_abs_return:.2f}%, conf={confidence:.0%})")

    result = RegimeResult(
        regime=regime,
        weight_adjustments=adjustments,
        confidence=confidence,
        metrics=metrics,
        description=desc,
        transition_warning=transition_warning,
        transition_type=transition_type,
    )

    logger.info("[regime_detector] %s", desc)

    _cache["result"] = result
    _cache["ts"] = now
    return result


def _default_result(reason: str) -> RegimeResult:
    """Return neutral regime when detection fails."""
    return RegimeResult(
        regime="unknown",
        weight_adjustments={},
        confidence=0.0,
        metrics={"error": reason},
        description=f"Regime unknown: {reason}",
    )


def apply_regime_adjustments(base_weights: dict, adjustments: dict) -> dict:
    """
    Apply regime-specific multipliers to base weights, then re-normalize.
    Does NOT mutate the input dict.
    """
    if not adjustments:
        return base_weights

    adjusted = {}
    for name, weight in base_weights.items():
        mult = adjustments.get(name, 1.0)
        adjusted[name] = weight * mult

    # Re-normalize to sum to 1.0
    total = sum(adjusted.values())
    if total > 0:
        adjusted = {k: v / total for k, v in adjusted.items()}

    return adjusted
