"""
Volatility Gate — ATR-based trade filter for the scalper.
Three Musketeers consensus: filter unfavorable volatility regimes.

Monte Carlo evidence (105K 5-min candles):
  - LOW vol regime:  0.6% profitable (worst — insufficient movement for 1% TP)
  - NORMAL vol:      1.5% profitable
  - HIGH vol:       15.3% profitable (best — enough movement to hit TP)
  - Volatility feature: -0.377 PnL correlation (as signal weight)

Two filters:
  1. TOO QUIET: Skip when 5-min ATR < 0.15% of price (can't reach 1% TP)
  2. TOO VOLATILE: Skip when 1h ATR > 2.5× 24h average (whipsaw/SL risk)

Expected impact: filters ~20-30% of trades, removing the lowest-quality setups.
"""

import aiohttp
import logging

logger = logging.getLogger(__name__)

# Thresholds (tuned from Monte Carlo regime analysis)
MIN_ATR_PCT = 0.15       # Minimum 5-min ATR as % of price — below this, TP unreachable
MAX_ATR_RATIO = 2.5      # Max short/long ATR ratio — above this, too erratic


async def check_volatility_gate(symbol: str = "SOLUSDT") -> tuple[bool, dict]:
    """
    Check if current volatility is suitable for scalper entry.

    Returns: (allow_trade, metadata_dict)
      allow_trade: True if vol is acceptable, False to skip
      metadata: atr values, ratio, gate decision for logging
    """
    try:
        async with aiohttp.ClientSession() as session:
            url = "https://api.binance.com/api/v3/klines"
            params = {"symbol": symbol, "interval": "5m", "limit": 300}
            async with session.get(url, params=params,
                                   timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status != 200:
                    return True, {"gate": "pass", "error": f"status_{resp.status}"}
                klines = await resp.json()
    except Exception as e:
        logger.debug("Volatility gate fetch error: %s", e)
        return True, {"gate": "pass", "error": str(e)}

    if len(klines) < 290:
        return True, {"gate": "pass", "error": "insufficient_data"}

    # Calculate true ranges for each candle
    true_ranges = []
    for i in range(1, len(klines)):
        high = float(klines[i][2])
        low = float(klines[i][3])
        prev_close = float(klines[i - 1][4])
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        true_ranges.append(tr)

    current_price = float(klines[-1][4])
    short_atr = sum(true_ranges[-12:]) / 12     # 1-hour ATR (12 × 5min)
    long_atr = sum(true_ranges[-288:]) / 288    # 24-hour ATR (288 × 5min)
    atr_pct = (short_atr / current_price) * 100 if current_price > 0 else 0
    atr_ratio = short_atr / long_atr if long_atr > 0 else 1.0

    meta = {
        "short_atr": round(short_atr, 4),
        "long_atr": round(long_atr, 4),
        "atr_pct": round(atr_pct, 4),
        "atr_ratio": round(atr_ratio, 3),
        "price": round(current_price, 2),
    }

    # Filter 1: Too quiet — not enough movement to hit 1% TP
    if atr_pct < MIN_ATR_PCT:
        meta["gate"] = "too_quiet"
        return False, meta

    # Filter 2: Too erratic — whipsaw risk, likely to hit SL before TP
    if atr_ratio > MAX_ATR_RATIO:
        meta["gate"] = "too_volatile"
        return False, meta

    meta["gate"] = "pass"
    return True, meta
