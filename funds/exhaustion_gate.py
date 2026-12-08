"""
Exhaustion Gate — Block entries after moves are already extended.

Prevents entering LONG near tops and SHORT near bottoms by checking
how far price has already moved in the signal direction.

Uses Binance spot 1h klines for 12h and 4h lookback windows:
  - LONG blocked if price up >4% from 12h low or >2.5% from 4h low
  - SHORT blocked if price down >4% from 12h high or >2.5% from 4h high

Thresholds configurable via strategy_scalper.json "exhaustion_gate" block.
"""

import aiohttp
import logging

logger = logging.getLogger(__name__)

BINANCE_SPOT = "https://api.binance.com"
DEFAULT_12H_THRESHOLD_PCT = 4.0
DEFAULT_4H_THRESHOLD_PCT = 2.5


async def check_exhaustion_gate(
    direction: str,
    current_price: float,
    symbol: str = "SOLUSDT",
    threshold_12h_pct: float = DEFAULT_12H_THRESHOLD_PCT,
    threshold_4h_pct: float = DEFAULT_4H_THRESHOLD_PCT,
) -> tuple[bool, dict]:
    """
    Check if the move in the signal direction is already extended.

    Returns: (allow_trade, metadata_dict)
      allow_trade: True if entry is allowed, False if exhausted
      metadata: range metrics for logging
    """
    try:
        async with aiohttp.ClientSession() as session:
            url = f"{BINANCE_SPOT}/api/v3/klines"
            params = {"symbol": symbol, "interval": "1h", "limit": 13}
            async with session.get(url, params=params,
                                   timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status != 200:
                    return True, {"gate": "pass", "error": f"status_{resp.status}"}
                klines = await resp.json()
    except Exception as e:
        logger.debug("Exhaustion gate fetch error: %s", e)
        return True, {"gate": "pass", "error": str(e)}

    if not klines or len(klines) < 5:
        return True, {"gate": "pass", "error": "insufficient_data"}

    highs = [float(k[2]) for k in klines]
    lows = [float(k[3]) for k in klines]

    # 12h window: all candles
    high_12h = max(highs)
    low_12h = min(lows)

    # 4h window: last 4 candles
    high_4h = max(highs[-4:])
    low_4h = min(lows[-4:])

    pct_from_low_12h = ((current_price - low_12h) / low_12h * 100) if low_12h > 0 else 0
    pct_from_high_12h = ((high_12h - current_price) / high_12h * 100) if high_12h > 0 else 0
    pct_from_low_4h = ((current_price - low_4h) / low_4h * 100) if low_4h > 0 else 0
    pct_from_high_4h = ((high_4h - current_price) / high_4h * 100) if high_4h > 0 else 0

    meta = {
        "high_12h": round(high_12h, 2),
        "low_12h": round(low_12h, 2),
        "high_4h": round(high_4h, 2),
        "low_4h": round(low_4h, 2),
        "pct_from_low_12h": round(pct_from_low_12h, 2),
        "pct_from_high_12h": round(pct_from_high_12h, 2),
        "pct_from_low_4h": round(pct_from_low_4h, 2),
        "pct_from_high_4h": round(pct_from_high_4h, 2),
        "price": round(current_price, 2),
        "direction": direction,
    }

    if direction == "long":
        if pct_from_low_12h > threshold_12h_pct:
            meta["gate"] = "exhausted_12h"
            meta["reason"] = (f"Price up {pct_from_low_12h:.1f}% from 12h low "
                              f"${low_12h:.2f} (threshold {threshold_12h_pct}%)")
            return False, meta
        if pct_from_low_4h > threshold_4h_pct:
            meta["gate"] = "exhausted_4h"
            meta["reason"] = (f"Price up {pct_from_low_4h:.1f}% from 4h low "
                              f"${low_4h:.2f} (threshold {threshold_4h_pct}%)")
            return False, meta

    elif direction == "short":
        if pct_from_high_12h > threshold_12h_pct:
            meta["gate"] = "exhausted_12h"
            meta["reason"] = (f"Price down {pct_from_high_12h:.1f}% from 12h high "
                              f"${high_12h:.2f} (threshold {threshold_12h_pct}%)")
            return False, meta
        if pct_from_high_4h > threshold_4h_pct:
            meta["gate"] = "exhausted_4h"
            meta["reason"] = (f"Price down {pct_from_high_4h:.1f}% from 4h high "
                              f"${high_4h:.2f} (threshold {threshold_4h_pct}%)")
            return False, meta

    meta["gate"] = "pass"
    return True, meta
