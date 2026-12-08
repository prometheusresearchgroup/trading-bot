"""
Order Book Imbalance Indicator
Data source: Binance Spot API (free, no key required)
Timeframe: short (scalper)

Signals:
  - Bid/ask depth imbalance at 5-level and 20-level depth
  - Large trade detection (3x average volume = sweep)
  - Spread analysis for liquidity quality

Bullish: bid depth > ask depth → buying pressure (support below)
Bearish: ask depth > bid depth → selling pressure (resistance above)

Three Musketeers consensus: microstructural signals provide real-time
supply/demand insight not captured by traditional indicators.
"""

import aiohttp
import asyncio
import logging
from .base import IndicatorResult, neutral_result, clamp

logger = logging.getLogger(__name__)

BINANCE_SPOT = "https://api.binance.com"


async def _get(session: aiohttp.ClientSession, url: str, params: dict = None):
    try:
        async with session.get(url, params=params,
                               timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status == 200:
                return await resp.json()
            return {}
    except Exception:
        return {}


async def fetch(symbol: str = "SOLUSDT") -> IndicatorResult:
    NAME = "orderbook_imbalance"
    raw = {}

    async with aiohttp.ClientSession() as session:
        # Fetch order book depth and recent trades concurrently
        depth_task = _get(session, f"{BINANCE_SPOT}/api/v3/depth",
                          {"symbol": symbol, "limit": 100})
        trades_task = _get(session, f"{BINANCE_SPOT}/api/v3/trades",
                           {"symbol": symbol, "limit": 500})

        depth, trades = await asyncio.gather(depth_task, trades_task)

    if not depth or not depth.get("bids") or not depth.get("asks"):
        return neutral_result(NAME, "short", "Order book fetch failed")

    bids = [(float(p), float(q)) for p, q in depth["bids"]]
    asks = [(float(p), float(q)) for p, q in depth["asks"]]

    # --- OBI at multiple depth levels ---

    # Top 5 levels (immediate pressure — market makers)
    bid_depth_5 = sum(q for _, q in bids[:5])
    ask_depth_5 = sum(q for _, q in asks[:5])
    total_5 = bid_depth_5 + ask_depth_5
    obi_5 = (bid_depth_5 - ask_depth_5) / total_5 if total_5 > 0 else 0

    # Top 20 levels (broader support/resistance)
    bid_depth_20 = sum(q for _, q in bids[:20])
    ask_depth_20 = sum(q for _, q in asks[:20])
    total_20 = bid_depth_20 + ask_depth_20
    obi_20 = (bid_depth_20 - ask_depth_20) / total_20 if total_20 > 0 else 0

    raw["obi_5"] = round(obi_5, 4)
    raw["obi_20"] = round(obi_20, 4)
    raw["bid_depth_5_sol"] = round(bid_depth_5, 1)
    raw["ask_depth_5_sol"] = round(ask_depth_5, 1)
    raw["bid_depth_20_sol"] = round(bid_depth_20, 1)
    raw["ask_depth_20_sol"] = round(ask_depth_20, 1)

    # --- Large trade / sweep detection ---
    large_buy_vol = 0.0
    large_sell_vol = 0.0
    large_imbalance = 0.0

    if trades and isinstance(trades, list) and len(trades) > 10:
        volumes = [float(t.get("qty", 0)) for t in trades]
        avg_vol = sum(volumes) / len(volumes) if volumes else 1.0
        threshold = avg_vol * 3  # 3x average = sweep/large trade

        for t in trades:
            qty = float(t.get("qty", 0))
            if qty >= threshold:
                # isBuyerMaker=True means the taker was selling (hitting bids)
                # isBuyerMaker=False means the taker was buying (lifting asks)
                if t.get("isBuyerMaker", False):
                    large_sell_vol += qty
                else:
                    large_buy_vol += qty

        large_total = large_buy_vol + large_sell_vol
        if large_total > 0:
            large_imbalance = (large_buy_vol - large_sell_vol) / large_total

    raw["large_buy_vol_sol"] = round(large_buy_vol, 1)
    raw["large_sell_vol_sol"] = round(large_sell_vol, 1)
    raw["large_imbalance"] = round(large_imbalance, 4)

    # --- Spread analysis ---
    best_bid = bids[0][0] if bids else 0
    best_ask = asks[0][0] if asks else 0
    mid_price = (best_bid + best_ask) / 2 if (best_bid + best_ask) > 0 else 1
    spread_pct = (best_ask - best_bid) / mid_price * 100
    raw["spread_pct"] = round(spread_pct, 5)
    raw["mid_price"] = round(mid_price, 4)

    # --- Composite score ---
    # Scale OBI from (-1, +1) to (0, 1): score = 0.5 + obi * scaling
    obi_score_5 = clamp(0.5 + obi_5 * 2.0)    # ±0.25 OBI → full range
    obi_score_20 = clamp(0.5 + obi_20 * 1.5)   # Broader, damped
    large_score = clamp(0.5 + large_imbalance * 1.5)

    # Weighted: 40% immediate + 30% broader + 30% sweeps
    final_score = obi_score_5 * 0.40 + obi_score_20 * 0.30 + large_score * 0.30

    # Confidence: based on depth and spread quality
    if spread_pct < 0.02 and total_5 > 100:
        confidence = 0.80
    elif spread_pct < 0.05 and total_5 > 50:
        confidence = 0.65
    elif total_5 > 20:
        confidence = 0.50
    else:
        confidence = 0.30

    raw["score_breakdown"] = {
        "obi_5_score": round(obi_score_5, 3),
        "obi_20_score": round(obi_score_20, 3),
        "large_score": round(large_score, 3),
    }

    return IndicatorResult(
        name=NAME,
        score=clamp(final_score),
        confidence=confidence,
        timeframe="short",
        raw_data=raw,
    )
