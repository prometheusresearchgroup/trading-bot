"""
Whale Money Flow Indicator — Follow the Money
================================================
Tracks institutional/whale behavior through FREE public data sources:

1. BTC Exchange Balance (CoinGlass) — supply on exchanges
   - Declining = OTC absorption = supply shock building = BULLISH
   - Increasing = distribution to exchanges = selling pressure = BEARISH

2. ETF Net Flows (Farside/CoinGlass) — institutional money in/out
   - Net inflows = institutional buying = BULLISH
   - Net outflows = institutional selling = BEARISH

3. Whale Wallet Movement (Grok X search) — large transfers
   - Off exchange = long-term hold = BULLISH
   - To exchange = preparing to sell = BEARISH

4. MicroStrategy/Major Buyer Tracking (Grok X search)
   - Recent purchases = institutional conviction = BULLISH

AXIOM: Exchange liquidity is a LAGGING indicator (consumer interest).
       The REAL movement happens OTC. Exchange supply drawdown is the
       confirming metric. Money is the most trustworthy indicator of
       real market direction.

Frequency: Daily (or every 3 days for slower signals)
Data sources: All FREE — web scraping + Grok X search
"""

import asyncio
import json
import logging
import os
import re
import time
from datetime import datetime, timezone, timedelta
from typing import Optional

import aiohttp

from .base import IndicatorResult, neutral_result, clamp

logger = logging.getLogger("indicator.whale_money_flow")

# Cache to avoid hitting sources too often
_cache = {
    "exchange_balance": {"data": None, "timestamp": 0, "ttl": 86400},  # 24h
    "etf_flows": {"data": None, "timestamp": 0, "ttl": 86400},        # 24h
    "whale_movement": {"data": None, "timestamp": 0, "ttl": 43200},   # 12h
    "saylor_buys": {"data": None, "timestamp": 0, "ttl": 259200},     # 72h
}


def _is_cached(key: str) -> bool:
    entry = _cache.get(key)
    if not entry or not entry["data"]:
        return False
    return (time.time() - entry["timestamp"]) < entry["ttl"]


def _set_cache(key: str, data):
    _cache[key]["data"] = data
    _cache[key]["timestamp"] = time.time()


# ══════════════════════════════════════════════════════════════════════════════
# 1. BTC Exchange Balance (CoinGlass scrape)
# ══════════════════════════════════════════════════════════════════════════════

async def _fetch_exchange_balance() -> Optional[dict]:
    """Fetch BTC balance on exchanges from CoinGlass."""
    if _is_cached("exchange_balance"):
        return _cache["exchange_balance"]["data"]

    url = "https://open-api-v3.coinglass.com/api/indicator/exchange/balance-list"
    headers = {"accept": "application/json"}

    # CoinGlass has a free tier — try without API key first
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    result = _parse_exchange_balance(data)
                    if result:
                        _set_cache("exchange_balance", result)
                        return result
    except Exception as e:
        logger.warning("[WhaleMoney] CoinGlass API failed: %s", e)

    # Fallback: use Grok X search for exchange balance data
    return await _grok_exchange_balance()


def _parse_exchange_balance(data: dict) -> Optional[dict]:
    """Parse CoinGlass exchange balance response."""
    try:
        # CoinGlass returns exchange-by-exchange balances
        items = data.get("data", [])
        if not items:
            return None

        total_btc = sum(float(item.get("balance", 0)) for item in items if item.get("balance"))
        change_24h = sum(float(item.get("change24H", 0)) for item in items if item.get("change24H"))
        change_7d = sum(float(item.get("change7D", 0)) for item in items if item.get("change7D"))

        return {
            "total_btc_on_exchanges": total_btc,
            "change_24h_btc": change_24h,
            "change_7d_btc": change_7d,
            "trend": "declining" if change_7d < 0 else "increasing",
            "source": "coinglass_api",
        }
    except Exception as e:
        logger.warning("[WhaleMoney] Parse exchange balance failed: %s", e)
        return None


async def _grok_exchange_balance() -> Optional[dict]:
    """Fallback: use Grok X search to find exchange balance data."""
    return await _grok_search(
        query="BTC exchange reserve balance all time low supply 2026",
        extract_type="exchange_balance",
    )


# ══════════════════════════════════════════════════════════════════════════════
# 2. ETF Flows (Farside scrape + Grok)
# ══════════════════════════════════════════════════════════════════════════════

async def _fetch_etf_flows() -> Optional[dict]:
    """Fetch Bitcoin ETF flow data."""
    if _is_cached("etf_flows"):
        return _cache["etf_flows"]["data"]

    # Try CoinGlass ETF endpoint
    try:
        async with aiohttp.ClientSession() as session:
            url = "https://open-api-v3.coinglass.com/api/etf/bitcoin/flow-total"
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    result = _parse_etf_flows(data)
                    if result:
                        _set_cache("etf_flows", result)
                        return result
    except Exception as e:
        logger.debug("[WhaleMoney] CoinGlass ETF API: %s", e)

    # Fallback: Grok X search for ETF flow data
    result = await _grok_search(
        query="bitcoin spot ETF IBIT net inflows outflows today daily 2026",
        extract_type="etf_flows",
    )
    if result:
        _set_cache("etf_flows", result)
    return result


def _parse_etf_flows(data: dict) -> Optional[dict]:
    """Parse CoinGlass ETF flow response."""
    try:
        items = data.get("data", [])
        if not items:
            return None

        # Get recent flows (last 7 days)
        recent = items[-7:] if len(items) >= 7 else items
        total_7d = sum(float(item.get("totalNetFlow", 0)) for item in recent)
        latest = items[-1] if items else {}
        latest_flow = float(latest.get("totalNetFlow", 0))

        return {
            "latest_daily_flow_usd": latest_flow,
            "total_7d_flow_usd": total_7d,
            "trend": "inflow" if total_7d > 0 else "outflow",
            "source": "coinglass_api",
        }
    except Exception as e:
        logger.warning("[WhaleMoney] Parse ETF flows failed: %s", e)
        return None


# ══════════════════════════════════════════════════════════════════════════════
# 3. Whale Movement (Grok X search)
# ══════════════════════════════════════════════════════════════════════════════

async def _fetch_whale_movement() -> Optional[dict]:
    """Track large BTC movements to/from exchanges via X search."""
    if _is_cached("whale_movement"):
        return _cache["whale_movement"]["data"]

    result = await _grok_search(
        query="whale alert bitcoin BTC transfer exchange withdrawal deposit large movement 2026",
        extract_type="whale_movement",
    )
    if result:
        _set_cache("whale_movement", result)
    return result


# ══════════════════════════════════════════════════════════════════════════════
# 4. Saylor/Major Buyer Tracking (Grok X search)
# ══════════════════════════════════════════════════════════════════════════════

async def _fetch_saylor_buys() -> Optional[dict]:
    """Track MicroStrategy and other major institutional BTC purchases."""
    if _is_cached("saylor_buys"):
        return _cache["saylor_buys"]["data"]

    result = await _grok_search(
        query="MicroStrategy Strategy bitcoin purchase buy Saylor IBIT BlackRock institutional 2026",
        extract_type="saylor_buys",
    )
    if result:
        _set_cache("saylor_buys", result)
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Grok X Search (shared utility)
# ══════════════════════════════════════════════════════════════════════════════

async def _grok_search(query: str, extract_type: str) -> Optional[dict]:
    """Use Grok Responses API with X search to find and analyze market data.

    Uses the same pattern as rangefinder.py — client.responses.create with
    x_search tool and grok-4 model.
    """
    api_key = os.getenv("GROK_API_KEY") or os.getenv("XAI_API_KEY")
    if not api_key:
        logger.warning("[WhaleMoney] No GROK_API_KEY — cannot search X")
        return None

    prompts = {
        "exchange_balance": (
            f"Search X for recent posts about Bitcoin exchange reserves and supply on exchanges. "
            f"Find: is BTC supply on exchanges declining or increasing? Is it near all-time lows? "
            f"What are the recent trends? Return ONLY valid JSON: "
            f'{{\"total_btc_estimate\": <number or null>, \"trend\": \"declining\"|\"increasing\"|\"stable\", '
            f'\"near_all_time_low\": true|false, \"summary\": \"<one sentence>\", \"confidence\": <0-1>}}'
        ),
        "etf_flows": (
            f"Search X for recent posts about Bitcoin spot ETF daily net flows (IBIT, FBTC, etc). "
            f"Find: are there net inflows or outflows this week? What's the trend? "
            f"Return ONLY valid JSON: "
            f'{{\"latest_daily_flow_estimate_usd\": <number or null>, \"weekly_trend\": \"inflow\"|\"outflow\"|\"neutral\", '
            f'\"ibit_trend\": \"buying\"|\"selling\"|\"neutral\", \"summary\": \"<one sentence>\", \"confidence\": <0-1>}}'
        ),
        "whale_movement": (
            f"Search X for recent posts about large Bitcoin whale transfers — especially from Whale Alert, "
            f"on-chain analysts. Focus on: large BTC moved TO exchanges (bearish, preparing to sell) vs "
            f"OFF exchanges to cold storage (bullish, long-term hold). Return ONLY valid JSON: "
            f'{{\"dominant_direction\": \"to_exchange\"|\"off_exchange\"|\"mixed\", '
            f'\"net_sentiment\": \"bullish\"|\"bearish\"|\"neutral\", \"summary\": \"<one sentence>\", \"confidence\": <0-1>}}'
        ),
        "saylor_buys": (
            f"Search X for recent posts about MicroStrategy (now called Strategy) Bitcoin purchases, "
            f"Michael Saylor BTC buys, and other major institutional Bitcoin accumulation. "
            f"Return ONLY valid JSON: "
            f'{{\"recent_purchase\": true|false, \"amount_btc\": <number or null>, '
            f'\"institutional_trend\": \"accumulating\"|\"stable\"|\"distributing\", '
            f'\"summary\": \"<one sentence>\", \"confidence\": <0-1>}}'
        ),
    }

    prompt = prompts.get(extract_type, f"Search X for: {query}. Return ONLY valid JSON.")

    try:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=api_key, base_url="https://api.x.ai/v1")

        response = await client.responses.create(
            model="grok-4",
            input=[{"role": "user", "content": prompt}],
            tools=[{"type": "x_search"}],
            max_output_tokens=500,
        )

        # Extract text from response (same pattern as rangefinder)
        text = ""
        for item in response.output:
            if hasattr(item, "content"):
                for c in item.content:
                    if hasattr(c, "text"):
                        text += c.text
        text = text.strip()

        # Parse JSON
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            result = json.loads(text[start:end])
            result["source"] = "grok_x_search"
            result["fetched_at"] = datetime.now(timezone.utc).isoformat()
            return result
        else:
            logger.warning("[WhaleMoney] No JSON in Grok response: %s", text[:100])
            return None

    except Exception as e:
        logger.error("[WhaleMoney] Grok X search failed for %s: %s", extract_type, e)
        return None


# ══════════════════════════════════════════════════════════════════════════════
# COMPOSITE SCORING
# ══════════════════════════════════════════════════════════════════════════════

def _score_components(exchange_bal, etf_flows, whale_move, saylor) -> tuple:
    """Score each component and combine into a composite signal.

    Returns (score, confidence, explanation).
    Score: -1 to +1 (bearish to bullish)
    """
    scores = []
    explanations = []
    total_weight = 0

    # 1. Exchange Balance (weight: 40% — most important per Jonathan)
    if exchange_bal and not exchange_bal.get("parse_error"):
        weight = 0.40
        trend = exchange_bal.get("trend", "stable")
        near_atl = exchange_bal.get("near_all_time_low", False)

        if trend == "declining":
            s = 0.6 if not near_atl else 0.9  # ATL = very bullish
        elif trend == "increasing":
            s = -0.5
        else:
            s = 0.0

        scores.append(s * weight)
        total_weight += weight
        explanations.append(f"Exchange supply {trend}" + (" (near ATL)" if near_atl else ""))

    # 2. ETF Flows (weight: 25%)
    if etf_flows and not etf_flows.get("parse_error"):
        weight = 0.25
        trend = etf_flows.get("weekly_trend", etf_flows.get("trend", "neutral"))

        if trend in ("inflow", "buying"):
            s = 0.7
        elif trend in ("outflow", "selling"):
            s = -0.7
        else:
            s = 0.0

        scores.append(s * weight)
        total_weight += weight
        explanations.append(f"ETF {trend}")

    # 3. Whale Movement (weight: 20%)
    if whale_move and not whale_move.get("parse_error"):
        weight = 0.20
        direction = whale_move.get("dominant_direction", whale_move.get("net_sentiment", "neutral"))

        if direction in ("off_exchange", "bullish"):
            s = 0.6  # Moving to cold storage = long-term hold
        elif direction in ("to_exchange", "bearish"):
            s = -0.7  # Moving to exchange = preparing to sell
        else:
            s = 0.0

        scores.append(s * weight)
        total_weight += weight
        explanations.append(f"Whale movement: {direction}")

    # 4. Saylor/Institutional (weight: 15%)
    if saylor and not saylor.get("parse_error"):
        weight = 0.15
        inst_trend = saylor.get("institutional_trend", "stable")
        recent = saylor.get("recent_purchase", False)

        if inst_trend == "accumulating" or recent:
            s = 0.6
        elif inst_trend == "distributing":
            s = -0.5
        else:
            s = 0.1  # Stable holding = slightly bullish (conviction)

        scores.append(s * weight)
        total_weight += weight
        if recent:
            explanations.append(f"Institutional: recent purchase, {inst_trend}")
        else:
            explanations.append(f"Institutional: {inst_trend}")

    if not scores:
        return 0.0, 0.0, "No whale money flow data available"

    # Normalize by actual weight used
    composite = sum(scores) / total_weight if total_weight > 0 else 0
    confidence = min(0.85, total_weight)  # More data sources = higher confidence

    explanation = " | ".join(explanations)
    return composite, confidence, explanation


# ══════════════════════════════════════════════════════════════════════════════
# MAIN FETCH
# ══════════════════════════════════════════════════════════════════════════════

async def fetch(asset: str = "BTC") -> IndicatorResult:
    """Fetch whale money flow indicator.

    Aggregates: exchange balance, ETF flows, whale movement, institutional buying.
    All from FREE sources (CoinGlass + Grok X search).

    Returns IndicatorResult with composite score and per-component breakdown.
    """
    # Fetch all components concurrently
    exchange_bal, etf_flows, whale_move, saylor = await asyncio.gather(
        _fetch_exchange_balance(),
        _fetch_etf_flows(),
        _fetch_whale_movement(),
        _fetch_saylor_buys(),
        return_exceptions=True,
    )

    # Handle exceptions
    for name, result in [("exchange", exchange_bal), ("etf", etf_flows),
                          ("whale", whale_move), ("saylor", saylor)]:
        if isinstance(result, Exception):
            logger.warning("[WhaleMoney] %s fetch failed: %s", name, result)

    exchange_bal = None if isinstance(exchange_bal, Exception) else exchange_bal
    etf_flows = None if isinstance(etf_flows, Exception) else etf_flows
    whale_move = None if isinstance(whale_move, Exception) else whale_move
    saylor = None if isinstance(saylor, Exception) else saylor

    # Score
    score, confidence, explanation = _score_components(exchange_bal, etf_flows, whale_move, saylor)

    # Determine direction
    if score > 0.15:
        direction = "long"
    elif score < -0.15:
        direction = "short"
    else:
        direction = "both"

    # Convert -1..+1 score to 0..1 for IndicatorResult
    normalized_score = (score + 1.0) / 2.0  # -1→0, 0→0.5, +1→1.0

    return IndicatorResult(
        name="whale_money_flow",
        score=clamp(normalized_score),
        confidence=clamp(confidence),
        timeframe="both",
        raw_data={
            "exchange_balance": exchange_bal if not isinstance(exchange_bal, Exception) else None,
            "etf_flows": etf_flows if not isinstance(etf_flows, Exception) else None,
            "whale_movement": whale_move if not isinstance(whale_move, Exception) else None,
            "institutional": saylor if not isinstance(saylor, Exception) else None,
            "composite_score": round(score, 4),
            "explanation": explanation,
        },
    )
