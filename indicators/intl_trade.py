"""
International Trade Indicator
Data sources: FRED API (trade balance — free) + Grok API (tariff/trade war news)
Timeframe: long

Signals computed:
  - US trade balance trend (widening deficit = dollar pressure = crypto can benefit)
  - Grok analysis of current trade war / tariff news
  - Dollar index pressure (DXY rising = crypto headwind, falling = crypto tailwind)

Trade wars, tariffs, and dollar strength are key macro signals.
A weakening dollar historically correlates with crypto bull runs.

Cache: full result cached for 4 hours (FRED data is monthly; Grok trade news shifts slowly).
"""

import os
import asyncio
import time
import aiohttp
from openai import AsyncOpenAI
from dotenv import load_dotenv
from .base import IndicatorResult, neutral_result, clamp

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

FRED_API_KEY = os.getenv("FRED_API_KEY", "")
GROK_API_KEY = os.getenv("GROK_API_KEY", "")
FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"

# DXY = Dollar Index (yfinance: "DX-Y.NYB")
TRADE_SERIES = {
    "trade_balance": "BOPGSTB",   # US Trade Balance (goods & services, $ millions)
}

_CACHE_TTL = 4 * 3600  # 4 hours
_cache: dict = {"result": None, "ts": 0.0}


async def fetch_fred(session: aiohttp.ClientSession, series_id: str, limit: int = 6) -> list[float]:
    if not FRED_API_KEY:
        return []
    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "limit": limit,
        "sort_order": "desc",
    }
    try:
        async with session.get(FRED_BASE, params=params, timeout=aiohttp.ClientTimeout(total=15)) as resp:
            if resp.status == 200:
                data = await resp.json()
                values = []
                for o in reversed(data.get("observations", [])):
                    try:
                        values.append(float(o["value"]))
                    except (ValueError, KeyError):
                        pass
                return values
    except Exception:
        pass
    return []


async def fetch_dxy() -> float | None:
    """Fetch Dollar Index via Yahoo Finance fallback."""
    try:
        import yfinance as yf
        loop = asyncio.get_running_loop()
        data = await loop.run_in_executor(None, lambda: yf.download("DX-Y.NYB", period="5d", progress=False, auto_adjust=True))
        if not data.empty:
            return float(data["Close"].squeeze().dropna().iloc[-1])
    except Exception:
        pass
    return None


async def grok_trade_sentiment() -> tuple[float, str]:
    """Ask Grok to score current international trade / tariff environment."""
    if not GROK_API_KEY:
        return 0.5, "Grok key not configured"

    client = AsyncOpenAI(api_key=GROK_API_KEY, base_url="https://api.x.ai/v1")
    prompt = (
        "You are a macro analyst for a crypto trading bot. "
        "Analyze the current international trade environment as of today. "
        "Consider: active tariffs, trade wars, sanctions, WTO disputes, dollar weaponization. "
        "Return ONLY a JSON object with two fields: "
        "\"score\" (float 0.0-1.0 where 1.0=maximum bullish for crypto, 0.0=maximum bearish) and "
        "\"summary\" (one sentence max explaining your score). "
        "Example: {\"score\": 0.4, \"summary\": \"US tariff escalation creates dollar strength headwind for crypto.\"}"
    )
    try:
        response = await client.chat.completions.create(
            model="grok-3-latest",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=100,
            temperature=0.2,
        )
        import json
        text = response.choices[0].message.content.strip()
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            parsed = json.loads(text[start:end])
            score = clamp(float(parsed.get("score", 0.5)))
            summary = parsed.get("summary", "")
            return score, summary
    except Exception as e:
        pass
    return 0.5, "Grok analysis unavailable"


def score_trade_balance(series: list[float]) -> float:
    """
    US trade balance is typically negative (deficit).
    Widening deficit = more dollar outflows = dollar pressure = mild crypto positive.
    Rapidly worsening = economic stress = negative.
    We look at trend direction.
    """
    if len(series) < 2:
        return 0.5
    current = series[-1]
    prev = series[0]
    change = current - prev  # Both negative; more negative = wider deficit

    # Deficit widening moderately = mild bullish (dollar outflow)
    if change < -5000:   # Significantly widening deficit (millions USD)
        return 0.60
    elif change < -1000:
        return 0.55
    elif abs(change) < 1000:
        return 0.50
    else:  # Deficit narrowing (surplus trend) = dollar strengthening = mild bearish
        return 0.40


async def fetch() -> IndicatorResult:
    NAME = "intl_trade"

    # Return cached result if fresh
    if _cache["result"] is not None and (time.time() - _cache["ts"]) < _CACHE_TTL:
        return _cache["result"]

    raw = {}
    scores = []
    weights = []

    async with aiohttp.ClientSession() as session:
        trade_data = await fetch_fred(session, "BOPGSTB", limit=6)

    # --- Trade Balance ---
    if trade_data:
        tb_score = score_trade_balance(trade_data)
        raw["trade_balance_latest_m"] = trade_data[-1]
        raw["trade_balance_6m_change_m"] = round(trade_data[-1] - trade_data[0], 1)
        scores.append(tb_score)
        weights.append(0.30)

    # --- Dollar Index ---
    dxy = await fetch_dxy()
    if dxy is not None:
        raw["dxy_level"] = round(dxy, 2)
        # DXY > 105 = strong dollar = bearish crypto
        # DXY < 95 = weak dollar = bullish crypto
        if dxy > 108:
            dxy_score = 0.20
        elif dxy > 104:
            dxy_score = 0.35
        elif dxy > 100:
            dxy_score = 0.48
        elif dxy > 96:
            dxy_score = 0.62
        else:
            dxy_score = 0.75
        raw["dxy_score"] = round(dxy_score, 3)
        scores.append(dxy_score)
        weights.append(0.30)

    # --- Grok Trade Sentiment ---
    grok_score, grok_summary = await grok_trade_sentiment()
    raw["grok_trade_score"] = round(grok_score, 3)
    raw["grok_trade_summary"] = grok_summary
    scores.append(grok_score)
    weights.append(0.40)

    if not scores:
        return neutral_result(NAME, "long", "No trade data available")

    total_weight = sum(weights)
    final_score = sum(s * w for s, w in zip(scores, weights)) / total_weight

    # Confidence lower if FRED key missing
    base_confidence = 0.70 if FRED_API_KEY else 0.45
    confidence = min(base_confidence, len(scores) / 3 * base_confidence + 0.1)

    result = IndicatorResult(
        name=NAME,
        score=clamp(final_score),
        confidence=confidence,
        timeframe="long",
        raw_data=raw
    )
    _cache["result"] = result
    _cache["ts"] = time.time()
    return result
