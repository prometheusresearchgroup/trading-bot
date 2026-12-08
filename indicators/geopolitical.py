"""
Geopolitical Events Indicator
Data source: Grok API (real-time news analysis)
Timeframe: long

Crypto is increasingly sensitive to geopolitical shocks:
  - Wars / military conflicts → short-term panic, then often flight to BTC/SOL
  - Regulatory crackdowns (specific countries) → sector fear
  - Sanctions / financial exclusion events → Bitcoin as escape hatch (bullish long-term)
  - Political instability in major economies → mixed signals

Grok has real-time web search capability — ideal for this.

Cache: result cached for 4 hours (geopolitics doesn't change in 30 minutes).
"""

import os
import time
import json
import asyncio
from openai import AsyncOpenAI
from dotenv import load_dotenv
from .base import IndicatorResult, neutral_result, clamp

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

GROK_API_KEY = os.getenv("GROK_API_KEY", "")

_CACHE_TTL = 4 * 3600  # 4 hours
_cache: dict = {"result": None, "ts": 0.0}


async def grok_geopolitical_analysis() -> tuple[float, float, dict]:
    """
    Ask Grok to assess the current geopolitical landscape for crypto impact.
    Returns (score, confidence, raw_data)
    """
    if not GROK_API_KEY:
        return 0.5, 0.0, {"error": "GROK_API_KEY not configured"}

    client = AsyncOpenAI(api_key=GROK_API_KEY, base_url="https://api.x.ai/v1")

    prompt = (
        "You are a geopolitical risk analyst for a crypto trading bot. "
        "Assess the current global geopolitical environment and its likely impact on cryptocurrency markets, "
        "especially Solana (SOL) and the broader crypto market. "
        "Consider: active military conflicts, major political elections/transitions, "
        "government crypto regulations/bans, financial sanctions, central bank policy shifts globally, "
        "social unrest in major economies. "
        "Return ONLY a JSON object with: "
        "{\"score\": float (0.0=max bearish for crypto, 1.0=max bullish), "
        "\"risk_level\": string (low/medium/high/extreme), "
        "\"top_risk\": string (biggest current geopolitical risk in max 10 words), "
        "\"top_opportunity\": string (biggest geopolitical tailwind for crypto in max 10 words), "
        "\"confidence\": float (0.0-1.0, how certain you are given available data)}. "
        "Be analytical, not alarmist. Use current real-time data."
    )

    try:
        response = await client.chat.completions.create(
            model="grok-3-latest",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.2,
        )
        text = response.choices[0].message.content.strip()
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            parsed = json.loads(text[start:end])
            score = clamp(float(parsed.get("score", 0.5)))
            confidence = clamp(float(parsed.get("confidence", 0.5)))
            raw = {
                "geopolitical_score": round(score, 3),
                "risk_level": parsed.get("risk_level", "unknown"),
                "top_risk": parsed.get("top_risk", ""),
                "top_opportunity": parsed.get("top_opportunity", ""),
                "grok_confidence": round(confidence, 3),
            }
            return score, confidence, raw
    except Exception as e:
        pass

    return 0.5, 0.0, {"error": "Grok geopolitical analysis failed"}


async def fetch() -> IndicatorResult:
    NAME = "geopolitical"

    # Return cached result if fresh
    if _cache["result"] is not None and (time.time() - _cache["ts"]) < _CACHE_TTL:
        return _cache["result"]

    score, confidence, raw = await grok_geopolitical_analysis()

    # Store Grok reasoning in FAISS memory (fire-and-forget)
    try:
        from memory_bridge import store_grok_reasoning
        store_grok_reasoning("geopolitical", score, raw.get("top_risk", ""), raw)
    except Exception:
        pass

    if confidence == 0.0:
        return neutral_result(NAME, "long", raw.get("error", "Analysis failed"))

    result = IndicatorResult(
        name=NAME,
        score=score,
        confidence=confidence,
        timeframe="long",
        raw_data=raw
    )
    _cache["result"] = result
    _cache["ts"] = time.time()
    return result
