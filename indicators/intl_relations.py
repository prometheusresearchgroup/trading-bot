"""
International Relations Indicator
Data source: Grok API (real-time news analysis)
Timeframe: long

Tracks the global risk-on / risk-off environment driven by:
  - US-China relations (trade, tech war, Taiwan tension)
  - US-EU relations (dollar dominance, SWIFT alternatives)
  - BRICS expansion and de-dollarization trends
  - G7/G20 crypto regulatory coordination
  - Emerging market currency crises (often drive crypto adoption)

De-dollarization and financial system fragmentation are structurally bullish for crypto.
Hot geopolitical tensions drive short-term fear but long-term BTC/crypto adoption.

Cache: result cached for 4 hours (international relations shift on days, not minutes).
"""

import os
import time
import json
from openai import AsyncOpenAI
from dotenv import load_dotenv
from .base import IndicatorResult, neutral_result, clamp

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

GROK_API_KEY = os.getenv("GROK_API_KEY", "")

_CACHE_TTL = 4 * 3600  # 4 hours
_cache: dict = {"result": None, "ts": 0.0}


async def grok_intl_relations_analysis() -> tuple[float, float, dict]:
    if not GROK_API_KEY:
        return 0.5, 0.0, {"error": "GROK_API_KEY not configured"}

    client = AsyncOpenAI(api_key=GROK_API_KEY, base_url="https://api.x.ai/v1")

    prompt = (
        "You are an international relations analyst for a crypto trading bot. "
        "Assess the current state of international relations and their impact on cryptocurrency adoption and prices. "
        "Focus specifically on: "
        "1. US-China relations and tech/financial decoupling "
        "2. De-dollarization trends (BRICS, petro-yuan, alternative payment systems) "
        "3. G7/G20 crypto regulatory stance and coordination "
        "4. Emerging market currency crises driving crypto adoption "
        "5. NATO/Russia/Ukraine conflict impact on crypto "
        "6. Middle East instability impact on energy and financial markets "
        "Return ONLY a JSON object: "
        "{\"score\": float (0.0=max bearish for crypto, 1.0=max bullish for crypto), "
        "\"dedollarization_trend\": string (accelerating/stable/reversing), "
        "\"em_adoption_driver\": bool (is emerging market instability currently driving crypto adoption?), "
        "\"regulatory_risk\": string (low/medium/high — global regulatory crackdown risk), "
        "\"summary\": string (max 20 words), "
        "\"confidence\": float (0.0-1.0)}. "
        "De-dollarization = structurally bullish crypto. Coordinated global crackdown = bearish."
    )

    try:
        response = await client.chat.completions.create(
            model="grok-3-latest",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=250,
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
                "intl_relations_score": round(score, 3),
                "dedollarization_trend": parsed.get("dedollarization_trend", "stable"),
                "em_adoption_driver": parsed.get("em_adoption_driver", False),
                "regulatory_risk": parsed.get("regulatory_risk", "medium"),
                "summary": parsed.get("summary", ""),
                "grok_confidence": round(confidence, 3),
            }

            # Boost score if de-dollarization accelerating (structural crypto bull)
            if raw["dedollarization_trend"] == "accelerating":
                score = clamp(score + 0.08)
            if raw["em_adoption_driver"]:
                score = clamp(score + 0.05)
            if raw["regulatory_risk"] == "high":
                score = clamp(score - 0.10)

            raw["final_adjusted_score"] = round(score, 3)
            return score, confidence, raw
    except Exception:
        pass

    return 0.5, 0.0, {"error": "Grok intl_relations analysis failed"}


async def fetch() -> IndicatorResult:
    NAME = "intl_relations"

    # Return cached result if fresh
    if _cache["result"] is not None and (time.time() - _cache["ts"]) < _CACHE_TTL:
        return _cache["result"]

    score, confidence, raw = await grok_intl_relations_analysis()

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
