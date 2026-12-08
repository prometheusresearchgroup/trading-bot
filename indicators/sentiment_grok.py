"""
Market Sentiment Indicator
Data sources:
  - CFGI.io — Solana-native Fear & Greed Index (SOL-specific, 1h updates, primary)
  - Alternative.me — BTC-weighted Fear & Greed Index (fallback if CFGI unavailable)
  - Grok API (xAI) — social/news sentiment analysis layer
Timeframe: short

The Fear & Greed Index captures retail sentiment (0=extreme fear, 100=extreme greed).
CFGI.io is SOL-native (10 AI algorithms: price, volatility, volume, impulse, technical,
social, dominance, search trends, whale movements, order book). Updates every 15 minutes.
Alternative.me is BTC-weighted with daily lag — used as fallback only.
Grok provides real-time social media and news sentiment layer.

Hybrid contrarian/momentum logic (fixed 2026-02-25 — pure contrarian was anti-predictive at 36.4%):
  Extreme Fear (<15) → contrarian buy (proven at extremes)
  Extreme Greed (>85) → contrarian sell (proven at extremes)
  Mid-range (15-85) → MOMENTUM: greed = bullish, fear = bearish (fear predicts more fear 63.6%)
"""

import os
import re
import asyncio
import aiohttp
import json
from openai import AsyncOpenAI
from dotenv import load_dotenv
from .base import IndicatorResult, neutral_result, clamp

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

GROK_API_KEY = os.getenv("GROK_API_KEY", "")

# Primary: CFGI.io SOL-native F&G (scrapes window.MAIN from server-rendered HTML)
CFGI_SOL_URL = "https://cfgi.io/SOL/1h"

# Fallback: Alternative.me BTC-weighted F&G (7-day history, no key needed)
FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=7&format=json"


async def fetch_cfgi_sol(session: aiohttp.ClientSession) -> dict | None:
    """
    Fetch Solana-native Fear & Greed from CFGI.io (1h timeframe).
    Parses window.MAIN from server-rendered HTML — no API key required.
    Returns dict with keys: value (0-100), label, components, or None on failure.
    """
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; trading-bot/1.0)"}
        async with session.get(CFGI_SOL_URL, timeout=aiohttp.ClientTimeout(total=15),
                               headers=headers) as resp:
            if resp.status == 200:
                html = await resp.text()
                match = re.search(r'window\.MAIN\s*=\s*(\{.*?\});', html)
                if match:
                    data = json.loads(match.group(1))
                    score = data.get("cfgi", 50)
                    label = str(data.get("cfgi_val", "NEUTRAL")).title()
                    # Extract component sub-scores for richer raw_data
                    components = {
                        k: round(data[k]["0"], 1)
                        for k in ("precio", "volatilidad", "volumen", "impulso",
                                  "tecnico", "social", "dominancia", "trends",
                                  "whales", "ordenes")
                        if k in data and isinstance(data[k], dict) and "0" in data[k]
                    }
                    return {"value": int(score), "label": label, "components": components}
    except Exception:
        pass
    return None


async def fetch_fear_greed_fallback(session: aiohttp.ClientSession) -> list[dict]:
    """
    Fallback: Fetch last 7 days of Alternative.me Fear & Greed data.
    BTC-weighted, daily lag — used only when CFGI.io is unavailable.
    """
    try:
        async with session.get(FEAR_GREED_URL, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status == 200:
                data = await resp.json()
                return data.get("data", [])
    except Exception:
        pass
    return []


def score_fear_greed(value: int, trend: int = 0) -> float:
    """
    Hybrid contrarian/momentum score from F&G value (0-100).

    Backtesting showed pure contrarian is anti-predictive (36.4% accuracy in mid-range).
    Fear predicts more fear 63.6% of the time. Fix:
      - Extremes (<15, >85): contrarian (proven at extremes)
      - Mid-range (15-85): momentum (greed=bullish, fear=bearish)

    trend > 0 = greed increasing; trend < 0 = fear increasing.
    Returns score 0.0-1.0.
    """
    if value <= 10:
        score = 0.85       # Extreme panic → contrarian buy
    elif value <= 15:
        score = 0.75       # Near-extreme fear → contrarian buy (weaker)
    elif value >= 90:
        score = 0.15       # Extreme greed → contrarian sell
    elif value >= 85:
        score = 0.25       # Near-extreme greed → contrarian sell (weaker)
    else:
        # Mid-range (15-85): MOMENTUM — greed = bullish, fear = bearish
        # Maps: 15 → 0.35, 50 → 0.50, 85 → 0.65
        score = 0.35 + (value - 15) / 70 * 0.30

    trend_adj = 0.03 if trend > 10 else (-0.03 if trend < -10 else 0)
    return clamp(score + trend_adj)


_SENTIMENT_CACHE_TTL = 6 * 3600  # 6 hours — reuse Grok sentiment if recent match exists
_sentiment_cache: dict = {"score": None, "summary": None, "ts": 0.0}


def _check_memory_cache() -> tuple[float, str] | None:
    """Check FAISS memory for recent Grok sentiment reasoning within TTL window."""
    import time
    if _sentiment_cache["score"] is not None and (time.time() - _sentiment_cache["ts"]) < _SENTIMENT_CACHE_TTL:
        return _sentiment_cache["score"], _sentiment_cache["summary"]
    try:
        from memory_bridge import query_signals
        results = query_signals("GROK SENTIMENT", k=1, track=True)
        if results:
            # Check if recent enough (within TTL)
            created = results[0].get("created_at", 0)
            if (time.time() - created) < _SENTIMENT_CACHE_TTL:
                text = results[0].get("text", "")
                # Parse score from stored text: "... | Score: 0.62 | ..."
                import re
                score_match = re.search(r'Score:\s*([\d.]+)', text)
                if score_match:
                    score = clamp(float(score_match.group(1)))
                    _sentiment_cache.update({"score": score, "summary": f"[cached] {text[:80]}", "ts": time.time()})
                    return score, _sentiment_cache["summary"]
    except Exception:
        pass
    return None


async def grok_sentiment_analysis() -> tuple[float, str]:
    """
    Ask Grok to score real-time crypto sentiment from social media and news.
    Returns (score 0.0-1.0, summary).

    Uses FAISS memory as a semantic cache: if recent sentiment reasoning exists
    within the 6-hour TTL window, reuse it and skip the API call.
    """
    if not GROK_API_KEY:
        return 0.5, "Grok key not configured"

    # Check memory cache first — skip API call if recent reasoning exists
    cached = _check_memory_cache()
    if cached is not None:
        return cached

    client = AsyncOpenAI(api_key=GROK_API_KEY, base_url="https://api.x.ai/v1")
    prompt = (
        "You are a sentiment analyst for a crypto trading bot specializing in the Solana ecosystem. "
        "Analyze the current social media and news sentiment for Solana (SOL) and the broader crypto market. "
        "Consider: X/Twitter posts, Reddit activity, news headlines, influencer tone, whale movements discussed publicly. "
        "Return ONLY a JSON object: "
        "{\"score\": float (0.0=max bearish, 1.0=max bullish), "
        "\"sol_sentiment\": string (one word: bullish/neutral/bearish), "
        "\"market_sentiment\": string (one word: bullish/neutral/bearish), "
        "\"summary\": string (max 20 words)}. "
        "Be direct and honest. Current date context: use your latest real-time data."
    )
    try:
        response = await client.chat.completions.create(
            model="grok-3-latest",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150,
            temperature=0.1,
        )
        text = response.choices[0].message.content.strip()
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            parsed = json.loads(text[start:end])
            score = clamp(float(parsed.get("score", 0.5)))
            summary = parsed.get("summary", "")
            # Update local cache to avoid redundant API calls within TTL
            import time
            _sentiment_cache.update({"score": score, "summary": summary, "ts": time.time()})
            return score, summary
    except Exception:
        pass
    return 0.5, "Grok sentiment analysis failed"


async def fetch() -> IndicatorResult:
    NAME = "sentiment_grok"
    raw = {}
    scores = []
    weights = []

    async with aiohttp.ClientSession() as session:
        # Run CFGI fetch and fallback concurrently (fallback only used if CFGI fails)
        cfgi_data, fg_fallback = await asyncio.gather(
            fetch_cfgi_sol(session),
            fetch_fear_greed_fallback(session),
        )

    # --- Fear & Greed (CFGI primary, Alternative.me fallback) ---
    if cfgi_data:
        fg_value = cfgi_data["value"]
        fg_score = score_fear_greed(fg_value)
        fg_confidence = 0.85  # SOL-native, 1h updates

        raw["fear_greed_value"] = fg_value
        raw["fear_greed_label"] = cfgi_data["label"]
        raw["fear_greed_source"] = "cfgi_sol_1h"
        raw["cfgi_components"] = cfgi_data.get("components", {})
        scores.append(fg_score)
        weights.append(0.40)

    elif fg_fallback:
        fg_value = int(fg_fallback[0].get("value", 50))
        fg_label = fg_fallback[0].get("value_classification", "Neutral")
        trend = fg_value - int(fg_fallback[-1].get("value", 50))
        fg_score = score_fear_greed(fg_value, trend)
        fg_confidence = 0.70  # BTC-weighted + daily lag penalty

        raw["fear_greed_value"] = fg_value
        raw["fear_greed_label"] = fg_label
        raw["fear_greed_7d_trend"] = trend
        raw["fear_greed_source"] = "alternative_me_btc_fallback"
        scores.append(fg_score)
        weights.append(0.40)
    else:
        fg_confidence = 0.0

    # --- Grok Sentiment ---
    grok_score, grok_summary = await grok_sentiment_analysis()
    raw["grok_sentiment_score"] = round(grok_score, 3)
    raw["grok_sentiment_summary"] = grok_summary

    # Store Grok reasoning in FAISS memory (fire-and-forget)
    try:
        from memory_bridge import store_grok_reasoning
        store_grok_reasoning("sentiment", grok_score, grok_summary, raw)
    except Exception:
        pass
    if GROK_API_KEY:
        scores.append(grok_score)
        weights.append(0.60)
    else:
        # No Grok — rely entirely on Fear & Greed
        if scores:
            weights = [1.0]

    if not scores:
        return neutral_result(NAME, "short", "No sentiment data available")

    total_weight = sum(weights)
    final_score = sum(s * w for s, w in zip(scores, weights)) / total_weight
    confidence = min(0.85, (fg_confidence * 0.4 + (0.75 if GROK_API_KEY else 0) * 0.6))

    return IndicatorResult(
        name=NAME,
        score=clamp(final_score),
        confidence=confidence,
        timeframe="short",
        raw_data=raw
    )
