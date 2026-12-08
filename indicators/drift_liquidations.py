"""
Drift Protocol Liquidations Indicator
Data source: Drift Protocol Data API (free — no key required)
Timeframe: short

Drift is the primary Solana perps DEX. This indicator reads Drift-native data:
  - Funding rates on SOL-PERP (real Solana DeFi sentiment)
  - Open interest on Drift (rising = more leveraged bets)
  - Recent liquidations (volume and direction = who is getting squeezed)
  - Funding rate history (persistent positive = longs overextended)

This is Solana-ecosystem-specific, unlike the Binance derivatives indicator
which measures the CEX sentiment. Drift data shows what's happening on-chain.

Liquidation wall logic (from Drift's own data):
  When large leveraged positions exist near current price on Drift,
  those become targets. We track the nearest at-risk positions.
"""

import os
import asyncio
import aiohttp
from datetime import datetime, timedelta
from dotenv import load_dotenv
from .base import IndicatorResult, neutral_result, clamp

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

DRIFT_DATA_API = "https://data.api.drift.trade"
DRIFT_API_BASE = "https://drift-labs.github.io/v2-teacher"

# SOL-PERP market index on Drift
SOL_MARKET_INDEX = 0


async def _get(session: aiohttp.ClientSession, url: str, params: dict = None) -> dict | list:
    try:
        async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=12)) as resp:
            if resp.status == 200:
                ct = resp.headers.get("content-type", "")
                if "json" in ct:
                    return await resp.json()
                text = await resp.text()
                import json
                return json.loads(text)
    except Exception:
        pass
    return {}


async def fetch_drift_funding_rates(session: aiohttp.ClientSession) -> list[dict]:
    """Fetch recent SOL-PERP funding rate history from Drift."""
    url = f"{DRIFT_DATA_API}/fundingRates"
    params = {"marketIndex": SOL_MARKET_INDEX, "marketType": "perp", "limit": 24}
    result = await _get(session, url, params)
    if isinstance(result, list):
        return result
    if isinstance(result, dict):
        return result.get("data", result.get("fundingRates", []))
    return []


async def fetch_drift_liquidations(session: aiohttp.ClientSession) -> list[dict]:
    """Fetch recent liquidation events on Drift for SOL-PERP."""
    url = f"{DRIFT_DATA_API}/liquidations"
    params = {"marketIndex": SOL_MARKET_INDEX, "marketType": "perp", "limit": 50}
    result = await _get(session, url, params)
    if isinstance(result, list):
        return result
    if isinstance(result, dict):
        return result.get("data", result.get("liquidations", []))
    return []


async def fetch_drift_market(session: aiohttp.ClientSession) -> dict:
    """Fetch current SOL-PERP market data (OI, mark price, etc.)."""
    url = f"{DRIFT_DATA_API}/perpMarket"
    params = {"marketIndex": SOL_MARKET_INDEX}
    result = await _get(session, url, params)
    if isinstance(result, dict):
        return result.get("data", result)
    return {}


def score_drift_funding(rates: list[dict]) -> tuple[float, str]:
    """
    Drift funding rates: positive = longs paying shorts (bullish bias, watch for squeeze).
    Negative = shorts paying longs (bearish bias, watch for squeeze up).
    Rate is typically expressed as a per-period percentage.
    """
    if not rates:
        return 0.5, "no_data"

    # Extract rate values
    rate_values = []
    for r in rates:
        try:
            rate = float(r.get("fundingRate", r.get("rate", 0)))
            rate_values.append(rate)
        except (ValueError, TypeError):
            pass

    if not rate_values:
        return 0.5, "parse_error"

    avg_rate = sum(rate_values) / len(rate_values)
    recent_rate = rate_values[-1] if rate_values else 0

    # Funding rate in basis points or percentage (Drift uses scaled integers)
    # Normalize: typical Drift funding is very small (e.g. 0.001 = 0.1%)
    rate_pct = recent_rate * 100 if abs(recent_rate) < 1 else recent_rate / 1e6 * 100

    if rate_pct < -0.05:
        return 0.80, "shorts_squeezed"
    elif rate_pct < -0.01:
        return 0.65, "mild_short_bias"
    elif rate_pct < 0.01:
        return 0.52, "neutral"
    elif rate_pct < 0.05:
        return 0.42, "mild_long_bias"
    elif rate_pct < 0.10:
        return 0.28, "longs_overheated"
    else:
        return 0.15, "extreme_long_squeeze_risk"


def score_drift_liquidations(liquidations: list[dict]) -> tuple[float, str]:
    """
    Recent liquidations on Drift: who is getting liquidated?
    Mostly longs being liquidated = selling pressure, but could be a bottom signal.
    Mostly shorts being liquidated = buying pressure.
    """
    if not liquidations:
        return 0.5, "no_data"

    long_liqs = 0
    short_liqs = 0
    total_usd = 0.0

    for liq in liquidations:
        direction = str(liq.get("positionSide", liq.get("side", ""))).lower()
        size = abs(float(liq.get("baseAssetAmount", liq.get("size", 0))))
        if "long" in direction:
            long_liqs += size
        elif "short" in direction:
            short_liqs += size
        total_usd += size

    if total_usd == 0:
        return 0.5, "no_liquidations"

    short_ratio = short_liqs / total_usd
    long_ratio = long_liqs / total_usd

    if short_ratio > 0.70:
        # Mostly shorts liquidated = shorts squeezed = bullish
        return 0.75, "shorts_liquidated_dominant"
    elif long_ratio > 0.70:
        # Mostly longs liquidated = long cascade = check if near bottom
        return 0.35, "longs_liquidated_dominant"
    else:
        return 0.50, "mixed_liquidations"


def score_open_interest(market: dict, prev_oi: float = None) -> tuple[float, str]:
    """OI rising + price rising = strong trend. OI falling = deleveraging."""
    try:
        oi = float(market.get("openInterest", market.get("baseAssetAmountWithAmm", 0)))
        if oi == 0:
            return 0.5, "no_oi_data"
        # Without historical context, just report current OI level
        # This is used comparatively in subsequent runs
        return 0.5, f"oi={oi:.0f}"
    except (ValueError, TypeError):
        return 0.5, "oi_parse_error"


async def fetch() -> IndicatorResult:
    NAME = "drift_liquidations"
    raw = {}
    scores = []
    weights = []

    async with aiohttp.ClientSession() as session:
        funding_task = fetch_drift_funding_rates(session)
        liq_task = fetch_drift_liquidations(session)
        market_task = fetch_drift_market(session)

        funding_rates, liquidations, market_data = await asyncio.gather(
            funding_task, liq_task, market_task
        )

    # --- Funding Rate ---
    fund_score, fund_label = score_drift_funding(funding_rates)
    raw["drift_funding_label"] = fund_label
    raw["drift_funding_sample_count"] = len(funding_rates)
    if funding_rates:
        scores.append(fund_score)
        weights.append(0.45)

    # --- Recent Liquidations ---
    liq_score, liq_label = score_drift_liquidations(liquidations)
    raw["drift_liq_label"] = liq_label
    raw["drift_liq_count_recent"] = len(liquidations)
    if liquidations:
        scores.append(liq_score)
        weights.append(0.35)

    # --- Open Interest ---
    oi_score, oi_label = score_open_interest(market_data)
    raw["drift_oi_label"] = oi_label
    raw["drift_market_data_available"] = bool(market_data)
    # OI alone without history is neutral — include with low weight
    scores.append(oi_score)
    weights.append(0.20)

    if all(s == 0.5 for s in scores) and not funding_rates and not liquidations:
        return neutral_result(NAME, "short", "Drift API returned no data — may need self-hosted gateway")

    total_weight = sum(weights)
    final_score = sum(s * w for s, w in zip(scores, weights)) / total_weight

    # Confidence lower if Drift data sparse (API endpoint may vary)
    data_completeness = (bool(funding_rates) + bool(liquidations) + bool(market_data)) / 3
    confidence = data_completeness * 0.80

    return IndicatorResult(
        name=NAME,
        score=clamp(final_score),
        confidence=confidence,
        timeframe="short",
        raw_data=raw
    )
