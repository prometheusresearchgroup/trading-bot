"""
Domestic Labor & Market Indicator
Data source: FRED API (Federal Reserve — free with API key)
Timeframe: long

Signals computed:
  - Unemployment rate trend (rising = risk-off)
  - CPI inflation trend (high inflation = Fed hawkish = risk-off)
  - Federal Funds Rate trend (rising rates = bearish crypto historically)
  - PCE (Fed's preferred inflation gauge) trend

FRED is the gold standard for US macro data. Free API key at fred.stlouisfed.org.
Without a key, we fall back to a 1-month delayed public dataset or neutral signal.
"""

import os
import asyncio
import aiohttp
from datetime import datetime, timedelta
from dotenv import load_dotenv
from .base import IndicatorResult, neutral_result, clamp

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

FRED_API_KEY = os.getenv("FRED_API_KEY", "")
FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"

SERIES = {
    "unemployment": "UNRATE",       # Unemployment rate
    "cpi":          "CPIAUCSL",     # Consumer Price Index
    "fed_rate":     "FEDFUNDS",     # Federal Funds Rate
    "pce":          "PCEPI",        # Personal Consumption Expenditures Price Index
}


async def fetch_fred_series(session: aiohttp.ClientSession, series_id: str, limit: int = 6) -> list[float]:
    if not FRED_API_KEY:
        return []
    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "limit": limit,
        "sort_order": "desc",
        "observation_end": datetime.utcnow().strftime("%Y-%m-%d"),
    }
    try:
        async with session.get(FRED_BASE, params=params, timeout=aiohttp.ClientTimeout(total=15)) as resp:
            if resp.status == 200:
                data = await resp.json()
                obs = data.get("observations", [])
                values = []
                for o in obs:
                    try:
                        values.append(float(o["value"]))
                    except (ValueError, KeyError):
                        pass
                return list(reversed(values))
    except Exception:
        pass
    return []


def trend_direction(series: list[float]) -> float:
    """
    Returns: 1.0 = rising, -1.0 = falling, 0 = flat
    Based on comparing most recent to 3 months prior.
    """
    if len(series) < 2:
        return 0.0
    recent = series[-1]
    older = series[0]
    if older == 0:
        return 0.0
    change = (recent - older) / abs(older)
    if change > 0.01:
        return 1.0
    elif change < -0.01:
        return -1.0
    return 0.0


def score_unemployment(series: list[float]) -> float:
    """
    Low unemployment = strong economy = risk-on = bullish crypto (long term).
    Rising unemployment = fear = risk-off = bearish.
    """
    if not series:
        return 0.5
    current = series[-1]
    direction = trend_direction(series)

    # Current level scoring
    if current < 4.0:
        level_score = 0.70
    elif current < 5.0:
        level_score = 0.55
    elif current < 7.0:
        level_score = 0.40
    else:
        level_score = 0.25

    # Trend adjustment
    trend_adj = -0.10 if direction > 0 else (0.10 if direction < 0 else 0)
    return clamp(level_score + trend_adj)


def score_cpi(series: list[float]) -> float:
    """
    CPI is a level series (not rate). We compute YoY change.
    High inflation → Fed hawkish → rate hikes → bearish crypto.
    Falling inflation → Fed dovish → bullish crypto.
    """
    if len(series) < 6:
        return 0.5
    yoy_change_pct = (series[-1] - series[0]) / series[0] * 100 * 2  # 6 months → annualize approx

    if yoy_change_pct < 2.0:
        return 0.70   # Below target = dovish = bullish
    elif yoy_change_pct < 3.0:
        return 0.55
    elif yoy_change_pct < 4.5:
        return 0.40
    elif yoy_change_pct < 6.0:
        return 0.25
    else:
        return 0.15   # Hot inflation = very bearish


def score_fed_rate(series: list[float]) -> float:
    """
    Fed rate level + direction.
    Rising rates = historically bearish crypto.
    Cuts = historically very bullish.
    """
    if not series:
        return 0.5
    current = series[-1]
    direction = trend_direction(series)

    if direction > 0:     # Hiking cycle
        if current > 5.0:
            return 0.20
        elif current > 3.0:
            return 0.35
        else:
            return 0.45
    elif direction < 0:   # Cutting cycle
        return 0.75
    else:                 # Holding
        if current > 5.0:
            return 0.40   # High but stable
        else:
            return 0.60   # Low and stable = risk-on


async def fetch() -> IndicatorResult:
    NAME = "domestic_market"
    raw = {}
    scores = []
    weights = []

    if not FRED_API_KEY:
        return neutral_result(NAME, "long", "FRED_API_KEY not configured — get free key at fred.stlouisfed.org")

    async with aiohttp.ClientSession() as session:
        tasks = {
            key: fetch_fred_series(session, series_id)
            for key, series_id in SERIES.items()
        }
        results = {}
        for key, coro in tasks.items():
            results[key] = await coro

    # --- Unemployment ---
    unemp = results.get("unemployment", [])
    if unemp:
        u_score = score_unemployment(unemp)
        raw["unemployment_rate"] = unemp[-1]
        raw["unemployment_trend"] = trend_direction(unemp)
        scores.append(u_score)
        weights.append(0.25)

    # --- CPI ---
    cpi = results.get("cpi", [])
    if cpi:
        cpi_score = score_cpi(cpi)
        raw["cpi_latest"] = cpi[-1]
        raw["cpi_6m_change_pct"] = round((cpi[-1] - cpi[0]) / cpi[0] * 100, 2) if cpi[0] else 0
        scores.append(cpi_score)
        weights.append(0.30)

    # --- Fed Rate ---
    fed = results.get("fed_rate", [])
    if fed:
        fed_score = score_fed_rate(fed)
        raw["fed_funds_rate"] = fed[-1]
        raw["fed_rate_direction"] = trend_direction(fed)
        scores.append(fed_score)
        weights.append(0.35)

    # --- PCE ---
    pce = results.get("pce", [])
    if pce and len(pce) >= 2:
        pce_change = (pce[-1] - pce[0]) / pce[0] * 100 * 2 if pce[0] else 0
        raw["pce_6m_annualized_pct"] = round(pce_change, 2)
        # PCE scored similarly to CPI
        pce_score = score_cpi(pce)
        scores.append(pce_score)
        weights.append(0.10)

    if not scores:
        return neutral_result(NAME, "long", "FRED data fetch returned no results")

    total_weight = sum(weights)
    final_score = sum(s * w for s, w in zip(scores, weights)) / total_weight
    confidence = min(1.0, len(scores) / 4 * 0.85 + 0.1)

    return IndicatorResult(
        name=NAME,
        score=clamp(final_score),
        confidence=confidence,
        timeframe="long",
        raw_data=raw
    )
