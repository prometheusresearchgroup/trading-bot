"""
Derivatives Indicator
Data source: Binance public API (free, no key required)
Timeframe: short

Signals computed:
  - Funding rate          (positive = longs overheated; negative = shorts squeezed)
  - Long/short ratio      (extreme crowding = contrarian reversal signal)
  - Open interest change  (rising OI + rising price = trend confirmation)
  - Liquidation flow      (Binance allForceOrders — free, no key)
      4h long vs short liquidation imbalance shows who is being forced out.
      Cascade detection: 1h spike vs 24h average → contrarian fade signal.

All four endpoints are on fapi.binance.com (public, no auth).
"""

import os
import aiohttp
import asyncio
from datetime import datetime, timezone
from dotenv import load_dotenv
from .base import IndicatorResult, neutral_result, clamp

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

BINANCE_BASE = "https://fapi.binance.com"


async def _get(session: aiohttp.ClientSession, url: str, params: dict = None) -> dict | list:
    try:
        async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status == 200:
                return await resp.json()
            return {}
    except Exception:
        return {}


def score_funding_rate(rate: float) -> tuple[float, str]:
    """
    Rate is expressed as a fraction (e.g. 0.0001 = 0.01%).
    Annualized: rate * 3 * 365 * 100 = annual %
    Healthy bull: 0.01% per 8h. Extreme: >0.1% per 8h.
    Bearish (shorts paying): negative rates.
    """
    pct = rate * 100  # Convert to percentage
    if pct < -0.05:
        return 0.85, "shorts_squeezed"       # Extreme negative = capitulation = bullish
    elif pct < -0.01:
        return 0.70, "mild_negative"          # Mild short bias = bullish lean
    elif pct < 0.01:
        return 0.55, "neutral"
    elif pct < 0.05:
        return 0.45, "mild_positive"          # Healthy longs, slight caution
    elif pct < 0.10:
        return 0.30, "elevated"               # Longs overheated, watch for squeeze
    else:
        return 0.15, "extreme_positive"       # Very likely squeeze incoming


def score_funding_rate_enhanced(rates: list[float]) -> tuple[float, str, dict]:
    """
    Enhanced funding rate scoring using delta and z-score analysis.
    Three Musketeers consensus: extract more from the strongest predictor.

    rates: list of funding rates (oldest first, most recent last),
           each as fraction (e.g. 0.0001 = 0.01%).

    Returns: (score, label, metadata_dict)

    Enhancements over base score:
      Delta (8h change): rising funding → bearish adjustment, falling → bullish
      Z-score (vs 7-day history): extremes strengthen the signal
      Interaction: extreme z-score + reversing delta = squeeze forming
    """
    if not rates:
        return 0.50, "no_data", {}

    current = rates[-1]
    base_score, base_label = score_funding_rate(current)

    meta = {}
    adjustment = 0.0

    # --- Delta: 8-hour change ---
    if len(rates) >= 2:
        delta = current - rates[-2]
        delta_pct = delta * 100
        meta["funding_delta_8h_pct"] = round(delta_pct, 5)
        # Rising funding (more long crowding) → bearish → lower score
        # Falling funding → bullish → higher score
        adjustment += clamp(-delta_pct * 4, -0.08, 0.08)

    # --- Z-score: current vs 7-day history ---
    if len(rates) >= 9:  # At least 3 days of data (3 rates/day)
        mean_r = sum(rates) / len(rates)
        variance = sum((r - mean_r) ** 2 for r in rates) / len(rates)
        std_r = variance ** 0.5
        if std_r > 1e-8:
            zscore = (current - mean_r) / std_r
            meta["funding_zscore_7d"] = round(zscore, 3)

            # High z-score (extreme positive funding) → more bearish
            # Low z-score (extreme negative) → more bullish
            if abs(zscore) > 1.5:
                adjustment += clamp(-zscore * 0.04, -0.08, 0.08)

            # Interaction: extreme + reversing = squeeze signal
            if len(rates) >= 2:
                delta = current - rates[-2]
                if zscore > 2.0 and delta < 0:
                    adjustment -= 0.05  # Longs overheated + funding dropping → squeeze
                    meta["squeeze_signal"] = "long_squeeze_forming"
                elif zscore < -2.0 and delta > 0:
                    adjustment += 0.05  # Shorts overheated + funding rising → short squeeze
                    meta["squeeze_signal"] = "short_squeeze_forming"

    final_score = clamp(base_score + adjustment)

    # Build enhanced label
    label_parts = [base_label]
    if "funding_delta_8h_pct" in meta and abs(meta["funding_delta_8h_pct"]) > 0.003:
        label_parts.append("delta_" + ("up" if meta["funding_delta_8h_pct"] > 0 else "down"))
    if "funding_zscore_7d" in meta and abs(meta["funding_zscore_7d"]) > 1.5:
        label_parts.append(f"z{meta['funding_zscore_7d']:+.1f}")
    if "squeeze_signal" in meta:
        label_parts.append(meta["squeeze_signal"])

    meta["base_score"] = round(base_score, 4)
    meta["adjustment"] = round(adjustment, 4)

    return final_score, "|".join(label_parts), meta


def score_long_short_ratio(ratio: float) -> float:
    """
    Contrarian signal: extreme longs = likely reversal down.
    ratio = longs / (longs + shorts)
    > 0.65 = very crowded long (bearish)
    < 0.40 = very crowded short (bullish)
    """
    if ratio > 0.70:
        return 0.15
    elif ratio > 0.60:
        return 0.30
    elif ratio > 0.50:
        return 0.45
    elif ratio > 0.40:
        return 0.60
    else:
        return 0.80


def score_open_interest_change(oi_change_pct: float, price_change_pct: float) -> float:
    """
    Rising OI + Rising price = strong bull trend.
    Rising OI + Falling price = strong bear trend.
    Falling OI = deleveraging (uncertain).
    """
    if oi_change_pct > 5 and price_change_pct > 1:
        return 0.80
    elif oi_change_pct > 5 and price_change_pct < -1:
        return 0.20
    elif oi_change_pct > 2 and price_change_pct > 0:
        return 0.65
    elif oi_change_pct > 2 and price_change_pct < 0:
        return 0.35
    elif oi_change_pct < -5:
        return 0.45    # Deleveraging — uncertain
    else:
        return 0.50


async def fetch_liquidation_flow(
    session: aiohttp.ClientSession,
    symbol: str = "SOLUSDT",
) -> tuple[float, float, float, float]:
    """
    Fetch forced liquidation orders from Binance for the past 24 hours.
    Returns (long_liq_usd_4h, short_liq_usd_4h, total_usd_24h, total_usd_1h).

    side="SELL" → a long position was force-closed  (long liquidation)
    side="BUY"  → a short position was force-closed (short liquidation / short squeeze)

    Binance limit: 1000 records per request, covering roughly the past 24h for SOL.
    """
    now_ms    = int(datetime.now(timezone.utc).timestamp() * 1000)
    since_ms  = now_ms - 24 * 3600 * 1000
    cut_4h    = now_ms -  4 * 3600 * 1000
    cut_1h    = now_ms -  1 * 3600 * 1000

    data = await _get(session, f"{BINANCE_BASE}/fapi/v1/allForceOrders",
                      {"symbol": symbol, "startTime": since_ms, "limit": 1000})

    if not data or not isinstance(data, list):
        return 0.0, 0.0, 0.0, 0.0

    longs_4h = shorts_4h = total_24h = total_1h = 0.0

    for event in data:
        try:
            ts    = int(event.get("time", 0))
            side  = event.get("side", "")
            qty   = float(event.get("executedQty") or event.get("origQty") or 0)
            price = float(event.get("averagePrice") or event.get("price") or 0)
            usd   = qty * price
        except (ValueError, TypeError):
            continue

        total_24h += usd
        if ts >= cut_1h:
            total_1h += usd
        if ts >= cut_4h:
            if side == "SELL":    # Long liquidated
                longs_4h += usd
            elif side == "BUY":   # Short liquidated
                shorts_4h += usd

    return longs_4h, shorts_4h, total_24h, total_1h


def score_liquidation_flow(
    longs_4h: float,
    shorts_4h: float,
    total_24h: float,
    total_1h: float,
) -> tuple[float, str]:
    """
    Derive a directional signal from who is being forced out of their positions.

    Direction signal (4h window):
      Shorts squeezed (BUY side dominates) → bullish: market hunting short stops
      Longs cascading (SELL side dominates) → bearish: leveraged longs getting wiped

    Cascade contrarian (1h spike):
      If 1h liquidations > 5× the hourly 24h average, a cascade is underway.
      Post-cascade mean reversion is likely → invert the direction signal.
    """
    MIN_USD = 500_000   # Ignore noise below $500k in 4h window

    total_4h = longs_4h + shorts_4h
    if total_4h < MIN_USD:
        return 0.50, "insufficient_volume"

    short_fraction = shorts_4h / total_4h   # Fraction that are short liquidations

    if short_fraction > 0.70:
        base, label = 0.78, "short_squeeze"
    elif short_fraction > 0.55:
        base, label = 0.63, "mild_short_pressure"
    elif short_fraction > 0.45:
        base, label = 0.50, "balanced"
    elif short_fraction > 0.30:
        base, label = 0.38, "mild_long_pressure"
    else:
        base, label = 0.22, "long_cascade"

    # Cascade contrarian: 1h spike signals exhaustion → fade the move
    hourly_avg = total_24h / 24 if total_24h > 0 else 1.0
    if total_1h > hourly_avg * 5:
        base  = 1.0 - base
        label = f"cascade_reversal_{label}"

    return clamp(base), label


async def fetch(symbol: str = "SOLUSDT") -> IndicatorResult:
    NAME = "derivatives"
    raw = {}
    scores = []
    weights = []

    async with aiohttp.ClientSession() as session:

        # Fire all four requests concurrently
        funding_task = _get(session, f"{BINANCE_BASE}/fapi/v1/fundingRate",
                            {"symbol": symbol, "limit": 30})
        ls_task      = _get(session, f"{BINANCE_BASE}/futures/data/topLongShortPositionRatio",
                            {"symbol": symbol, "period": "1h", "limit": 1})
        oi_task      = _get(session, f"{BINANCE_BASE}/futures/data/openInterestHist",
                            {"symbol": symbol, "period": "1h", "limit": 25})
        price_task   = _get(session, f"{BINANCE_BASE}/fapi/v1/klines",
                            {"symbol": symbol, "interval": "1h", "limit": 2})
        liq_task     = fetch_liquidation_flow(session, symbol)

        funding_data, ls_data, oi_data, price_data, liq_result = await asyncio.gather(
            funding_task, ls_task, oi_task, price_task, liq_task
        )

        # --- Funding Rate (weight 0.30) — enhanced with delta + z-score ---
        if funding_data and isinstance(funding_data, list) and len(funding_data) > 0:
            all_rates = [float(r.get("fundingRate", 0)) for r in funding_data]
            latest_rate = all_rates[-1]
            raw["funding_rate_pct"] = round(latest_rate * 100, 5)
            rate_score, rate_label, rate_meta = score_funding_rate_enhanced(all_rates)
            raw["funding_label"] = rate_label
            raw.update(rate_meta)
            scores.append(rate_score)
            weights.append(0.30)

        # --- Long/Short Ratio (weight 0.25) ---
        if ls_data and isinstance(ls_data, list):
            ls_ratio_raw = float(ls_data[-1].get("longShortRatio", 1.0))
            ls_fraction  = ls_ratio_raw / (1 + ls_ratio_raw)
            raw["long_short_ratio"] = round(ls_ratio_raw, 3)
            raw["long_fraction"]    = round(ls_fraction, 3)
            ls_score = score_long_short_ratio(ls_fraction)
            scores.append(ls_score)
            weights.append(0.25)

        # --- Open Interest (weight 0.20) ---
        if oi_data and isinstance(oi_data, list) and len(oi_data) >= 2:
            oi_now  = float(oi_data[-1].get("sumOpenInterest", 0))
            oi_prev = float(oi_data[0].get("sumOpenInterest", 1))
            oi_change_pct = (oi_now - oi_prev) / oi_prev * 100 if oi_prev else 0
            raw["open_interest_change_pct_24h"] = round(oi_change_pct, 2)

            price_change_pct = 0.0
            if price_data and isinstance(price_data, list) and len(price_data) >= 2:
                p_now  = float(price_data[-1][4])
                p_prev = float(price_data[0][4])
                price_change_pct = (p_now - p_prev) / p_prev * 100 if p_prev else 0
                raw["price_change_pct_1h"] = round(price_change_pct, 3)

            oi_score = score_open_interest_change(oi_change_pct, price_change_pct)
            scores.append(oi_score)
            weights.append(0.20)

        # --- Liquidation Flow (weight 0.25) ---
        longs_4h, shorts_4h, total_24h, total_1h = liq_result
        raw["liq_long_usd_4h"]  = round(longs_4h)
        raw["liq_short_usd_4h"] = round(shorts_4h)
        raw["liq_total_usd_24h"] = round(total_24h)
        raw["liq_total_usd_1h"]  = round(total_1h)

        liq_score, liq_label = score_liquidation_flow(longs_4h, shorts_4h, total_24h, total_1h)
        raw["liq_flow_label"] = liq_label
        if liq_label != "insufficient_volume":
            scores.append(liq_score)
            weights.append(0.25)

    if not scores:
        return neutral_result(NAME, "short", "Binance derivatives fetch failed")

    total_weight = sum(weights)
    final_score  = sum(s * w for s, w in zip(scores, weights)) / total_weight
    # Confidence scales with how many of the 4 signals responded
    confidence   = min(1.0, len(scores) / 4 * 0.85 + 0.10)

    return IndicatorResult(
        name=NAME,
        score=clamp(final_score),
        confidence=confidence,
        timeframe="short",
        raw_data=raw
    )
