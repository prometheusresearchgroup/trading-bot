"""
Historical Indicators
Wraps the live indicator scoring logic to operate on pre-cached data instead
of making live API calls. No network access — reads from data_cache dicts only.

Each function:
  - Takes a target_date and the relevant cache maps
  - Slices data up to target_date (no look-ahead)
  - Calls the same scoring functions used by the live indicators
  - Returns IndicatorResult identical in structure to the live version
"""

import sys
import os
from datetime import date
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indicators.base import IndicatorResult, neutral_result, clamp

# Import scoring functions directly from live indicators (no duplication)
from indicators.technical import (
    rsi, macd, bollinger_position, sma_crossover_score, volume_trend_score
)
from indicators.stock_market import trend_score, score_vix
from indicators.qqq import ma_stack_score, rate_of_change
from indicators.sentiment_grok import score_fear_greed
from indicators.derivatives import (
    score_funding_rate, score_long_short_ratio, score_open_interest_change
)
from indicators.rangefinder import range_position, score_rangefinder, btc_correlation_adjustment

from backtester.data_cache import (
    get_closes_up_to, get_volumes_up_to, get_highs_up_to, get_lows_up_to
)

# Lookback windows needed per indicator
TECHNICAL_LOOKBACK   = 210   # 200 for SMA200 + buffer
STOCK_SPY_LOOKBACK   = 60    # 50 for long MA
STOCK_VIX_LOOKBACK   = 30
STOCK_GLD_LOOKBACK   = 30
QQQ_LOOKBACK         = 60    # 50 for MA50
FNG_LOOKBACK         = 7     # 7-day trend for F&G


# ── Technical ─────────────────────────────────────────────────────────────────

def technical_historical(
    target_date: date,
    close_map: dict,     # {date_str: close_price} — SOL or BTC
    volume_map: dict,
) -> IndicatorResult:
    """
    Compute technical indicator scores for a given historical date.
    Uses the same RSI/MACD/BB/SMA/Volume logic as the live indicator.
    """
    NAME = "technical"

    prices  = get_closes_up_to(close_map, target_date, TECHNICAL_LOOKBACK)
    volumes = get_volumes_up_to(volume_map, target_date, TECHNICAL_LOOKBACK)

    if len(prices) < 30:
        return neutral_result(NAME, "both", f"Insufficient price history at {target_date}")

    scores  = []
    weights = []
    raw     = {}

    # RSI
    rsi_val = rsi(prices)
    if rsi_val is not None:
        raw["rsi"] = round(rsi_val, 2)
        if rsi_val <= 30:
            rsi_score = clamp(0.85 + (30 - rsi_val) / 30 * 0.15)
        elif rsi_val >= 70:
            rsi_score = clamp(0.15 - (rsi_val - 70) / 30 * 0.15)
        else:
            rsi_score = clamp(0.5 + (50 - rsi_val) / 50 * 0.35)
        scores.append(rsi_score)
        weights.append(0.30)

    # MACD
    macd_val, signal_val, histogram_val = macd(prices)
    if macd_val is not None:
        raw["macd_histogram"] = round(histogram_val, 4)
        price_scale = prices[-1] if prices[-1] > 0 else 1
        norm_hist   = histogram_val / (price_scale * 0.02)
        macd_score  = clamp(0.5 + norm_hist * 0.4)
        scores.append(macd_score)
        weights.append(0.25)

    # Bollinger Bands
    bb_pos = bollinger_position(prices)
    if bb_pos is not None:
        raw["bollinger_position"] = round(bb_pos, 3)
        bb_score = clamp(1.0 - bb_pos)
        if bb_pos < 0.1:
            bb_score = 0.80
        elif bb_pos > 0.9:
            bb_score = 0.20
        scores.append(bb_score)
        weights.append(0.20)

    # SMA crossover
    sma_score = sma_crossover_score(prices)
    if sma_score is not None:
        raw["sma_50_200"] = round(sma_score, 3)
        scores.append(sma_score)
        weights.append(0.15)

    # Volume trend
    if volumes:
        vol_score = volume_trend_score(volumes, prices)
        raw["volume_trend"] = round(vol_score, 3)
        scores.append(vol_score)
        weights.append(0.10)

    if not scores:
        return neutral_result(NAME, "both", "No technical signals available")

    total_weight = sum(weights)
    final_score  = sum(s * w for s, w in zip(scores, weights)) / total_weight
    confidence   = min(1.0, len(scores) / 5 * 0.9 + 0.1)

    raw["price_current"] = round(prices[-1], 4) if prices else 0

    return IndicatorResult(
        name=NAME,
        score=clamp(final_score),
        confidence=confidence,
        timeframe="both",
        raw_data=raw,
    )


# ── Stock market ──────────────────────────────────────────────────────────────

def stock_market_historical(
    target_date: date,
    spy_map: dict,
    vix_map: dict,
    gld_map: dict,
) -> IndicatorResult:
    """Compute stock_market indicator for a historical date."""
    NAME = "stock_market"
    raw     = {}
    scores  = []
    weights = []

    spy_closes = get_closes_up_to(spy_map, target_date, STOCK_SPY_LOOKBACK)
    vix_closes = get_closes_up_to(vix_map, target_date, STOCK_VIX_LOOKBACK)
    gld_closes = get_closes_up_to(gld_map, target_date, STOCK_GLD_LOOKBACK)

    # SPY trend
    if len(spy_closes) >= 50:
        spy_score = trend_score(spy_closes)
        raw["spy_trend_score"] = round(spy_score, 3)
        raw["spy_price"] = round(spy_closes[-1], 2)
        if len(spy_closes) >= 21:
            raw["spy_20d_change_pct"] = round(
                (spy_closes[-1] - spy_closes[-21]) / spy_closes[-21] * 100, 2
            )
        scores.append(spy_score)
        weights.append(0.40)

    # VIX
    if vix_closes:
        vix_now   = vix_closes[-1]
        vix_score = score_vix(vix_now)
        raw["vix_level"]  = round(vix_now, 2)
        raw["vix_score"]  = round(vix_score, 3)
        scores.append(vix_score)
        weights.append(0.40)

    # Gold vs SPY divergence
    if gld_closes and len(gld_closes) >= 10 and len(spy_closes) >= 10:
        gld_change = (gld_closes[-1] - gld_closes[-10]) / gld_closes[-10]
        spy_change = (spy_closes[-1] - spy_closes[-10]) / spy_closes[-10]
        divergence = spy_change - gld_change
        safety_score = clamp(0.5 + divergence * 5)
        raw["gld_spy_divergence"] = round(divergence, 4)
        raw["safety_score"]       = round(safety_score, 3)
        scores.append(safety_score)
        weights.append(0.20)

    if not scores:
        return neutral_result(NAME, "long", f"Insufficient market data at {target_date}")

    total_weight = sum(weights)
    final_score  = sum(s * w for s, w in zip(scores, weights)) / total_weight
    confidence   = min(1.0, len(scores) / 3 * 0.85 + 0.1)

    return IndicatorResult(
        name=NAME,
        score=clamp(final_score),
        confidence=confidence,
        timeframe="long",
        raw_data=raw,
    )


# ── QQQ ───────────────────────────────────────────────────────────────────────

def qqq_historical(
    target_date: date,
    qqq_map: dict,
    spy_map: dict,
) -> IndicatorResult:
    """Compute QQQ indicator for a historical date."""
    NAME = "qqq"
    raw     = {}
    scores  = []
    weights = []

    qqq_closes = get_closes_up_to(qqq_map, target_date, QQQ_LOOKBACK)
    spy_closes = get_closes_up_to(spy_map, target_date, 30)

    if not qqq_closes or len(qqq_closes) < 20:
        return neutral_result(NAME, "both", f"Insufficient QQQ data at {target_date}")

    raw["qqq_price"] = round(qqq_closes[-1], 2)

    # MA stack
    stack = ma_stack_score(qqq_closes)
    raw["qqq_ma_stack"] = round(stack, 3)
    scores.append(stack)
    weights.append(0.40)

    # 5-day ROC
    roc5       = rate_of_change(qqq_closes, 5)
    roc5_score = clamp(0.5 + roc5 / 10)
    raw["qqq_roc_5d"] = round(roc5, 3)
    scores.append(roc5_score)
    weights.append(0.30)

    # QQQ vs SPY relative strength
    if spy_closes and len(spy_closes) >= 10 and len(qqq_closes) >= 10:
        qqq_change = (qqq_closes[-1] - qqq_closes[-10]) / qqq_closes[-10]
        spy_change = (spy_closes[-1] - spy_closes[-10]) / spy_closes[-10]
        rs         = qqq_change - spy_change
        rs_score   = clamp(0.5 + rs * 10)
        raw["qqq_vs_spy_rs"] = round(rs, 4)
        scores.append(rs_score)
        weights.append(0.30)

    total_weight = sum(weights)
    final_score  = sum(s * w for s, w in zip(scores, weights)) / total_weight
    confidence   = min(1.0, len(scores) / 3 * 0.85 + 0.1)

    return IndicatorResult(
        name=NAME,
        score=clamp(final_score),
        confidence=confidence,
        timeframe="both",
        raw_data=raw,
    )


# ── Fear & Greed ──────────────────────────────────────────────────────────────

def fear_greed_historical(
    target_date: date,
    fng_records: list[dict],   # [{date, value, label}] sorted oldest→newest
) -> IndicatorResult:
    """
    Compute Fear & Greed score for a historical date.
    Returns only the F&G component (no Grok portion available historically).

    Improvements over naive 7-day window:
      - 14-day lookback for better regime detection
      - Persistence score: days in extreme zone amplifies contrarian confidence
      - Recovery signal: F&G rising from fear floor = timing confirmation
    """
    NAME = "sentiment_grok"

    entries = [r for r in fng_records if r["date"] <= target_date.isoformat()]
    if not entries:
        return neutral_result(NAME, "short", f"No F&G data at {target_date}")

    # Use up to 14 days
    recent_14 = entries[-14:]

    current_val = recent_14[-1]["value"]
    fg_label    = recent_14[-1]["label"]
    val_3d_ago  = recent_14[-4]["value"] if len(recent_14) >= 4 else current_val
    val_7d_ago  = recent_14[-8]["value"] if len(recent_14) >= 8 else recent_14[0]["value"]

    trend_7d = current_val - val_7d_ago
    fg_base  = score_fear_greed(current_val, trend_7d)

    # Days in extreme zones over past 7 days
    last7_vals     = [r["value"] for r in recent_14[-7:]]
    days_in_fear   = sum(1 for v in last7_vals if v < 30)
    days_in_greed  = sum(1 for v in last7_vals if v > 70)

    # Recovery / continuation adjustment
    # Contrarian signal is strongest when: been in extreme for 4+ days AND starting to reverse
    recovery_adj = 0.0
    if days_in_fear >= 4 and current_val > val_3d_ago:
        recovery_adj = +0.07    # Fear floor + recovery started → stronger buy
    elif days_in_fear >= 2 and current_val < val_3d_ago - 5:
        recovery_adj = -0.05    # Still deepening into fear → signal premature
    elif days_in_greed >= 4 and current_val < val_3d_ago:
        recovery_adj = -0.07    # Greed peak + reversal started → stronger sell
    elif days_in_greed >= 2 and current_val > val_3d_ago + 5:
        recovery_adj = +0.05    # Deepening into greed → signal premature

    final_score = clamp(fg_base + recovery_adj)

    # Confidence: higher when persistent extreme gives clearer contrarian setup
    if days_in_fear >= 4 or days_in_greed >= 4:
        confidence = 0.72
    else:
        confidence = 0.65

    raw = {
        "fear_greed_value":    current_val,
        "fear_greed_label":    recent_14[-1]["label"],
        "fear_greed_7d_trend": current_val - val_7d_ago,
        "days_in_fear_7d":     days_in_fear,
        "days_in_greed_7d":    days_in_greed,
        "recovery_adj":        round(recovery_adj, 3),
        "grok_available":      False,
    }

    return IndicatorResult(
        name=NAME,
        score=final_score,
        confidence=confidence,
        timeframe="short",
        raw_data=raw,
    )


# ── Domestic Market — ETF Money Flow ─────────────────────────────────────────

def domestic_market_historical(
    target_date: date,
    spy_map: dict,       # {date_str: close}
    spy_vol_map: dict,   # {date_str: volume}
    qqq_map: dict,       # {date_str: close}
    qqq_vol_map: dict,   # {date_str: volume}
) -> IndicatorResult:
    """
    ETF money flow proxy for domestic institutional sentiment.
    Measures buying vs selling pressure in SPY and QQQ via volume patterns.

    Logic: volume on up-close days = buying (inflow signal → bullish)
           volume on down-close days = selling (outflow signal → bearish)
    Score = up_volume / (up_volume + down_volume) over 20 trading days.
    Maps naturally to 0-1 and complements the FRED macro version of this indicator.
    """
    NAME = "domestic_market"
    LOOKBACK = 21  # 21 closes → 20 daily changes; 21 volumes for the same days

    spy_closes  = get_closes_up_to(spy_map,      target_date, LOOKBACK)
    spy_volumes = get_volumes_up_to(spy_vol_map,  target_date, LOOKBACK)
    qqq_closes  = get_closes_up_to(qqq_map,      target_date, LOOKBACK)
    qqq_volumes = get_volumes_up_to(qqq_vol_map,  target_date, LOOKBACK)

    def money_flow(closes: list, volumes: list) -> Optional[float]:
        """Volume-weighted directional money flow score."""
        n = min(len(closes), len(volumes))
        if n < 5:
            return None
        up_vol = down_vol = 0.0
        for i in range(1, n):
            # Close i vs close i-1 = direction; volume i = the day's activity
            if closes[i] > closes[i - 1]:
                up_vol   += volumes[i]
            elif closes[i] < closes[i - 1]:
                down_vol += volumes[i]
        total = up_vol + down_vol
        return up_vol / total if total > 0 else 0.5

    scores  = []
    weights = []
    raw     = {}

    spy_flow = money_flow(spy_closes, spy_volumes)
    if spy_flow is not None:
        raw["spy_money_flow"] = round(spy_flow, 3)
        scores.append(spy_flow)
        weights.append(0.55)

    qqq_flow = money_flow(qqq_closes, qqq_volumes)
    if qqq_flow is not None:
        raw["qqq_money_flow"] = round(qqq_flow, 3)
        scores.append(qqq_flow)
        weights.append(0.45)

    if not scores:
        return neutral_result(NAME, "long", f"Insufficient ETF volume data at {target_date}")

    total_w = sum(weights)
    final   = sum(s * w for s, w in zip(scores, weights)) / total_w
    # Confidence proportional to data availability; volume data is high quality
    confidence = min(0.78, 0.55 + len(scores) * 0.10)

    return IndicatorResult(
        name=NAME,
        score=clamp(final),
        confidence=confidence,
        timeframe="long",
        raw_data=raw,
    )


# ── Rangefinder ───────────────────────────────────────────────────────────────

RANGEFINDER_LOOKBACK = 14

def rangefinder_historical(
    target_date: date,
    close_map: dict,              # {date_str: close_price} — target asset (SOL)
    high_map: dict,               # {date_str: daily_high}  — target asset
    low_map: dict,                # {date_str: daily_low}   — target asset
    btc_close_map: dict = None,   # BTC closes for correlation layer (None = skip)
    btc_high_map:  dict = None,   # BTC highs
    btc_low_map:   dict = None,   # BTC lows
) -> IndicatorResult:
    """
    Compute rangefinder score for a historical date using actual OHLC high/low.
    Uses 14-day rolling high/low for liquidation wall estimation — no look-ahead:
    the range window is the 14 days prior to target_date (today's high/low excluded).

    BTC correlation layer applied when btc_*_map args are provided (SOL only).
    Mirrors the live indicator's btc_correlation_adjustment() logic exactly.
    """
    NAME = "rangefinder"

    prices = get_closes_up_to(close_map, target_date, RANGEFINDER_LOOKBACK + 2)

    if len(prices) < RANGEFINDER_LOOKBACK + 1:
        return neutral_result(NAME, "short", f"Insufficient price history at {target_date}")

    close      = prices[-1]
    prev_close = prices[-2]

    # Fetch LOOKBACK+1 highs/lows up to and including target_date, then drop today.
    # This gives exactly 14 days of prior OHLC — no look-ahead.
    highs = get_highs_up_to(high_map, target_date, RANGEFINDER_LOOKBACK + 1)
    lows  = get_lows_up_to(low_map,   target_date, RANGEFINDER_LOOKBACK + 1)
    window_highs = highs[:-1]   # exclude today's high
    window_lows  = lows[:-1]    # exclude today's low

    if len(window_highs) < RANGEFINDER_LOOKBACK or len(window_lows) < RANGEFINDER_LOOKBACK:
        return neutral_result(NAME, "short", f"Insufficient OHLC history at {target_date}")

    range_high = max(window_highs)
    range_low  = min(window_lows)

    if range_high == range_low:
        return neutral_result(NAME, "short", f"Zero price range at {target_date}")

    momentum_pct = (close - prev_close) / prev_close * 100 if prev_close > 0 else 0.0
    position     = range_position(close, range_high, range_low)
    score, conf, label = score_rangefinder(position, momentum_pct)

    raw = {
        "range_position":   round(position, 3),
        "range_high_14d":   round(range_high, 4),
        "range_low_14d":    round(range_low, 4),
        "momentum_pct_1d":  round(momentum_pct, 3),
        "signal_label":     label,
        "data_source":      "ohlc",
        "btc_correlation":  "btc_unavailable",
    }

    # ── BTC correlation layer ──────────────────────────────────────────────────
    if btc_close_map and btc_high_map and btc_low_map:
        btc_prices = get_closes_up_to(btc_close_map, target_date, RANGEFINDER_LOOKBACK + 2)
        btc_highs  = get_highs_up_to(btc_high_map,   target_date, RANGEFINDER_LOOKBACK + 1)
        btc_lows   = get_lows_up_to(btc_low_map,     target_date, RANGEFINDER_LOOKBACK + 1)
        btc_window_highs = btc_highs[:-1]
        btc_window_lows  = btc_lows[:-1]

        if (len(btc_prices) >= RANGEFINDER_LOOKBACK + 1
                and len(btc_window_highs) >= RANGEFINDER_LOOKBACK
                and len(btc_window_lows)  >= RANGEFINDER_LOOKBACK):
            btc_close      = btc_prices[-1]
            btc_prev_close = btc_prices[-2]
            btc_range_high = max(btc_window_highs)
            btc_range_low  = min(btc_window_lows)

            if btc_range_high > btc_range_low:
                btc_momentum = (
                    (btc_close - btc_prev_close) / btc_prev_close * 100
                    if btc_prev_close > 0 else 0.0
                )
                btc_position = range_position(btc_close, btc_range_high, btc_range_low)
                adj, btc_corr_label = btc_correlation_adjustment(
                    position, momentum_pct, btc_position, btc_momentum
                )
                conf = clamp(min(0.90, conf + adj))
                raw["btc_correlation"] = btc_corr_label
                raw["btc_position"]    = round(btc_position, 3)
                raw["data_source"]     = "ohlc+btc_corr"
        else:
            raw["btc_correlation"] = "btc_insufficient_data"

    return IndicatorResult(
        name=NAME,
        score=score,
        confidence=conf,
        timeframe="short",
        raw_data=raw,
    )


# ── Derivatives ───────────────────────────────────────────────────────────────

def derivatives_historical(
    target_date: date,
    deriv_map: dict,   # {date_str: {funding_rate_8h_avg?, ls_ratio?, oi?}}
    close_map: dict,   # {date_str: close_price} — for price change in OI scoring
) -> IndicatorResult:
    """
    Compute derivatives indicator for a historical date using cached Binance data.
    Three signals available (liquidation flow endpoint was deprecated by Binance):
      - Funding rate (weight 0.30): sentiment from perpetual funding
      - Long/short ratio (weight 0.25): crowding / contrarian setup
      - OI change (weight 0.20): open interest trend vs price direction

    Weights are the same as the live indicator; normalization handles the missing
    liquidation flow signal automatically (total_weight in denominator).
    """
    NAME = "derivatives"

    target_str = target_date.isoformat()
    rec = deriv_map.get(target_str)
    if not rec:
        return neutral_result(NAME, "short", f"No derivatives data at {target_date}")

    scores:  list[float] = []
    weights: list[float] = []
    raw:     dict        = {}

    # ── Funding Rate (weight 0.30) ─────────────────────────────────────────────
    if "funding_rate_8h_avg" in rec:
        rate = rec["funding_rate_8h_avg"]
        rate_score, rate_label = score_funding_rate(rate)
        raw["funding_rate_pct"] = round(rate * 100, 5)
        raw["funding_label"]    = rate_label
        scores.append(rate_score)
        weights.append(0.30)

    # ── Long/Short Ratio (weight 0.25) ─────────────────────────────────────────
    if "ls_ratio" in rec:
        ls_ratio_raw = rec["ls_ratio"]
        ls_fraction  = ls_ratio_raw / (1 + ls_ratio_raw)
        raw["long_short_ratio"] = round(ls_ratio_raw, 3)
        raw["long_fraction"]    = round(ls_fraction, 3)
        ls_score = score_long_short_ratio(ls_fraction)
        scores.append(ls_score)
        weights.append(0.25)

    # ── Open Interest Change (weight 0.20) ─────────────────────────────────────
    if "oi" in rec:
        oi_now = rec["oi"]
        # Find most recent previous date in deriv_map
        prev_dates = sorted(d for d in deriv_map if d < target_str and "oi" in deriv_map[d])
        oi_prev = deriv_map[prev_dates[-1]]["oi"] if prev_dates else None

        if oi_prev and oi_prev > 0:
            oi_change_pct = (oi_now - oi_prev) / oi_prev * 100

            # Price change from close_map
            prev_price_dates = sorted(d for d in close_map if d < target_str)
            price_change_pct = 0.0
            if prev_price_dates and target_str in close_map:
                p_now  = close_map[target_str]
                p_prev = close_map[prev_price_dates[-1]]
                price_change_pct = (p_now - p_prev) / p_prev * 100 if p_prev else 0.0

            raw["open_interest_change_pct"] = round(oi_change_pct, 2)
            raw["price_change_pct_1d"]      = round(price_change_pct, 3)
            oi_score = score_open_interest_change(oi_change_pct, price_change_pct)
            scores.append(oi_score)
            weights.append(0.20)

    if not scores:
        return neutral_result(NAME, "short", f"No valid derivatives signals at {target_date}")

    total_weight = sum(weights)
    final_score  = sum(s * w for s, w in zip(scores, weights)) / total_weight
    # 3 of 4 live signals available (liquidation deprecated); scale confidence accordingly
    confidence   = min(1.0, len(scores) / 4 * 0.85 + 0.10)

    return IndicatorResult(
        name=NAME,
        score=clamp(final_score),
        confidence=confidence,
        timeframe="short",
        raw_data=raw,
    )


# ── Convenience wrapper ───────────────────────────────────────────────────────

def compute_all_historical(
    target_date: date,
    asset: str,           # "SOL" or "BTC"
    cache: dict,          # output of data_cache.load_all()
) -> dict[str, IndicatorResult]:
    """
    Compute all available historical indicators for a given date and asset.
    Returns dict of {indicator_name: IndicatorResult}.
    Unavailable indicators (need API keys) return neutral_result.
    """
    # Select asset price data
    ohlcv_key = "sol" if asset == "SOL" else "btc"
    ohlcv     = cache[ohlcv_key]
    close_map = {r["date"]: r["close"]              for r in ohlcv}
    high_map  = {r["date"]: r.get("high", r["close"]) for r in ohlcv}
    low_map   = {r["date"]: r.get("low",  r["close"]) for r in ohlcv}
    vol_map   = {r["date"]: r.get("volume", 0)      for r in ohlcv}

    spy_map     = {r["date"]: r["close"]           for r in cache["spy"]}
    spy_vol_map = {r["date"]: r.get("volume", 0)  for r in cache["spy"]}
    qqq_map     = {r["date"]: r["close"]           for r in cache["qqq"]}
    qqq_vol_map = {r["date"]: r.get("volume", 0)  for r in cache["qqq"]}
    vix_map     = {r["date"]: r["close"]           for r in cache["vix"]}
    gld_map     = {r["date"]: r["close"]           for r in cache["gld"]}
    fng         = cache["fng"]

    deriv_key = "deriv_sol" if asset == "SOL" else "deriv_btc"
    deriv_map = {r["date"]: r for r in cache.get(deriv_key, [])}

    results = {}

    results["technical"]       = technical_historical(target_date, close_map, vol_map)
    results["stock_market"]    = stock_market_historical(target_date, spy_map, vix_map, gld_map)
    results["qqq"]             = qqq_historical(target_date, qqq_map, spy_map)
    results["sentiment_grok"]  = fear_greed_historical(target_date, fng)
    results["domestic_market"] = domestic_market_historical(
        target_date, spy_map, spy_vol_map, qqq_map, qqq_vol_map
    )
    results["derivatives"]     = derivatives_historical(target_date, deriv_map, close_map)
    # BTC correlation maps — only relevant when computing an altcoin (SOL)
    if asset == "SOL":
        btc_ohlcv     = cache["btc"]
        btc_close_map = {r["date"]: r["close"]              for r in btc_ohlcv}
        btc_high_map  = {r["date"]: r.get("high", r["close"]) for r in btc_ohlcv}
        btc_low_map   = {r["date"]: r.get("low",  r["close"]) for r in btc_ohlcv}
        results["rangefinder"] = rangefinder_historical(
            target_date, close_map, high_map, low_map,
            btc_close_map, btc_high_map, btc_low_map,
        )
    else:
        results["rangefinder"] = rangefinder_historical(target_date, close_map, high_map, low_map)

    # Unavailable indicators — return neutral (confidence=0 → zero effective weight)
    unavailable = [
        "drift_liquidations", "whale_activity",
        "exchange_flows", "geopolitical",
        "intl_relations", "intl_trade",
    ]
    for name in unavailable:
        results[name] = neutral_result(name, "both", "Not available in backtest (no API key)")

    return results
