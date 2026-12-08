"""
Setup Scanner — Defensive Layer for Live Trading
==================================================
Detects dangerous market setups BEFORE the bot opens new positions.
Based on the Setup Library backtested patterns (2026-02-25):

  LIQUIDATION_CASCADE_SETUP: 100% directional accuracy, avg -14.9% in 5d
  LONG_SQUEEZE_SETUP: avg absolute 16.4% 5d move
  SHORT_SQUEEZE_SETUP: 69% negative outcomes (shorts were RIGHT)
  BTC_DIVERGENCE: 6-9% absolute move predictor (no directional bias)

When a dangerous setup is detected, the bot adjusts:
  - Position size multiplier (reduce exposure)
  - Confidence threshold (only trade strong signals)
  - Allowed directions (e.g., skip longs during cascade setup)

All data fetched from Binance public API — no additional keys needed.
Cached for 30 minutes to avoid hammering the API.
"""

import time
import math
import logging
import aiohttp
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

BINANCE_FAPI = "https://fapi.binance.com"
CACHE_TTL_SEC = 1800  # 30 minutes


@dataclass
class SetupResult:
    """Result of the setup scan."""
    setups_detected: list[str]       # List of active setup types
    position_size_mult: float        # 0.0-1.0 multiplier on position size
    confidence_threshold: float      # Minimum confidence to trade (default 0.55)
    blocked_directions: list[str]    # Directions to skip: ["long"], ["short"], or []
    description: str                 # Human-readable summary
    metrics: dict                    # Raw metrics for logging
    btc_confirmation: Optional[str] = None  # "long" if BTC >2% up (62% acc), None otherwise
    spread_fade_bias: Optional[str] = None   # "short" when SOL/BTC z>1.5 (72.4% reversion rate)


# Module-level cache
_cache: dict = {"result": None, "ts": 0}


async def _fetch_binance(session: aiohttp.ClientSession,
                          endpoint: str, params: dict = None) -> dict | list:
    """Fetch from Binance futures API."""
    try:
        url = f"{BINANCE_FAPI}{endpoint}"
        async with session.get(url, params=params,
                               timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status == 200:
                return await resp.json()
    except Exception as e:
        logger.debug("Setup scanner fetch error (%s): %s", endpoint, e)
    return {}


async def scan_setups(symbol: str = "SOLUSDT") -> SetupResult:
    """
    Scan current market conditions for dangerous setups.
    Returns position size adjustments and direction restrictions.

    Cached for 30 minutes — safe to call every signal tick.
    """
    now = time.time()
    if _cache["result"] and now - _cache["ts"] < CACHE_TTL_SEC:
        return _cache["result"]

    setups = []
    metrics = {}
    position_mult = 1.0
    conf_threshold = 0.55
    blocked_dirs = []

    try:
        async with aiohttp.ClientSession() as session:
            # Fetch funding rate
            fr_data = await _fetch_binance(session, "/fapi/v1/fundingRate",
                                           {"symbol": symbol, "limit": 10})
            # Fetch open interest
            oi_data = await _fetch_binance(session, "/futures/data/openInterestHist",
                                           {"symbol": symbol, "period": "1d", "limit": 8})
            # Fetch L/S ratio
            ls_data = await _fetch_binance(session, "/futures/data/globalLongShortAccountRatio",
                                           {"symbol": symbol, "period": "1d", "limit": 3})
            # Fetch recent klines for price volatility + BTC-SOL correlation (need 20+ days)
            klines = await _fetch_binance(session, "/fapi/v1/klines",
                                          {"symbol": symbol, "interval": "1d", "limit": 25})

    except Exception as e:
        logger.warning("Setup scanner data fetch failed: %s", e)
        result = SetupResult(
            setups_detected=[], position_size_mult=1.0,
            confidence_threshold=0.55, blocked_directions=[],
            description="Data fetch failed — proceeding normally",
            metrics={},
        )
        _cache["result"] = result
        _cache["ts"] = now
        return result

    # ── Parse funding rate ─────────────────────────────────────────────────
    funding_rate_bps = 0.0
    if fr_data and isinstance(fr_data, list) and len(fr_data) > 0:
        latest_fr = float(fr_data[-1].get("fundingRate", 0))
        funding_rate_bps = latest_fr * 10000
        metrics["funding_rate_bps"] = round(funding_rate_bps, 2)

    # ── Parse OI change ────────────────────────────────────────────────────
    oi_change_7d = 0.0
    if oi_data and isinstance(oi_data, list) and len(oi_data) >= 2:
        try:
            oi_latest = float(oi_data[-1].get("sumOpenInterestValue", 0))
            oi_7d_ago = float(oi_data[0].get("sumOpenInterestValue", 0))
            if oi_7d_ago > 0:
                oi_change_7d = (oi_latest - oi_7d_ago) / oi_7d_ago * 100
                metrics["oi_change_7d_pct"] = round(oi_change_7d, 2)
                metrics["oi_latest_usd"] = round(oi_latest, 0)
        except (ValueError, TypeError):
            pass

    # ── Parse L/S ratio ────────────────────────────────────────────────────
    ls_ratio = 1.0
    if ls_data and isinstance(ls_data, list) and len(ls_data) > 0:
        try:
            ls_ratio = float(ls_data[-1].get("longShortRatio", 1.0))
            metrics["ls_ratio"] = round(ls_ratio, 3)
        except (ValueError, TypeError):
            pass

    # ── Parse price volatility ─────────────────────────────────────────────
    price_change_7d = 0.0
    avg_daily_vol = 0.0
    if klines and isinstance(klines, list) and len(klines) >= 8:
        try:
            closes = [float(k[4]) for k in klines]
            if len(closes) >= 8:
                price_change_7d = (closes[-1] - closes[-8]) / closes[-8] * 100
                daily_changes = [abs(closes[i] - closes[i-1]) / closes[i-1] * 100
                                for i in range(1, len(closes))]
                avg_daily_vol = sum(daily_changes) / len(daily_changes) if daily_changes else 0
                metrics["price_change_7d_pct"] = round(price_change_7d, 2)
                metrics["avg_daily_vol_pct"] = round(avg_daily_vol, 2)
        except (ValueError, TypeError, ZeroDivisionError):
            pass

    # ── Setup Detection ────────────────────────────────────────────────────

    # 1. LIQUIDATION_CASCADE_SETUP: OI building + extreme funding + compressed vol
    cascade_conditions = 0
    if oi_change_7d > 8:
        cascade_conditions += 1
    if abs(funding_rate_bps) > 3:
        cascade_conditions += 1
    if avg_daily_vol < 2.5 and avg_daily_vol > 0:
        cascade_conditions += 1
    if ls_ratio > 2.0 or ls_ratio < 0.5:
        cascade_conditions += 1

    if cascade_conditions >= 3:
        setups.append("LIQUIDATION_CASCADE_SETUP")
        position_mult = min(position_mult, 0.25)  # 75% reduction
        conf_threshold = max(conf_threshold, 0.75)
        logger.warning("[setup_scanner] LIQUIDATION CASCADE SETUP detected! "
                      "Reducing position size to 25%%. Conditions: %d/4", cascade_conditions)

    elif cascade_conditions >= 2:
        setups.append("CASCADE_WARNING")
        position_mult = min(position_mult, 0.50)  # 50% reduction
        conf_threshold = max(conf_threshold, 0.65)
        logger.info("[setup_scanner] Cascade warning: %d/4 conditions met", cascade_conditions)

    # 2. LONG_SQUEEZE_SETUP: Extreme positive funding + high OI + price near high
    if funding_rate_bps > 3 and oi_change_7d > 5 and price_change_7d > 3:
        setups.append("LONG_SQUEEZE_SETUP")
        blocked_dirs.append("long")
        position_mult = min(position_mult, 0.50)
        logger.warning("[setup_scanner] LONG SQUEEZE SETUP detected! "
                      "Blocking long entries. FR: %.1fbps, OI: +%.1f%%",
                      funding_rate_bps, oi_change_7d)

    # 3. SHORT_SQUEEZE_SETUP (anti-contrarian): Negative funding + shorts crowded
    #    Our data shows shorts are RIGHT 69% of the time — don't go long
    if funding_rate_bps < -1 and ls_ratio < 0.8:
        setups.append("SHORT_SQUEEZE_SETUP")
        blocked_dirs.append("long")
        conf_threshold = max(conf_threshold, 0.65)
        logger.info("[setup_scanner] Short squeeze setup: negative funding + shorts "
                   "crowded. Blocking longs (shorts are right 69%% of the time)")

    # 4. EXTREME_FUNDING: Any direction — extreme funding precedes volatility
    if abs(funding_rate_bps) > 5:
        if "LIQUIDATION_CASCADE_SETUP" not in setups:
            setups.append("EXTREME_FUNDING")
            position_mult = min(position_mult, 0.60)
            logger.info("[setup_scanner] Extreme funding (%.1fbps) — reducing size 40%%",
                       funding_rate_bps)

    # 5. VOLUME_ANOMALY: Unusual volume patterns (SNR 19.6 — #1 lead indicator)
    try:
        async with aiohttp.ClientSession() as session:
            vol_klines = await _fetch_binance(session, "/fapi/v1/klines",
                                              {"symbol": symbol, "interval": "1d", "limit": 25})
        if vol_klines and isinstance(vol_klines, list) and len(vol_klines) >= 20:
            volumes = [float(k[5]) for k in vol_klines]  # quote volume
            avg_20d = sum(volumes[:-3]) / max(1, len(volumes) - 3)
            avg_3d = sum(volumes[-3:]) / 3 if len(volumes) >= 3 else avg_20d
            if avg_20d > 0:
                vol_ratio = avg_3d / avg_20d
                metrics["vol_ratio_3d_vs_20d"] = round(vol_ratio, 3)
                # Volume spike >1.8x average = something is happening
                if vol_ratio > 1.8:
                    setups.append("VOLUME_SPIKE")
                    position_mult = min(position_mult, 0.70)
                    conf_threshold = max(conf_threshold, 0.60)
                    logger.info("[setup_scanner] Volume spike detected (%.1fx average) — "
                               "reducing size 30%%", vol_ratio)
                # Very low volume (<0.5x) = liquidity risk
                elif vol_ratio < 0.5:
                    setups.append("LOW_LIQUIDITY")
                    position_mult = min(position_mult, 0.50)
                    logger.info("[setup_scanner] Low liquidity (%.2fx average) — "
                               "reducing size 50%%", vol_ratio)
    except Exception as e:
        logger.debug("Setup scanner volume analysis error: %s", e)

    # 6-7. BTC analysis: divergence + momentum confirmation + correlation gating + spread fade
    #       Single BTC fetch (25 days) for all checks.
    btc_confirm = None
    spread_fade_bias = None
    try:
        async with aiohttp.ClientSession() as session:
            btc_klines = await _fetch_binance(session, "/fapi/v1/klines",
                                              {"symbol": "BTCUSDT", "interval": "1d", "limit": 25})

        if btc_klines and isinstance(btc_klines, list) and len(btc_klines) >= 8:
            btc_closes_list = [float(k[4]) for k in btc_klines]

            # 6a. BTC_DIVERGENCE: SOL decoupled from BTC (6-9% abs move expected)
            if klines and isinstance(klines, list) and len(klines) >= 8:
                sol_closes_list = [float(k[4]) for k in klines]
                sol_7d = (sol_closes_list[-1] - sol_closes_list[-8]) / sol_closes_list[-8] * 100
                btc_7d = (btc_closes_list[-1] - btc_closes_list[-8]) / btc_closes_list[-8] * 100
                divergence = sol_7d - btc_7d
                metrics["sol_7d_change_pct"] = round(sol_7d, 2)
                metrics["btc_7d_change_pct"] = round(btc_7d, 2)
                metrics["btc_sol_divergence_pct"] = round(divergence, 2)
                if abs(divergence) > 7:
                    setups.append("BTC_DIVERGENCE")
                    position_mult = min(position_mult, 0.70)
                    logger.info("[setup_scanner] BTC-SOL divergence %.1f%% — "
                               "expect 6-9%% abs move, reducing size 30%%", divergence)

            # 6b. Rolling 20-day BTC-SOL correlation
            #     When > 0.95 (lockstep), BTC signal adds no independent info → suppress
            btc_sol_corr = None
            if (klines and isinstance(klines, list) and len(klines) >= 20
                    and len(btc_closes_list) >= 20):
                sol_closes_20 = [float(k[4]) for k in klines[-20:]]
                btc_closes_20 = btc_closes_list[-20:]
                # Daily returns
                sol_rets = [(sol_closes_20[i] - sol_closes_20[i-1]) / sol_closes_20[i-1]
                            for i in range(1, len(sol_closes_20))]
                btc_rets = [(btc_closes_20[i] - btc_closes_20[i-1]) / btc_closes_20[i-1]
                            for i in range(1, len(btc_closes_20))]
                if len(sol_rets) >= 10 and len(btc_rets) >= 10:
                    n = min(len(sol_rets), len(btc_rets))
                    sol_rets = sol_rets[:n]
                    btc_rets = btc_rets[:n]
                    mean_s = sum(sol_rets) / n
                    mean_b = sum(btc_rets) / n
                    cov = sum((s - mean_s) * (b - mean_b) for s, b in zip(sol_rets, btc_rets)) / n
                    std_s = math.sqrt(sum((s - mean_s)**2 for s in sol_rets) / n)
                    std_b = math.sqrt(sum((b - mean_b)**2 for b in btc_rets) / n)
                    if std_s > 0 and std_b > 0:
                        btc_sol_corr = cov / (std_s * std_b)
                        metrics["btc_sol_corr_20d"] = round(btc_sol_corr, 4)

            # 6c. SOL/BTC spread fade (one-directional)
            #     z>1.5 (SOL overvalued vs BTC) reverts 72.4% within 10d → short bias
            #     z<-1.5 only 35.6% reversion → NOT exploitable, skip
            if (klines and isinstance(klines, list) and len(klines) >= 20
                    and len(btc_closes_list) >= 20):
                sol_closes_all = [float(k[4]) for k in klines]
                # SOL/BTC price ratio over last 20 days
                spread_ratios = []
                n_spread = min(len(sol_closes_all), len(btc_closes_list))
                for i in range(max(0, n_spread - 20), n_spread):
                    if btc_closes_list[i] > 0:
                        spread_ratios.append(sol_closes_all[i] / btc_closes_list[i])

                if len(spread_ratios) >= 15:
                    spread_mean = sum(spread_ratios) / len(spread_ratios)
                    spread_std = math.sqrt(
                        sum((r - spread_mean) ** 2 for r in spread_ratios) / len(spread_ratios))
                    if spread_std > 0:
                        spread_z = (spread_ratios[-1] - spread_mean) / spread_std
                        metrics["spread_sol_btc_z"] = round(spread_z, 3)
                        metrics["spread_sol_btc_ratio"] = round(spread_ratios[-1], 8)

                        if spread_z > 1.5:
                            # SOL overvalued vs BTC — 72.4% chance of mean reversion
                            spread_fade_bias = "short"
                            logger.info(
                                "[setup_scanner] SOL/BTC spread fade: z=%.2f (>1.5) — "
                                "short bias active (72.4%% 10d reversion rate)", spread_z)
                        # z < -1.5: 35.6% reversion — NOT exploitable, no action

            # 7. BTC_MOMENTUM_CONFIRMATION: BTC >2% up today → long SOL confirmation
            #    62% accuracy (100 trades, 610 days, +0.77% avg return)
            #    Gated: suppressed when BTC-SOL correlation > 0.95 (lockstep = no independent info)
            if len(btc_klines) >= 2:
                btc_open = float(btc_klines[-1][1])
                btc_close = float(btc_klines[-1][4])
                if btc_open > 0:
                    btc_daily_pct = (btc_close - btc_open) / btc_open * 100
                    metrics["btc_daily_change_pct"] = round(btc_daily_pct, 2)
                    if btc_daily_pct > 2.0:
                        # Correlation gate: only confirm when correlation < 0.95
                        if btc_sol_corr is not None and btc_sol_corr > 0.95:
                            logger.info("[setup_scanner] BTC +%.1f%% but corr=%.3f (lockstep) "
                                       "— suppressing confirmation (no independent signal)",
                                       btc_daily_pct, btc_sol_corr)
                        else:
                            btc_confirm = "long"
                            corr_str = f", corr={btc_sol_corr:.3f}" if btc_sol_corr else ""
                            logger.info("[setup_scanner] BTC confirmation: +%.1f%% today%s → "
                                       "long SOL confirmation active (62%% historical accuracy)",
                                       btc_daily_pct, corr_str)
    except Exception as e:
        logger.debug("Setup scanner BTC analysis error: %s", e)

    # Build description
    if not setups:
        desc = "No dangerous setups detected — normal trading"
    else:
        desc = f"Active setups: {', '.join(setups)}"
    if btc_confirm:
        desc += f" | BTC confirmation: {btc_confirm}"
    if spread_fade_bias:
        desc += f" | Spread fade: {spread_fade_bias}"

    result = SetupResult(
        setups_detected=setups,
        position_size_mult=round(position_mult, 2),
        confidence_threshold=round(conf_threshold, 2),
        blocked_directions=list(set(blocked_dirs)),
        description=desc,
        metrics=metrics,
        btc_confirmation=btc_confirm,
        spread_fade_bias=spread_fade_bias,
    )

    _cache["result"] = result
    _cache["ts"] = now
    return result
