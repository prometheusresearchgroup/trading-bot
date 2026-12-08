"""
S21 Polished Gem — Strategy Modifiers (Round 3)
================================================
Centralized position sizing and leverage modifiers from S21 strategy lab.
Called by both scalper_bot.py and longterm_bot.py during the sizing step.

Original S21 features (7):
  - Confidence leverage: STRONG signals get 1.5x base leverage, WEAK get 0.5x
  - Regime leverage: choppy 0.5x, trending_up 1.2x
  - Choppy skip: block ALL entries in choppy regime (not just reduce confidence)
  - Asymmetric beta: short positions get 1.30x wider TP/SL (SOL downside beta 1.49x)
  - Geometric sizing: scale position size with account growth (cap 2.5x)
  - Vol scaling: size inversely to realized volatility (target 2.5% daily)
  - Offpeak sizing: 0.6x position size during offpeak hours

Round 3 features (4, from structural market analysis):
  - Correlation gate: modulate BTC edge based on 20d SOL-BTC correlation
  - Vol regime TP/SL: adjust TP/SL percentages based on realized vol vs median
  - Post-chop caution: reduce longs 30%, widen short SL 15% for 48h after chop
  - Halving cycle bias: weak directional nudge from BTC 4-year cycle
"""

import logging
import math
import time
from datetime import date, datetime
from typing import Optional

logger = logging.getLogger(__name__)


def apply_confidence_leverage(base_leverage: int, signal_label: str,
                               config: dict) -> int:
    """Multiply leverage based on signal strength."""
    if not config.get("enabled", False):
        return base_leverage

    strong_mult = config.get("strong_mult", 1.5)
    weak_mult = config.get("weak_mult", 0.5)

    if signal_label in ("STRONG_BULL", "STRONG_BEAR"):
        leverage = int(base_leverage * strong_mult)
    else:
        leverage = int(base_leverage * weak_mult)

    leverage = max(1, min(leverage, 30))
    if leverage != base_leverage:
        logger.info("[s21] Confidence leverage: %dx → %dx (%s)",
                    base_leverage, leverage, signal_label)
    return leverage


def apply_regime_leverage(leverage: int, regime_name: str,
                           config: dict) -> int:
    """Multiply leverage based on market regime."""
    if not config.get("enabled", False):
        return leverage

    mults = {
        "trending_up": config.get("trending_up_mult", 1.2),
        "trending_down": config.get("trending_down_mult", 1.0),
        "choppy": config.get("choppy_mult", 0.5),
    }

    mult = mults.get(regime_name, 1.0)
    new_lev = max(1, min(int(leverage * mult), 30))
    if new_lev != leverage:
        logger.info("[s21] Regime leverage: %dx → %dx (regime=%s, mult=%.2f)",
                    leverage, new_lev, regime_name, mult)
    return new_lev


def should_skip_choppy(regime_name: str, config: dict) -> bool:
    """Return True if choppy_skip is enabled and regime is choppy.
    NOTE: Range mode (if enabled) overrides choppy_skip for boundary entries.
    """
    if config.get("choppy_skip", False) and regime_name == "choppy":
        # Check if range mode will handle this instead
        range_cfg = config.get("range_mode", {})
        if range_cfg.get("enabled", False):
            # Don't skip yet — let compute_range_mode decide
            return False
        logger.info("[s21] Choppy skip: blocking ALL entries in choppy regime")
        return True
    return False


def compute_range_mode(regime_name: str, config: dict,
                       rangefinder_data: dict) -> dict:
    """Compute range-mode trading parameters for choppy markets.

    Returns dict with:
      - active: bool — whether range mode triggered
      - should_skip: bool — True if mid-range (no entry)
      - direction: "long" | "short" — direction override
      - sl_price: float — dynamic SL anchored to range boundary
      - tp_price: float — 30% mark into range
      - capital_mult: float — proximity-based sizing
      - entry_info: str — human-readable description
    """
    result = {"active": False, "should_skip": False}

    if not config.get("enabled", False) or regime_name != "choppy":
        return result

    position = rangefinder_data.get("range_position", 0.5)
    range_high = rangefinder_data.get("range_high_14d", 0)
    range_low = rangefinder_data.get("range_low_14d", 0)
    close = rangefinder_data.get("close", 0)

    if range_high <= range_low or close <= 0:
        logger.debug("[s21] Range mode: invalid range data (high=%.2f, low=%.2f)",
                     range_high, range_low)
        result["should_skip"] = True
        return result

    entry_zone = config.get("entry_zone", 0.20)
    inner_zone = config.get("inner_zone", 0.10)
    mid_zone = config.get("mid_zone", 0.15)
    buffer_pct = config.get("boundary_buffer_pct", 1.5) / 100.0
    max_sl_pct = config.get("max_sl_pct", 3.0) / 100.0
    tp_target_pct = config.get("tp_target_pct", 0.30)
    capital_mult = config.get("capital_mult", 0.50)
    boost_inner = config.get("proximity_boost_inner", 1.3)
    boost_mid = config.get("proximity_boost_mid", 1.15)

    range_spread = range_high - range_low

    # Mid-range: maintain choppy skip
    if entry_zone <= position <= (1.0 - entry_zone):
        logger.info("[s21] Range mode: position %.2f in mid-range (%.2f–%.2f) — skip",
                    position, entry_zone, 1.0 - entry_zone)
        result["should_skip"] = True
        return result

    result["active"] = True

    # Near floor → LONG
    if position < entry_zone:
        direction = "long"
        sl_price = range_low * (1.0 - buffer_pct)
        tp_price = range_low + tp_target_pct * range_spread

        # Proximity boost: closer to boundary = bigger size
        if position < inner_zone:
            capital_mult *= boost_inner
        elif position < mid_zone:
            capital_mult *= boost_mid

        sl_pct_from_entry = (close - sl_price) / close
        label = f"LONG near floor (pos={position:.2f}, SL=${sl_price:.2f}, TP=${tp_price:.2f})"

    # Near ceiling → SHORT
    else:
        direction = "short"
        sl_price = range_high * (1.0 + buffer_pct)
        tp_price = range_high - tp_target_pct * range_spread

        # Proximity boost
        if position > (1.0 - inner_zone):
            capital_mult *= boost_inner
        elif position > (1.0 - mid_zone):
            capital_mult *= boost_mid

        sl_pct_from_entry = (sl_price - close) / close
        label = f"SHORT near ceiling (pos={position:.2f}, SL=${sl_price:.2f}, TP=${tp_price:.2f})"

    # Cap SL at max percentage from entry
    if sl_pct_from_entry > max_sl_pct:
        if direction == "long":
            sl_price = close * (1.0 - max_sl_pct)
        else:
            sl_price = close * (1.0 + max_sl_pct)
        logger.info("[s21] Range mode: SL capped at %.1f%% max", max_sl_pct * 100)

    sl_pct_actual = abs(close - sl_price) / close * 100
    tp_pct_actual = abs(tp_price - close) / close * 100
    rr_ratio = tp_pct_actual / sl_pct_actual if sl_pct_actual > 0 else 0

    logger.info("[s21] RANGE MODE: %s | SL=%.1f%% TP=%.1f%% R:R=%.1f:1 | cap_mult=%.2f",
                label, sl_pct_actual, tp_pct_actual, rr_ratio, capital_mult)

    result.update({
        "direction": direction,
        "sl_price": round(sl_price, 4),
        "tp_price": round(tp_price, 4),
        "sl_pct": round(sl_pct_actual, 3),
        "tp_pct": round(tp_pct_actual, 3),
        "capital_mult": capital_mult,
        "rr_ratio": round(rr_ratio, 2),
        "entry_info": label,
        "range_position": position,
        "range_high": range_high,
        "range_low": range_low,
    })
    return result


def apply_asymmetric_beta(tp_pct: float, sl_pct: float, direction: str,
                           config: dict) -> tuple[float, float]:
    """Widen short TP/SL by beta multiplier (SOL downside beta 1.49x)."""
    if not config.get("enabled", False):
        return tp_pct, sl_pct

    if direction == "short":
        mult = config.get("short_tp_sl_mult", 1.18)
        new_tp = tp_pct * mult
        new_sl = sl_pct * mult
        logger.info("[s21] Asymmetric beta: short TP %.1f%% → %.1f%%, SL %.1f%% → %.1f%%",
                    tp_pct, new_tp, sl_pct, new_sl)
        return new_tp, new_sl
    return tp_pct, sl_pct


def apply_geometric_sizing(capital: float, account_balance: float,
                            config: dict) -> float:
    """Scale position size with account growth."""
    if not config.get("enabled", False):
        return capital

    base = config.get("base_capital", 50.0)
    cap = config.get("cap", 2.5)

    if account_balance > base:
        geo_mult = min(account_balance / base, cap)
        new_capital = capital * geo_mult
        logger.info("[s21] Geometric sizing: $%.2f → $%.2f (balance=$%.2f, mult=%.2fx)",
                    capital, new_capital, account_balance, geo_mult)
        return new_capital
    return capital


async def compute_vol_scale(config: dict) -> float:
    """Compute volatility scaling multiplier from recent ATR data.
    Returns a multiplier [0.25, 2.0] to scale position size.
    Falls back to 1.0 if data unavailable."""
    if not config.get("enabled", False):
        return 1.0

    target = config.get("target_pct", 0.025)

    try:
        from funds.volatility_gate import check_volatility_gate
        _ok, atr_meta = await check_volatility_gate()
        atr_pct = atr_meta.get("atr_pct", 0)
        if atr_pct > 0:
            # atr_pct is in percentage (e.g. 0.35 = 0.35%), convert to fraction
            realized_vol = atr_pct / 100.0
            if realized_vol > 0:
                mult = target / realized_vol
                mult = max(0.25, min(mult, 2.0))
                if abs(mult - 1.0) > 0.05:
                    logger.info("[s21] Vol scaling: realized=%.3f%%, target=%.3f%%, mult=%.2fx",
                                realized_vol * 100, target * 100, mult)
                return mult
    except Exception as e:
        logger.debug("[s21] Vol scaling fallback to 1.0: %s", e)

    return 1.0


def apply_offpeak_sizing(capital: float, config: dict) -> float:
    """Reduce position size during offpeak hours."""
    if not config.get("enabled", False):
        return capital

    mult = config.get("offpeak_mult", 0.6)

    try:
        from funds.session_filter import get_session, SESSION_PEAK, SESSION_LATE_US
        session = get_session()
        if session not in (SESSION_PEAK, SESSION_LATE_US):
            new_capital = capital * mult
            logger.info("[s21] Offpeak sizing: $%.2f → $%.2f (session=%s, mult=%.1fx)",
                        capital, new_capital, session, mult)
            return new_capital
    except Exception as e:
        logger.debug("[s21] Offpeak sizing error (skipping): %s", e)

    return capital


# ── Round 3: Structural Market Analysis Modifiers ────────────────────────────

async def apply_correlation_gate(capital: float, direction: str,
                                  config: dict) -> tuple[float, bool]:
    """Modulate BTC edge contribution based on rolling 20d SOL-BTC correlation.

    At r>0.85: BTC and SOL are lockstep — dampen BTC confirmation boost.
    At r<0.70: Decoupling — BTC edge is most informative, boost.
    Detect correlation breaks (r drops from >0.85 to <0.70) as regime shift.

    Returns: (capital, correlation_break_flag)
    """
    if not config.get("enabled", False):
        return capital, False

    try:
        from funds.setup_scanner import _cache as scanner_cache
        cached = scanner_cache.get("result")
        if not cached or not hasattr(cached, 'metrics') or not cached.metrics:
            return capital, False

        corr = cached.metrics.get("btc_sol_corr_20d")
        if corr is None:
            return capital, False

        high_thresh = config.get("high_corr_threshold", 0.85)
        low_thresh = config.get("low_corr_threshold", 0.70)
        high_mult = config.get("high_corr_btc_mult", 0.50)
        low_mult = config.get("low_corr_btc_mult", 1.30)

        # Correlation break detection
        correlation_break = False
        global _prev_correlation
        if _prev_correlation is not None:
            if _prev_correlation > high_thresh and corr < low_thresh:
                correlation_break = True
                logger.warning("[s21] CORRELATION BREAK: r=%.3f → %.3f. "
                               "Potential regime shift.", _prev_correlation, corr)
        _prev_correlation = corr

        # Modulate capital based on BTC confirmation + correlation level
        btc_confirm = getattr(cached, 'btc_confirmation', None)
        if btc_confirm and direction == "long":
            if corr > high_thresh:
                new_capital = capital * high_mult
                logger.info("[s21] Correlation gate: r=%.3f (>%.2f lockstep), "
                            "dampening BTC edge → $%.2f", corr, high_thresh, new_capital)
                return new_capital, correlation_break
            elif corr < low_thresh:
                new_capital = capital * low_mult
                logger.info("[s21] Correlation gate: r=%.3f (<%.2f decoupled), "
                            "boosting BTC edge → $%.2f", corr, low_thresh, new_capital)
                return new_capital, correlation_break

        return capital, correlation_break

    except Exception as e:
        logger.debug("[s21] Correlation gate error: %s", e)
        return capital, False


async def apply_vol_regime_tpsl(tp_pct: float, sl_pct: float,
                                 config: dict) -> tuple[float, float]:
    """Adjust TP/SL percentages based on realized vol vs historical median.

    High vol (above median): widen TP/SL to avoid noise-driven stops.
    Low vol (below median): tighten TP/SL to capture smaller moves.
    Different from vol_scaling (which adjusts position SIZE).
    Applied BEFORE asymmetric_beta (beta multiplies on top).

    Returns: (tp_pct, sl_pct)
    """
    if not config.get("enabled", False):
        return tp_pct, sl_pct

    try:
        from funds.volatility_gate import check_volatility_gate
        _ok, atr_meta = await check_volatility_gate()
        atr_pct = atr_meta.get("atr_pct", 0)
        if atr_pct <= 0:
            return tp_pct, sl_pct

        median_atr = config.get("median_atr_pct", 0.35)
        max_widen = config.get("max_widen_mult", 1.30)
        max_tighten = config.get("max_tighten_mult", 0.75)

        ratio = atr_pct / median_atr
        adj_mult = max(max_tighten, min(ratio, max_widen))

        if abs(adj_mult - 1.0) > 0.03:
            new_tp = tp_pct * adj_mult
            new_sl = sl_pct * adj_mult
            logger.info("[s21] Vol regime TP/SL: ATR=%.3f%% (median=%.3f%%), "
                        "mult=%.2fx → TP %.1f%%→%.1f%%, SL %.1f%%→%.1f%%",
                        atr_pct, median_atr, adj_mult,
                        tp_pct, new_tp, sl_pct, new_sl)
            return new_tp, new_sl

    except Exception as e:
        logger.debug("[s21] Vol regime TP/SL error: %s", e)

    return tp_pct, sl_pct


# Module-level state for post-chop tracking
_post_chop_state: dict = {"active": False, "activated_at": 0.0, "prev_regime": "unknown"}
# Module-level state for correlation tracking
_prev_correlation: Optional[float] = None


def apply_post_chop_caution(capital: float, sl_pct: float, direction: str,
                             regime_name: str, config: dict) -> tuple[float, float]:
    """After choppy regime ends, reduce long capital 30% and widen short SL 15%
    for 48 hours. SOL choppy→bear transition is 100% (N=3, avg -15.5% in 10d).

    Returns: (capital, sl_pct)
    """
    if not config.get("enabled", False):
        return capital, sl_pct

    global _post_chop_state
    now = time.time()
    duration_sec = config.get("duration_hours", 48) * 3600
    long_mult = config.get("long_capital_mult", 0.70)
    short_sl_mult = config.get("short_sl_widen_mult", 1.15)

    # Detect choppy → non-choppy transition
    if (_post_chop_state["prev_regime"] == "choppy"
            and regime_name not in ("choppy", "unknown")):
        _post_chop_state["active"] = True
        _post_chop_state["activated_at"] = now
        logger.warning("[s21] Post-chop caution ACTIVATED (choppy → %s). "
                       "48h caution window started.", regime_name)

    if regime_name != "unknown":
        _post_chop_state["prev_regime"] = regime_name

    if not _post_chop_state["active"]:
        return capital, sl_pct

    elapsed = now - _post_chop_state["activated_at"]
    if elapsed > duration_sec:
        _post_chop_state["active"] = False
        logger.info("[s21] Post-chop caution expired (%.0fh elapsed)", elapsed / 3600)
        return capital, sl_pct

    remaining_h = (duration_sec - elapsed) / 3600
    if direction == "long":
        new_capital = capital * long_mult
        logger.info("[s21] Post-chop caution: long capital $%.2f → $%.2f "
                    "(-%.0f%%, %.0fh remaining)",
                    capital, new_capital, (1 - long_mult) * 100, remaining_h)
        return new_capital, sl_pct
    elif direction == "short":
        new_sl = sl_pct * short_sl_mult
        logger.info("[s21] Post-chop caution: short SL %.1f%% → %.1f%% "
                    "(+%.0f%%, %.0fh remaining)",
                    sl_pct, new_sl, (short_sl_mult - 1) * 100, remaining_h)
        return capital, new_sl

    return capital, sl_pct


def apply_halving_cycle_bias(capital: float, direction: str,
                              config: dict) -> float:
    """Weak directional nudge from BTC halving cycle.

    Months 0-18 post-halving (bull phase): reduce short capital by ~13%.
    Months 18-30 post-halving (bear phase): reduce long capital by ~13%.
    Beyond 30 months: no adjustment (cycle position uncertain).

    Returns: capital (potentially reduced).
    """
    if not config.get("enabled", False):
        return capital

    halving_str = config.get("last_halving_date", "2024-04-20")
    bull_months = config.get("bull_phase_months", 18)
    bear_end = config.get("bear_end_months", 30)
    bull_short_mult = config.get("bull_short_capital_mult", 0.87)
    bear_long_mult = config.get("bear_long_capital_mult", 0.87)

    try:
        halving = date.fromisoformat(halving_str)
        today = date.today()
        months_since = (today.year - halving.year) * 12 + (today.month - halving.month)

        if months_since < 0 or months_since > bear_end:
            return capital

        if months_since <= bull_months:
            if direction == "short":
                new_capital = capital * bull_short_mult
                logger.info("[s21] Halving cycle: %dmo post-halving (bull), "
                            "short capital $%.2f → $%.2f (-%.0f%%)",
                            months_since, capital, new_capital,
                            (1 - bull_short_mult) * 100)
                return new_capital
        else:
            if direction == "long":
                new_capital = capital * bear_long_mult
                logger.info("[s21] Halving cycle: %dmo post-halving (bear), "
                            "long capital $%.2f → $%.2f (-%.0f%%)",
                            months_since, capital, new_capital,
                            (1 - bear_long_mult) * 100)
                return new_capital

    except Exception as e:
        logger.debug("[s21] Halving cycle bias error: %s", e)

    return capital


async def apply_all_modifiers(
    capital: float,
    leverage: int,
    tp_pct: float,
    sl_pct: float,
    direction: str,
    signal_label: str,
    regime_name: str,
    account_balance: float,
    s21_config: dict,
    rangefinder_data: dict | None = None,
    contributions: list | None = None,
) -> tuple[float, int, float, float, bool, dict]:
    """
    Apply all S21 modifiers in sequence (11 steps + range mode, Round 3,
    + Prometheus theory-derived modifiers).

    Returns: (capital, leverage, tp_pct, sl_pct, should_skip, range_result)
    range_result is empty dict unless range mode activated.
    """
    range_result: dict = {}

    # 1. Choppy skip (hard block) — defers to range mode if enabled
    if should_skip_choppy(regime_name, s21_config):
        return capital, leverage, tp_pct, sl_pct, True, range_result

    # 1.5 Range mode (choppy regime boundary trading)
    range_cfg = s21_config.get("range_mode", {})
    if range_cfg.get("enabled", False) and regime_name == "choppy" and rangefinder_data:
        range_result = compute_range_mode(regime_name, range_cfg, rangefinder_data)
        if range_result.get("should_skip"):
            return capital, leverage, tp_pct, sl_pct, True, range_result
        if range_result.get("active"):
            # Range mode overrides TP/SL/direction/sizing — remaining modifiers still apply
            capital *= range_result.get("capital_mult", 0.5)
            tp_pct = range_result.get("tp_pct", tp_pct)
            sl_pct = range_result.get("sl_pct", sl_pct)
            direction = range_result.get("direction", direction)

    # 2. Confidence leverage
    leverage = apply_confidence_leverage(
        leverage, signal_label,
        s21_config.get("confidence_leverage", {}))

    # 3. Correlation gate (BTC edge modulation) [Round 3]
    capital, _corr_break = await apply_correlation_gate(
        capital, direction,
        s21_config.get("correlation_gate", {}))

    # 4. Regime leverage
    leverage = apply_regime_leverage(
        leverage, regime_name,
        s21_config.get("regime_leverage", {}))

    # 5. Vol regime TP/SL adjustment [Round 3]
    tp_pct, sl_pct = await apply_vol_regime_tpsl(
        tp_pct, sl_pct,
        s21_config.get("vol_regime_tpsl", {}))

    # 6. Asymmetric beta (TP/SL) — applied AFTER vol regime
    tp_pct, sl_pct = apply_asymmetric_beta(
        tp_pct, sl_pct, direction,
        s21_config.get("asymmetric_beta", {}))

    # 7. Post-chop caution (capital + SL) [Round 3]
    capital, sl_pct = apply_post_chop_caution(
        capital, sl_pct, direction, regime_name,
        s21_config.get("post_chop_caution", {}))

    # 8. Geometric sizing
    capital = apply_geometric_sizing(
        capital, account_balance,
        s21_config.get("geometric_sizing", {}))

    # 9. Vol scaling (position SIZE)
    vol_mult = await compute_vol_scale(s21_config.get("vol_scaling", {}))
    if vol_mult != 1.0:
        capital *= vol_mult

    # 10. Offpeak sizing
    capital = apply_offpeak_sizing(capital, s21_config.get("offpeak_sizing", {}))

    # 11. Halving cycle bias (weakest — last) [Round 3]
    capital = apply_halving_cycle_bias(
        capital, direction,
        s21_config.get("halving_cycle_bias", {}))

    # 12. Prometheus: Desert-width sizing [Theory-derived]
    prometheus_cfg = s21_config.get("prometheus", {})
    desert_cfg = prometheus_cfg.get("desert_width_sizing", {})
    if desert_cfg.get("enabled", False) and contributions is not None:
        capital = _apply_desert_width(capital, contributions, desert_cfg)

    return capital, leverage, tp_pct, sl_pct, False, range_result


def _apply_desert_width(capital, contributions, config):
    """Wrapper for prometheus desert-width sizing."""
    try:
        from funds.prometheus_modifiers import apply_desert_width_sizing
        return apply_desert_width_sizing(capital, contributions, config)
    except Exception as e:
        logger.debug("[s21] Prometheus desert-width error: %s", e)
        return capital
