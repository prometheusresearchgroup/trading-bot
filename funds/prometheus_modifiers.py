"""
Prometheus Modifiers — Theory-Inspired Trading Enhancements
============================================================
Derived from Project Prometheus (Time's Ledger Theory) simulation findings.

Six improvements mapped from physics simulation to market dynamics:

1. f² Decoherence Kill: High-frequency fund (scalper) goes fully dormant in
   trending_down regimes. Theory: high-frequency modes die first under
   adverse decoherence (Caldeira-Leggett f² scaling).

2. Desert-Width Position Sizing: Size positions proportional to the "desert"
   (gap) between conflicting indicator scores. Wider deserts = more stable
   modes = larger positions. Narrow deserts = contested = smaller positions.

3. Adaptive Signal Interval: Signal check interval self-adjusts with volatility,
   analogous to the heartbeat period self-adjusting to maintain φ invariance.
   High vol → slow down (avoid whipsaw). Low vol → tighten interval.

4. Signal Compatibility Voting: Indicators sharing "geometry" (both momentum-based)
   are merged via max(). Cross-geometry indicators (sentiment vs momentum) vote
   independently — trade only when both agree. From the {2,3}/{5} cipher:
   same-geometry mixes, different geometry must agree or no trade.

5. Inconclusive-as-Transition: When inconclusive signal rate spikes, treat it as
   a regime transition marker (noble gas node) rather than "no data." Increase
   alertness for regime change.

6. Three-Mode Operation: Add "accumulation" mode between dead-zone and active
   trading. In trending_down with weak signal, DCA small amounts instead of
   going fully dark. Analogous to the Hilbert domain — featureless but not empty.
"""

import logging
import math
import time
from typing import Optional

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# 1. f² DECOHERENCE KILL — Scalper dormancy in trending_down
# ═══════════════════════════════════════════════════════════════════════

def should_f2_kill_scalper(fund_name: str, regime_name: str,
                           config: dict) -> bool:
    """Kill scalper entirely in trending_down regimes.

    Theory: f² decoherence kills high-frequency modes first. The scalper
    (15-min signals) is the highest-frequency fund. In adverse conditions
    (trending_down), it bleeds capital while the longterm fund survives.

    Returns True if the scalper should be fully dormant.
    """
    if not config.get("enabled", False):
        return False

    if fund_name != "scalper":
        return False

    if regime_name == "trending_down":
        logger.info("[prometheus] f² decoherence kill: scalper dormant in "
                    "trending_down regime (high-freq modes die first)")
        return True

    return False


# ═══════════════════════════════════════════════════════════════════════
# 2. DESERT-WIDTH POSITION SIZING — Gap between signals
# ═══════════════════════════════════════════════════════════════════════

def apply_desert_width_sizing(capital: float, contributions: list,
                               config: dict) -> float:
    """Scale position size by the "desert width" around the composite score.

    Theory: Frequency deserts (empty bands) provide stability through isolation.
    Wider desert = more separation between conflicting indicators = more stable
    signal = larger position.

    Desert width = distance between max bearish and max bullish indicator scores.
    If all indicators agree (small spread), desert is wide (stable).
    If indicators are split (large spread), desert is narrow (contested).
    """
    if not config.get("enabled", False):
        return capital

    if not contributions:
        return capital

    # Get scores from active indicators only (effective_weight > 0)
    active_scores = []
    for c in contributions:
        if hasattr(c, 'effective_weight') and c.effective_weight > 0.001:
            active_scores.append(c.raw_score)
        elif isinstance(c, dict) and c.get('effective_weight', 0) > 0.001:
            active_scores.append(c.get('raw_score', 0.5))

    if len(active_scores) < 2:
        return capital

    # Spread = max - min of active indicator scores
    spread = max(active_scores) - min(active_scores)

    # Desert width = 1 - spread (higher = more agreement = wider desert)
    desert_width = 1.0 - spread

    # Scale: desert_width 0.0 → min_mult, 1.0 → max_mult
    min_mult = config.get("min_mult", 0.4)
    max_mult = config.get("max_mult", 1.3)
    mult = min_mult + desert_width * (max_mult - min_mult)
    mult = max(min_mult, min(max_mult, mult))

    new_capital = capital * mult
    if abs(mult - 1.0) > 0.05:
        logger.info("[prometheus] Desert-width sizing: spread=%.2f, "
                    "desert=%.2f, mult=%.2f → $%.2f → $%.2f",
                    spread, desert_width, mult, capital, new_capital)
    return new_capital


# ═══════════════════════════════════════════════════════════════════════
# 3. ADAPTIVE SIGNAL INTERVAL — Heartbeat self-adjustment
# ═══════════════════════════════════════════════════════════════════════

# Module-level state for adaptive interval
_adaptive_state = {
    "last_vol_check": 0,
    "cached_mult": 1.0,
    "cache_ttl": 1800,  # 30 min cache
}


def compute_adaptive_interval_mult(base_interval_sec: int,
                                    config: dict,
                                    atr_pct: float = None) -> float:
    """Compute multiplier for signal check interval based on volatility.

    Theory: The simulation's heartbeat period self-adjusts from 110 to 2,950
    frames to maintain golden-ratio invariance. Higher decoherence → slower
    heartbeat. In trading: higher volatility → slower signal checks to avoid
    whipsaw. Lower volatility → faster checks to catch moves.

    Returns: multiplier for signal_interval_seconds (1.0 = no change)
    """
    if not config.get("enabled", False):
        return 1.0

    now = time.time()
    if now - _adaptive_state["last_vol_check"] < _adaptive_state["cache_ttl"]:
        return _adaptive_state["cached_mult"]

    if atr_pct is None:
        _adaptive_state["cached_mult"] = 1.0
        _adaptive_state["last_vol_check"] = now
        return 1.0

    # Target ATR from config (default 2.5% daily)
    target_atr = config.get("target_atr_pct", 2.5)
    # Min/max multipliers
    min_mult = config.get("min_interval_mult", 0.5)   # 2x faster at low vol
    max_mult = config.get("max_interval_mult", 2.5)    # 2.5x slower at high vol

    # Ratio of actual vol to target
    vol_ratio = atr_pct / target_atr if target_atr > 0 else 1.0

    # Linear mapping: low vol → faster, high vol → slower
    # vol_ratio 0.5 → mult 0.5 (faster), vol_ratio 2.0 → mult 2.5 (slower)
    mult = 0.5 + vol_ratio * 1.0
    mult = max(min_mult, min(max_mult, mult))

    _adaptive_state["cached_mult"] = mult
    _adaptive_state["last_vol_check"] = now

    if abs(mult - 1.0) > 0.1:
        logger.info("[prometheus] Adaptive interval: ATR=%.2f%% (target %.2f%%), "
                    "mult=%.2f → interval %ds → %ds",
                    atr_pct, target_atr, mult,
                    base_interval_sec, int(base_interval_sec * mult))

    return mult


# ═══════════════════════════════════════════════════════════════════════
# 4. SIGNAL COMPATIBILITY VOTING — {2,3}/{5} cipher for indicators
# ═══════════════════════════════════════════════════════════════════════

# Indicator geometry families (from the cipher: shared prime factors = compatible)
MOMENTUM_FAMILY = {"technical", "rangefinder", "derivatives"}  # Same "geometry"
SENTIMENT_FAMILY = {"sentiment_grok", "geopolitical", "intl_relations"}  # Cross-geometry
MACRO_FAMILY = {"stock_market", "qqq", "domestic_market", "intl_trade"}  # Third family

INDICATOR_FAMILIES = {
    "momentum": MOMENTUM_FAMILY,
    "sentiment": SENTIMENT_FAMILY,
    "macro": MACRO_FAMILY,
}


def check_signal_compatibility(contributions: list, composite_score: float,
                                config: dict) -> tuple[bool, str]:
    """Check if indicator families agree on direction.

    Theory: The {2,3}/{5} cipher says same-geometry structures mix freely
    (FCC+FCC = solid solution), but incompatible geometries reject
    (FCC+BCC = 0% mixing). Apply to indicators:
    - Within a family: merge scores (they measure similar things)
    - Across families: require directional agreement to proceed

    Returns: (should_trade, reason)
    """
    if not config.get("enabled", False):
        return True, ""

    # Compute family-level directional signal
    family_directions = {}
    neutral_zone = config.get("neutral_zone", 0.05)  # ±5% from 0.5

    for family_name, members in INDICATOR_FAMILIES.items():
        family_scores = []
        family_weights = []
        for c in contributions:
            name = c.name if hasattr(c, 'name') else c.get('name', '')
            ew = c.effective_weight if hasattr(c, 'effective_weight') else c.get('effective_weight', 0)
            score = c.raw_score if hasattr(c, 'raw_score') else c.get('raw_score', 0.5)
            if name in members and ew > 0.001:
                family_scores.append(score)
                family_weights.append(ew)

        if not family_scores:
            continue

        # Weighted average within family
        total_w = sum(family_weights)
        family_avg = sum(s * w for s, w in zip(family_scores, family_weights)) / total_w

        if family_avg > 0.5 + neutral_zone:
            family_directions[family_name] = "bull"
        elif family_avg < 0.5 - neutral_zone:
            family_directions[family_name] = "bear"
        else:
            family_directions[family_name] = "neutral"

    if len(family_directions) < 2:
        return True, ""  # Not enough families active to vote

    # Check cross-family agreement
    active_dirs = [d for d in family_directions.values() if d != "neutral"]
    if not active_dirs:
        return True, ""  # All neutral — defer to composite

    # If active families disagree (bull + bear), block the trade
    has_bull = "bull" in active_dirs
    has_bear = "bear" in active_dirs

    if has_bull and has_bear:
        logger.info("[prometheus] Signal incompatibility: families disagree "
                    "(%s) — blocking trade (cipher rule: incompatible "
                    "geometries don't mix)",
                    {k: v for k, v in family_directions.items()})
        return False, f"family_disagreement:{family_directions}"

    return True, ""


# ═══════════════════════════════════════════════════════════════════════
# 5. INCONCLUSIVE-AS-TRANSITION — Noble gas node detection
# ═══════════════════════════════════════════════════════════════════════

# Track recent inconclusive rate
_inconclusive_tracker = {
    "recent_signals": [],  # list of (timestamp, is_inconclusive)
    "window_sec": 14400,   # 4 hour window
}


def track_inconclusive(signal_label: str, config: dict) -> dict:
    """Track inconclusive signal rate and detect regime transition nodes.

    Theory: Noble gases sit at nodes of complete destructive interference
    where all signals cancel. In trading, a spike in NEUTRAL/HOLD signals
    indicates a regime transition — not absence of information.

    Returns dict with:
        transition_likely: bool — True if inconclusive rate above threshold
        inconclusive_rate: float — fraction of signals that were inconclusive
        regime_cache_bust: bool — True if regime cache should be invalidated
    """
    if not config.get("enabled", False):
        return {"transition_likely": False, "inconclusive_rate": 0.0,
                "regime_cache_bust": False}

    now = time.time()
    is_inconclusive = signal_label in ("NEUTRAL", "HOLD", None)

    _inconclusive_tracker["recent_signals"].append((now, is_inconclusive))

    # Prune old entries
    cutoff = now - _inconclusive_tracker["window_sec"]
    _inconclusive_tracker["recent_signals"] = [
        (t, inc) for t, inc in _inconclusive_tracker["recent_signals"]
        if t > cutoff
    ]

    signals = _inconclusive_tracker["recent_signals"]
    if len(signals) < 3:
        return {"transition_likely": False, "inconclusive_rate": 0.0,
                "regime_cache_bust": False}

    inc_count = sum(1 for _, inc in signals if inc)
    inc_rate = inc_count / len(signals)

    threshold = config.get("transition_threshold", 0.60)
    transition_likely = inc_rate >= threshold

    if transition_likely:
        logger.warning("[prometheus] Noble gas node detected: %.0f%% inconclusive "
                       "rate (%d/%d signals in %dh window) — regime transition "
                       "likely imminent",
                       inc_rate * 100, inc_count, len(signals),
                       _inconclusive_tracker["window_sec"] // 3600)

    return {
        "transition_likely": transition_likely,
        "inconclusive_rate": round(inc_rate, 3),
        "regime_cache_bust": transition_likely,  # Force regime re-check
    }


# ═══════════════════════════════════════════════════════════════════════
# 6. THREE-MODE OPERATION — Accumulation mode (Hilbert domain)
# ═══════════════════════════════════════════════════════════════════════

def compute_accumulation_mode(fund_name: str, regime_name: str,
                               signal_label: str, composite_score: float,
                               config: dict) -> dict:
    """Determine if accumulation mode should activate.

    Theory: TLT's three domains — Hilbert (featureless potential), Physical
    (structured), Super-c (collapsed). The bot currently has only two modes:
    active trading (Physical) and dead zone (Super-c). This adds the third:
    accumulation (Hilbert) — small DCA positions when signals are weak but
    not dead.

    Returns dict with:
        active: bool — whether accumulation mode is triggered
        direction: str — "long" or "short"
        capital_fraction: float — fraction of normal capital to use
        reason: str — human-readable explanation
    """
    if not config.get("enabled", False):
        return {"active": False}

    # Accumulation only in trending_down for longterm, or when scalper is dormant
    if regime_name not in ("trending_down",):
        return {"active": False}

    # Only activate on NEUTRAL or weak signals that would otherwise be HOLD
    if signal_label not in ("NEUTRAL", "BULL", "BEAR"):
        return {"active": False}

    # Determine accumulation direction from composite score
    if composite_score >= 0.48:
        direction = "long"
    else:
        direction = "short"

    # Capital fraction: tiny — 10-20% of normal position
    base_fraction = config.get("capital_fraction", 0.15)

    # Scale by how close to neutral (closer to 0.5 = smaller, further = larger)
    distance_from_neutral = abs(composite_score - 0.5)
    # distance 0.0 → fraction * 0.5, distance 0.14 → fraction * 1.0
    scale = 0.5 + min(distance_from_neutral / 0.14, 1.0) * 0.5
    capital_fraction = base_fraction * scale

    logger.info("[prometheus] Accumulation mode: %s %s at %.0f%% capital "
                "(score=%.3f, regime=%s, Hilbert-domain micro-DCA)",
                fund_name, direction, capital_fraction * 100,
                composite_score, regime_name)

    return {
        "active": True,
        "direction": direction,
        "capital_fraction": round(capital_fraction, 4),
        "reason": f"Hilbert-domain DCA: {regime_name}, score={composite_score:.3f}",
    }
