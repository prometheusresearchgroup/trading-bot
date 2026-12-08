"""
Position tier definitions for multi-tier concurrent trading.

Three tiers: SCALP (15 min), INTRADAY (4h), SWING (3 days).
Tier assignment is driven by signal confidence; the bot selects the
highest tier the current signal qualifies for, subject to concurrent caps.

Hold durations and concurrent limits are ADAPTIVE — the base values here
are defaults that the adaptive_params module overrides based on trade
outcomes. SL/TP percentages remain fixed (risk guardrails).
"""

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class PositionTier:
    name: str                  # "scalp" | "intraday" | "swing"
    max_hold_minutes: int      # maximum position hold time (adaptive)
    tp_pct: float              # take-profit % from entry (fixed — risk guardrail)
    sl_pct: float              # stop-loss % from entry (fixed — risk guardrail)
    trail_trigger_pct: float   # start trailing when unrealised gain reaches this %
    max_concurrent: int        # max simultaneous positions of this tier (adaptive)
    min_confidence: float      # minimum signal confidence required
    kelly_fraction: float      # Kelly multiplier (0.5 = half-Kelly for all tiers)

    @property
    def reward_risk_ratio(self) -> float:
        return self.tp_pct / self.sl_pct

    def with_adaptive(self, max_hold_minutes: int = None,
                      max_concurrent: int = None) -> "PositionTier":
        """Return a copy with adaptive overrides applied."""
        return PositionTier(
            name=self.name,
            max_hold_minutes=max_hold_minutes or self.max_hold_minutes,
            tp_pct=self.tp_pct,
            sl_pct=self.sl_pct,
            trail_trigger_pct=self.trail_trigger_pct,
            max_concurrent=max_concurrent or self.max_concurrent,
            min_confidence=self.min_confidence,
            kelly_fraction=self.kelly_fraction,
        )


# Base tier definitions — these are defaults; adaptive_params overrides hold/concurrent
_SCALP_BASE = PositionTier(
    name="scalp",
    max_hold_minutes=15,
    tp_pct=0.5,
    sl_pct=0.3,
    trail_trigger_pct=0.25,
    max_concurrent=2,
    min_confidence=0.55,
    kelly_fraction=0.5,
)

_INTRADAY_BASE = PositionTier(
    name="intraday",
    max_hold_minutes=240,
    tp_pct=3.0,
    sl_pct=1.5,
    trail_trigger_pct=1.50,
    max_concurrent=2,
    min_confidence=0.60,
    kelly_fraction=0.5,
)

_SWING_BASE = PositionTier(
    name="swing",
    max_hold_minutes=4320,
    tp_pct=8.0,
    sl_pct=4.0,
    trail_trigger_pct=4.00,
    max_concurrent=1,
    min_confidence=0.68,
    kelly_fraction=0.5,
)

# Backward-compatible aliases — point to base defaults
SCALP = _SCALP_BASE
INTRADAY = _INTRADAY_BASE
SWING = _SWING_BASE

_BASE_TIERS = {"scalp": _SCALP_BASE, "intraday": _INTRADAY_BASE, "swing": _SWING_BASE}


def get_adaptive_tiers(fund: str = "short") -> list[PositionTier]:
    """
    Return tier list with adaptive overrides applied.
    Falls back to base defaults if adaptive manager is unavailable.
    """
    try:
        from engine.adaptive_params import get_adaptive_manager
        manager = get_adaptive_manager()
        params = manager.get_params(fund)

        tiers = []
        for base_tier in [_SWING_BASE, _INTRADAY_BASE, _SCALP_BASE]:
            tier_params = params.tiers.get(base_tier.name)
            if tier_params:
                adapted = base_tier.with_adaptive(
                    max_hold_minutes=tier_params.max_hold_minutes,
                    max_concurrent=tier_params.max_concurrent,
                )
                tiers.append(adapted)
            else:
                tiers.append(base_tier)
        return tiers
    except Exception as e:
        logger.debug("Adaptive tiers unavailable: %s — using defaults", e)
        return [_SWING_BASE, _INTRADAY_BASE, _SCALP_BASE]


ALL_TIERS: list[PositionTier] = [SWING, INTRADAY, SCALP]  # highest → lowest priority


def assign_tier(confidence: float, composite_score: float,
                strong_buy_threshold: float,
                fund: str = "short") -> PositionTier | None:
    """
    Return the highest-priority tier the signal qualifies for, or None.
    Uses adaptive parameters for hold time and concurrent limits.

    SWING requires both confidence ≥ 0.68 AND composite score ≥ strong_buy_threshold.
    INTRADAY requires confidence ≥ 0.60.
    SCALP requires confidence ≥ 0.55.
    """
    tiers = get_adaptive_tiers(fund)
    # tiers is ordered SWING → INTRADAY → SCALP (highest priority first)

    for tier in tiers:
        if tier.name == "swing":
            if confidence >= tier.min_confidence and composite_score >= strong_buy_threshold:
                return tier
        elif confidence >= tier.min_confidence:
            return tier

    return None


def kelly_size(win_rate: float, tier: PositionTier, bankroll: float, hard_cap_pct: float = 0.20) -> float:
    """
    Half-Kelly position size in USD.

    f* = (b*p - q) / b   where b = reward/risk ratio, p = win_rate, q = 1-p
    Applied at tier.kelly_fraction.  Hard cap: hard_cap_pct of bankroll.
    Returns 0 if Kelly formula is negative (unfavourable edge).
    """
    b = tier.reward_risk_ratio
    p = win_rate
    q = 1.0 - p
    f_star = (b * p - q) / b
    if f_star <= 0:
        return 0.0
    size = bankroll * f_star * tier.kelly_fraction
    max_size = bankroll * hard_cap_pct
    return min(size, max_size)
