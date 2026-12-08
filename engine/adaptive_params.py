"""
Adaptive Trading Parameters — Learn Optimal Timing from Trade Outcomes
======================================================================
Replaces hard-coded tier parameters with learned values based on actual
trade performance. The bot adapts:

  1. Hold duration (max_hold_minutes per tier)
  2. Signal frequency (how often to generate new signals)
  3. Concurrent position limits (how many positions per tier)

Biases:
  - Short fund: biased toward shorter timeframes but can extend
  - Long fund: biased toward longer cycles but can shorten

Safety:
  - All parameters have absolute min/max bounds
  - Changes are gradual (EMA smoothing)
  - Consecutive loss circuit breaker reverts to defaults
  - Minimum trade count before adaptation begins
  - Risk guardrails (SL/TP, Kelly, max portfolio risk) are NOT touched

Data source: trade outcomes from learning_tracker.py + position_manager.py
Storage: logs/adaptive_params.json (persists across restarts)
"""

import json
import logging
import os
import time
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger("engine.adaptive_params")

ADAPTIVE_FILE = os.path.join(os.path.dirname(__file__), "../logs/adaptive_params.json")

# ══════════════════════════════════════════════════════════════════════════════
# PARAMETER BOUNDS — absolute safety limits
# ══════════════════════════════════════════════════════════════════════════════

# Hold duration bounds (minutes)
HOLD_BOUNDS = {
    "scalp":    {"min": 5,    "max": 120,   "default": 15},
    "intraday": {"min": 60,   "max": 720,   "default": 240},
    "swing":    {"min": 720,  "max": 10080, "default": 4320},  # 12h → 7 days
    "long":     {"min": 1440, "max": 43200, "default": 10080}, # 1d → 30 days
}

# Signal interval bounds (seconds)
SIGNAL_INTERVAL_BOUNDS = {
    "short": {"min": 300,  "max": 7200,  "default": 1800},  # 5min → 2hr, default 30min
    "long":  {"min": 3600, "max": 86400, "default": 14400},  # 1hr → 24hr, default 4hr
}

# Concurrent position bounds per tier
CONCURRENT_BOUNDS = {
    "scalp":    {"min": 1, "max": 5, "default": 2},
    "intraday": {"min": 1, "max": 4, "default": 2},
    "swing":    {"min": 1, "max": 3, "default": 1},
}

# Total max positions across all tiers (short fund)
MAX_TOTAL_POSITIONS = 8

# Learning constants
MIN_TRADES_BEFORE_ADAPT = 15      # Cold start protection
EMA_ALPHA = 0.15                   # Smoothing factor (0=no change, 1=instant)
MAX_CHANGE_PER_CYCLE = 0.25       # Max 25% change per adaptation cycle
ADAPT_INTERVAL_SEC = 3600         # Re-evaluate every hour
CONSECUTIVE_LOSS_REVERT = 5       # 5 consecutive losses → revert to defaults


@dataclass
class AdaptedTierParams:
    """Adapted parameters for a single tier."""
    name: str
    max_hold_minutes: int
    max_concurrent: int
    # Metadata
    adapted_from_trades: int = 0
    avg_profitable_hold_min: float = 0.0
    avg_losing_hold_min: float = 0.0
    tp_before_expiry_pct: float = 0.0  # % of trades that hit TP before max hold
    expired_pct: float = 0.0           # % of trades that expired
    last_adapted: str = ""


@dataclass
class AdaptedFundParams:
    """Adapted parameters for a fund."""
    fund: str
    signal_interval_sec: int
    tiers: dict  # {tier_name: AdaptedTierParams}
    total_trades_analyzed: int = 0
    last_adapted: str = ""
    consecutive_losses: int = 0
    in_default_mode: bool = False  # True = reverted to defaults


class AdaptiveTierManager:
    """
    Learns optimal trading parameters from historical outcomes.

    Usage:
        manager = get_adaptive_manager()
        params = manager.get_params("short")
        signal_interval = params.signal_interval_sec
        tier_hold = params.tiers["scalp"].max_hold_minutes
        tier_concurrent = params.tiers["scalp"].max_concurrent
    """

    def __init__(self):
        self._params: dict[str, AdaptedFundParams] = {}
        self._last_adapt_time: float = 0
        self._load()

    def _load(self):
        """Load persisted adaptive parameters."""
        if not os.path.exists(ADAPTIVE_FILE):
            self._init_defaults()
            return
        try:
            with open(ADAPTIVE_FILE, "r") as f:
                data = json.load(f)
            for fund_name, fund_data in data.items():
                tiers = {}
                for tier_name, tier_data in fund_data.get("tiers", {}).items():
                    tiers[tier_name] = AdaptedTierParams(**tier_data)
                self._params[fund_name] = AdaptedFundParams(
                    fund=fund_name,
                    signal_interval_sec=fund_data["signal_interval_sec"],
                    tiers=tiers,
                    total_trades_analyzed=fund_data.get("total_trades_analyzed", 0),
                    last_adapted=fund_data.get("last_adapted", ""),
                    consecutive_losses=fund_data.get("consecutive_losses", 0),
                    in_default_mode=fund_data.get("in_default_mode", False),
                )
            logger.info("[Adaptive] Loaded params: %s",
                       {f: p.signal_interval_sec for f, p in self._params.items()})
        except Exception as e:
            logger.warning("[Adaptive] Failed to load: %s — using defaults", e)
            self._init_defaults()

    def _init_defaults(self):
        """Initialize with default parameters."""
        self._params = {
            "short": AdaptedFundParams(
                fund="short",
                signal_interval_sec=SIGNAL_INTERVAL_BOUNDS["short"]["default"],
                tiers={
                    "scalp": AdaptedTierParams(
                        name="scalp",
                        max_hold_minutes=HOLD_BOUNDS["scalp"]["default"],
                        max_concurrent=CONCURRENT_BOUNDS["scalp"]["default"],
                    ),
                    "intraday": AdaptedTierParams(
                        name="intraday",
                        max_hold_minutes=HOLD_BOUNDS["intraday"]["default"],
                        max_concurrent=CONCURRENT_BOUNDS["intraday"]["default"],
                    ),
                    "swing": AdaptedTierParams(
                        name="swing",
                        max_hold_minutes=HOLD_BOUNDS["swing"]["default"],
                        max_concurrent=CONCURRENT_BOUNDS["swing"]["default"],
                    ),
                },
            ),
            "long": AdaptedFundParams(
                fund="long",
                signal_interval_sec=SIGNAL_INTERVAL_BOUNDS["long"]["default"],
                tiers={
                    "long": AdaptedTierParams(
                        name="long",
                        max_hold_minutes=HOLD_BOUNDS["long"]["default"],
                        max_concurrent=2,
                    ),
                },
            ),
        }

    def _save(self):
        """Persist adapted parameters."""
        try:
            os.makedirs(os.path.dirname(ADAPTIVE_FILE), exist_ok=True)
            data = {}
            for fund_name, params in self._params.items():
                tiers = {}
                for tier_name, tier in params.tiers.items():
                    tiers[tier_name] = asdict(tier)
                data[fund_name] = {
                    "fund": params.fund,
                    "signal_interval_sec": params.signal_interval_sec,
                    "tiers": tiers,
                    "total_trades_analyzed": params.total_trades_analyzed,
                    "last_adapted": params.last_adapted,
                    "consecutive_losses": params.consecutive_losses,
                    "in_default_mode": params.in_default_mode,
                }
            with open(ADAPTIVE_FILE, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error("[Adaptive] Failed to save: %s", e)

    # ══════════════════════════════════════════════════════════════════════════
    # PUBLIC API
    # ══════════════════════════════════════════════════════════════════════════

    def get_params(self, fund: str) -> AdaptedFundParams:
        """Get current adaptive params for a fund."""
        if fund not in self._params:
            self._init_defaults()
        return self._params[fund]

    def get_signal_interval(self, fund: str) -> int:
        """Get adaptive signal interval in seconds."""
        return self.get_params(fund).signal_interval_sec

    def get_hold_minutes(self, fund: str, tier: str) -> int:
        """Get adaptive max hold minutes for a tier."""
        params = self.get_params(fund)
        tier_params = params.tiers.get(tier)
        if tier_params:
            return tier_params.max_hold_minutes
        return HOLD_BOUNDS.get(tier, {}).get("default", 240)

    def get_max_concurrent(self, fund: str, tier: str) -> int:
        """Get adaptive max concurrent for a tier."""
        params = self.get_params(fund)
        tier_params = params.tiers.get(tier)
        if tier_params:
            return tier_params.max_concurrent
        return CONCURRENT_BOUNDS.get(tier, {}).get("default", 2)

    def should_adapt(self) -> bool:
        """Check if enough time has passed for a new adaptation cycle."""
        return (time.time() - self._last_adapt_time) >= ADAPT_INTERVAL_SEC

    # ══════════════════════════════════════════════════════════════════════════
    # ADAPTATION ENGINE
    # ══════════════════════════════════════════════════════════════════════════

    def adapt(self, fund: str, closed_positions: list) -> bool:
        """
        Analyze closed positions and adapt parameters.

        Args:
            fund: "short" or "long"
            closed_positions: list of Position objects from position_manager

        Returns True if params were changed.
        """
        if not self.should_adapt():
            return False

        self._last_adapt_time = time.time()

        # Filter to relevant positions (paper mode, correct fund)
        relevant = [
            p for p in closed_positions
            if p.fund == fund and p.mode == "paper" and p.pnl_usd is not None
        ]

        if len(relevant) < MIN_TRADES_BEFORE_ADAPT:
            logger.debug("[Adaptive|%s] Only %d trades (need %d) — skipping",
                        fund, len(relevant), MIN_TRADES_BEFORE_ADAPT)
            return False

        params = self.get_params(fund)

        # Check consecutive loss circuit breaker
        recent = sorted(relevant, key=lambda p: p.closed_at or "")[-10:]
        consec_losses = 0
        for p in reversed(recent):
            if p.pnl_usd is not None and p.pnl_usd <= 0:
                consec_losses += 1
            else:
                break

        if consec_losses >= CONSECUTIVE_LOSS_REVERT:
            if not params.in_default_mode:
                logger.warning(
                    "[Adaptive|%s] %d consecutive losses — reverting to defaults",
                    fund, consec_losses)
                params.in_default_mode = True
                params.consecutive_losses = consec_losses
                self._revert_to_defaults(fund)
                self._save()
                return True
        else:
            if params.in_default_mode:
                logger.info("[Adaptive|%s] Loss streak broken — re-enabling adaptation", fund)
                params.in_default_mode = False
            params.consecutive_losses = consec_losses

        if params.in_default_mode:
            return False

        changed = False

        # ── Adapt hold durations per tier ─────────────────────────────────
        changed |= self._adapt_hold_durations(fund, relevant)

        # ── Adapt signal frequency ────────────────────────────────────────
        changed |= self._adapt_signal_interval(fund, relevant)

        # ── Adapt concurrent positions ────────────────────────────────────
        changed |= self._adapt_concurrent(fund, relevant, closed_positions)

        if changed:
            params.total_trades_analyzed = len(relevant)
            params.last_adapted = datetime.now(timezone.utc).isoformat()
            self._save()
            logger.info("[Adaptive|%s] Parameters updated: interval=%ds tiers=%s",
                       fund, params.signal_interval_sec,
                       {t: f"{p.max_hold_minutes}m/{p.max_concurrent}c"
                        for t, p in params.tiers.items()})

        return changed

    def _adapt_hold_durations(self, fund: str, positions: list) -> bool:
        """
        Learn optimal hold durations from trade outcomes.

        Logic:
        - If trades hit TP well before max_hold → reduce max_hold (more capital turnover)
        - If trades frequently expire → extend max_hold (trade needed more time)
        - If profitable trades hold longer than losing trades → the time was worth it
        - Weight recent trades more heavily
        """
        params = self.get_params(fund)
        changed = False

        # Group by tier
        by_tier = defaultdict(list)
        for p in positions:
            tier = p.tier or ("long" if fund == "long" else "intraday")
            by_tier[tier].append(p)

        for tier_name, tier_positions in by_tier.items():
            if tier_name not in params.tiers:
                continue
            if len(tier_positions) < 5:
                continue

            tier_params = params.tiers[tier_name]
            bounds = HOLD_BOUNDS.get(tier_name, HOLD_BOUNDS.get("intraday"))

            # Calculate hold durations
            tp_holds = []  # hold time for TP-closed trades
            sl_holds = []  # hold time for SL-closed trades
            expired_count = 0
            total = len(tier_positions)

            for p in tier_positions:
                hold_min = self._calc_hold_min(p)
                if hold_min is None:
                    continue

                if p.exit_reason in ("tp1", "tp2"):
                    tp_holds.append(hold_min)
                elif p.exit_reason == "sl":
                    sl_holds.append(hold_min)
                elif p.exit_reason == "expired":
                    expired_count += 1

            # Stats
            avg_tp_hold = sum(tp_holds) / len(tp_holds) if tp_holds else 0
            avg_sl_hold = sum(sl_holds) / len(sl_holds) if sl_holds else 0
            expired_pct = expired_count / total if total > 0 else 0
            tp_before_expiry = len(tp_holds) / total if total > 0 else 0

            # Record stats
            tier_params.avg_profitable_hold_min = round(avg_tp_hold, 1)
            tier_params.avg_losing_hold_min = round(avg_sl_hold, 1)
            tier_params.tp_before_expiry_pct = round(tp_before_expiry * 100, 1)
            tier_params.expired_pct = round(expired_pct * 100, 1)
            tier_params.adapted_from_trades = len(tier_positions)

            # ── Decision logic ────────────────────────────────────────────

            current_hold = tier_params.max_hold_minutes
            target_hold = current_hold

            if expired_pct > 0.30:
                # >30% of trades expiring → give them more time
                # The trade thesis was right but needed more runway
                extension = 1.0 + (expired_pct * 0.5)  # up to 1.15x at 30%
                target_hold = current_hold * extension
                logger.info("[Adaptive|%s|%s] %.0f%% expired — extending hold %.0f → %.0f min",
                           fund, tier_name, expired_pct * 100, current_hold, target_hold)

            elif tp_holds and avg_tp_hold < current_hold * 0.4:
                # TP trades finish well before max hold → tighten the window
                # More capital turnover = more opportunities
                # Target: 2x the average profitable hold (headroom for variability)
                target_hold = max(avg_tp_hold * 2.5, bounds["min"])
                logger.info("[Adaptive|%s|%s] TP avg %.0fmin << max %dmin — reducing to %.0f",
                           fund, tier_name, avg_tp_hold, current_hold, target_hold)

            elif tp_holds and avg_tp_hold > current_hold * 0.85:
                # Profitable trades are using nearly all the hold time
                # They might benefit from a bit more runway
                target_hold = current_hold * 1.15
                logger.info("[Adaptive|%s|%s] TP avg %.0fmin near max %dmin — extending",
                           fund, tier_name, avg_tp_hold, current_hold)

            # Apply EMA smoothing
            new_hold = int(current_hold + EMA_ALPHA * (target_hold - current_hold))

            # Cap the change rate
            max_delta = int(current_hold * MAX_CHANGE_PER_CYCLE)
            new_hold = max(current_hold - max_delta, min(current_hold + max_delta, new_hold))

            # Enforce bounds
            new_hold = max(bounds["min"], min(bounds["max"], new_hold))

            if new_hold != current_hold:
                tier_params.max_hold_minutes = new_hold
                tier_params.last_adapted = datetime.now(timezone.utc).isoformat()
                changed = True
                logger.info("[Adaptive|%s|%s] Hold: %d → %d min (tp_avg=%.0f sl_avg=%.0f expired=%.0f%%)",
                           fund, tier_name, current_hold, new_hold,
                           avg_tp_hold, avg_sl_hold, expired_pct * 100)

        return changed

    def _adapt_signal_interval(self, fund: str, positions: list) -> bool:
        """
        Learn optimal signal frequency.

        Logic:
        - If profitable trades cluster close together → faster signals catch more
        - If signals are repetitive (same direction back-to-back) → slow down
        - Volatile periods (many SL hits) benefit from faster signals
        - Calm periods (many expirations) benefit from slower signals
        """
        params = self.get_params(fund)
        bounds = SIGNAL_INTERVAL_BOUNDS[fund]
        current = params.signal_interval_sec

        # Analyze recent trading patterns
        recent = sorted(positions, key=lambda p: p.opened_at or "")[-30:]
        if len(recent) < 10:
            return False

        # Calculate inter-trade intervals
        intervals = []
        for i in range(1, len(recent)):
            try:
                t1 = datetime.fromisoformat(recent[i-1].opened_at.replace("Z", "+00:00"))
                t2 = datetime.fromisoformat(recent[i].opened_at.replace("Z", "+00:00"))
                gap_sec = (t2 - t1).total_seconds()
                if gap_sec > 0:
                    intervals.append(gap_sec)
            except (ValueError, TypeError, AttributeError):
                continue

        if not intervals:
            return False

        # What was the result when trades came faster vs slower?
        median_interval = sorted(intervals)[len(intervals) // 2]
        fast_trades = [p for i, p in enumerate(recent[1:])
                      if i < len(intervals) and intervals[i] < median_interval]
        slow_trades = [p for i, p in enumerate(recent[1:])
                      if i < len(intervals) and intervals[i] >= median_interval]

        fast_wr = (sum(1 for p in fast_trades if p.pnl_usd and p.pnl_usd > 0) /
                   len(fast_trades)) if fast_trades else 0.5
        slow_wr = (sum(1 for p in slow_trades if p.pnl_usd and p.pnl_usd > 0) /
                   len(slow_trades)) if slow_trades else 0.5

        # Target: if fast trades win more → reduce interval; if slow trades win more → increase
        target = current
        if fast_wr > slow_wr + 0.05:
            # Faster trading is winning → speed up
            target = current * 0.85
            logger.info("[Adaptive|%s] Fast trades WR %.1f%% > slow %.1f%% — speeding up",
                       fund, fast_wr * 100, slow_wr * 100)
        elif slow_wr > fast_wr + 0.05:
            # Slower trading is winning → slow down
            target = current * 1.15
            logger.info("[Adaptive|%s] Slow trades WR %.1f%% > fast %.1f%% — slowing down",
                       fund, slow_wr * 100, fast_wr * 100)

        # Also check: are many trades expiring? → we're checking too often
        expired_pct = sum(1 for p in recent if p.exit_reason == "expired") / len(recent)
        if expired_pct > 0.4:
            target = current * 1.10  # Don't waste compute on dead signals

        # EMA smoothing
        new_interval = int(current + EMA_ALPHA * (target - current))

        # Cap change rate
        max_delta = int(current * MAX_CHANGE_PER_CYCLE)
        new_interval = max(current - max_delta, min(current + max_delta, new_interval))

        # Enforce bounds
        new_interval = max(bounds["min"], min(bounds["max"], new_interval))

        if new_interval != current:
            params.signal_interval_sec = new_interval
            logger.info("[Adaptive|%s] Signal interval: %ds → %ds (%.1fmin → %.1fmin)",
                       fund, current, new_interval, current / 60, new_interval / 60)
            return True

        return False

    def _adapt_concurrent(self, fund: str, positions: list,
                          all_positions: list) -> bool:
        """
        Learn optimal concurrent position limits.

        Logic:
        - Track P&L during periods of different concurrency levels
        - If more concurrent positions correlate with better total P&L → increase
        - If positions cannibalize each other (same direction, same loss) → decrease
        - Cap total at MAX_TOTAL_POSITIONS
        """
        params = self.get_params(fund)
        changed = False

        # Group positions by tier
        by_tier = defaultdict(list)
        for p in positions:
            tier = p.tier or ("long" if fund == "long" else "intraday")
            by_tier[tier].append(p)

        for tier_name, tier_positions in by_tier.items():
            if tier_name not in params.tiers:
                continue
            if len(tier_positions) < 10:
                continue

            tier_params = params.tiers[tier_name]
            bounds = CONCURRENT_BOUNDS.get(tier_name, {"min": 1, "max": 3, "default": 2})
            current = tier_params.max_concurrent

            # Analyze: during each trade, how many other same-tier positions were open?
            # And what was the P&L correlation?
            concurrent_pnls = defaultdict(list)  # {concurrency_level: [pnl_pcts]}

            for p in tier_positions:
                # Count how many same-tier positions were open at the same time
                overlap = 0
                for other in all_positions:
                    if (other.id != p.id and other.fund == fund
                            and other.tier == tier_name and other.status != "cancelled"):
                        # Check temporal overlap
                        if self._overlaps(p, other):
                            overlap += 1
                concurrent_pnls[min(overlap + 1, 5)].append(p.pnl_pct or 0)

            # Compare P&L at different concurrency levels
            if len(concurrent_pnls) < 2:
                continue

            # If higher concurrency produces better average P&L → increase limit
            best_level = max(concurrent_pnls.keys(),
                           key=lambda k: (sum(concurrent_pnls[k]) / len(concurrent_pnls[k]))
                           if concurrent_pnls[k] else -999)
            worst_level = min(concurrent_pnls.keys(),
                            key=lambda k: (sum(concurrent_pnls[k]) / len(concurrent_pnls[k]))
                            if concurrent_pnls[k] else 999)

            target = current
            if best_level > current and len(concurrent_pnls[best_level]) >= 3:
                target = min(current + 1, bounds["max"])
                logger.info("[Adaptive|%s|%s] Best P&L at concurrency %d > current %d — increasing",
                           fund, tier_name, best_level, current)
            elif worst_level >= current and best_level < current:
                target = max(current - 1, bounds["min"])
                logger.info("[Adaptive|%s|%s] Best P&L at concurrency %d < current %d — decreasing",
                           fund, tier_name, best_level, current)

            # Check total across all tiers doesn't exceed MAX_TOTAL_POSITIONS
            total_concurrent = sum(t.max_concurrent for t in params.tiers.values())
            if target > current and (total_concurrent + (target - current)) > MAX_TOTAL_POSITIONS:
                target = current  # Can't increase, at total cap

            if target != current:
                tier_params.max_concurrent = target
                tier_params.last_adapted = datetime.now(timezone.utc).isoformat()
                changed = True
                logger.info("[Adaptive|%s|%s] Concurrent: %d → %d",
                           fund, tier_name, current, target)

        return changed

    # ══════════════════════════════════════════════════════════════════════════
    # HELPERS
    # ══════════════════════════════════════════════════════════════════════════

    def _calc_hold_min(self, position) -> Optional[float]:
        """Calculate how long a position was held in minutes."""
        if not position.opened_at or not position.closed_at:
            return None
        try:
            opened = datetime.fromisoformat(position.opened_at.replace("Z", "+00:00"))
            closed = datetime.fromisoformat(position.closed_at.replace("Z", "+00:00"))
            return (closed - opened).total_seconds() / 60
        except (ValueError, TypeError):
            return None

    def _overlaps(self, pos_a, pos_b) -> bool:
        """Check if two positions were open at the same time."""
        try:
            a_open = datetime.fromisoformat(pos_a.opened_at.replace("Z", "+00:00"))
            b_open = datetime.fromisoformat(pos_b.opened_at.replace("Z", "+00:00"))
            a_close = (datetime.fromisoformat(pos_a.closed_at.replace("Z", "+00:00"))
                      if pos_a.closed_at else datetime.now(timezone.utc))
            b_close = (datetime.fromisoformat(pos_b.closed_at.replace("Z", "+00:00"))
                      if pos_b.closed_at else datetime.now(timezone.utc))
            return a_open < b_close and b_open < a_close
        except (ValueError, TypeError, AttributeError):
            return False

    def _revert_to_defaults(self, fund: str):
        """Revert a fund's parameters to defaults."""
        params = self.get_params(fund)
        bounds_map = SIGNAL_INTERVAL_BOUNDS.get(fund, SIGNAL_INTERVAL_BOUNDS["short"])
        params.signal_interval_sec = bounds_map["default"]
        for tier_name, tier_params in params.tiers.items():
            hold_bounds = HOLD_BOUNDS.get(tier_name, HOLD_BOUNDS.get("intraday"))
            conc_bounds = CONCURRENT_BOUNDS.get(tier_name, {"default": 2})
            tier_params.max_hold_minutes = hold_bounds["default"]
            tier_params.max_concurrent = conc_bounds.get("default", 2)
        logger.info("[Adaptive|%s] Reverted to default parameters", fund)

    def get_stats(self) -> dict:
        """Return current adaptive parameters for dashboard/monitoring."""
        result = {}
        for fund_name, params in self._params.items():
            tiers = {}
            for tier_name, tier in params.tiers.items():
                tiers[tier_name] = {
                    "max_hold_min": tier.max_hold_minutes,
                    "max_concurrent": tier.max_concurrent,
                    "trades_analyzed": tier.adapted_from_trades,
                    "avg_tp_hold_min": tier.avg_profitable_hold_min,
                    "avg_sl_hold_min": tier.avg_losing_hold_min,
                    "tp_before_expiry_pct": tier.tp_before_expiry_pct,
                    "expired_pct": tier.expired_pct,
                }
            result[fund_name] = {
                "signal_interval_sec": params.signal_interval_sec,
                "signal_interval_human": f"{params.signal_interval_sec / 60:.0f}min",
                "tiers": tiers,
                "total_trades": params.total_trades_analyzed,
                "consecutive_losses": params.consecutive_losses,
                "in_default_mode": params.in_default_mode,
                "last_adapted": params.last_adapted,
            }
        return result


# ══════════════════════════════════════════════════════════════════════════════
# MODULE-LEVEL SINGLETON
# ══════════════════════════════════════════════════════════════════════════════

_manager: Optional[AdaptiveTierManager] = None


def get_adaptive_manager() -> AdaptiveTierManager:
    """Get or create the singleton adaptive tier manager."""
    global _manager
    if _manager is None:
        _manager = AdaptiveTierManager()
    return _manager
