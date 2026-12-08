"""
Live Learner — hot-reload trading lessons from Memory Cortex.

Runs as an async loop inside the bot scheduler (every 2 hours).
Queries the memory system for trading lessons and outcomes,
then adjusts confidence thresholds and signal interpretation
WITHOUT requiring a bot restart.

The learner does NOT modify strategy weight files — those are set
by the backtest optimizer. Instead, it maintains a runtime overlay
of confidence adjustments that the composite scorer can query.

Features (Three Musketeers review 2026-02-25):
  - Kill switch: floor multiplier to 0.0 when indicator has 5+ consecutive losses
  - Event-driven: on_big_loss() publishes immediate lesson to Cortex on >5% loss
  - Exponential decay: stale adjustments decay toward 1.0 every refresh cycle
  - Tag-filtered queries: precise outcome retrieval (no semantic fuzzy matching)

Thread-safe: all state is read-only from the scorer's perspective.
"""

import asyncio
import logging
import math
import time
import sys
import os
from threading import Lock
from typing import Optional

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────

KILL_SWITCH_THRESHOLD = 5       # consecutive losses before zeroing indicator
BIG_LOSS_THRESHOLD = 0.05       # 5% loss triggers event-driven lesson
DECAY_FACTOR = 0.85             # adjustments decay toward 1.0 each cycle
MIN_ADJUSTMENT = 0.0            # kill switch floor
MAX_ADJUSTMENT = 1.2            # ceiling for boosts

# ── Runtime state (read by composite scorer, written by learner) ──────────

_lock = Lock()
_last_refresh: float = 0.0
_refresh_interval: float = 7200.0  # 2 hours

# Confidence adjustments: indicator_name → multiplier (1.0 = no change)
_confidence_adjustments: dict[str, float] = {}

# WEIGHT adjustments: indicator_name → multiplier (1.0 = no change)
# Applied to base weights from strategy JSON. Allows dynamic reallocation
# toward indicators that are performing well and away from those that aren't.
_weight_adjustments: dict[str, float] = {}

# Adjustment ages: indicator_name → cycles since last update (for decay)
_adjustment_ages: dict[str, int] = {}

# Weight adjustment ages (separate decay)
_weight_ages: dict[str, int] = {}

# Lesson-derived signal modifiers
_signal_modifiers: dict[str, dict] = {}

# Stats for dashboard
_stats: dict = {
    "last_refresh": None,
    "lessons_applied": 0,
    "outcomes_analyzed": 0,
    "adjustments_active": 0,
    "weight_adjustments_active": 0,
    "kill_switches_active": 0,
    "big_losses_reported": 0,
}


def get_confidence_adjustment(indicator_name: str) -> float:
    """Called by composite_score.py to get lesson-derived confidence multiplier.

    Returns 1.0 if no adjustment (default). Thread-safe read.
    """
    with _lock:
        return _confidence_adjustments.get(indicator_name, 1.0)


def get_weight_adjustment(indicator_name: str) -> float:
    """Called by composite_score.py to get dynamic weight multiplier.

    Returns a multiplier on the base weight from strategy JSON.
    1.0 = no change. >1.0 = boost (performing well). <1.0 = reduce (underperforming).
    The composite scorer multiplies: effective_weight = base_weight × weight_adjustment × confidence_dampening

    Thread-safe read.
    """
    with _lock:
        return _weight_adjustments.get(indicator_name, 1.0)


def get_all_weight_adjustments() -> dict:
    """Return all active weight adjustments. For dashboard/debugging."""
    with _lock:
        return dict(_weight_adjustments)


def get_signal_modifiers() -> dict:
    """Called by signal_generator.py for lesson-based signal adjustments."""
    with _lock:
        return dict(_signal_modifiers)


def get_learner_stats() -> dict:
    """Dashboard endpoint data."""
    with _lock:
        return {
            **_stats,
            "confidence_adjustments": dict(_confidence_adjustments),
            "weight_adjustments": dict(_weight_adjustments),
            "adjustment_ages": dict(_adjustment_ages),
            "weight_ages": dict(_weight_ages),
            "signal_modifiers": dict(_signal_modifiers),
        }


def on_big_loss(fund: str, pnl: float, pnl_pct: float, direction: str,
                entry_price: float, exit_price: float, exit_reason: str = ""):
    """Event-driven: called immediately when a trade closes with >5% loss.

    Publishes an urgent lesson to Memory Cortex and forces an early refresh.
    This bypasses the 2-hour schedule for rapid learning.
    """
    if abs(pnl_pct) < BIG_LOSS_THRESHOLD:
        return

    global _last_refresh
    logger.warning("[LiveLearner] BIG LOSS detected: %s %.1f%% ($%.2f) — triggering event-driven lesson",
                   fund, pnl_pct * 100, pnl)

    with _lock:
        _stats["big_losses_reported"] += 1

    # Publish urgent insight to Cortex
    try:
        _ensure_memory_path()
        from memory.client import MemoryClient
        mc = MemoryClient("trading_bot")
        mc.publish_insight(
            f"BIG LOSS EVENT: {direction.upper()} {fund} lost {abs(pnl_pct):.1%} (${abs(pnl):.2f}). "
            f"Entry: ${entry_price:.2f} → Exit: ${exit_price:.2f}. Reason: {exit_reason}. "
            f"Requires immediate review of indicator confidence for {fund} signals.",
            context={
                "event_type": "big_loss",
                "fund": fund, "pnl": pnl, "pnl_pct": pnl_pct,
                "direction": direction, "exit_reason": exit_reason,
            },
            tier="DEPARTMENT", tier_name="market_app_trading",
            tags=["big_loss", "urgent", fund, "loss"],
        )
    except Exception as e:
        logger.warning("[LiveLearner] Failed to publish big loss lesson: %s", e)

    # Force early refresh on next cycle (reset rate limit timer)
    _last_refresh = 0.0


def _ensure_memory_path():
    """Add Productivity Tools to sys.path for memory imports."""
    pt = "/root/rhetroiluso/Wiggle Worm Media/Productivity Tools"
    if pt not in sys.path:
        sys.path.insert(0, pt)


def refresh_from_memory() -> dict:
    """Pull lessons from Memory Cortex and update runtime state (sync version).

    Called by the scheduler loop every 2 hours.
    Safe to call anytime — uses internal rate limiting.
    """
    global _last_refresh

    now = time.time()
    if now - _last_refresh < _refresh_interval:
        return {"skipped": True, "reason": "too_recent"}

    try:
        _ensure_memory_path()
        return _do_refresh()
    except Exception as e:
        logger.warning("Live learner refresh failed: %s", e)
        return {"error": str(e)}
    finally:
        _last_refresh = now


async def async_refresh_from_memory() -> dict:
    """Non-blocking async version — runs sync refresh in a thread pool.

    Use this from the scheduler's asyncio loop to avoid blocking the event loop.
    FAISS queries and HTTP calls are CPU/IO-bound and would stall the loop.
    """
    return await asyncio.to_thread(refresh_from_memory)


def _do_refresh() -> dict:
    """Internal: query memory and update adjustments."""
    results = {
        "lessons_found": 0,
        "outcomes_found": 0,
        "adjustments_made": 0,
    }

    # ── Query Memory Cortex for trading lessons ──────────────────────────
    try:
        from memory.client import MemoryClient
        mc = MemoryClient("trading_bot")
    except Exception as e:
        logger.debug("MemoryClient unavailable: %s", e)
        mc = None

    # ── Pull lessons from local FAISS (always available) ─────────────────
    try:
        from memory_bridge import extract_trading_lessons, get_trading_learning_report
        lessons = extract_trading_lessons()
        results["lessons_found"] = len(lessons)
    except Exception as e:
        logger.debug("Local lesson extraction: %s", e)
        lessons = []

    # ── Pull learning report for outcome stats ───────────────────────────
    try:
        from memory_bridge import get_trading_learning_report
        report = get_trading_learning_report()
        results["outcomes_found"] = report.get("totals", {}).get("outcomes", 0)
    except Exception:
        report = {}

    # ── Query Cortex for recent trade outcomes (tag-filtered) ────────────
    outcome_insights = []
    try:
        import urllib.request
        import json
        url = "http://localhost:8101/query/tagged?tags=profit,loss,trade_close&k=30&max_age_hours=336"
        with urllib.request.urlopen(url, timeout=10) as r:
            data = json.loads(r.read())
            outcome_insights = data.get("results", [])
    except Exception:
        pass

    # ── Analyze outcomes and derive confidence adjustments ────────────────
    new_adjustments = {}
    new_modifiers = {}

    if outcome_insights:
        wins = 0
        losses = 0
        for insight in outcome_insights:
            tags = insight.get("tags", [])
            if "profit" in tags:
                wins += 1
            elif "loss" in tags:
                losses += 1

        total = wins + losses
        if total >= 3:
            win_rate = wins / total
            results["live_win_rate"] = round(win_rate, 3)

            baseline_wr = 0.535
            if win_rate > baseline_wr + 0.05:
                new_modifiers["confidence_boost"] = {
                    "factor": min(1.0 + (win_rate - baseline_wr), 1.15),
                    "reason": f"Win rate {win_rate:.1%} above baseline {baseline_wr:.1%}",
                    "sample_size": total,
                }
            elif win_rate < baseline_wr - 0.10:
                new_modifiers["confidence_penalty"] = {
                    "factor": max(0.85, 1.0 - (baseline_wr - win_rate)),
                    "reason": f"Win rate {win_rate:.1%} below baseline {baseline_wr:.1%}",
                    "sample_size": total,
                }

    # ── Per-indicator outcome stats from Cortex (direct, no text matching) ──
    kill_switches = []
    all_indicators = (
        "sentiment_grok", "derivatives", "rangefinder", "technical",
        "stock_market", "domestic_market", "geopolitical",
        "intl_relations", "intl_trade", "cia_intel",
        "manipulation_detector", "whale_money_flow",
    )

    indicator_stats = {}
    try:
        import urllib.request
        import json
        url = "http://localhost:8101/indicators/outcome-stats"
        with urllib.request.urlopen(url, timeout=10) as r:
            data = json.loads(r.read())
            indicator_stats = data.get("indicators", {})
    except Exception as e:
        logger.debug("[LiveLearner] Failed to fetch indicator outcome stats: %s", e)

    # Apply per-indicator adjustments based on actual outcome data
    for indicator in all_indicators:
        stats = indicator_stats.get(indicator)
        if not stats:
            continue

        trades = stats.get("trades", 0)
        wins = stats.get("wins", 0)
        losses = stats.get("losses", 0)
        win_rate = stats.get("win_rate", 0.5)

        if trades < 2:
            continue  # Not enough data

        results["adjustments_made"] += 1

        # Kill switch: 5+ consecutive losses (0% WR with 5+ trades)
        if losses >= KILL_SWITCH_THRESHOLD and wins == 0:
            new_adjustments[indicator] = MIN_ADJUSTMENT
            kill_switches.append(indicator)
            logger.warning("[LiveLearner] KILL SWITCH: %s zeroed (0%% WR, %d trades)",
                           indicator, trades)
        elif win_rate < 0.25 and trades >= 3:
            # Severely penalize indicators with very low win rate
            new_adjustments[indicator] = max(MIN_ADJUSTMENT, 0.5)
            logger.info("[LiveLearner] Penalize %s: WR=%.0f%% (%d trades) → mult=0.50",
                        indicator, win_rate * 100, trades)
        elif win_rate < 0.40 and trades >= 3:
            # Moderate penalty
            new_adjustments[indicator] = max(MIN_ADJUSTMENT, 0.75)
            logger.info("[LiveLearner] Reduce %s: WR=%.0f%% (%d trades) → mult=0.75",
                        indicator, win_rate * 100, trades)
        elif win_rate > 0.60 and trades >= 3:
            # Boost high-performing indicators
            new_adjustments[indicator] = min(MAX_ADJUSTMENT, 1.1)
            logger.info("[LiveLearner] Boost %s: WR=%.0f%% (%d trades) → mult=1.10",
                        indicator, win_rate * 100, trades)

    # Also scan lesson text as fallback (original logic, but less relied upon)
    for lesson in lessons:
        text = lesson.get("text", "").lower()
        ltype = lesson.get("type", "")
        count = lesson.get("count", 0)
        tags = lesson.get("tags", "")

        for indicator in all_indicators:
            # Skip if already handled by direct outcome stats
            if indicator in new_adjustments:
                continue
            if indicator not in text and indicator not in str(tags):
                continue

            if ltype in ("loss", "wrong") and count >= KILL_SWITCH_THRESHOLD:
                new_adjustments[indicator] = MIN_ADJUSTMENT
                kill_switches.append(indicator)
                results["adjustments_made"] += 1
                logger.warning("[LiveLearner] KILL SWITCH (lesson): %s (%d consecutive)",
                               indicator, count)
            elif ltype in ("profit", "correct") and count >= 3:
                current = new_adjustments.get(indicator, 1.0)
                new_adjustments[indicator] = min(MAX_ADJUSTMENT, current * 1.05)
                results["adjustments_made"] += 1

    # ── Exponential decay: stale adjustments drift toward 1.0 ──────────
    new_ages = {}
    with _lock:
        for ind, adj in _confidence_adjustments.items():
            if ind in new_adjustments:
                # Fresh update — reset age
                new_ages[ind] = 0
            elif ind not in kill_switches:
                # No new data — decay toward 1.0
                age = _adjustment_ages.get(ind, 0) + 1
                new_ages[ind] = age
                decayed = 1.0 + (adj - 1.0) * (DECAY_FACTOR ** age)
                # If close enough to 1.0, drop it
                if abs(decayed - 1.0) < 0.01:
                    continue
                new_adjustments[ind] = decayed

    results["kill_switches"] = kill_switches

    # ── Dynamic weight adjustments (based on per-indicator performance) ──
    # Weight adjustments are SEPARATE from confidence adjustments.
    # Confidence adjustments dampen unreliable data (API failures, bad data).
    # Weight adjustments shift allocation toward indicators that PREDICT correctly.
    #
    # The base weight from strategy JSON is the starting point.
    # The weight multiplier adjusts it based on recent performance:
    #   WR > 60% → boost (up to 1.5x)
    #   WR 45-60% → neutral (1.0x)
    #   WR < 45% → reduce (down to 0.5x)
    #   WR < 25% → near-zero (0.1x) — effectively disabled
    #
    # Regularization: max ±20% change per cycle. Decay toward 1.0 over time.
    new_weight_adjustments = {}
    for indicator in all_indicators:
        stats = indicator_stats.get(indicator)
        if not stats:
            continue

        trades = stats.get("trades", 0)
        win_rate = stats.get("win_rate", 0.5)

        if trades < 3:
            continue  # Need minimum sample

        # Compute target weight multiplier from win rate
        if win_rate > 0.65 and trades >= 5:
            target = min(1.5, 1.0 + (win_rate - 0.50) * 2.0)  # Up to 1.5x
        elif win_rate > 0.55:
            target = 1.0 + (win_rate - 0.50) * 1.0  # Slight boost
        elif win_rate > 0.45:
            target = 1.0  # Neutral zone
        elif win_rate > 0.25:
            target = max(0.5, 1.0 - (0.45 - win_rate) * 2.0)  # Reduce
        else:
            target = 0.1  # Near-zero for very bad performers

        # Regularize: max ±20% change from current
        current = _weight_adjustments.get(indicator, 1.0)
        max_change = 0.20
        clamped = max(current - max_change, min(current + max_change, target))
        new_weight_adjustments[indicator] = round(clamped, 3)

        if abs(clamped - 1.0) > 0.05:
            logger.info("[LiveLearner] Weight adjust %s: WR=%.0f%% (%d trades) → mult=%.2f",
                        indicator, win_rate * 100, trades, clamped)

    # Decay stale weight adjustments toward 1.0
    new_weight_ages = {}
    with _lock:
        for ind, adj in _weight_adjustments.items():
            if ind in new_weight_adjustments:
                new_weight_ages[ind] = 0
            else:
                age = _weight_ages.get(ind, 0) + 1
                new_weight_ages[ind] = age
                decayed = 1.0 + (adj - 1.0) * (DECAY_FACTOR ** age)
                if abs(decayed - 1.0) < 0.02:
                    continue
                new_weight_adjustments[ind] = round(decayed, 3)

    results["weight_adjustments"] = new_weight_adjustments

    # ── Commit updates atomically ────────────────────────────────────────
    with _lock:
        _confidence_adjustments.clear()
        _confidence_adjustments.update(new_adjustments)
        _adjustment_ages.clear()
        _adjustment_ages.update(new_ages)
        _weight_adjustments.clear()
        _weight_adjustments.update(new_weight_adjustments)
        _weight_ages.clear()
        _weight_ages.update(new_weight_ages)
        _signal_modifiers.clear()
        _signal_modifiers.update(new_modifiers)
        _stats["last_refresh"] = time.time()
        _stats["lessons_applied"] = len(lessons)
        _stats["outcomes_analyzed"] = results["outcomes_found"]
        _stats["adjustments_active"] = len(new_adjustments)
        _stats["kill_switches_active"] = len(kill_switches)

    if new_adjustments or new_modifiers:
        logger.info("[LiveLearner] Updated: %d confidence adjustments (%d kill switches), %d signal modifiers",
                    len(new_adjustments), len(kill_switches), len(new_modifiers))
    else:
        logger.info("[LiveLearner] Refreshed — no adjustments needed (baseline performing well)")

    return results
