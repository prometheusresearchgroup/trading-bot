"""
Memory Bridge — connects the trading bot to the Wiggleworm FAISS memory system.

Stores composite signal snapshots and Grok reasoning into hierarchical vector memory,
enabling semantic search over historical signals ("when did we last see STRONG_BULL?",
"what did Grok say about sentiment when SOL was at $150?").

All operations are wrapped in try/except — memory failure NEVER crashes the bot.
Store operations run in a background thread to avoid blocking the asyncio event loop.
"""

import json
import os
import sys
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

# ── Lazy import of memory package ────────────────────────────────────────────

_memory_loaded = False
_loading = False


def _ensure_memory():
    """Lazy sys.path injection + import. Only runs once."""
    global _memory_loaded, _loading
    if _memory_loaded:
        return True
    if _loading:
        return False  # Another thread is loading — skip this cycle
    _loading = True
    try:
        import os
        prod_tools = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "..", "Wiggle Worm Media", "Productivity Tools",
        )
        prod_tools = os.path.normpath(prod_tools)
        if prod_tools not in sys.path:
            sys.path.insert(0, prod_tools)
        from memory import store, query, MemoryTier  # noqa: F401
        _memory_loaded = True
        logger.info("Memory bridge: FAISS memory system loaded successfully")
        return True
    except Exception as e:
        logger.warning(f"Memory bridge: failed to load memory system: {e}")
        return False
    finally:
        _loading = False


def _run_in_thread(fn, *args, **kwargs):
    """Fire-and-forget: run fn in a daemon thread so we never block the event loop."""
    def _wrapper():
        try:
            fn(*args, **kwargs)
        except Exception as e:
            logger.warning(f"Memory bridge thread error: {e}")
    t = threading.Thread(target=_wrapper, daemon=True)
    t.start()


# ── Persistent Signal UUID Cache ──────────────────────────────────────────────
# Maps fund → memory UUID of the most recent signal snapshot.
# Persisted to disk so outcome-to-memory linking survives restarts.

_SIGNAL_UUID_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "logs", "signal_uuids.json"
)
_SIGNAL_UUID_MAX_ENTRIES = 1000
_SIGNAL_UUID_MAX_AGE_SEC = 7 * 86400  # 7 days
_signal_uuid_lock = threading.Lock()


def _load_signal_uuids() -> dict:
    """Load persisted signal UUID mapping from disk."""
    try:
        if os.path.exists(_SIGNAL_UUID_FILE):
            with open(_SIGNAL_UUID_FILE, "r") as f:
                data = json.load(f)
            if isinstance(data, dict):
                # Migrate old format: {fund: uuid_str} → {fund: {uuid, ts}}
                migrated = {}
                for k, v in data.items():
                    if isinstance(v, str):
                        migrated[k] = {"uuid": v, "ts": time.time()}
                    elif isinstance(v, dict):
                        migrated[k] = v
                return migrated
    except Exception as e:
        logger.debug(f"Memory bridge: failed to load signal UUIDs from disk: {e}")
    return {}


def _save_signal_uuids(data: dict):
    """Persist signal UUID mapping to disk (fire-and-forget)."""
    try:
        os.makedirs(os.path.dirname(_SIGNAL_UUID_FILE), exist_ok=True)
        with open(_SIGNAL_UUID_FILE, "w") as f:
            json.dump(data, f)
    except Exception as e:
        logger.debug(f"Memory bridge: failed to save signal UUIDs: {e}")


def _prune_signal_uuids(data: dict) -> dict:
    """Remove entries older than TTL or exceeding max size."""
    now = time.time()
    # Remove stale entries
    pruned = {
        k: v for k, v in data.items()
        if isinstance(v, dict) and (now - v.get("ts", 0)) < _SIGNAL_UUID_MAX_AGE_SEC
    }
    # If still too large, keep the newest entries
    if len(pruned) > _SIGNAL_UUID_MAX_ENTRIES:
        sorted_items = sorted(pruned.items(), key=lambda x: x[1].get("ts", 0), reverse=True)
        pruned = dict(sorted_items[:_SIGNAL_UUID_MAX_ENTRIES])
    return pruned


# Load on import (module init)
_recent_signal_uuids_store: dict = _load_signal_uuids()


class _SignalUUIDCache:
    """Thread-safe persistent cache for signal-to-memory-UUID mappings.

    Provides dict-like .get() and __setitem__ while persisting to JSON on write.
    """

    def __init__(self):
        self._data = _recent_signal_uuids_store

    def get(self, key: str, default=None):
        with _signal_uuid_lock:
            entry = self._data.get(key)
            if entry is None:
                return default
            if isinstance(entry, dict):
                return entry.get("uuid", default)
            return entry  # Backward compat (plain string)

    def __setitem__(self, key: str, uuid_value: str):
        with _signal_uuid_lock:
            self._data[key] = {"uuid": uuid_value, "ts": time.time()}
            # Prune periodically (every 100 writes, cheap check)
            if len(self._data) > _SIGNAL_UUID_MAX_ENTRIES:
                self._data = _prune_signal_uuids(self._data)
            _save_signal_uuids(self._data)

    def __contains__(self, key: str) -> bool:
        with _signal_uuid_lock:
            return key in self._data

    def keys(self):
        with _signal_uuid_lock:
            return list(self._data.keys())

    def stats(self) -> dict:
        """Return cache stats for dashboard/debugging."""
        with _signal_uuid_lock:
            now = time.time()
            ages = [now - v.get("ts", 0) for v in self._data.values()
                    if isinstance(v, dict)]
            return {
                "entries": len(self._data),
                "oldest_age_hours": round(max(ages) / 3600, 1) if ages else 0,
                "newest_age_hours": round(min(ages) / 3600, 1) if ages else 0,
                "file": _SIGNAL_UUID_FILE,
            }


_recent_signal_uuids = _SignalUUIDCache()


# ── Store: composite signal snapshot ─────────────────────────────────────────

def _store_composite_sync(result_data: dict):
    """Synchronous store — called from a background thread."""
    try:
        if not _ensure_memory():
            return
        from memory import store, MemoryTier

        text = result_data["text"]
        tags = result_data["tags"]
        doc_uuid = store(
            text,
            tier=MemoryTier.DEPARTMENT,
            name="market_app_trading",
            source="composite_score",
            tags=tags,
            entity="market_app",
        )
        # Cache UUID so we can link outcomes later
        _recent_signal_uuids[result_data.get("fund", "unknown")] = doc_uuid
        logger.info(f"Memory bridge: stored composite signal ({tags[1]} {tags[2]}) uuid={doc_uuid[:8]}")
    except Exception as e:
        logger.warning(f"Memory bridge: store_composite failed: {e}")


def store_composite(result) -> None:
    """
    Store a CompositeResult snapshot into DEPARTMENT/market_app_trading.
    Runs in a background thread — returns immediately.
    """
    try:
        ts = result.timestamp.strftime("%Y-%m-%dT%H:%M")
        top = sorted(result.contributions, key=lambda c: -c.effective_weight)
        top_str = ", ".join(
            f"{c.name}({c.raw_score:.2f} w={c.effective_weight:.0%})"
            for c in top[:3] if c.effective_weight > 0.001
        )
        text = (
            f"{ts} | {result.fund.upper()} FUND | {result.signal_label} "
            f"({result.composite_score:.3f}) | Confidence {result.composite_confidence:.0%} | "
            f"Top: {top_str} | {result.indicators_available}/{result.indicators_total} indicators live"
        )
        tags = ["composite", result.fund, result.signal_label.lower()]
        _run_in_thread(_store_composite_sync, {"text": text, "tags": tags})
    except Exception as e:
        logger.warning(f"Memory bridge: store_composite prep failed: {e}")


# ── Store: Grok reasoning ────────────────────────────────────────────────────

def _store_grok_sync(text: str, tags: list, source: str):
    """Synchronous store — called from a background thread."""
    try:
        if not _ensure_memory():
            return
        from memory import store, MemoryTier

        store(
            text,
            tier=MemoryTier.PROJECT,
            name="trading_bot",
            source=source,
            tags=tags,
            entity="market_app",
        )
        logger.info(f"Memory bridge: stored grok reasoning ({tags[1]})")
    except Exception as e:
        logger.warning(f"Memory bridge: store_grok_reasoning failed: {e}")


def store_grok_reasoning(indicator: str, score: float, summary: str, raw: dict) -> None:
    """
    Store Grok reasoning from sentiment or geopolitical indicators
    into PROJECT/trading_bot. Runs in a background thread.
    """
    try:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M")
        detail_parts = []
        if indicator == "sentiment":
            sol = raw.get("grok_sentiment_summary", "")
            detail_parts.append(f"Summary: {sol}" if sol else "")
            fg_val = raw.get("fear_greed_value")
            if fg_val is not None:
                detail_parts.append(f"F&G: {fg_val} ({raw.get('fear_greed_label', '')})")
        elif indicator == "geopolitical":
            risk = raw.get("risk_level", "")
            top_risk = raw.get("top_risk", "")
            top_opp = raw.get("top_opportunity", "")
            if risk:
                detail_parts.append(f"Risk: {risk}")
            if top_risk:
                detail_parts.append(f"Top risk: {top_risk}")
            if top_opp:
                detail_parts.append(f"Top opportunity: {top_opp}")
        else:
            detail_parts.append(str(summary)[:200])

        detail = " | ".join(p for p in detail_parts if p)
        text = f"GROK {indicator.upper()} {ts} | Score: {score:.2f} | {detail}"
        tags = ["grok_reasoning", indicator]
        source = f"indicator_{indicator}"

        _run_in_thread(_store_grok_sync, text, tags, source)
    except Exception as e:
        logger.warning(f"Memory bridge: store_grok_reasoning prep failed: {e}")


# ── Query helpers (synchronous — used by dashboard endpoints) ────────────────

# Cache of retrieval IDs from recent queries, keyed by fund
# Used to mark retrievals as useful when subsequent trades succeed
_recent_retrieval_ids: dict[str, list[int]] = {}


def query_signals(query_text: str, k: int = 5, fund: Optional[str] = None,
                  track: bool = False) -> list[dict]:
    """
    Search composite signal memories from DEPARTMENT/market_app_trading.
    Optionally filter by fund tag after retrieval.

    track=True enables retrieval tracking for the feedback loop.
    """
    try:
        if not _ensure_memory():
            return []

        if track:
            from memory.client import MemoryClient
            mc = MemoryClient("trading_bot")
            results = mc.query_with_tracking(
                query_text,
                k=k * 2 if fund else k,
                threshold=0.3,
                tiers=["department"],
                tier_names=["market_app_trading"],
            )
        else:
            from memory import query, MemoryTier
            results = query(
                query_text,
                tiers=[MemoryTier.DEPARTMENT],
                tier_names=["market_app_trading"],
                k=k * 2 if fund else k,
                threshold=0.3,
                entity="market_app",
            )

        if fund:
            results = [r for r in results if fund in r.get("tags", [])][:k]

        # Cache retrieval IDs for later feedback
        if track and fund:
            _recent_retrieval_ids[fund] = [
                r["retrieval_id"] for r in results if "retrieval_id" in r
            ]

        return results
    except Exception as e:
        logger.warning(f"Memory bridge: query_signals failed: {e}")
        return []


def query_similar_context(query_text: str, k: int = 5,
                          track: bool = False) -> list[dict]:
    """
    Search across both signal and Grok reasoning memories.
    track=True enables retrieval tracking for the feedback loop.
    """
    try:
        if not _ensure_memory():
            return []

        if track:
            from memory.client import MemoryClient
            mc = MemoryClient("trading_bot")
            dept_results = mc.query_with_tracking(
                query_text, k=k, threshold=0.3,
                tiers=["department"], tier_names=["market_app_trading"],
            )
            proj_results = mc.query_with_tracking(
                query_text, k=k, threshold=0.3,
                tiers=["project"], tier_names=["trading_bot"],
            )
        else:
            from memory import query, MemoryTier
            dept_results = query(
                query_text,
                tiers=[MemoryTier.DEPARTMENT],
                tier_names=["market_app_trading"],
                k=k,
                threshold=0.3,
                entity="market_app",
            )
            proj_results = query(
                query_text,
                tiers=[MemoryTier.PROJECT],
                tier_names=["trading_bot"],
                k=k,
                threshold=0.3,
                entity="market_app",
            )

        merged = dept_results + proj_results
        merged.sort(key=lambda x: x.get("score", 0), reverse=True)
        return merged[:k]
    except Exception as e:
        logger.warning(f"Memory bridge: query_similar_context failed: {e}")
        return []


def _mark_recent_retrievals_useful(fund: str, useful: bool = True):
    """Mark cached retrieval IDs as useful/not useful after trade outcome.

    Called from record_trade_outcome: winning trades mark their retrievals
    as useful, losing trades mark them as not useful.
    """
    try:
        retrieval_ids = _recent_retrieval_ids.pop(fund, [])
        if not retrieval_ids:
            return
        from memory.client import MemoryClient
        mc = MemoryClient("trading_bot")
        for rid in retrieval_ids:
            mc.mark_useful(rid, useful=useful)
        logger.debug(f"Memory bridge: marked {len(retrieval_ids)} retrievals as "
                      f"{'useful' if useful else 'not_useful'} for {fund}")
    except Exception as e:
        logger.debug(f"Memory bridge: mark_recent_retrievals failed: {e}")


# ── Outcome recording (called when positions close) ─────────────────────

def _record_outcome_sync(fund: str, outcome_type: str, score: float, details: str,
                         indicators: Optional[list] = None):
    """Record P&L outcome against the signal that opened the position."""
    try:
        if not _ensure_memory():
            return
        from memory import record_outcome, MemoryTier

        signal_uuid = _recent_signal_uuids.get(fund)
        if not signal_uuid:
            logger.debug(f"Memory bridge: no cached signal UUID for fund={fund}, skipping outcome")
            return

        record_outcome(
            memory_uuid=signal_uuid,
            outcome_type=outcome_type,
            score=score,
            details=details,
            tier=MemoryTier.DEPARTMENT,
            name="market_app_trading",
            indicators=indicators,
        )
        logger.info(f"Memory bridge: recorded {outcome_type} outcome for {fund} (score={score:.2f})")
    except Exception as e:
        logger.warning(f"Memory bridge: record_outcome failed: {e}")


def record_trade_outcome(
    fund: str,
    pnl: float,
    direction: str,
    entry_price: float,
    exit_price: float,
    exit_reason: str = "",
    duration_minutes: int = 0,
    indicators: Optional[list] = None,
) -> None:
    """Record the outcome of a closed trade against its signal memory.

    Call this from position close handlers (TP hit, SL hit, timeout, manual close).
    Runs in a background thread.

    indicators: optional list of dicts with per-indicator info:
        [{"name": "rangefinder", "confidence": 0.7, "direction": "long", "score": 0.65}, ...]
    """
    outcome_type = "profit" if pnl > 0 else "loss"
    details = (
        f"{direction.upper()} {fund} | P&L: ${pnl:.2f} | "
        f"Entry: ${entry_price:.2f} → Exit: ${exit_price:.2f} | "
        f"Reason: {exit_reason} | Duration: {duration_minutes}min"
    )
    _run_in_thread(_record_outcome_sync, fund, outcome_type, pnl, details, indicators)

    # Mark retrieval feedback: winning trades = useful, losing = not useful
    _run_in_thread(_mark_recent_retrievals_useful, fund, pnl > 0)

    # Also publish to Memory Cortex via Redis for cross-service learning
    def _publish_to_cortex():
        try:
            from memory.client import MemoryClient
            mc = MemoryClient("trading_bot")
            ctx = {
                "fund": fund, "pnl": pnl, "direction": direction,
                "entry_price": entry_price, "exit_price": exit_price,
                "exit_reason": exit_reason, "duration_minutes": duration_minutes,
                "outcome": outcome_type,
            }
            # Include per-indicator data if available (Improvement 2)
            if indicators:
                ctx["indicators"] = indicators
            mc.publish_insight(
                f"Trade closed: {direction.upper()} {fund} | P&L: ${pnl:.2f} | "
                f"Entry: ${entry_price:.2f} → Exit: ${exit_price:.2f} | "
                f"Reason: {exit_reason} | Duration: {duration_minutes}min",
                context=ctx,
                tier="DEPARTMENT", tier_name="market_app_trading", entity="market_app",
                tags=["trade_close", outcome_type, fund, exit_reason],
            )
            # Publish outcome — Cortex will match to existing memory or create
            # standalone record if memory_uuid is empty (e.g. after bot restart)
            indicator_details = details
            if indicators:
                ind_summary = ", ".join(
                    f"{ind['name']}({ind.get('score', 0):.2f}@{ind.get('confidence', 0):.0%})"
                    for ind in indicators[:5]
                )
                indicator_details = f"{details} | Indicators: {ind_summary}"
            mc.publish_outcome(
                memory_uuid=_recent_signal_uuids.get(fund, ""),
                outcome_type=outcome_type,
                score=pnl,
                details=indicator_details,
                tier="DEPARTMENT", tier_name="market_app_trading",
                indicators=indicators,
            )
            logger.info(f"Memory bridge: published outcome to Cortex: {outcome_type} ${pnl:.2f} for {fund}")
        except Exception as e:
            logger.warning(f"Memory bridge: Cortex publish failed: {e}")
    _run_in_thread(_publish_to_cortex)


def record_signal_accuracy(
    fund: str,
    signal_label: str,
    predicted_direction: str,
    actual_direction: str,
    price_move_pct: float,
) -> None:
    """Record whether a signal's directional prediction was correct.

    Call this periodically (e.g. 1h after signal) to track accuracy.
    """
    correct = predicted_direction == actual_direction
    outcome_type = "correct" if correct else "wrong"
    details = (
        f"{fund} signal={signal_label} | Predicted: {predicted_direction} "
        f"Actual: {actual_direction} | Move: {price_move_pct:+.2f}%"
    )
    _run_in_thread(_record_outcome_sync, fund, outcome_type, price_move_pct, details)


# ── Lesson extraction (periodic, e.g. daily or weekly) ──────────────────

def extract_trading_lessons() -> list[dict]:
    """Synthesize lessons from accumulated trading outcomes.

    Call this periodically (e.g. daily at midnight, or weekly).
    Returns list of new lessons generated.
    """
    try:
        if not _ensure_memory():
            return []
        from memory import extract_lessons, MemoryTier

        dept_lessons = extract_lessons(
            MemoryTier.DEPARTMENT, name="market_app_trading", min_outcomes=5
        )
        proj_lessons = extract_lessons(
            MemoryTier.PROJECT, name="trading_bot", min_outcomes=3
        )
        all_lessons = dept_lessons + proj_lessons
        if all_lessons:
            logger.info(f"Memory bridge: extracted {len(all_lessons)} new trading lessons")
        return all_lessons
    except Exception as e:
        logger.warning(f"Memory bridge: extract_trading_lessons failed: {e}")
        return []


def get_trading_learning_report() -> dict:
    """Get learning stats for the trading bot's memory stores."""
    try:
        if not _ensure_memory():
            return {}
        from memory import get_learning_report
        report = get_learning_report()
        # Add signal UUID cache stats
        report["signal_uuid_cache"] = _recent_signal_uuids.stats()
        return report
    except Exception as e:
        logger.warning(f"Memory bridge: get_learning_report failed: {e}")
        return {}


# ── Push Stream Consumer (cross-pollination insights from Memory Cortex) ──────

_push_consumer_started = False
_received_insights: list[dict] = []  # Buffer of insights received from other services
_RECEIVED_INSIGHTS_MAX = 100  # Keep last N insights in buffer


def _handle_pushed_insight(insight: dict):
    """Callback for insights pushed to the trading bot by Memory Cortex.

    These come from cross-pollination: insights from other services that the
    Cortex determined are relevant to trading. Also includes structural
    reflection insights (cross-domain analogies).

    We log them, buffer them for the learning loop, and send feedback back
    to the Cortex so it knows the insight was received.
    """
    text = insight.get("text", "")
    source = insight.get("source_service", "unknown")
    relevance = insight.get("relevance", 0.0)
    lesson_id = insight.get("lesson_id", "")

    logger.info(
        f"Memory bridge: received cross-pollination insight from {source} "
        f"(relevance={relevance:.3f}): {text[:120]}"
    )

    # Buffer for dashboard / learning loop inspection
    _received_insights.append({
        "text": text,
        "source_service": source,
        "relevance": relevance,
        "lesson_id": lesson_id,
        "received_at": datetime.now(timezone.utc).isoformat(),
    })
    # Trim buffer
    while len(_received_insights) > _RECEIVED_INSIGHTS_MAX:
        _received_insights.pop(0)

    # Send feedback to Cortex acknowledging receipt
    if lesson_id:
        try:
            from memory.client import MemoryClient
            mc = MemoryClient("trading_bot")
            mc.feedback(lesson_id, "accepted")
            logger.debug(f"Memory bridge: sent feedback for insight {lesson_id[:8]}")
        except Exception as e:
            logger.debug(f"Memory bridge: feedback send failed: {e}")


def start_push_consumer():
    """Start the background push stream consumer.

    Call this once at bot startup. It registers a consumer group on the
    trading bot's push stream and starts listening for cross-pollination
    insights in a daemon thread.

    Safe to call multiple times — only starts once.
    """
    global _push_consumer_started
    if _push_consumer_started:
        return

    try:
        _ensure_memory()
        from memory.client import MemoryClient
        mc = MemoryClient("trading_bot")
        mc.on_insight(_handle_pushed_insight)
        _push_consumer_started = True
        logger.info("Memory bridge: push stream consumer started — listening for cross-pollination insights")
    except Exception as e:
        logger.warning(f"Memory bridge: failed to start push consumer: {e}")


def get_received_insights() -> list[dict]:
    """Return buffered cross-pollination insights (for dashboard / learning loop)."""
    return list(_received_insights)


# ── Non-trade recording (gate-blocked signals → Cortex) ─────────────────

def _record_blocked_signal_sync(data: dict):
    """Record a gate-blocked signal to the Cortex so it can learn from non-trades."""
    try:
        if not _ensure_memory():
            return
        from memory.client import MemoryClient
        mc = MemoryClient("trading_bot")

        # Build descriptive text
        indicators_str = ", ".join(
            f"{ind['name']}({ind['score']:.2f}@{ind['confidence']:.0%})"
            for ind in data.get("indicators", [])[:5]
        )
        text = (
            f"BLOCKED SIGNAL: {data['fund']} {data['direction']} {data['signal_label']} "
            f"(score={data['composite_score']:.3f}, conf={data['composite_confidence']:.0%}) "
            f"| Gate: {data['gate']} | Price: ${data['price']:.2f} | "
            f"Regime: {data.get('regime', 'unknown')} | "
            f"Indicators: {indicators_str}"
        )

        mc.publish_insight(
            text,
            context={
                "event_type": "blocked_signal",
                "fund": data["fund"],
                "direction": data["direction"],
                "signal_label": data["signal_label"],
                "composite_score": data["composite_score"],
                "composite_confidence": data["composite_confidence"],
                "gate_blocked_by": data["gate"],
                "price": data["price"],
                "regime": data.get("regime", "unknown"),
                "indicators": data.get("indicators", []),
            },
            tier="DEPARTMENT", tier_name="market_app_trading", entity="market_app",
            tags=["blocked_signal", data["fund"], data["gate"], data["direction"]],
        )
        logger.debug("Memory bridge: recorded blocked signal (%s gate, %s %s)",
                      data["gate"], data["fund"], data["signal_label"])
    except Exception as e:
        logger.debug("Memory bridge: record_blocked_signal failed: %s", e)


def record_blocked_signal(
    fund: str,
    direction: str,
    signal_label: str,
    composite_score: float,
    composite_confidence: float,
    gate_blocked_by: str,
    current_price: float,
    contributions: list = None,
    regime: str = "unknown",
) -> None:
    """Record a signal that was blocked by a gate — enables learning from non-trades.

    Call this whenever a signal passes scoring but gets blocked by a gate
    (regime_filter, cooldown, exhaustion, daily_risk, etc.).
    Runs in a background thread.
    """
    indicators = []
    if contributions:
        for c in contributions:
            if hasattr(c, 'effective_weight') and c.effective_weight > 0.001:
                indicators.append({
                    "name": c.name,
                    "score": round(c.raw_score, 4),
                    "confidence": round(c.confidence, 4),
                    "weight": round(c.effective_weight, 4),
                    "signal_label": c.signal_label,
                })

    _run_in_thread(_record_blocked_signal_sync, {
        "fund": fund,
        "direction": direction,
        "signal_label": signal_label,
        "composite_score": composite_score,
        "composite_confidence": composite_confidence,
        "gate": gate_blocked_by,
        "price": current_price,
        "regime": regime,
        "indicators": indicators,
    })


# ── Market snapshot publishing (raw indicator data → Cortex) ─────────────

def _publish_market_snapshot_sync(data: dict):
    """Publish raw market data from all indicators to the Cortex."""
    try:
        if not _ensure_memory():
            return
        from memory.client import MemoryClient
        mc = MemoryClient("trading_bot")

        # Build a compact human-readable summary
        parts = [f"MARKET SNAPSHOT {data['timestamp']}"]
        raw = data.get("raw_data", {})

        # Price info
        price = raw.get("price")
        if price:
            parts.append(f"SOL: ${price:.2f}")

        # Rangefinder
        rf = raw.get("rangefinder", {})
        if rf:
            rp = rf.get("range_position")
            if rp is not None:
                parts.append(f"Range: {rp:.0%}")
            btc_corr = rf.get("btc_correlation")
            if btc_corr is not None:
                parts.append(f"BTC-corr: {btc_corr:.2f}")
            mom = rf.get("momentum_pct_1d")
            if mom is not None:
                parts.append(f"Mom1d: {mom:+.1f}%")

        # Derivatives
        deriv = raw.get("derivatives", {})
        if deriv:
            fr = deriv.get("funding_rate")
            if fr is not None:
                parts.append(f"Funding: {fr:.4f}")
            ls = deriv.get("long_short_ratio")
            if ls is not None:
                parts.append(f"L/S: {ls:.2f}")
            oi = deriv.get("open_interest_change_pct")
            if oi is not None:
                parts.append(f"OI-chg: {oi:+.1f}%")

        # Sentiment
        sent = raw.get("sentiment_grok", {})
        if sent:
            fg = sent.get("fear_greed_value")
            if fg is not None:
                parts.append(f"F&G: {fg} ({sent.get('fear_greed_label', '')})")

        # Domestic
        dom = raw.get("domestic_market", {})
        if dom:
            for k in ("gdp_growth", "cpi_yoy", "unemployment_rate"):
                v = dom.get(k)
                if v is not None:
                    parts.append(f"{k}: {v}")

        text = " | ".join(parts)

        mc.publish_insight(
            text,
            context={
                "event_type": "market_snapshot",
                "fund": data.get("fund", "all"),
                "raw_indicators": raw,
            },
            tier="DEPARTMENT", tier_name="market_app_trading", entity="market_app",
            tags=["market_snapshot", "indicator_data", data.get("fund", "all")],
        )
        logger.debug("Memory bridge: published market snapshot (%d indicators)",
                      len(raw))
    except Exception as e:
        logger.debug("Memory bridge: publish_market_snapshot failed: %s", e)


def publish_market_snapshot(fund: str, indicator_results: list, timestamp: str = None) -> None:
    """Publish raw indicator data as a market context snapshot to the Cortex.

    Call this after each signal cycle with the list of (name, IndicatorResult) tuples.
    The Cortex uses this for learning context — understanding market conditions
    beyond just the trade decision.
    Runs in a background thread.
    """
    raw_data = {}
    price = None

    for name, result in indicator_results:
        if not result or not hasattr(result, 'raw_data') or not result.raw_data:
            continue
        raw_data[name] = result.raw_data

        # Extract price from rangefinder or whale_activity
        if name == "rangefinder" and result.raw_data.get("close"):
            price = result.raw_data["close"]
        elif name == "whale_activity" and result.raw_data.get("sol_price"):
            price = result.raw_data["sol_price"]

    if not raw_data:
        return  # Nothing to publish

    if price:
        raw_data["price"] = price

    ts = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M")
    _run_in_thread(_publish_market_snapshot_sync, {
        "timestamp": ts,
        "fund": fund,
        "raw_data": raw_data,
    })


# ── Hypothesis + Structural Analogy queries ────────────────────────────────

_HYPOTHESIS_CACHE: dict = {"data": None, "ts": 0.0}
_HYPOTHESIS_CACHE_TTL = 600  # 10 minutes

def query_active_hypotheses(domain: str = "market") -> list[dict]:
    """Query active hypotheses relevant to trading from the Cortex.

    Returns cached results for 10 minutes to avoid hammering the API.
    Called during composite scoring to surface deductive predictions.
    """
    import time as _time
    now = _time.time()
    cache_key = f"hyp_{domain}"
    if (_HYPOTHESIS_CACHE.get("key") == cache_key
            and _HYPOTHESIS_CACHE["data"] is not None
            and (now - _HYPOTHESIS_CACHE["ts"]) < _HYPOTHESIS_CACHE_TTL):
        return _HYPOTHESIS_CACHE["data"]

    try:
        import urllib.request, json as _json
        url = f"http://localhost:8101/hypotheses?domain={domain}&status=active&limit=10"
        with urllib.request.urlopen(url, timeout=5) as r:
            result = _json.loads(r.read())
        hyps = result.get("hypotheses", [])
        _HYPOTHESIS_CACHE["data"] = hyps
        _HYPOTHESIS_CACHE["ts"] = now
        _HYPOTHESIS_CACHE["key"] = cache_key
        return hyps
    except Exception as e:
        logger.debug("Memory bridge: hypothesis query failed: %s", e)
        return []


def query_structural_analogies(signal_text: str, k: int = 3) -> list[dict]:
    """Query the Cortex for structural analogies to the current market signal.

    Finds past patterns that are structurally similar (same causal shape,
    different domain or time period). Returns matches with scores.
    """
    try:
        import urllib.request, json as _json
        from urllib.parse import quote
        url = f"http://localhost:8101/query/analogical?q={quote(signal_text[:200])}&k={k}"
        with urllib.request.urlopen(url, timeout=5) as r:
            result = _json.loads(r.read())
        return result.get("results", [])
    except Exception as e:
        logger.debug("Memory bridge: structural analogy query failed: %s", e)
        return []


def get_hypothesis_context(composite_result) -> dict:
    """Build hypothesis context for the current composite signal.

    Queries active hypotheses and finds any that are relevant to the
    current market signal. Returns a dict with hypothesis warnings/confirmations.
    """
    try:
        # Query geopolitical + market hypotheses
        geo_hyps = query_active_hypotheses("geopolitical")
        mkt_hyps = query_active_hypotheses("market")
        all_hyps = geo_hyps + mkt_hyps

        if not all_hyps:
            return {"active_hypotheses": 0}

        # Classify hypotheses by their prediction direction
        bearish_hyps = []
        bullish_hyps = []
        for h in all_hyps:
            pred = (h.get("prediction", "") + h.get("condition", "")).lower()
            if any(w in pred for w in ("drop", "sell", "crash", "decline", "risk-off", "bearish")):
                bearish_hyps.append(h)
            elif any(w in pred for w in ("rise", "rally", "bull", "risk-on", "recover")):
                bullish_hyps.append(h)

        # Check if hypothesis direction conflicts with or confirms signal
        signal_label = composite_result.signal_label
        warnings = []
        confirmations = []

        if signal_label in ("BULL", "STRONG_BULL") and bearish_hyps:
            for h in bearish_hyps[:2]:
                ev_count = len(json.loads(h.get("evidence_json", "[]")))
                warnings.append({
                    "condition": h["condition"][:100],
                    "prediction": h["prediction"][:100],
                    "confidence": h.get("confidence", 0),
                    "evidence_count": ev_count,
                })

        if signal_label in ("BEAR", "STRONG_BEAR") and bullish_hyps:
            for h in bullish_hyps[:2]:
                ev_count = len(json.loads(h.get("evidence_json", "[]")))
                warnings.append({
                    "condition": h["condition"][:100],
                    "prediction": h["prediction"][:100],
                    "confidence": h.get("confidence", 0),
                    "evidence_count": ev_count,
                })

        if signal_label in ("BULL", "STRONG_BULL") and bullish_hyps:
            for h in bullish_hyps[:2]:
                confirmations.append(h["prediction"][:100])

        if signal_label in ("BEAR", "STRONG_BEAR") and bearish_hyps:
            for h in bearish_hyps[:2]:
                confirmations.append(h["prediction"][:100])

        return {
            "active_hypotheses": len(all_hyps),
            "bearish_active": len(bearish_hyps),
            "bullish_active": len(bullish_hyps),
            "warnings": warnings[:3],
            "confirmations": confirmations[:3],
        }
    except Exception as e:
        logger.debug("Memory bridge: hypothesis context failed: %s", e)
        return {"active_hypotheses": 0}
