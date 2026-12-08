"""
Prediction Logger — Phase 0 of the Predictive Simulation Engine.

Tracks every signal the bot generates as a structured prediction record,
evaluates predictions against actual price outcomes at +4h and +24h,
and computes learning rate metrics (improvement trajectory over time).

Runs in permanent shadow mode — never influences trading decisions.
Failures are essential to learning and expected, especially early on.

Usage:
    from engine.prediction_logger import get_logger
    pred = get_logger()
    pred.log_prediction(composite, signal, price, regime_result)
    # ... later ...
    pred.evaluate_pending(current_price)
    stats = pred.compute_stats()
"""

import os
import json
import logging
import uuid
import threading
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone, timedelta
from typing import Optional

logger = logging.getLogger(__name__)

LOGS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
PREDICTIONS_PATH = os.path.join(LOGS_DIR, "predictions.jsonl")
INSIGHT_DATES_PATH = os.path.join(LOGS_DIR, "prediction_insight_dates.txt")
PRUNE_DAYS = 90
CORRECT_THRESHOLD_PCT = 1.0  # Match backtester threshold


# ── Prediction Record ────────────────────────────────────────────────────────

@dataclass
class PredictionRecord:
    id: str
    timestamp: str
    fund: str
    asset: str

    # What we predicted
    direction: str              # "long" or "short"
    signal_label: str           # STRONG_BULL, BULL, BEAR, STRONG_BEAR
    composite_score: float
    composite_confidence: float

    # Context at prediction time
    entry_price: float
    regime: str
    regime_confidence: float
    top_indicators: list        # [{name, score, eff_weight, signal_label}]

    # Outcomes (filled by evaluator)
    price_4h: Optional[float] = None
    price_24h: Optional[float] = None
    outcome_4h: Optional[str] = None
    outcome_24h: Optional[str] = None
    pct_change_4h: Optional[float] = None
    pct_change_24h: Optional[float] = None
    evaluated_4h: bool = False
    evaluated_24h: bool = False

    # Gate outcomes
    passed_gates: bool = True
    gate_blocked_by: str = ""


def _classify_outcome(direction: str, pct_chg: float) -> str:
    """Classify a prediction outcome using the same logic as the backtester."""
    magnitude = abs(pct_chg)
    if magnitude < CORRECT_THRESHOLD_PCT:
        return "inconclusive"
    moved_up = pct_chg > 0
    predicted_up = direction == "long"
    if (predicted_up and moved_up) or (not predicted_up and not moved_up):
        return "correct"
    return "wrong"


def _pct_change(price_a: float, price_b: float) -> float:
    if price_a == 0:
        return 0.0
    return (price_b - price_a) / price_a * 100


# ── PredictionLogger ─────────────────────────────────────────────────────────

class PredictionLogger:
    """Log predictions, evaluate outcomes, compute learning metrics."""

    def __init__(self):
        os.makedirs(LOGS_DIR, exist_ok=True)
        self._lock = threading.Lock()
        self._last_prediction_id: Optional[str] = None

    # ── Logging ───────────────────────────────────────────────────────────────

    def log_prediction(self, composite, signal, current_price: float,
                       regime_result=None, passed_gates: bool = True,
                       gate_blocked_by: str = "") -> Optional[str]:
        """
        Log a prediction record from a CompositeResult + TradingSignal.
        Returns the prediction ID. Fire-and-forget — never raises.
        """
        try:
            if signal.action == "HOLD":
                return None

            # Extract top 5 indicators by effective weight
            top = sorted(composite.contributions,
                         key=lambda c: -c.effective_weight)[:5]
            top_indicators = [
                {
                    "name": c.name,
                    "score": round(c.raw_score, 4),
                    "eff_weight": round(c.effective_weight, 4),
                    "signal_label": c.signal_label,
                }
                for c in top if c.effective_weight > 0.001
            ]

            regime = "unknown"
            regime_conf = 0.0
            if regime_result:
                regime = getattr(regime_result, "regime", "unknown")
                regime_conf = getattr(regime_result, "confidence", 0.0)

            pred_id = str(uuid.uuid4())[:12]
            record = PredictionRecord(
                id=pred_id,
                timestamp=datetime.now(timezone.utc).isoformat(),
                fund=composite.fund,
                asset="SOL",
                direction=getattr(signal, "direction", "long"),
                signal_label=signal.signal_label,
                composite_score=round(composite.composite_score, 4),
                composite_confidence=round(composite.composite_confidence, 4),
                entry_price=round(current_price, 4),
                regime=regime,
                regime_confidence=round(regime_conf, 3),
                top_indicators=top_indicators,
                passed_gates=passed_gates,
                gate_blocked_by=gate_blocked_by,
            )

            with self._lock:
                with open(PREDICTIONS_PATH, "a") as f:
                    f.write(json.dumps(asdict(record)) + "\n")
                self._last_prediction_id = pred_id

            logger.info("[PredictionLogger] Logged %s %s %s (%.3f, conf=%.0f%%) @ $%.2f [%s]",
                        record.fund, record.direction, record.signal_label,
                        record.composite_score, record.composite_confidence * 100,
                        current_price, regime)
            return pred_id

        except Exception as e:
            logger.debug("[PredictionLogger] log_prediction error: %s", e)
            return None

    def update_last(self, passed_gates: bool = False, gate_blocked_by: str = ""):
        """Update the most recent prediction's gate status (best-effort)."""
        try:
            if not self._last_prediction_id:
                return
            records = self._load_recent(hours=1)
            updated = False
            for rec in records:
                if rec["id"] == self._last_prediction_id:
                    rec["passed_gates"] = passed_gates
                    rec["gate_blocked_by"] = gate_blocked_by
                    updated = True
                    break
            if updated:
                self._rewrite_recent(records, hours=1)
        except Exception as e:
            logger.debug("[PredictionLogger] update_last error: %s", e)

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate_pending(self, current_price: float) -> int:
        """
        Evaluate predictions that are old enough for +4h or +24h comparison.
        Returns count of newly evaluated predictions.
        """
        try:
            records = self._load_recent(hours=48)
            if not records:
                return 0

            now = datetime.now(timezone.utc)
            evaluated_count = 0

            for rec in records:
                ts = datetime.fromisoformat(rec["timestamp"])
                age_hours = (now - ts).total_seconds() / 3600
                entry_price = rec.get("entry_price", 0)

                if not entry_price:
                    continue

                # Evaluate 4h horizon
                if age_hours >= 4 and not rec.get("evaluated_4h"):
                    pct = _pct_change(entry_price, current_price)
                    direction = rec.get("direction", "long")
                    rec["price_4h"] = round(current_price, 4)
                    rec["pct_change_4h"] = round(pct, 4)
                    rec["outcome_4h"] = _classify_outcome(direction, pct)
                    rec["evaluated_4h"] = True
                    evaluated_count += 1

                # Evaluate 24h horizon
                if age_hours >= 24 and not rec.get("evaluated_24h"):
                    pct = _pct_change(entry_price, current_price)
                    direction = rec.get("direction", "long")
                    rec["price_24h"] = round(current_price, 4)
                    rec["pct_change_24h"] = round(pct, 4)
                    rec["outcome_24h"] = _classify_outcome(direction, pct)
                    rec["evaluated_24h"] = True
                    evaluated_count += 1

            if evaluated_count > 0:
                self._rewrite_recent(records, hours=48)
                logger.info("[PredictionLogger] Evaluated %d predictions", evaluated_count)

            return evaluated_count

        except Exception as e:
            logger.warning("[PredictionLogger] evaluate_pending error: %s", e)
            return 0

    # ── Stats ─────────────────────────────────────────────────────────────────

    def compute_stats(self, lookback_days: int = 30) -> dict:
        """Compute rolling prediction stats for dashboard."""
        try:
            records = self._load_recent(hours=lookback_days * 24)
            if not records:
                return {"status": "no_data", "total_predictions": 0}

            stats = {
                "total_predictions": len(records),
                "lookback_days": lookback_days,
                "last_updated": datetime.now(timezone.utc).isoformat(),
            }

            # Per-fund accuracy
            for fund in ("scalper", "longterm"):
                fund_recs = [r for r in records if r.get("fund") == fund]
                if not fund_recs:
                    continue

                fund_stats = {"total": len(fund_recs)}

                for horizon in ("4h", "24h"):
                    key = f"outcome_{horizon}"
                    evaluated = [r for r in fund_recs if r.get(f"evaluated_{horizon}")]
                    outcomes = [r[key] for r in evaluated if r.get(key)]

                    correct = outcomes.count("correct")
                    wrong = outcomes.count("wrong")
                    inconclusive = outcomes.count("inconclusive")
                    decisive = correct + wrong

                    fund_stats[horizon] = {
                        "evaluated": len(evaluated),
                        "correct": correct,
                        "wrong": wrong,
                        "inconclusive": inconclusive,
                        "decisive": decisive,
                        "accuracy_pct": round(correct / decisive * 100, 1) if decisive else None,
                        "inconclusive_pct": round(inconclusive / len(outcomes) * 100, 1) if outcomes else None,
                    }

                stats[fund] = fund_stats

            # Brier score (composite_confidence vs binary outcome)
            brier = self._compute_brier(records)
            stats["brier_score"] = brier

            # Learning rate
            learning = self.compute_learning_rate(records=records)
            stats["learning_rate"] = learning

            # Per-regime accuracy (4h)
            regime_stats = {}
            for regime in ("trending_up", "trending_down", "choppy"):
                regime_recs = [r for r in records
                               if r.get("regime") == regime and r.get("evaluated_4h")]
                outcomes = [r["outcome_4h"] for r in regime_recs if r.get("outcome_4h")]
                correct = outcomes.count("correct")
                wrong = outcomes.count("wrong")
                decisive = correct + wrong
                regime_stats[regime] = {
                    "n": len(regime_recs),
                    "accuracy_pct": round(correct / decisive * 100, 1) if decisive else None,
                }
            stats["by_regime"] = regime_stats

            # Per-signal-label accuracy (4h)
            label_stats = {}
            for label in ("STRONG_BULL", "BULL", "BEAR", "STRONG_BEAR"):
                label_recs = [r for r in records
                              if r.get("signal_label") == label and r.get("evaluated_4h")]
                outcomes = [r["outcome_4h"] for r in label_recs if r.get("outcome_4h")]
                correct = outcomes.count("correct")
                wrong = outcomes.count("wrong")
                decisive = correct + wrong
                label_stats[label] = {
                    "n": len(label_recs),
                    "accuracy_pct": round(correct / decisive * 100, 1) if decisive else None,
                }
            stats["by_signal_label"] = label_stats

            # Gate filter effectiveness
            gated = [r for r in records if r.get("evaluated_4h")]
            passed = [r for r in gated if r.get("passed_gates")]
            blocked = [r for r in gated if not r.get("passed_gates")]

            def _acc(subset):
                outcomes = [r["outcome_4h"] for r in subset if r.get("outcome_4h")]
                c = outcomes.count("correct")
                w = outcomes.count("wrong")
                d = c + w
                return round(c / d * 100, 1) if d else None

            stats["gate_effectiveness"] = {
                "passed_accuracy_4h": _acc(passed),
                "passed_count": len(passed),
                "blocked_accuracy_4h": _acc(blocked),
                "blocked_count": len(blocked),
            }

            return stats

        except Exception as e:
            logger.warning("[PredictionLogger] compute_stats error: %s", e)
            return {"status": "error", "error": str(e)}

    def _compute_brier(self, records: list) -> dict:
        """Compute Brier score from evaluated predictions."""
        scores_4h = []
        scores_24h = []

        for r in records:
            conf = r.get("composite_confidence", 0.5)

            if r.get("evaluated_4h") and r.get("outcome_4h") in ("correct", "wrong"):
                actual = 1.0 if r["outcome_4h"] == "correct" else 0.0
                scores_4h.append((conf - actual) ** 2)

            if r.get("evaluated_24h") and r.get("outcome_24h") in ("correct", "wrong"):
                actual = 1.0 if r["outcome_24h"] == "correct" else 0.0
                scores_24h.append((conf - actual) ** 2)

        return {
            "brier_4h": round(sum(scores_4h) / len(scores_4h), 4) if scores_4h else None,
            "brier_24h": round(sum(scores_24h) / len(scores_24h), 4) if scores_24h else None,
            "n_4h": len(scores_4h),
            "n_24h": len(scores_24h),
        }

    def compute_learning_rate(self, window_days: int = 7,
                              records: list = None) -> dict:
        """
        Compare recent Brier score vs previous window to measure improvement.
        Positive learning_rate_pct = improving. Negative = degrading.
        """
        try:
            if records is None:
                records = self._load_recent(hours=window_days * 2 * 24)

            now = datetime.now(timezone.utc)
            cutoff = now - timedelta(days=window_days)
            older_cutoff = cutoff - timedelta(days=window_days)

            recent = []
            older = []
            for r in records:
                if not r.get("evaluated_4h") or r.get("outcome_4h") not in ("correct", "wrong"):
                    continue
                ts = datetime.fromisoformat(r["timestamp"])
                if ts >= cutoff:
                    recent.append(r)
                elif ts >= older_cutoff:
                    older.append(r)

            def _brier(subset):
                if not subset:
                    return None
                scores = []
                for r in subset:
                    conf = r.get("composite_confidence", 0.5)
                    actual = 1.0 if r["outcome_4h"] == "correct" else 0.0
                    scores.append((conf - actual) ** 2)
                return sum(scores) / len(scores)

            current_brier = _brier(recent)
            previous_brier = _brier(older)

            if current_brier is not None and previous_brier is not None and previous_brier > 0:
                rate = (previous_brier - current_brier) / previous_brier * 100
                if rate > 2:
                    trend = "improving"
                elif rate < -2:
                    trend = "degrading"
                else:
                    trend = "flat"
            else:
                rate = None
                trend = "insufficient_data"

            return {
                "current_brier": round(current_brier, 4) if current_brier else None,
                "previous_brier": round(previous_brier, 4) if previous_brier else None,
                "learning_rate_pct": round(rate, 2) if rate is not None else None,
                "trend": trend,
                "window_days": window_days,
                "recent_n": len(recent),
                "older_n": len(older),
            }

        except Exception as e:
            logger.warning("[PredictionLogger] compute_learning_rate error: %s", e)
            return {"trend": "error", "error": str(e)}

    # ── Memory Cortex Integration ─────────────────────────────────────────────

    def maybe_publish_daily_insight(self):
        """Publish daily learning rate insight to Memory Cortex (once per day)."""
        try:
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

            # Check if already published today
            published = set()
            if os.path.exists(INSIGHT_DATES_PATH):
                with open(INSIGHT_DATES_PATH) as f:
                    published = {line.strip() for line in f if line.strip()}

            if today in published:
                return

            stats = self.compute_stats(lookback_days=14)
            if stats.get("status") in ("no_data", "error"):
                return

            learning = stats.get("learning_rate", {})
            trend = learning.get("trend", "unknown")
            rate = learning.get("learning_rate_pct")
            brier = stats.get("brier_score", {})

            parts = [f"Prediction learning rate: {trend}"]
            if rate is not None:
                parts[0] += f" ({rate:+.1f}%)"
            if brier.get("brier_4h") is not None:
                parts.append(f"Brier 4h: {brier['brier_4h']:.3f} (n={brier['n_4h']})")

            for fund in ("scalper", "longterm"):
                fund_stats = stats.get(fund, {})
                h4 = fund_stats.get("4h", {})
                if h4.get("accuracy_pct") is not None:
                    parts.append(f"{fund} 4h: {h4['accuracy_pct']}% ({h4['decisive']} decisive)")

            by_regime = stats.get("by_regime", {})
            best_regime = max(
                ((r, d.get("accuracy_pct", 0) or 0) for r, d in by_regime.items()),
                key=lambda x: x[1], default=None
            )
            if best_regime and best_regime[1] > 0:
                parts.append(f"Best regime: {best_regime[0]} ({best_regime[1]}%)")

            text = ". ".join(parts)

            # Fire-and-forget HTTP POST to Memory Cortex
            import urllib.request
            import urllib.parse
            params = urllib.parse.urlencode({
                "text": text,
                "service": "trading_bot",
                "tags": "prediction,learning_rate,daily",
            })
            url = f"http://localhost:8101/ingest?{params}"
            req = urllib.request.Request(url, method="POST")
            try:
                urllib.request.urlopen(req, timeout=5)
            except Exception:
                pass  # Fire and forget

            # Mark as published
            with open(INSIGHT_DATES_PATH, "a") as f:
                f.write(today + "\n")

            logger.info("[PredictionLogger] Published daily insight: %s", text[:100])

        except Exception as e:
            logger.debug("[PredictionLogger] daily insight error: %s", e)

    # ── Storage helpers ───────────────────────────────────────────────────────

    def _load_recent(self, hours: int = 48) -> list[dict]:
        """Load prediction records from the last N hours, pruning old records."""
        if not os.path.exists(PREDICTIONS_PATH):
            return []

        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        prune_cutoff = datetime.now(timezone.utc) - timedelta(days=PRUNE_DAYS)
        records = []
        pruned = 0

        with self._lock:
            with open(PREDICTIONS_PATH) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        ts = datetime.fromisoformat(rec["timestamp"])
                        if ts < prune_cutoff:
                            pruned += 1
                            continue
                        if ts >= cutoff:
                            records.append(rec)
                    except (json.JSONDecodeError, KeyError):
                        continue

        if pruned > 0:
            logger.info("[PredictionLogger] Pruned %d records older than %d days",
                        pruned, PRUNE_DAYS)

        return records

    def _load_all(self) -> list[dict]:
        """Load all non-pruned records."""
        if not os.path.exists(PREDICTIONS_PATH):
            return []

        prune_cutoff = datetime.now(timezone.utc) - timedelta(days=PRUNE_DAYS)
        records = []

        with self._lock:
            with open(PREDICTIONS_PATH) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        ts = datetime.fromisoformat(rec["timestamp"])
                        if ts >= prune_cutoff:
                            records.append(rec)
                    except (json.JSONDecodeError, KeyError):
                        continue

        return records

    def _rewrite_recent(self, updated_records: list[dict], hours: int = 48):
        """Rewrite JSONL with updated records for the recent window."""
        try:
            cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
            prune_cutoff = datetime.now(timezone.utc) - timedelta(days=PRUNE_DAYS)

            # Load older records that aren't in the updated set
            older = []
            updated_ids = {r["id"] for r in updated_records}

            with self._lock:
                if os.path.exists(PREDICTIONS_PATH):
                    with open(PREDICTIONS_PATH) as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                rec = json.loads(line)
                                ts = datetime.fromisoformat(rec["timestamp"])
                                if ts < prune_cutoff:
                                    continue
                                if rec["id"] not in updated_ids:
                                    older.append(rec)
                            except (json.JSONDecodeError, KeyError):
                                continue

                # Write all records back
                all_records = older + updated_records
                all_records.sort(key=lambda r: r.get("timestamp", ""))

                with open(PREDICTIONS_PATH, "w") as f:
                    for rec in all_records:
                        f.write(json.dumps(rec) + "\n")

        except Exception as e:
            logger.warning("[PredictionLogger] rewrite error: %s", e)


# ── Singleton ─────────────────────────────────────────────────────────────────

_instance: Optional[PredictionLogger] = None
_instance_lock = threading.Lock()


def get_logger() -> PredictionLogger:
    """Get or create the singleton PredictionLogger."""
    global _instance
    if _instance is None:
        with _instance_lock:
            if _instance is None:
                _instance = PredictionLogger()
    return _instance
