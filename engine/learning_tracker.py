"""
Learning Tracker — Per-Regime Outcome Recording & Adaptive Weight Updates
==========================================================================
Records trade outcomes with their indicator context, enabling the bot to
learn which indicators work best in each market regime.

Components:
  1. Outcome recording: captures indicator scores + regime at trade close
  2. Sliding window accuracy: computes per-indicator hit rate over recent trades
  3. Weight adaptation: adjusts weights toward what's working NOW
  4. Safety guardrails: prevents runaway weight shifts

Storage: logs/trade_learning.json (append-only JSONL)
"""

import json
import logging
import os
import time
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger("engine.learning_tracker")

LEARNING_FILE = os.path.join(os.path.dirname(__file__), "../logs/trade_learning.json")
WEIGHT_HISTORY_FILE = os.path.join(os.path.dirname(__file__), "../logs/weight_adaptation_history.json")

# Safety constants
MIN_TRADES_BEFORE_ADAPT = 20          # Cold start protection
MAX_WEIGHT_CHANGE_PER_CYCLE = 0.15    # No indicator changes more than 15% per update
MIN_INDICATOR_WEIGHT = 0.05           # No indicator goes below 5%
MAX_INDICATOR_WEIGHT = 0.70           # No single indicator exceeds 70%
REVERT_TRIGGER_CONSECUTIVE_LOSSES = 3  # 3 losing days → revert to static
KILL_SWITCH_ACCURACY = 0.45           # Below 45% over 50 trades → kill adaptive
KILL_SWITCH_WINDOW = 50               # Window for kill switch check


@dataclass
class TradeOutcome:
    """Record of a closed trade with its indicator context."""
    trade_id: str
    fund: str
    timestamp: str
    regime: str                    # trending_up, trending_down, choppy
    regime_confidence: float
    direction: str                 # long or short
    composite_score: float         # The composite score that triggered the trade
    indicator_scores: dict         # {indicator_name: score} at entry
    indicator_weights: dict        # {indicator_name: weight} at entry
    entry_price: float
    exit_price: float
    pnl_pct: float
    hold_duration_min: float
    exit_reason: str
    correct: bool                  # Did the trade go in the predicted direction?


class LearningTracker:
    """Tracks trade outcomes and adapts weights based on performance."""

    def __init__(self):
        self._outcomes: list[TradeOutcome] = []
        self._daily_pnl: dict[str, float] = {}  # date → cumulative P&L
        self._consecutive_losing_days = 0
        self._adaptive_mode = True
        self._revert_until: float = 0  # timestamp when revert expires
        self._load()

    def _load(self):
        """Load existing outcomes from JSONL file."""
        if not os.path.exists(LEARNING_FILE):
            return
        try:
            with open(LEARNING_FILE, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        self._outcomes.append(TradeOutcome(**data))
                    except (json.JSONDecodeError, TypeError):
                        continue
            logger.info("[LearningTracker] Loaded %d historical outcomes", len(self._outcomes))
        except Exception as e:
            logger.warning("[LearningTracker] Failed to load: %s", e)

    def record_outcome(self, trade_id: str, fund: str, direction: str,
                        composite_score: float, indicator_scores: dict,
                        indicator_weights: dict, regime: str,
                        regime_confidence: float, entry_price: float,
                        exit_price: float, pnl_pct: float,
                        hold_duration_min: float, exit_reason: str):
        """Record a trade outcome for learning.

        Called by position_manager.close_position() with the indicator
        context that was active when the trade was opened.
        """
        # Determine if the trade was "correct" (moved in predicted direction)
        if direction == "long":
            correct = exit_price > entry_price
        else:
            correct = exit_price < entry_price

        outcome = TradeOutcome(
            trade_id=trade_id,
            fund=fund,
            timestamp=datetime.now(timezone.utc).isoformat(),
            regime=regime,
            regime_confidence=regime_confidence,
            direction=direction,
            composite_score=composite_score,
            indicator_scores=indicator_scores,
            indicator_weights=indicator_weights,
            entry_price=entry_price,
            exit_price=exit_price,
            pnl_pct=pnl_pct,
            hold_duration_min=hold_duration_min,
            exit_reason=exit_reason,
            correct=correct,
        )

        self._outcomes.append(outcome)
        self._save_outcome(outcome)

        # Update daily P&L tracking
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self._daily_pnl[today] = self._daily_pnl.get(today, 0) + pnl_pct

        logger.info(
            "[LearningTracker] Recorded: %s %s %s | regime=%s | pnl=%.2f%% | correct=%s",
            fund, direction, "✓" if correct else "✗", regime, pnl_pct, correct,
        )

        return outcome

    def _save_outcome(self, outcome: TradeOutcome):
        """Append outcome to JSONL file."""
        os.makedirs(os.path.dirname(LEARNING_FILE), exist_ok=True)
        try:
            with open(LEARNING_FILE, "a") as f:
                f.write(json.dumps(asdict(outcome)) + "\n")
        except Exception as e:
            logger.error("[LearningTracker] Failed to save: %s", e)

    # ══════════════════════════════════════════════════════════════════════
    # SLIDING WINDOW ACCURACY
    # ══════════════════════════════════════════════════════════════════════

    def get_per_indicator_accuracy(self, window: int = 20,
                                    regime: Optional[str] = None) -> dict:
        """Compute per-indicator accuracy over the last N trades.

        For each indicator, checks: when this indicator had a strong signal
        (score far from 0.5), was the trade correct?

        Args:
            window: Number of recent trades to analyze
            regime: If set, only consider trades in this regime

        Returns:
            {indicator_name: {accuracy, n_trades, avg_contribution}}
        """
        relevant = self._outcomes[-window:]
        if regime:
            relevant = [o for o in relevant if o.regime == regime]

        if len(relevant) < 5:
            return {}

        indicator_stats = defaultdict(lambda: {"correct": 0, "total": 0, "contributions": []})

        for outcome in relevant:
            for indicator, score in outcome.indicator_scores.items():
                weight = outcome.indicator_weights.get(indicator, 0)
                if weight < 0.01:
                    continue  # Skip zero-weight indicators

                # Did this indicator's signal agree with the trade direction?
                indicator_bullish = score > 0.55
                indicator_bearish = score < 0.45
                trade_was_long = outcome.direction == "long"

                if indicator_bullish and trade_was_long:
                    agreed = True
                elif indicator_bearish and not trade_was_long:
                    agreed = True
                elif not indicator_bullish and not indicator_bearish:
                    continue  # Neutral — doesn't count
                else:
                    agreed = False

                stats = indicator_stats[indicator]
                stats["total"] += 1
                if agreed and outcome.correct:
                    stats["correct"] += 1
                elif not agreed and not outcome.correct:
                    stats["correct"] += 1  # Correctly disagreed
                stats["contributions"].append(score * weight)

        result = {}
        for indicator, stats in indicator_stats.items():
            if stats["total"] >= 3:
                result[indicator] = {
                    "accuracy": stats["correct"] / stats["total"],
                    "n_trades": stats["total"],
                    "avg_contribution": (
                        sum(stats["contributions"]) / len(stats["contributions"])
                        if stats["contributions"] else 0
                    ),
                }

        return result

    # ══════════════════════════════════════════════════════════════════════
    # ADAPTIVE WEIGHT UPDATES
    # ══════════════════════════════════════════════════════════════════════

    def compute_adapted_weights(self, current_weights: dict,
                                 current_regime: str) -> Optional[dict]:
        """Compute adapted weights based on recent trade performance.

        Returns None if:
          - Not enough trades yet (cold start)
          - Kill switch triggered
          - Currently in revert mode
          - No significant changes needed

        Returns dict of new weights if adaptation is warranted.
        """
        # Safety checks
        if not self._adaptive_mode:
            return None

        if time.time() < self._revert_until:
            logger.info("[LearningTracker] In revert mode until %s",
                       datetime.fromtimestamp(self._revert_until).isoformat())
            return None

        if len(self._outcomes) < MIN_TRADES_BEFORE_ADAPT:
            return None

        # Kill switch check
        recent = self._outcomes[-KILL_SWITCH_WINDOW:]
        if len(recent) >= KILL_SWITCH_WINDOW:
            accuracy = sum(1 for o in recent if o.correct) / len(recent)
            if accuracy < KILL_SWITCH_ACCURACY:
                logger.warning(
                    "[LearningTracker] KILL SWITCH: accuracy %.1f%% < %.1f%% over %d trades. "
                    "Reverting to static weights.",
                    accuracy * 100, KILL_SWITCH_ACCURACY * 100, KILL_SWITCH_WINDOW,
                )
                self._adaptive_mode = False
                return None

        # Consecutive losing days check
        sorted_dates = sorted(self._daily_pnl.keys(), reverse=True)
        consecutive_losses = 0
        for date in sorted_dates[:5]:
            if self._daily_pnl[date] < 0:
                consecutive_losses += 1
            else:
                break

        if consecutive_losses >= REVERT_TRIGGER_CONSECUTIVE_LOSSES:
            logger.warning(
                "[LearningTracker] %d consecutive losing days — reverting for 48h",
                consecutive_losses,
            )
            self._revert_until = time.time() + 48 * 3600
            return None

        # Get per-indicator accuracy for current regime
        accuracies = self.get_per_indicator_accuracy(window=20, regime=current_regime)
        if not accuracies:
            accuracies = self.get_per_indicator_accuracy(window=20)

        if not accuracies:
            return None

        # Compute new weights using EMA of accuracy
        new_weights = dict(current_weights)
        changes_made = False

        for indicator, stats in accuracies.items():
            if indicator not in new_weights:
                continue

            current = new_weights[indicator]
            target_direction = stats["accuracy"] - 0.5  # Positive = performing well

            # EMA adjustment: move toward accuracy
            adjustment = target_direction * 0.1  # 10% of the accuracy signal

            # Cap change
            adjustment = max(-MAX_WEIGHT_CHANGE_PER_CYCLE,
                           min(MAX_WEIGHT_CHANGE_PER_CYCLE, adjustment))

            new_weight = current + adjustment
            new_weight = max(MIN_INDICATOR_WEIGHT, min(MAX_INDICATOR_WEIGHT, new_weight))

            if abs(new_weight - current) > 0.01:
                changes_made = True
                new_weights[indicator] = new_weight

        if not changes_made:
            return None

        # Renormalize
        total = sum(new_weights.values())
        if total > 0:
            new_weights = {k: round(v / total, 4) for k, v in new_weights.items()}

        # Log the adaptation
        self._log_adaptation(current_weights, new_weights, current_regime, accuracies)

        return new_weights

    def _log_adaptation(self, old_weights: dict, new_weights: dict,
                         regime: str, accuracies: dict):
        """Log weight adaptation for review."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "regime": regime,
            "total_trades": len(self._outcomes),
            "old_weights": old_weights,
            "new_weights": new_weights,
            "accuracies": accuracies,
            "changes": {
                k: {"from": old_weights.get(k, 0), "to": new_weights.get(k, 0)}
                for k in set(old_weights) | set(new_weights)
                if abs(old_weights.get(k, 0) - new_weights.get(k, 0)) > 0.005
            },
        }

        try:
            os.makedirs(os.path.dirname(WEIGHT_HISTORY_FILE), exist_ok=True)
            with open(WEIGHT_HISTORY_FILE, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as e:
            logger.error("[LearningTracker] Failed to log adaptation: %s", e)

        logger.info(
            "[LearningTracker] Weight adaptation in %s regime: %s",
            regime,
            {k: f"{v['from']:.3f}→{v['to']:.3f}" for k, v in entry["changes"].items()},
        )

    # ══════════════════════════════════════════════════════════════════════
    # STATUS
    # ══════════════════════════════════════════════════════════════════════

    def get_stats(self) -> dict:
        """Return learning tracker statistics."""
        total = len(self._outcomes)
        correct = sum(1 for o in self._outcomes if o.correct)

        regime_counts = defaultdict(int)
        for o in self._outcomes:
            regime_counts[o.regime] += 1

        return {
            "total_trades_tracked": total,
            "overall_accuracy": correct / total if total > 0 else 0,
            "adaptive_mode": self._adaptive_mode,
            "in_revert": time.time() < self._revert_until,
            "min_trades_for_adaptation": MIN_TRADES_BEFORE_ADAPT,
            "trades_until_adaptation": max(0, MIN_TRADES_BEFORE_ADAPT - total),
            "regime_distribution": dict(regime_counts),
        }


# Module-level singleton
_tracker: Optional[LearningTracker] = None


def get_tracker() -> LearningTracker:
    """Get or create the singleton learning tracker."""
    global _tracker
    if _tracker is None:
        _tracker = LearningTracker()
    return _tracker
