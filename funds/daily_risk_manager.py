"""
Daily Risk Manager — Capital-Scaled Profit Targets & Loss Limits
================================================================
Implements three key rules:
  1. Daily profit target: once daily PnL hits +X%, trading quality shifts
     - After target: only STRONG signals (highest confidence) allowed
  2. Daily loss circuit breaker: once daily loss hits -Y%, stop all trading
     - Loss limit scales DOWN as capital grows (protect larger bankrolls)
  3. Confidence gating: only trade high-confidence signals

Capital-scaled daily loss limits:
  $0-500:     -20%  (aggressive growth, can afford risk)
  $500-2000:  -12%  (moderate)
  $2000-5000:  -8%  (conservative)
  $5000+:      -5%  (wealth preservation)

Daily profit target:
  Always 15% of capital → shift to STRONG-signal-only mode

Resets at midnight UTC.
"""

import logging
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)


# Capital-scaled daily loss limits (as negative percentages)
LOSS_TIERS = [
    (500,   0.20),   # $0-500: 20% loss limit
    (2000,  0.12),   # $500-2000: 12%
    (5000,  0.08),   # $2000-5000: 8%
    (float("inf"), 0.05),  # $5000+: 5%
]

DAILY_PROFIT_TARGET_PCT = 0.15    # 15% of capital
MIN_CONFIDENCE_NORMAL = 0.55      # Normal mode: 55% confidence minimum
MIN_CONFIDENCE_TARGET_HIT = 0.75  # After target: 75% (only strong setups)


class DailyRiskManager:
    """
    Tracks daily P&L and enforces capital-scaled risk limits.

    Usage:
        mgr = DailyRiskManager()
        # On each trade settlement:
        mgr.record_pnl(pair.net_pnl_usd, current_capital)
        # Before entry:
        if mgr.allow_entry(current_capital, signal_confidence):
            # proceed with trade
    """

    def __init__(self):
        self._today: str = ""
        self._daily_pnl: float = 0.0
        self._daily_trades: int = 0
        self._daily_wins: int = 0
        self._target_hit: bool = False
        self._circuit_breaker: bool = False

    def _check_date_reset(self):
        """Reset counters at midnight UTC."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != self._today:
            if self._today:
                logger.info("[DailyRisk] Day %s ended: PnL=$%.2f, trades=%d, wins=%d",
                            self._today, self._daily_pnl, self._daily_trades, self._daily_wins)
            self._today = today
            self._daily_pnl = 0.0
            self._daily_trades = 0
            self._daily_wins = 0
            self._target_hit = False
            self._circuit_breaker = False

    def _loss_limit_pct(self, capital: float) -> float:
        """Get the daily loss limit as a fraction based on capital size."""
        for threshold, limit_pct in LOSS_TIERS:
            if capital < threshold:
                return limit_pct
        return LOSS_TIERS[-1][1]

    def record_pnl(self, pnl_usd: float, current_capital: float):
        """Record a settled trade's PnL."""
        self._check_date_reset()
        self._daily_pnl += pnl_usd
        self._daily_trades += 1
        if pnl_usd > 0:
            self._daily_wins += 1

        profit_target = current_capital * DAILY_PROFIT_TARGET_PCT
        loss_limit = current_capital * self._loss_limit_pct(current_capital)

        # Check profit target
        if not self._target_hit and self._daily_pnl >= profit_target:
            self._target_hit = True
            logger.info("[DailyRisk] PROFIT TARGET HIT: $%.2f (%.1f%% of $%.0f) — "
                        "switching to high-confidence only",
                        self._daily_pnl, self._daily_pnl / current_capital * 100, current_capital)

        # Check circuit breaker
        if not self._circuit_breaker and self._daily_pnl <= -loss_limit:
            self._circuit_breaker = True
            logger.warning("[DailyRisk] CIRCUIT BREAKER: daily loss $%.2f exceeds limit $%.2f "
                           "(%.1f%% of $%.0f) — STOPPING TRADING FOR TODAY",
                           self._daily_pnl, loss_limit,
                           self._loss_limit_pct(current_capital) * 100, current_capital)

    def allow_entry(self, current_capital: float, signal_confidence: float,
                    signal_label: str = "") -> tuple[bool, str]:
        """
        Check if a new trade entry is allowed.

        Returns: (allowed, reason)
        """
        self._check_date_reset()

        # Circuit breaker — no trading at all
        if self._circuit_breaker:
            return False, f"circuit_breaker (daily loss ${self._daily_pnl:.2f})"

        # After profit target: only STRONG signals with high confidence
        if self._target_hit:
            if signal_label not in ("STRONG_BULL", "STRONG_BEAR"):
                return False, f"target_hit_weak_signal (PnL=${self._daily_pnl:.2f}, signal={signal_label})"
            if signal_confidence < MIN_CONFIDENCE_TARGET_HIT:
                return False, f"target_hit_low_conf ({signal_confidence:.0%} < {MIN_CONFIDENCE_TARGET_HIT:.0%})"
            # Strong signal with high confidence after target — allow the cherry-pick
            return True, "target_hit_strong_signal"

        # Normal mode: standard confidence gate
        if signal_confidence < MIN_CONFIDENCE_NORMAL:
            return False, f"low_confidence ({signal_confidence:.0%} < {MIN_CONFIDENCE_NORMAL:.0%})"

        return True, "normal"

    def status(self) -> dict:
        """Return current daily risk state for dashboard."""
        self._check_date_reset()
        return {
            "date": self._today,
            "daily_pnl_usd": round(self._daily_pnl, 2),
            "daily_trades": self._daily_trades,
            "daily_wins": self._daily_wins,
            "target_hit": self._target_hit,
            "circuit_breaker": self._circuit_breaker,
        }
