"""
Paper Portfolio
Simulates trade execution and P&L without real money.
Mirrors live trading logic exactly — same signals, same position sizing,
same SL/TP rules — so paper results are a valid predictor of live performance.

Tracks:
  - Virtual starting balance
  - Open virtual positions (stored in position_manager with mode="paper")
  - P&L per trade and cumulative
  - Win rate, max drawdown, Sharpe-style metrics
  - Liquidation wall hit events (for training the bot to avoid them)
  - Virtual yield income (for long fund JupSOL / Drift vault simulation)

Price monitoring: caller must supply current_price on each check() call.
The scheduler calls check() on every run-loop tick.
"""

import os
import json
import logging
from datetime import datetime
from typing import Optional

from funds.position_manager import PositionManager, Position
from engine.signal_generator import TradingSignal

logger = logging.getLogger(__name__)

PAPER_LOG_FILE = os.path.join(os.path.dirname(__file__), "../logs/paper_trades.json")
CAPITAL_BASELINE = float(os.getenv("CAPITAL_BASELINE_USD", "200"))


class PaperPortfolio:
    """
    Paper trading portfolio — one instance per fund.
    """

    def __init__(self, fund: str, position_manager: PositionManager,
                 starting_capital: float = CAPITAL_BASELINE,
                 mode: str = "paper"):
        self.fund = fund
        self.pm = position_manager
        self.mode = mode
        self.starting_capital = starting_capital
        self.virtual_balance = starting_capital  # Cash not in positions
        self._log_file = PAPER_LOG_FILE
        os.makedirs(os.path.dirname(self._log_file), exist_ok=True)

        # Yield tracking for long fund lending simulation
        self.total_yield_earned_usd: float = 0.0

        # Deduct capital already deployed in open positions (survives restart)
        deployed = self.capital_at_risk
        if deployed > 0:
            self.virtual_balance = max(0.0, self.virtual_balance - deployed)
            logger.info("[PAPER|%s|%s] Restored capital: $%.2f deployed, $%.2f available",
                        fund, mode, deployed, self.virtual_balance)

    # ─── Capital management ───────────────────────────────────────────────────

    @property
    def capital_at_risk(self) -> float:
        return self.pm.capital_at_risk(fund=self.fund, mode=self.mode)

    @property
    def total_virtual_capital(self) -> float:
        """Cash + deployed capital (excluding unrealised P&L for simplicity)."""
        return self.virtual_balance + self.capital_at_risk

    @property
    def available_capital(self) -> float:
        return max(0.0, self.virtual_balance)

    # ─── Execute signal ───────────────────────────────────────────────────────

    def execute_signal(self, signal: TradingSignal,
                       current_price: float,
                       tier_name: str = "") -> Optional[Position]:
        """
        Paper-execute a TradingSignal. Checks available capital, opens
        virtual position, logs the trade.

        tier_name: "scalp" | "intraday" | "swing" | "long" | ""
        Returns the opened Position or None if rejected.
        """
        if signal.action == "HOLD" or signal.direction == "none":
            return None

        # Capital check
        size = min(signal.position_size_usd, self.available_capital)
        if size < 1.0:
            logger.warning("[PAPER|%s] Insufficient paper capital (available=$%.2f)",
                           self.fund, self.available_capital)
            return None

        # Deduct from virtual balance
        self.virtual_balance -= size

        pos = self.pm.open_position(
            fund=self.fund,
            mode="paper",
            direction=signal.direction,
            symbol="SOL/USDC",
            entry_price=current_price,
            size_usd=size,
            leverage=signal.leverage,
            notional_usd=round(size * signal.leverage, 4),
            stop_loss_price=signal.stop_loss_price or (
                current_price * (0.975 if signal.direction == "long" else 1.025)
            ),
            take_profit_price=signal.take_profit_price or (
                current_price * (1.05 if signal.direction == "long" else 0.95)
            ),
            take_profit_2_price=signal.take_profit_2_price,
            liquidation_price=signal.liquidation_price,
            valid_until=signal.valid_until.isoformat() if signal.valid_until else None,
            entry_composite_score=signal.composite_score,
            entry_signal_label=signal.signal_label,
            entry_confidence=signal.composite_confidence,
            indicator_snapshot=(
                {c.name: c.weighted_score for c in signal.composite_result.contributions}
                if signal.composite_result and hasattr(signal.composite_result, 'contributions')
                else {}
            ),
            tier=tier_name,
            trail_high_water=current_price,  # initialise HWM at entry
        )

        self._append_log("OPEN", pos, current_price)
        logger.info("[PAPER|%s] Opened virtual %s %s $%.2f x%d @ $%.4f tier=%s",
                    self.fund, signal.direction, "SOL/USDC",
                    size, signal.leverage, current_price, tier_name or "none")
        return pos

    # ─── Monitor open positions ───────────────────────────────────────────────

    def check_positions(self, current_price: float) -> list[dict]:
        """
        Check all open paper positions against current price.
        Closes positions that hit SL, TP, or expiry.
        Returns list of close events for logging.
        """
        events = []
        open_pos = self.pm.get_open_positions(fund=self.fund, mode="paper")
        for pos in open_pos:
            event = self._evaluate_position(pos, current_price)
            if event:
                events.append(event)
        return events

    def _evaluate_position(self, pos: Position, price: float) -> Optional[dict]:
        reason = None

        if pos.is_sl_hit(price):
            reason = "sl"
        elif pos.is_tp_hit(price):
            reason = "tp1"
        elif pos.is_expired():
            reason = "expired"

        # Log TP2 passage without closing
        if reason is None and pos.is_tp2_hit(price):
            logger.info("[PAPER|%s] Position %s hit TP2 @ $%.4f (monitoring for TP1)",
                        self.fund, pos.id, price)
            return None

        if reason is None:
            return None

        closed = self.pm.close_position(pos.id, price, reason)
        if closed is None:
            return None

        # Return capital + P&L to virtual balance
        self.virtual_balance += pos.size_usd + (closed.pnl_usd or 0)
        self.virtual_balance = max(0.0, self.virtual_balance)

        self._append_log("CLOSE", closed, price)

        event = {
            "position_id": pos.id,
            "reason": reason,
            "entry_price": pos.entry_price,
            "exit_price": price,
            "pnl_usd": closed.pnl_usd,
            "pnl_pct": closed.pnl_pct,
            "tier": pos.tier,
            "trailing_active": pos.trailing_active,
        }
        logger.info("[PAPER|%s] Closed %s via %s tier=%s trail=%s | P&L=$%+.4f (%+.2f%%)",
                    self.fund, pos.id, reason, pos.tier or "—",
                    pos.trailing_active, closed.pnl_usd, closed.pnl_pct)
        return event

    # ─── Hedge pair support ──────────────────────────────────────────────────

    def execute_hedge_pair(self, capital_per_leg: float) -> bool:
        """
        Deduct capital for a hedge pair (2 legs).
        Returns True if sufficient capital, False otherwise.
        Called by HedgeExecutor._open_paper_pair().
        """
        total = capital_per_leg * 2
        if self.available_capital < total:
            return False
        self.virtual_balance -= total
        return True

    def return_hedge_capital(self, capital: float, pnl: float):
        """Return capital + P&L from a closed hedge leg."""
        self.virtual_balance += capital + pnl
        self.virtual_balance = max(0.0, self.virtual_balance)

    # ─── Yield simulation (long fund) ─────────────────────────────────────────

    def accrue_yield(self, daily_yield_usd: float, asset: str = "JupSOL",
                     notes: str = "") -> None:
        """
        Credit virtual yield income (JupSOL staking / Drift vault) to the balance.
        Called daily by long_fund's lending state machine.
        """
        if daily_yield_usd <= 0:
            return
        self.virtual_balance += daily_yield_usd
        self.total_yield_earned_usd += daily_yield_usd
        logger.info("[PAPER|%s] Yield accrued: +$%.4f (%s) %s balance=%.2f",
                    self.fund, daily_yield_usd, asset, notes, self.virtual_balance)
        self._append_log("YIELD", None, daily_yield_usd)

    # ─── Reporting ────────────────────────────────────────────────────────────

    def report(self) -> str:
        closed = [
            p for p in self.pm.get_all_positions(fund=self.fund)
            if p.status == "closed" and p.mode == "paper"
        ]
        total_pnl = sum(p.pnl_usd for p in closed if p.pnl_usd)
        wins = [p for p in closed if p.pnl_usd and p.pnl_usd > 0]
        losses = [p for p in closed if p.pnl_usd and p.pnl_usd <= 0]
        wr = len(wins) / len(closed) if closed else 0

        sl_hits = sum(1 for p in closed if p.exit_reason == "sl")
        tp_hits = sum(1 for p in closed if p.exit_reason in ("tp1", "tp2"))
        trailing_sl_hits = sum(1 for p in closed if p.exit_reason == "sl" and p.trailing_active)

        avg_win  = sum(p.pnl_usd for p in wins)  / len(wins)  if wins   else 0
        avg_loss = sum(p.pnl_usd for p in losses) / len(losses) if losses else 0
        expectancy = (wr * avg_win) + ((1 - wr) * avg_loss) if closed else 0

        lines = [
            f"\n{'═'*50}",
            f"  PAPER PORTFOLIO — {self.fund.upper()}-TERM FUND",
            f"{'═'*50}",
            f"  Starting capital: ${self.starting_capital:.2f}",
            f"  Virtual balance:  ${self.virtual_balance:.2f}",
            f"  Capital at risk:  ${self.capital_at_risk:.2f}",
            f"  Total P&L:        ${total_pnl:+.2f}",
            f"  Yield earned:     ${self.total_yield_earned_usd:+.2f}",
            f"{'─'*50}",
            f"  Trades:           {len(closed)} closed",
            f"  Win rate:         {wr:.1%}  ({len(wins)}W / {len(losses)}L)",
            f"  SL hits:          {sl_hits}  (trailing: {trailing_sl_hits})",
            f"  TP hits:          {tp_hits}",
            f"  Avg win:          ${avg_win:+.4f}",
            f"  Avg loss:         ${avg_loss:+.4f}",
            f"  Expectancy:       ${expectancy:+.4f} per trade",
            f"{'═'*50}\n",
        ]
        return "\n".join(lines)

    # ─── Logging ──────────────────────────────────────────────────────────────

    def _append_log(self, event_type: str, pos: Optional[Position], value: float):
        entry = {
            "event": event_type,
            "timestamp": datetime.utcnow().isoformat(),
            "position": pos.to_dict() if pos else None,
            "value_at_event": value,
        }
        try:
            log = []
            if os.path.exists(self._log_file):
                with open(self._log_file, "r") as f:
                    log = json.load(f)
            log.append(entry)
            with open(self._log_file, "w") as f:
                json.dump(log, f, indent=2)
        except Exception as e:
            logger.error(f"Paper log write failed: {e}")
