"""
Directional Position Executor
Opens and manages single directional positions (long OR short) per signal.

Replaces the hedge pair system. One position per signal direction, with:
  - Fixed SL (floor, always checked first)
  - Trailing TP (V4): activate at trigger_pct gain, track high-water, exit on retrace
  - Fixed TP fallback (if trailing disabled)
  - Timeout with extension while trailing

Uses PositionManager for persistence — no separate state file needed.
"""

import logging
import os
from datetime import datetime, timedelta
from typing import Optional, Literal

from funds.position_manager import PositionManager, Position
from funds.paper_portfolio import PaperPortfolio

logger = logging.getLogger(__name__)

FundName = Literal["scalper", "longterm"]


def _extract_indicators_for_outcome(fund: str) -> Optional[list]:
    """Extract per-indicator contributions from the bot's last composite result.

    This reads from the dashboard state which is updated after each signal run.
    Returns a list of dicts suitable for memory outcome storage:
    [{"name": "rangefinder", "confidence": 0.7, "direction": "long", "score": 0.65, "weight": 0.6}, ...]
    """
    try:
        from dashboard.api_server import _state
        indicators = _state.get("last_indicators", {}).get(fund, {}).get("indicators", {})
        if not indicators:
            return None

        result = []
        for name, data in indicators.items():
            eff_weight = data.get("effective_weight", 0.0)
            if eff_weight < 0.001:
                continue  # Skip zero-weight indicators
            score = data.get("score", 0.5)
            # Derive direction from score: >0.5 = long signal, <0.5 = short signal
            if score > 0.55:
                direction = "long"
            elif score < 0.45:
                direction = "short"
            else:
                direction = "neutral"
            result.append({
                "name": name,
                "score": round(score, 4),
                "confidence": round(data.get("confidence", 0.0), 4),
                "weight": round(data.get("weight", 0.0), 4),
                "effective_weight": round(eff_weight, 4),
                "direction": direction,
            })
        return result if result else None
    except Exception:
        return None


class PositionExecutor:
    """
    Opens and manages single directional positions for a fund.
    Paper mode: uses PositionManager for virtual positions.
    Live mode: uses DriftClient for on-chain execution.
    """

    def __init__(self, drift_client, position_manager: PositionManager,
                 paper_portfolio: PaperPortfolio, fund: FundName,
                 mode: str = "paper", trailing_tp_config: Optional[dict] = None,
                 sub_account_id: int = 0, cell_id: int = None):
        self.drift = drift_client
        self.pm = position_manager
        self.paper = paper_portfolio
        self.fund = fund
        self.mode = mode
        self._sub_account_id = sub_account_id
        self._cell_id = cell_id

        # V4 trailing TP config
        cfg = trailing_tp_config or {}
        self._trail_enabled = cfg.get("enabled", False)
        self._trail_trigger_pct = cfg.get("trigger_pct", 2.75) / 100
        self._trail_distance_pct = cfg.get("trail_distance_pct", 0.5) / 100
        self._trail_timeout_mult = cfg.get("extended_timeout_mult", 3.0)

        # Active position IDs (rebuilt from PM on restart)
        self._active_ids: list[str] = []

        # Positions that need SL placed on-chain (retried each check cycle)
        self._pending_sl: dict[str, dict] = {}  # pos_id -> {direction, sl_price, capital, entry_price, leverage}

        # Consume-once PnL buffer for profit cycle integration
        self._pnl_buffer: list[dict] = []

        # Rebuild active positions from PM
        for pos in self.pm.get_open_positions(fund=self.fund, mode=self.mode):
            self._active_ids.append(pos.id)

        logger.info("[PositionExec|%s] Loaded %d active positions", self.fund, len(self._active_ids))

    # ─── Open a position ─────────────────────────────────────────────────────

    async def open_position(
        self,
        direction: str,
        capital: float,
        leverage: int,
        entry_price: float,
        tp_pct: float,
        sl_pct: float,
        timeout_minutes: int,
        composite_score: float = None,
        signal_label: str = None,
        composite_confidence: float = None,
    ) -> Optional[Position]:
        """Open a single directional position (long or short)."""

        # Compute price levels
        if direction == "long":
            tp_price = round(entry_price * (1 + tp_pct / 100), 6)
            sl_price = round(entry_price * (1 - sl_pct / 100), 6)
        else:
            tp_price = round(entry_price * (1 - tp_pct / 100), 6)
            sl_price = round(entry_price * (1 + sl_pct / 100), 6)

        valid_until = (datetime.utcnow() + timedelta(minutes=timeout_minutes)).isoformat()

        # Capital check (both modes use paper tracker for sizing)
        if self.paper.available_capital < capital:
            logger.warning("[PositionExec|%s|%s] Insufficient capital ($%.2f < $%.2f)",
                           self.fund, self.mode, self.paper.available_capital, capital)
            return None
        self.paper.virtual_balance -= capital

        if self.mode == "live":
            if not self.drift or not self.drift.is_ready():
                logger.error("[PositionExec|%s] Drift not ready — returning capital", self.fund)
                self.paper.virtual_balance += capital
                return None
            try:
                if direction == "long":
                    tx = await self.drift.open_long(capital, leverage, entry_price, sub_account_id=self._sub_account_id)
                else:
                    tx = await self.drift.open_short(capital, leverage, entry_price, sub_account_id=self._sub_account_id)
                if not tx:
                    self.paper.virtual_balance += capital  # Return capital on failure
                    return None
                # Place SL on Drift as emergency backstop (no TP — bot manages trailing TP)
                sl_tx = await self.drift.place_stop_loss(direction, sl_price, capital, entry_price, leverage, sub_account_id=self._sub_account_id)
                _sl_needs_retry = not sl_tx
                if _sl_needs_retry:
                    logger.warning(
                        "[PositionExec|%s] SL placement failed — will retry next check cycle (sub=%d)",
                        self.fund, self._sub_account_id,
                    )
            except Exception as e:
                logger.error("[PositionExec|%s] Live open failed: %s", self.fund, e)
                self.paper.virtual_balance += capital  # Return capital on failure
                return None
        else:
            _sl_needs_retry = False

        pos = self.pm.open_position(
            fund=self.fund,
            mode=self.mode,
            direction=direction,
            symbol="SOL/USDC",
            entry_price=entry_price,
            size_usd=capital,
            leverage=leverage,
            notional_usd=round(capital * leverage, 4),
            stop_loss_price=sl_price,
            take_profit_price=tp_price,
            take_profit_2_price=None,
            liquidation_price=None,
            valid_until=valid_until,
            trail_high_water=entry_price,
            entry_composite_score=composite_score,
            entry_signal_label=signal_label,
            entry_confidence=composite_confidence,
            cell_id=self._cell_id,
        )

        self._active_ids.append(pos.id)

        # Queue SL for retry if initial placement failed
        if _sl_needs_retry:
            self._pending_sl[pos.id] = {
                "direction": direction, "sl_price": sl_price,
                "capital": capital, "entry_price": entry_price,
                "leverage": leverage,
            }

        logger.info(
            "[PositionExec|%s] Opened %s %s: $%.2f x%d @ $%.4f TP=%.2f%% SL=%.2f%% timeout=%dmin",
            self.fund, pos.id, direction, capital, leverage, entry_price, tp_pct, sl_pct, timeout_minutes
        )
        return pos

    # ─── Check positions (called every tick) ─────────────────────────────────

    async def check_positions(self, current_price: float) -> list[dict]:
        """Check all active positions for SL/TP/trailing/timeout."""
        # ── SL retry scanner: fix positions with missing on-chain SL ──────
        if self._pending_sl and self.mode == "live":
            resolved = []
            for pos_id, sl_info in self._pending_sl.items():
                sl_tx = await self.drift.place_stop_loss(
                    sl_info["direction"], sl_info["sl_price"],
                    sl_info["capital"], sl_info["entry_price"],
                    sl_info["leverage"],
                    sub_account_id=self._sub_account_id,
                )
                if sl_tx:
                    logger.info("[PositionExec|%s] SL retry succeeded for %s (sub=%d)",
                                self.fund, pos_id, self._sub_account_id)
                    resolved.append(pos_id)
                else:
                    logger.warning("[PositionExec|%s] SL retry still failing for %s — will try again",
                                   self.fund, pos_id)
            for pid in resolved:
                del self._pending_sl[pid]

        events = []
        closed_ids = []

        for pos_id in list(self._active_ids):
            pos = self.pm.get_position(pos_id)
            if pos is None or pos.status != "open":
                closed_ids.append(pos_id)
                continue

            event = await self._check_position(pos, current_price)
            if event:
                events.append(event)
                closed_ids.append(pos_id)

        for pid in closed_ids:
            if pid in self._active_ids:
                self._active_ids.remove(pid)
            self._pending_sl.pop(pid, None)  # Clean up SL retry queue

        return events

    async def _check_position(self, pos: Position, price: float) -> Optional[dict]:
        """Check a single position for exit conditions."""

        # 1. SL check (floor — always first)
        if pos.is_sl_hit(price):
            return await self._close_position(pos.id, price, "sl")

        # 2. Trailing TP (V4)
        if self._trail_enabled:
            if pos.direction == "long":
                gain_pct = (price - pos.entry_price) / pos.entry_price
            else:
                gain_pct = (pos.entry_price - price) / pos.entry_price

            # Activate trailing when gain >= trigger
            if not pos.trailing_active and gain_pct >= self._trail_trigger_pct:
                pos.trailing_active = True
                pos.trail_high_water = price
                self.pm._save()
                logger.info("[PositionExec|%s] %s trail activated at $%.2f (gain %.2f%%)",
                            self.fund, pos.id, price, gain_pct * 100)

            # Update high-water and check retrace
            if pos.trailing_active:
                if pos.direction == "long":
                    if price > pos.trail_high_water:
                        pos.trail_high_water = price
                        self.pm._save()
                    retrace = (pos.trail_high_water - price) / pos.trail_high_water
                else:
                    if price < pos.trail_high_water:
                        pos.trail_high_water = price
                        self.pm._save()
                    retrace = (price - pos.trail_high_water) / pos.trail_high_water

                if retrace >= self._trail_distance_pct:
                    logger.info("[PositionExec|%s] %s trailing TP exit: hw $%.2f → $%.2f (retrace %.2f%%)",
                                self.fund, pos.id, pos.trail_high_water, price, retrace * 100)
                    return await self._close_position(pos.id, price, "tp")
        else:
            # 3. Fixed TP (fallback when trailing disabled)
            if pos.is_tp_hit(price):
                return await self._close_position(pos.id, price, "tp")

        # 4. Timeout (extended while trailing)
        if pos.valid_until:
            if pos.trailing_active and self._trail_enabled:
                opened = datetime.fromisoformat(pos.opened_at)
                orig_timeout = datetime.fromisoformat(pos.valid_until)
                orig_duration = orig_timeout - opened
                extended = opened + orig_duration * self._trail_timeout_mult
                timed_out = datetime.utcnow() > extended
            else:
                timed_out = pos.is_expired()

            if timed_out:
                return await self._close_position(pos.id, price, "expired")

        return None

    async def _close_position(self, pos_id: str, price: float, reason: str) -> Optional[dict]:
        """Close a position, return capital to paper portfolio, buffer PnL."""
        pos = self.pm.get_position(pos_id)
        if pos is None or pos.status != "open":
            return None

        pnl_usd, pnl_pct = pos.calculate_pnl(price)

        # Live mode: close on-chain position via Drift
        if self.mode == "live" and self.drift and self.drift.is_ready():
            try:
                await self.drift.close_position(sub_account_id=self._sub_account_id)
                logger.info("[PositionExec|%s] Live close on Drift: %s reason=%s",
                            self.fund, pos_id, reason)
            except Exception as e:
                logger.error("[PositionExec|%s] Live close failed (PM still closing): %s",
                             self.fund, e)

        closed = self.pm.close_position(pos_id, price, reason)

        # Return capital + PnL to paper tracker (both paper and live modes)
        if closed:
            self.paper.virtual_balance += pos.size_usd + pnl_usd
            self.paper.virtual_balance = max(0.0, self.paper.virtual_balance)

            # Record outcome to memory system (non-blocking background thread)
            try:
                from memory_bridge import record_trade_outcome
                duration_min = int((datetime.utcnow() - datetime.fromisoformat(
                    pos.opened_at)).total_seconds() // 60) if pos.opened_at else 0

                # Extract per-indicator contributions from the last composite result
                # This enables per-indicator outcome tracking in the Memory Cortex
                indicators_data = None
                try:
                    indicators_data = _extract_indicators_for_outcome(self.fund)
                except Exception:
                    pass

                record_trade_outcome(
                    fund=self.fund,
                    pnl=pnl_usd,
                    direction=pos.direction,
                    entry_price=pos.entry_price,
                    exit_price=price,
                    exit_reason=reason,
                    duration_minutes=duration_min,
                    indicators=indicators_data,
                )
            except Exception as e:
                logger.debug("[PositionExec] Memory outcome recording skipped: %s", e)

            # Event-driven learning: trigger on big losses (>5%)
            try:
                if pnl_pct < -0.05:
                    from engine.live_learner import on_big_loss
                    on_big_loss(
                        fund=self.fund, pnl=pnl_usd, pnl_pct=pnl_pct,
                        direction=pos.direction, entry_price=pos.entry_price,
                        exit_price=price, exit_reason=reason,
                    )
            except Exception as e:
                logger.debug("[PositionExec] Big loss learner trigger skipped: %s", e)

        # Buffer for profit cycle consumption
        self._pnl_buffer.append({
            "position_id": pos_id,
            "fund": self.fund,
            "mode": self.mode,
            "direction": pos.direction,
            "reason": reason,
            "entry_price": pos.entry_price,
            "exit_price": price,
            "pnl_usd": pnl_usd,
            "pnl_pct": pnl_pct,
            "trailing_active": pos.trailing_active,
            "sub_account_id": self._sub_account_id,
            "cell_id": self._cell_id,
        })

        logger.info(
            "[PositionExec|%s|%s] %s %s closed_%s @ $%.4f | P&L=$%+.4f (%+.2f%%)",
            self.fund, self.mode, pos_id, pos.direction, reason, price, pnl_usd, pnl_pct
        )
        return self._pnl_buffer[-1]

    # ─── PnL consumption (for profit cycle) ──────────────────────────────────

    def consume_pnl_events(self) -> list[dict]:
        """Return and clear buffered PnL events. Called by profit cycle loop."""
        events = list(self._pnl_buffer)
        self._pnl_buffer.clear()
        return events

    # ─── Public close (for re-evaluation, manual intervention) ───────────────

    async def close_position(self, pos_id: str, price: float, reason: str) -> Optional[dict]:
        """Close a specific position by ID. Used by signal re-evaluation."""
        return await self._close_position(pos_id, price, reason)

    # ─── Emergency close ─────────────────────────────────────────────────────

    async def close_all(self, current_price: float) -> int:
        """Close all active positions at market."""
        count = 0
        for pos_id in list(self._active_ids):
            result = self._close_position(pos_id, current_price, "manual")
            if result:
                count += 1
        self._active_ids.clear()
        return count

    # ─── Stats ───────────────────────────────────────────────────────────────

    def active_count(self) -> int:
        return len(self._active_ids)

    @property
    def active_positions(self) -> list[Position]:
        return [self.pm.get_position(pid) for pid in self._active_ids
                if self.pm.get_position(pid) is not None]

    def stats(self) -> dict:
        """Summary stats for dashboard."""
        closed = [p for p in self.pm.get_all_positions(fund=self.fund)
                  if p.status == "closed" and p.pnl_usd is not None]
        if not closed:
            return {
                "fund": self.fund,
                "active_positions": len(self._active_ids),
                "closed_positions": 0,
                "total_pnl": 0.0,
                "win_rate": 0.0,
                "avg_pnl": 0.0,
            }
        wins = [p for p in closed if p.pnl_usd > 0]
        total_pnl = sum(p.pnl_usd for p in closed)
        return {
            "fund": self.fund,
            "active_positions": len(self._active_ids),
            "closed_positions": len(closed),
            "total_pnl": round(total_pnl, 4),
            "win_rate": round(len(wins) / len(closed), 4),
            "avg_pnl": round(total_pnl / len(closed), 4),
            "sub_account_id": self._sub_account_id,
            "cell_id": self._cell_id,
        }
