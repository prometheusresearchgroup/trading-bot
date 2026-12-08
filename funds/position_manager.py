"""
Position Manager
Persistent JSON-backed store of all open and closed positions.
Shared by paper trading and live trading — same interface, different execution.

Position lifecycle:
  open → monitoring → closed (TP hit | SL hit | manual close | expired)

State file: logs/positions.json — survives restarts.
"""

import os
import json
import logging
from dataclasses import dataclass, asdict, field
from datetime import datetime
from typing import Optional, Literal
from uuid import uuid4

logger = logging.getLogger(__name__)

POSITIONS_FILE = os.path.join(os.path.dirname(__file__), "../logs/positions.json")

Status = Literal["open", "closed", "cancelled"]
Mode   = Literal["paper", "live"]


@dataclass
class Position:
    id: str
    fund: str                          # "short" or "long"
    mode: Mode                         # "paper" or "live"
    direction: str                     # "long" or "short"
    symbol: str                        # e.g. "SOL/USDC"
    entry_price: float
    size_usd: float                    # Capital deployed (pre-leverage)
    leverage: int
    notional_usd: float                # size_usd * leverage

    stop_loss_price: float
    take_profit_price: float
    take_profit_2_price: Optional[float]
    liquidation_price: Optional[float]

    status: Status = "open"
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None  # "tp1", "tp2", "sl", "manual", "expired"
    pnl_usd: Optional[float] = None
    pnl_pct: Optional[float] = None

    opened_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    closed_at: Optional[str] = None
    valid_until: Optional[str] = None

    # Live trade metadata
    tx_signature: Optional[str] = None    # Solana transaction sig
    drift_order_id: Optional[str] = None  # Drift order ID for perps
    jupiter_tx: Optional[str] = None      # Jupiter swap tx

    # Composite score at entry for post-analysis
    entry_composite_score: Optional[float] = None
    entry_signal_label: Optional[str] = None
    entry_confidence: Optional[float] = None
    indicator_snapshot: Optional[dict] = None

    # Tier and trailing stop-loss (multi-tier short fund)
    tier: str = ""                          # "scalp" | "intraday" | "swing" | "long" | ""
    trailing_active: bool = False           # True once gain has passed trail_trigger_pct
    trail_high_water: float = 0.0          # peak price (long) or trough price (short)
    trail_stop_loss: Optional[float] = None # current trailing SL; overrides stop_loss_price

    # Hedge pair linkage (empty = standalone position)
    hedge_pair_id: str = ""

    # Cell division (R14): which cell opened this position
    cell_id: Optional[int] = None

    # Bot version tag for filtering historical performance data
    bot_version: str = ""  # "" = current (S21), "pre-s21" = old bot versions before 2026-03-01

    def calculate_pnl(self, exit_price: float) -> tuple[float, float]:
        """Calculate P&L for this position given an exit price."""
        if self.direction == "long":
            price_change_pct = (exit_price - self.entry_price) / self.entry_price
        else:
            price_change_pct = (self.entry_price - exit_price) / self.entry_price

        pnl_pct = price_change_pct * self.leverage * 100
        pnl_usd = self.size_usd * (price_change_pct * self.leverage)
        return round(pnl_usd, 4), round(pnl_pct, 4)

    def is_sl_hit(self, current_price: float) -> bool:
        # Use trailing SL price if active, otherwise use fixed stop_loss_price
        sl = self.trail_stop_loss if (self.trailing_active and self.trail_stop_loss) else self.stop_loss_price
        if self.direction == "long":
            return current_price <= sl
        else:
            return current_price >= sl

    def is_tp_hit(self, current_price: float) -> bool:
        if self.direction == "long":
            return current_price >= self.take_profit_price
        else:
            return current_price <= self.take_profit_price

    def is_tp2_hit(self, current_price: float) -> bool:
        if self.take_profit_2_price is None:
            return False
        if self.direction == "long":
            return current_price >= self.take_profit_2_price
        else:
            return current_price <= self.take_profit_2_price

    def is_expired(self) -> bool:
        if self.valid_until is None:
            return False
        return datetime.utcnow().isoformat() > self.valid_until

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Position":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class PositionManager:
    """
    Thread-safe (single-process) persistent position store.
    Reads/writes to logs/positions.json on every mutation.
    """

    def __init__(self, file_path: str = POSITIONS_FILE):
        self.file_path = file_path
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        self._positions: dict[str, Position] = {}
        self._load()

    def _load(self):
        if not os.path.exists(self.file_path):
            self._positions = {}
            return
        try:
            with open(self.file_path, "r") as f:
                raw = json.load(f)
            self._positions = {pid: Position.from_dict(p) for pid, p in raw.items()}
            logger.info(f"Loaded {len(self._positions)} positions from disk")
        except Exception as e:
            logger.error(f"Failed to load positions: {e}")
            self._positions = {}

    def _save(self):
        try:
            with open(self.file_path, "w") as f:
                json.dump(
                    {pid: p.to_dict() for pid, p in self._positions.items()},
                    f, indent=2
                )
        except Exception as e:
            logger.error(f"Failed to save positions: {e}")

    # ─── CRUD ─────────────────────────────────────────────────────────────────

    def open_position(self, **kwargs) -> Position:
        pos = Position(id=str(uuid4())[:8], **kwargs)
        self._positions[pos.id] = pos
        self._save()
        logger.info(f"Opened position {pos.id} | {pos.fund} | {pos.direction} "
                    f"{pos.symbol} @ ${pos.entry_price} | ${pos.size_usd} x{pos.leverage}")
        return pos

    def close_position(self, position_id: str, exit_price: float,
                        reason: str) -> Optional[Position]:
        pos = self._positions.get(position_id)
        if pos is None or pos.status != "open":
            return None

        pnl_usd, pnl_pct = pos.calculate_pnl(exit_price)
        pos.exit_price = exit_price
        pos.exit_reason = reason
        pos.pnl_usd = pnl_usd
        pos.pnl_pct = pnl_pct
        pos.status = "closed"
        pos.closed_at = datetime.utcnow().isoformat()

        self._save()
        logger.info(f"Closed position {pos.id} | reason={reason} | "
                    f"exit=${exit_price} | P&L=${pnl_usd:+.4f} ({pnl_pct:+.2f}%)")

        # Record outcome for adaptive learning
        try:
            from engine.learning_tracker import get_tracker
            tracker = get_tracker()

            # Calculate hold duration
            hold_min = 0
            if pos.opened_at and pos.closed_at:
                try:
                    from datetime import datetime as dt
                    opened = dt.fromisoformat(pos.opened_at.replace("Z", "+00:00"))
                    closed = dt.fromisoformat(pos.closed_at.replace("Z", "+00:00"))
                    hold_min = (closed - opened).total_seconds() / 60
                except Exception:
                    pass

            # Get current regime (from cached regime detector)
            regime = "unknown"
            regime_conf = 0.0
            try:
                from engine.regime_detector import _cache as regime_cache
                if regime_cache.get("result"):
                    regime = regime_cache["result"].regime
                    regime_conf = regime_cache["result"].confidence
            except Exception:
                pass

            tracker.record_outcome(
                trade_id=pos.id,
                fund=pos.fund,
                direction=pos.direction,
                composite_score=pos.entry_composite_score or 0.5,
                indicator_scores=pos.indicator_snapshot or {},
                indicator_weights={},  # Will be populated when we wire weight tracking
                regime=regime,
                regime_confidence=regime_conf,
                entry_price=pos.entry_price,
                exit_price=exit_price,
                pnl_pct=pnl_pct,
                hold_duration_min=hold_min,
                exit_reason=reason,
            )
        except Exception as e:
            logger.error("[PositionManager] Learning tracker record FAILED: %s", e, exc_info=True)

        return pos

    def get_open_positions(self, fund: str = None, mode: str = None,
                           cell_id: int = None) -> list[Position]:
        return [
            p for p in self._positions.values()
            if p.status == "open"
            and (fund is None or p.fund == fund)
            and (mode is None or p.mode == mode)
            and (cell_id is None or getattr(p, "cell_id", None) == cell_id)
        ]

    def get_all_positions(self, fund: str = None) -> list[Position]:
        return [
            p for p in self._positions.values()
            if fund is None or p.fund == fund
        ]

    def get_position(self, position_id: str) -> Optional[Position]:
        return self._positions.get(position_id)

    # ─── Analytics ────────────────────────────────────────────────────────────

    def total_pnl(self, fund: str = None, mode: str = None) -> float:
        closed = [
            p for p in self._positions.values()
            if p.status == "closed"
            and p.pnl_usd is not None
            and (fund is None or p.fund == fund)
            and (mode is None or p.mode == mode)
        ]
        return round(sum(p.pnl_usd for p in closed), 4)

    def win_rate(self, fund: str = None, mode: str = None) -> Optional[float]:
        closed = [
            p for p in self._positions.values()
            if p.status == "closed"
            and p.pnl_usd is not None
            and (fund is None or p.fund == fund)
            and (mode is None or p.mode == mode)
        ]
        if not closed:
            return None
        wins = sum(1 for p in closed if p.pnl_usd > 0)
        return round(wins / len(closed), 4)

    def get_hedge_pair_positions(self, pair_id: str) -> list[Position]:
        """Get all positions linked to a hedge pair ID."""
        return [
            p for p in self._positions.values()
            if p.hedge_pair_id == pair_id
        ]

    def capital_at_risk(self, fund: str = None, mode: str = None,
                        cell_id: int = None) -> float:
        """Total USD currently deployed in open positions."""
        return sum(
            p.size_usd for p in self.get_open_positions(
                fund=fund, mode=mode, cell_id=cell_id)
        )

    def summary(self, fund: str = None, mode: str = None) -> str:
        open_pos = self.get_open_positions(fund=fund, mode=mode)
        total = self.total_pnl(fund=fund, mode=mode)
        wr = self.win_rate(fund=fund, mode=mode)
        at_risk = self.capital_at_risk(fund=fund, mode=mode)

        lines = [
            f"\n{'─'*45}",
            f"  Position Manager Summary",
            f"{'─'*45}",
            f"  Open positions: {len(open_pos)}",
            f"  Capital at risk: ${at_risk:.2f}",
            f"  Total P&L (closed): ${total:+.4f}",
            f"  Win rate: {wr:.1%}" if wr is not None else "  Win rate: N/A",
            f"{'─'*45}",
        ]
        for p in open_pos:
            lines.append(
                f"  [{p.id}] {p.fund} {p.direction} {p.symbol} "
                f"@ ${p.entry_price} x{p.leverage} | ${p.size_usd}"
            )
        return "\n".join(lines)
