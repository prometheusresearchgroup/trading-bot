"""
US-compliant transaction tax tracker.

Records every taxable event (buys, sells, yield income, profit allocations).
Uses FIFO cost-basis matching for capital gain/loss calculation.
Exports Koinly Universal CSV format for CPA / tax software import.

Storage: logs/tax_events.json (append-only)
"""

import csv
import json
import logging
import os
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"
TAX_EVENTS_FILE = LOGS_DIR / "tax_events.json"

# Koinly CSV column order
KOINLY_HEADERS = [
    "Date",
    "Sent Amount",
    "Sent Currency",
    "Received Amount",
    "Received Currency",
    "Fee Amount",
    "Fee Currency",
    "Net Worth Amount",
    "Net Worth Currency",
    "Label",
    "Description",
    "TxHash",
]

# Koinly label mapping
KOINLY_LABELS = {
    "BUY": "",                    # plain trade — no special label
    "SELL": "",
    "STOP_LOSS": "realized loss",
    "TAKE_PROFIT": "realized gain",
    "PROFIT_ALLOCATION": "transfer",
    "LENDING_DEPOSIT": "staking",
    "LENDING_WITHDRAWAL": "staking",
    "YIELD_EARNED": "staking income",
}


@dataclass
class TaxLot:
    """A single cost-basis lot for FIFO matching."""
    acquired_date: str          # ISO date string
    quantity: float             # asset units
    cost_basis_usd: float       # total USD cost of this lot


@dataclass
class TaxEvent:
    timestamp_utc: str          # ISO 8601 UTC
    event_type: str             # BUY | SELL | STOP_LOSS | TAKE_PROFIT | PROFIT_ALLOCATION |
                                # LENDING_DEPOSIT | LENDING_WITHDRAWAL | YIELD_EARNED
    asset: str                  # e.g. "SOL", "USDC", "JupSOL"
    quantity: float             # units bought/sold/earned
    price_usd: float            # price per unit at time of event
    total_usd: float            # quantity * price_usd
    fee_usd: float              # transaction fee in USD
    tx_hash: str                # on-chain tx hash or "" for paper trades
    fund: str                   # "short" | "long"
    position_id: str            # position UUID
    tier: str                   # "scalp" | "intraday" | "swing" | "long" | ""
    cost_basis_usd: float       # for sell events: total cost basis of disposed lots
    gain_loss_usd: float        # for sell events: total_usd - cost_basis_usd - fee_usd
    notes: str                  # human-readable context

    def to_koinly_row(self) -> dict:
        """Convert to a Koinly Universal CSV row."""
        is_buy  = self.event_type == "BUY"
        is_sell = self.event_type in ("SELL", "STOP_LOSS", "TAKE_PROFIT")
        is_yield = self.event_type == "YIELD_EARNED"

        sent_amt  = ""
        sent_cur  = ""
        recv_amt  = ""
        recv_cur  = ""

        if is_buy:
            sent_amt = f"{self.total_usd:.2f}"
            sent_cur = "USD"
            recv_amt = f"{self.quantity:.8f}"
            recv_cur = self.asset
        elif is_sell:
            sent_amt = f"{self.quantity:.8f}"
            sent_cur = self.asset
            recv_amt = f"{self.total_usd:.2f}"
            recv_cur = "USD"
        elif is_yield:
            recv_amt = f"{self.quantity:.8f}"
            recv_cur = self.asset
        elif self.event_type in ("LENDING_DEPOSIT",):
            sent_amt = f"{self.quantity:.8f}"
            sent_cur = self.asset
            recv_amt = f"{self.quantity:.8f}"
            recv_cur = self.asset
        elif self.event_type in ("LENDING_WITHDRAWAL",):
            sent_amt = f"{self.quantity:.8f}"
            sent_cur = self.asset
            recv_amt = f"{self.quantity:.8f}"
            recv_cur = self.asset
        elif self.event_type == "PROFIT_ALLOCATION":
            sent_amt = f"{self.quantity:.2f}"
            sent_cur = "USDC"
            recv_amt = f"{self.quantity:.2f}"
            recv_cur = "USDC"

        label = KOINLY_LABELS.get(self.event_type, "")

        return {
            "Date": self.timestamp_utc,
            "Sent Amount": sent_amt,
            "Sent Currency": sent_cur,
            "Received Amount": recv_amt,
            "Received Currency": recv_cur,
            "Fee Amount": f"{self.fee_usd:.4f}" if self.fee_usd else "",
            "Fee Currency": "USD" if self.fee_usd else "",
            "Net Worth Amount": f"{self.total_usd:.2f}" if self.total_usd else "",
            "Net Worth Currency": "USD" if self.total_usd else "",
            "Label": label,
            "Description": self.notes,
            "TxHash": self.tx_hash,
        }


class TaxTracker:
    """
    Tracks all taxable events and maintains FIFO cost-basis lots per asset.

    Thread-safety: single-threaded scheduler loop; no locking needed.
    """

    def __init__(self, events_file: Path = TAX_EVENTS_FILE):
        self._events_file = events_file
        self._events: list[TaxEvent] = []
        # {asset: deque of TaxLot}  — FIFO order (oldest first)
        self._lots: dict[str, deque] = defaultdict(deque)
        self._load()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record_buy(
        self,
        asset: str,
        quantity: float,
        price_usd: float,
        fee_usd: float = 0.0,
        tx_hash: str = "",
        fund: str = "",
        position_id: str = "",
        tier: str = "",
        notes: str = "",
    ) -> TaxEvent:
        now = _now_iso()
        event = TaxEvent(
            timestamp_utc=now,
            event_type="BUY",
            asset=asset,
            quantity=quantity,
            price_usd=price_usd,
            total_usd=round(quantity * price_usd, 4),
            fee_usd=fee_usd,
            tx_hash=tx_hash,
            fund=fund,
            position_id=position_id,
            tier=tier,
            cost_basis_usd=round(quantity * price_usd + fee_usd, 4),
            gain_loss_usd=0.0,
            notes=notes,
        )
        # Add lot to FIFO queue
        self._lots[asset].append(TaxLot(
            acquired_date=now,
            quantity=quantity,
            cost_basis_usd=event.cost_basis_usd,
        ))
        self._append(event)
        return event

    def record_sell(
        self,
        asset: str,
        quantity: float,
        price_usd: float,
        event_type: str = "SELL",   # SELL | STOP_LOSS | TAKE_PROFIT
        fee_usd: float = 0.0,
        tx_hash: str = "",
        fund: str = "",
        position_id: str = "",
        tier: str = "",
        notes: str = "",
    ) -> TaxEvent:
        total_usd = round(quantity * price_usd, 4)
        cost_basis, _ = self._consume_lots(asset, quantity)
        gain_loss = round(total_usd - cost_basis - fee_usd, 4)

        event = TaxEvent(
            timestamp_utc=_now_iso(),
            event_type=event_type,
            asset=asset,
            quantity=quantity,
            price_usd=price_usd,
            total_usd=total_usd,
            fee_usd=fee_usd,
            tx_hash=tx_hash,
            fund=fund,
            position_id=position_id,
            tier=tier,
            cost_basis_usd=cost_basis,
            gain_loss_usd=gain_loss,
            notes=notes,
        )
        self._append(event)
        return event

    def record_yield(
        self,
        asset: str,
        quantity: float,
        price_usd: float,
        fund: str = "",
        notes: str = "",
    ) -> TaxEvent:
        """Yield / staking income — ordinary income for US tax purposes."""
        total_usd = round(quantity * price_usd, 4)
        # Yield adds a new lot at FMV (income basis)
        self._lots[asset].append(TaxLot(
            acquired_date=_now_iso(),
            quantity=quantity,
            cost_basis_usd=total_usd,
        ))
        event = TaxEvent(
            timestamp_utc=_now_iso(),
            event_type="YIELD_EARNED",
            asset=asset,
            quantity=quantity,
            price_usd=price_usd,
            total_usd=total_usd,
            fee_usd=0.0,
            tx_hash="",
            fund=fund,
            position_id="",
            tier="",
            cost_basis_usd=total_usd,
            gain_loss_usd=0.0,
            notes=notes,
        )
        self._append(event)
        return event

    def record_lending_deposit(
        self, asset: str, quantity: float, price_usd: float,
        fund: str = "", tx_hash: str = "", notes: str = ""
    ) -> TaxEvent:
        event = TaxEvent(
            timestamp_utc=_now_iso(),
            event_type="LENDING_DEPOSIT",
            asset=asset, quantity=quantity, price_usd=price_usd,
            total_usd=round(quantity * price_usd, 4), fee_usd=0.0,
            tx_hash=tx_hash, fund=fund, position_id="", tier="",
            cost_basis_usd=0.0, gain_loss_usd=0.0, notes=notes,
        )
        self._append(event)
        return event

    def record_lending_withdrawal(
        self, asset: str, quantity: float, price_usd: float,
        fund: str = "", tx_hash: str = "", notes: str = ""
    ) -> TaxEvent:
        event = TaxEvent(
            timestamp_utc=_now_iso(),
            event_type="LENDING_WITHDRAWAL",
            asset=asset, quantity=quantity, price_usd=price_usd,
            total_usd=round(quantity * price_usd, 4), fee_usd=0.0,
            tx_hash=tx_hash, fund=fund, position_id="", tier="",
            cost_basis_usd=0.0, gain_loss_usd=0.0, notes=notes,
        )
        self._append(event)
        return event

    def record_profit_allocation(
        self, amount_usd: float, reserve_usd: float, reinvest_usd: float, notes: str = ""
    ) -> TaxEvent:
        """Record a daily profit-allocation event (transfer to USDC reserve)."""
        event = TaxEvent(
            timestamp_utc=_now_iso(),
            event_type="PROFIT_ALLOCATION",
            asset="USDC", quantity=reserve_usd, price_usd=1.0,
            total_usd=reserve_usd, fee_usd=0.0, tx_hash="",
            fund="", position_id="", tier="",
            cost_basis_usd=0.0, gain_loss_usd=0.0,
            notes=notes or f"Daily allocation: reserve={reserve_usd:.2f} reinvest={reinvest_usd:.2f}",
        )
        self._append(event)
        return event

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_events(
        self,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        event_type: Optional[str] = None,
    ) -> list[TaxEvent]:
        result = self._events
        if start:
            result = [e for e in result if e.timestamp_utc >= start.isoformat()]
        if end:
            result = [e for e in result if e.timestamp_utc <= end.isoformat()]
        if event_type:
            result = [e for e in result if e.event_type == event_type]
        return result

    def total_realized_gain_loss(self) -> float:
        return sum(
            e.gain_loss_usd for e in self._events
            if e.event_type in ("SELL", "STOP_LOSS", "TAKE_PROFIT")
        )

    def total_yield_income(self) -> float:
        return sum(e.total_usd for e in self._events if e.event_type == "YIELD_EARNED")

    # ------------------------------------------------------------------
    # Koinly CSV Export
    # ------------------------------------------------------------------

    def export_koinly_csv(
        self,
        output_path: Path,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> Path:
        events = self.get_events(start=start, end=end)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=KOINLY_HEADERS)
            writer.writeheader()
            for event in events:
                writer.writerow(event.to_koinly_row())
        logger.info("Koinly CSV exported: %s (%d events)", output_path, len(events))
        return output_path

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _consume_lots(self, asset: str, quantity: float) -> tuple[float, list[TaxLot]]:
        """FIFO: consume lots oldest-first. Returns (total_cost_basis, consumed_lots)."""
        lots = self._lots[asset]
        remaining = quantity
        total_cost = 0.0
        consumed = []

        while remaining > 1e-10 and lots:
            lot = lots[0]
            if lot.quantity <= remaining + 1e-10:
                # Consume entire lot
                total_cost += lot.cost_basis_usd
                remaining -= lot.quantity
                consumed.append(lots.popleft())
            else:
                # Partial lot
                fraction = remaining / lot.quantity
                partial_cost = lot.cost_basis_usd * fraction
                total_cost += partial_cost
                lot_remaining_cost = lot.cost_basis_usd - partial_cost
                lots[0] = TaxLot(lot.acquired_date, lot.quantity - remaining, lot_remaining_cost)
                consumed.append(TaxLot(lot.acquired_date, remaining, partial_cost))
                remaining = 0.0

        if remaining > 1e-8:
            logger.warning("Sold %.6f %s but only found %.6f in lots — using zero basis for remainder",
                           quantity, asset, quantity - remaining)
        return round(total_cost, 4), consumed

    def _append(self, event: TaxEvent) -> None:
        self._events.append(event)
        self._persist(event)
        logger.debug("TaxEvent: %s %s %.6f %s @ %.2f (G/L: %.2f)",
                     event.event_type, event.asset, event.quantity,
                     event.asset, event.price_usd, event.gain_loss_usd)

    def _persist(self, event: TaxEvent) -> None:
        """Append single event to JSONL file (append-only, never truncated)."""
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        with open(self._events_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(event)) + "\n")

    def _load(self) -> None:
        """Load existing events from file and rebuild FIFO lots."""
        if not self._events_file.exists():
            return
        with open(self._events_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    event = TaxEvent(**d)
                    self._events.append(event)
                    # Rebuild lots from BUY / YIELD events
                    if event.event_type in ("BUY", "YIELD_EARNED"):
                        self._lots[event.asset].append(TaxLot(
                            acquired_date=event.timestamp_utc,
                            quantity=event.quantity,
                            cost_basis_usd=event.cost_basis_usd,
                        ))
                    elif event.event_type in ("SELL", "STOP_LOSS", "TAKE_PROFIT"):
                        self._consume_lots(event.asset, event.quantity)
                except Exception as exc:
                    logger.warning("Skipping malformed tax event line: %s", exc)
        logger.info("TaxTracker loaded %d historical events", len(self._events))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
