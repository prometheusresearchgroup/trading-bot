"""
Daily Profit Allocator — replaces profit_sweep.py

Runs at midnight UTC. For any net realized P&L since the last allocation:
  • 60% → USDC reserve (untouchable; bot never re-deploys)
  • 40% → stays in long fund compounding base

The USDC reserve is tracked here as a running total. In live mode it sits
as wallet USDC with a "reserved" flag; bot capital calculations exclude it.

All allocation events are recorded through TaxTracker.
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from trading.tax_tracker import TaxTracker

logger = logging.getLogger(__name__)

LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"
ALLOCATION_LOG_FILE = LOGS_DIR / "profit_allocations.json"

RESERVE_PCT = float(os.getenv("PROFIT_USDC_RESERVE_PCT", "0.60"))   # 60% to reserve
REINVEST_PCT = 1.0 - RESERVE_PCT                                      # 40% stays in fund


class ProfitAllocator:
    """
    Tracks the USDC reserve and performs daily profit splits.

    State persisted in logs/profit_allocations.json.
    """

    def __init__(self, tax_tracker: TaxTracker, reserve_pct: float = RESERVE_PCT):
        self._tax = tax_tracker
        self._reserve_pct = reserve_pct
        self._reinvest_pct = 1.0 - reserve_pct
        self._allocations: list[dict] = []
        self._usdc_reserve: float = 0.0   # running total of set-aside USDC
        self._load()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def usdc_reserve(self) -> float:
        """Running USDC reserve balance (untouchable by bot)."""
        return self._usdc_reserve

    def run_daily_allocation(
        self,
        net_pnl_usd: float,
        notes: str = "",
    ) -> dict:
        """
        Perform one daily allocation.

        net_pnl_usd: net realized P&L since last allocation (from position manager).
        Returns allocation record dict.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        record = {
            "timestamp": now_iso,
            "net_pnl_usd": round(net_pnl_usd, 4),
            "reserve_pct": self._reserve_pct,
            "reinvest_pct": self._reinvest_pct,
            "reserve_added_usd": 0.0,
            "reinvest_usd": 0.0,
            "usdc_reserve_total": self._usdc_reserve,
            "notes": notes,
            "status": "no_profit",
        }

        if net_pnl_usd <= 0:
            logger.info("[Allocator] No net profit today (%.2f) — no allocation", net_pnl_usd)
            self._persist(record)
            return record

        reserve_usd  = round(net_pnl_usd * self._reserve_pct,  4)
        reinvest_usd = round(net_pnl_usd * self._reinvest_pct, 4)

        # Update running reserve total
        self._usdc_reserve = round(self._usdc_reserve + reserve_usd, 4)

        # Record tax event
        self._tax.record_profit_allocation(
            amount_usd=net_pnl_usd,
            reserve_usd=reserve_usd,
            reinvest_usd=reinvest_usd,
            notes=notes or f"Daily allocation {now_iso[:10]}",
        )

        record.update({
            "reserve_added_usd": reserve_usd,
            "reinvest_usd": reinvest_usd,
            "usdc_reserve_total": self._usdc_reserve,
            "status": "allocated",
        })

        logger.info(
            "[Allocator] P&L %.2f → reserve +%.2f (total %.2f) | reinvest %.2f",
            net_pnl_usd, reserve_usd, self._usdc_reserve, reinvest_usd,
        )

        self._allocations.append(record)
        self._persist(record)
        return record

    def total_reserved(self) -> float:
        return self._usdc_reserve

    def total_reinvested(self) -> float:
        return round(sum(a["reinvest_usd"] for a in self._allocations), 4)

    def allocation_history(self) -> list[dict]:
        return list(self._allocations)

    def summary(self) -> dict:
        return {
            "usdc_reserve_usd": self._usdc_reserve,
            "total_reinvested_usd": self.total_reinvested(),
            "total_allocated_count": len(self._allocations),
            "reserve_pct": self._reserve_pct,
            "reinvest_pct": self._reinvest_pct,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _persist(self, record: dict) -> None:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        # Load existing log, append, save
        data = self._load_file()
        data.append(record)
        with open(ALLOCATION_LOG_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def _load(self) -> None:
        data = self._load_file()
        self._allocations = [r for r in data if r.get("status") == "allocated"]
        # Rebuild reserve from allocation history
        self._usdc_reserve = round(sum(r.get("reserve_added_usd", 0) for r in self._allocations), 4)
        if self._allocations:
            logger.info("[Allocator] Loaded %d allocations; reserve=%.2f",
                        len(self._allocations), self._usdc_reserve)

    @staticmethod
    def _load_file() -> list[dict]:
        if not ALLOCATION_LOG_FILE.exists():
            return []
        try:
            with open(ALLOCATION_LOG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
