"""
Profit Cycle Management
Handles profit compounding, staging, and distribution for the hedge-pair bots.

ScalperProfitCycle:
  - 30-day compounding cycles: ALL profits reinvest during the cycle
  - Day 30: profits staged as USDC with 24-hour pull window
  - Manual pull: 40% to longterm bot, 60% stays in scalper (compounds)
  - If not pulled within 24h: auto-reinvest into next cycle

LongtermProfitManager:
  - Continuous settlement: 60% reinvest, 40% to stock fund (staged for future MSTRx/TSLAx)
"""

import json
import logging
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
from typing import Optional

logger = logging.getLogger(__name__)

LOGS_DIR = os.path.join(os.path.dirname(__file__), "../logs")

PROFIT_CYCLE_DAYS = int(os.getenv("PROFIT_CYCLE_DAYS", "30"))
PROFIT_PULL_WINDOW_HOURS = int(os.getenv("PROFIT_PULL_WINDOW_HOURS", "24"))


@dataclass
class ProfitCycle:
    cycle_id: int
    started_at: str
    ends_at: str
    starting_capital: float
    accumulated_pnl: float = 0.0
    status: str = "active"             # active | staged | pulled | reinvested
    staged_at: Optional[str] = None
    pull_deadline: Optional[str] = None
    pulled_at: Optional[str] = None
    pull_amount_sweep: float = 0.0     # 60% to cold wallet
    pull_amount_longterm: float = 0.0  # 40% to longterm bot
    reinvested_at: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ProfitCycle":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class ScalperProfitCycle:
    """
    Manages 30-day compounding cycles for the scalper bot.

    During a cycle, all profits are reinvested (compounding).
    At the end of a cycle, profits are staged for 24 hours.
    User can pull (60% sweep / 40% to longterm) or let auto-reinvest.
    """

    def __init__(self, starting_capital: float = 200.0):
        self._starting_capital = starting_capital
        self._cycles: list[ProfitCycle] = []
        self._current_cycle: Optional[ProfitCycle] = None
        self._log_file = os.path.join(LOGS_DIR, "profit_cycles.json")
        os.makedirs(LOGS_DIR, exist_ok=True)
        self._load()

    def _load(self):
        if not os.path.exists(self._log_file):
            self._start_new_cycle()
            return
        try:
            with open(self._log_file, "r") as f:
                data = json.load(f)
            self._cycles = [ProfitCycle.from_dict(d) for d in data]
            # Find the active or staged cycle
            active = [c for c in self._cycles if c.status in ("active", "staged")]
            if active:
                self._current_cycle = active[-1]
            else:
                self._start_new_cycle()
            logger.info("[ProfitCycle] Loaded %d cycles, current: %s",
                        len(self._cycles), self._current_cycle.status if self._current_cycle else "none")
        except Exception as e:
            logger.error("[ProfitCycle] Load failed: %s", e)
            self._start_new_cycle()

    def _save(self):
        try:
            with open(self._log_file, "w") as f:
                json.dump([c.to_dict() for c in self._cycles], f, indent=2)
        except Exception as e:
            logger.error("[ProfitCycle] Save failed: %s", e)

    def _start_new_cycle(self):
        now = datetime.now(timezone.utc)
        cycle = ProfitCycle(
            cycle_id=len(self._cycles) + 1,
            started_at=now.isoformat(),
            ends_at=(now + timedelta(days=PROFIT_CYCLE_DAYS)).isoformat(),
            starting_capital=self._starting_capital,
        )
        self._cycles.append(cycle)
        self._current_cycle = cycle
        self._save()
        logger.info("[ProfitCycle] Started cycle %d (ends %s)", cycle.cycle_id, cycle.ends_at)

    @property
    def current_cycle(self) -> Optional[ProfitCycle]:
        return self._current_cycle

    def record_pnl(self, pnl_usd: float):
        """Record P&L from a settled hedge pair. Called after each pair close."""
        if self._current_cycle and self._current_cycle.status == "active":
            self._current_cycle.accumulated_pnl = round(
                self._current_cycle.accumulated_pnl + pnl_usd, 4)
            self._save()

    def check_cycle(self) -> Optional[str]:
        """
        Check if cycle needs state transition. Call periodically.
        Returns action taken: "staged", "auto_reinvested", or None.
        """
        if not self._current_cycle:
            return None

        now = datetime.now(timezone.utc).isoformat()

        # Active cycle reached end date → stage profits
        if self._current_cycle.status == "active" and now >= self._current_cycle.ends_at:
            if self._current_cycle.accumulated_pnl <= 0:
                # No profit to stage — start new cycle immediately
                logger.info("[ProfitCycle] Cycle %d ended with no profit ($%.2f) — auto-renew",
                            self._current_cycle.cycle_id, self._current_cycle.accumulated_pnl)
                self._current_cycle.status = "reinvested"
                self._current_cycle.reinvested_at = now
                self._start_new_cycle()
                return "auto_reinvested"

            self._current_cycle.status = "staged"
            self._current_cycle.staged_at = now
            self._current_cycle.pull_deadline = (
                datetime.now(timezone.utc) + timedelta(hours=PROFIT_PULL_WINDOW_HOURS)
            ).isoformat()
            self._save()
            logger.info("[ProfitCycle] Cycle %d STAGED: $%.2f profit, pull deadline %s",
                        self._current_cycle.cycle_id,
                        self._current_cycle.accumulated_pnl,
                        self._current_cycle.pull_deadline)
            return "staged"

        # Staged cycle past pull deadline → auto-reinvest
        if (self._current_cycle.status == "staged"
                and self._current_cycle.pull_deadline
                and now >= self._current_cycle.pull_deadline):
            self._current_cycle.status = "reinvested"
            self._current_cycle.reinvested_at = now
            logger.info("[ProfitCycle] Cycle %d auto-reinvested: $%.2f back to trading",
                        self._current_cycle.cycle_id, self._current_cycle.accumulated_pnl)
            self._start_new_cycle()
            return "auto_reinvested"

        return None

    def manual_pull(self) -> Optional[dict]:
        """
        Manually pull profits during the 24h window.
        Splits: 60% to sweep wallet, 40% to longterm bot.
        Returns dict with amounts or None if not in staged state.
        """
        if not self._current_cycle or self._current_cycle.status != "staged":
            logger.warning("[ProfitCycle] Cannot pull — not in staged state")
            return None

        profit = self._current_cycle.accumulated_pnl
        if profit <= 0:
            logger.warning("[ProfitCycle] Cannot pull — no profit")
            return None

        # 40% to longterm bot, 60% stays in scalper (compounds into next cycle)
        longterm = round(profit * 0.40, 4)
        stays_in_scalper = round(profit * 0.60, 4)

        self._current_cycle.status = "pulled"
        self._current_cycle.pulled_at = datetime.now(timezone.utc).isoformat()
        self._current_cycle.pull_amount_sweep = 0.0  # No sweep — 60% stays in scalper
        self._current_cycle.pull_amount_longterm = longterm

        logger.info("[ProfitCycle] Cycle %d PULLED: longterm=$%.2f scalper_keeps=$%.2f",
                    self._current_cycle.cycle_id, longterm, stays_in_scalper)

        # Start next cycle
        self._start_new_cycle()

        return {
            "cycle_id": self._current_cycle.cycle_id - 1,
            "total_profit": profit,
            "longterm_amount": longterm,
            "scalper_keeps": stays_in_scalper,
        }

    def status(self) -> dict:
        """Current cycle status for dashboard."""
        c = self._current_cycle
        if not c:
            return {"status": "no_cycle"}
        now = datetime.now(timezone.utc)
        started = datetime.fromisoformat(c.started_at.replace("Z", "+00:00"))
        ends = datetime.fromisoformat(c.ends_at.replace("Z", "+00:00"))
        days_elapsed = (now - started).days
        days_remaining = max(0, (ends - now).days)
        return {
            "cycle_id": c.cycle_id,
            "status": c.status,
            "started_at": c.started_at,
            "ends_at": c.ends_at,
            "days_elapsed": days_elapsed,
            "days_remaining": days_remaining,
            "starting_capital": c.starting_capital,
            "accumulated_pnl": c.accumulated_pnl,
            "pull_deadline": c.pull_deadline,
            "total_cycles": len(self._cycles),
        }


class LongtermProfitManager:
    """
    Continuous profit settlement for the longterm bot.
    On each profitable trade close:
      60% reinvest → stays in longterm trading capital
      40% → stock fund (staged for future MSTRx/TSLAx purchases)
    """

    def __init__(self):
        self._log_file = os.path.join(LOGS_DIR, "longterm_profits.json")
        self._records: list[dict] = []
        self._stock_fund_staged: float = 0.0
        self._total_reinvested: float = 0.0
        os.makedirs(LOGS_DIR, exist_ok=True)
        self._load()

    def _load(self):
        if not os.path.exists(self._log_file):
            return
        try:
            with open(self._log_file, "r") as f:
                self._records = json.load(f)
            self._stock_fund_staged = sum(r.get("stock_fund", 0) for r in self._records)
            self._total_reinvested = sum(r.get("reinvest", 0) for r in self._records)
            logger.info("[LongtermProfit] Loaded %d records, stock_fund=$%.2f",
                        len(self._records), self._stock_fund_staged)
        except Exception as e:
            logger.error("[LongtermProfit] Load failed: %s", e)

    def _save(self):
        try:
            with open(self._log_file, "w") as f:
                json.dump(self._records, f, indent=2)
        except Exception as e:
            logger.error("[LongtermProfit] Save failed: %s", e)

    def settle_profit(self, net_pnl: float, pair_id: str = "") -> Optional[dict]:
        """
        Settle profit from a closed hedge pair.
        If profitable: 60% reinvest, 40% to stock fund.
        If loss: full loss absorbed by trading capital.
        """
        if net_pnl <= 0:
            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "pair_id": pair_id,
                "net_pnl": round(net_pnl, 4),
                "reinvest": round(net_pnl, 4),
                "stock_fund": 0.0,
                "type": "loss",
            }
            self._records.append(record)
            self._save()
            return record

        reinvest = round(net_pnl * 0.60, 4)
        stock_fund = round(net_pnl * 0.40, 4)
        self._stock_fund_staged += stock_fund
        self._total_reinvested += reinvest

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "pair_id": pair_id,
            "net_pnl": round(net_pnl, 4),
            "reinvest": reinvest,
            "stock_fund": stock_fund,
            "type": "profit",
        }
        self._records.append(record)
        self._save()

        logger.info("[LongtermProfit] Pair %s: pnl=$%+.4f → reinvest=$%.4f stock=$%.4f",
                    pair_id, net_pnl, reinvest, stock_fund)
        return record

    def consume_stock_fund(self, amount: float = None) -> float:
        """
        Deduct from staged stock fund balance.
        If amount is None, consume the entire staged balance.
        Returns the amount actually consumed.
        """
        if self._stock_fund_staged <= 0:
            return 0.0
        if amount is None or amount >= self._stock_fund_staged:
            consumed = self._stock_fund_staged
            self._stock_fund_staged = 0.0
        else:
            consumed = round(amount, 4)
            self._stock_fund_staged = round(self._stock_fund_staged - consumed, 4)
        self._save()
        logger.info("[LongtermProfit] Stock fund consumed: $%.4f (remaining: $%.4f)",
                    consumed, self._stock_fund_staged)
        return consumed

    def status(self) -> dict:
        return {
            "total_reinvested": round(self._total_reinvested, 4),
            "stock_fund_staged": round(self._stock_fund_staged, 4),
            "total_settlements": len(self._records),
        }
