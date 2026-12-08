"""
Profit Skim Manager — CHAMPION_NOTRAIL Tested Strategy (R6, validated R8-R13).

Extracts 10% of each win's net PnL. Does NOT reset balance to base.
Capital compounds; only a thin skim is taken per win.

Per-fund routing:
  Scalper:  10% skim → withdraw USDC from Drift → wallet (cold storage)
  Longterm: 10% skim → stock fund (MSTRx / TESLAx purchases via Jupiter)

In live/dual mode, scalper profits are actually withdrawn as USDC from Drift.
Longterm profits are routed to the stock fund manager for investment.

R6 finding: 10% skim is optimal. Each +10% above that costs 6-8% returns.
R6 rejected: full_reset (destroys 72% of returns), ratchet (85% DD).

Persistence: logs/profit_skim_events.json (append-only JSONL)
"""

import json
import logging
import os
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

LOGS_DIR = os.path.join(os.path.dirname(__file__), "../logs")
EVENTS_FILE = os.path.join(LOGS_DIR, "profit_skim_events.json")

# ─── Config ──────────────────────────────────────────────────────────────────
# CHAMPION_NOTRAIL tested values (R6: 10% skim optimal, R8: confirmed)
SKIM_PCT = float(os.getenv("PROFIT_SKIM_PCT", "0.10"))  # 10% of each win's PnL

# Minimum extraction threshold — don't bother withdrawing dust
MIN_EXTRACT_USD = float(os.getenv("MIN_EXTRACT_USD", "0.50"))


class ProfitSkimManager:
    """
    CHAMPION_NOTRAIL profit extraction: 10% skim per win.

    On a winning scalper trade:
      1. extract = pnl * 10%
      2. Withdraw extract as USDC from Drift → wallet (cold storage)
      3. Reduce capital tracker by extract (rest compounds)

    On a winning longterm trade:
      1. extract = pnl * 10%
      2. Route extract to stock fund (MSTRx / TESLAx via Jupiter)
      3. Reduce capital tracker by extract (rest compounds)

    On a losing trade: no action.
    """

    def __init__(self, stock_fund=None,
                 drift_client_scalper=None, drift_client_longterm=None):
        self._stock_fund = stock_fund
        self._drift_scalper = drift_client_scalper
        self._drift_longterm = drift_client_longterm

        # Lifetime stats
        self._total_extracted = 0.0
        self._total_to_cold = 0.0       # Scalper skims → wallet
        self._total_to_stock = 0.0      # Longterm skims → stock fund
        self._total_skims = 0
        self._events: list[dict] = []

        os.makedirs(LOGS_DIR, exist_ok=True)

    # ─── Paper mode ───────────────────────────────────────────────────────────

    def process_pnl(self, evt: dict, paper_portfolio, fund: str) -> Optional[dict]:
        """
        Process a paper PnL event. Skim 10% of wins.
        Scalper: extract tracked as cold storage (virtual).
        Longterm: extract routed to stock fund.
        """
        pnl = evt.get("pnl_usd", 0)
        if pnl <= 0:
            return None

        extract = round(pnl * SKIM_PCT, 4)
        if extract < MIN_EXTRACT_USD:
            return None

        pre_balance = paper_portfolio.virtual_balance

        # Deduct skim from trading capital (rest compounds)
        paper_portfolio.virtual_balance -= extract

        # Route per fund
        destination = self._route_extract(fund, extract)

        event = self._make_event(
            fund=fund, mode=evt.get("mode", "paper"),
            position_id=evt.get("position_id", "?"),
            pnl=pnl, extract=extract, destination=destination,
            pre_balance=pre_balance,
            post_balance=paper_portfolio.virtual_balance,
        )
        self._record(event, extract, fund)

        logger.info(
            "[ProfitSkim|%s] Win $%.2f → skim 10%% = $%.2f → %s. "
            "Balance: $%.2f → $%.2f",
            fund, pnl, extract, destination,
            pre_balance, paper_portfolio.virtual_balance,
        )
        return event

    # ─── Live mode ────────────────────────────────────────────────────────────

    async def process_live_pnl(self, evt: dict, paper_portfolio,
                               fund: str) -> Optional[dict]:
        """
        Process a LIVE PnL event. Same skim logic, but:
        - Scalper: actually withdraws USDC from Drift → wallet
        - Longterm: routes to stock fund (same as paper — stock fund handles live swaps)
        """
        pnl = evt.get("pnl_usd", 0)
        if pnl <= 0:
            return None

        extract = round(pnl * SKIM_PCT, 4)
        if extract < MIN_EXTRACT_USD:
            return None

        pre_balance = paper_portfolio.virtual_balance

        # Deduct skim from live capital tracker
        paper_portfolio.virtual_balance -= extract

        # Route per fund
        withdraw_tx = None

        if fund == "scalper":
            # Scalper: withdraw USDC from Drift → wallet
            drift = self._drift_scalper
            if drift and drift.is_ready() and extract >= MIN_EXTRACT_USD:
                try:
                    sub_id = evt.get("sub_account_id", 0)
                    withdraw_tx = await drift.withdraw_usdc(extract, sub_account_id=sub_id)
                    if withdraw_tx:
                        logger.info(
                            "[ProfitSkim|scalper|live] Withdrew $%.2f USDC "
                            "from Drift → wallet: %s", extract, withdraw_tx)
                    else:
                        logger.warning(
                            "[ProfitSkim|scalper|live] USDC withdrawal "
                            "returned no tx for $%.2f", extract)
                except Exception as e:
                    logger.error(
                        "[ProfitSkim|scalper|live] USDC withdrawal "
                        "failed ($%.2f): %s", extract, e)
            destination = "wallet_usdc"
        else:
            # Longterm: route to stock fund (MSTRx/TESLAx)
            self._route_extract(fund, extract)
            destination = "stock_fund"

        event = self._make_event(
            fund=fund, mode="live",
            position_id=evt.get("position_id", "?"),
            pnl=pnl, extract=extract, destination=destination,
            pre_balance=pre_balance,
            post_balance=paper_portfolio.virtual_balance,
            withdraw_tx=withdraw_tx,
        )
        self._record(event, extract, fund)

        logger.info(
            "[ProfitSkim|%s|live] Win $%.2f → skim $%.2f → %s%s. "
            "Balance: $%.2f → $%.2f",
            fund, pnl, extract, destination,
            f" tx={withdraw_tx[:16]}..." if withdraw_tx else "",
            pre_balance, paper_portfolio.virtual_balance,
        )
        return event

    # ─── Routing ──────────────────────────────────────────────────────────────

    def _route_extract(self, fund: str, extract: float) -> str:
        """Route extracted profits to the correct destination per fund."""
        if fund == "longterm":
            # Longterm skims → stock fund (MSTRx / TESLAx)
            if self._stock_fund and extract > 0:
                self._stock_fund.consume_staged_funds(extract)
            return "stock_fund"
        else:
            # Scalper skims → cold storage (wallet USDC)
            return "wallet_usdc"

    # ─── Event helpers ────────────────────────────────────────────────────────

    def _make_event(self, fund: str, mode: str, position_id: str,
                    pnl: float, extract: float, destination: str,
                    pre_balance: float, post_balance: float,
                    withdraw_tx: str = None) -> dict:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "fund": fund,
            "mode": mode,
            "position_id": position_id,
            "pnl_usd": round(pnl, 4),
            "skim_pct": SKIM_PCT,
            "extracted": round(extract, 4),
            "destination": destination,
            "pre_balance": round(pre_balance, 4),
            "post_balance": round(post_balance, 4),
        }
        if withdraw_tx:
            event["withdraw_tx"] = withdraw_tx
        return event

    def _record(self, event: dict, extract: float, fund: str):
        if fund == "scalper":
            self._total_to_cold += extract
        else:
            self._total_to_stock += extract
        self._total_extracted += extract
        self._total_skims += 1
        self._events.append(event)
        self._persist_event(event)

    def _persist_event(self, event: dict):
        try:
            with open(EVENTS_FILE, "a") as f:
                f.write(json.dumps(event) + "\n")
        except Exception as e:
            logger.error("[ProfitSkim] Failed to persist event: %s", e)

    # ─── Status / Dashboard ───────────────────────────────────────────────────

    def status(self) -> dict:
        return {
            "strategy": "skim_10pct",
            "skim_pct": SKIM_PCT,
            "routing": {
                "scalper": "wallet_usdc (withdraw from Drift)",
                "longterm": "stock_fund (MSTRx/TESLAx)",
            },
            "total_skims": self._total_skims,
            "total_extracted_usd": round(self._total_extracted, 4),
            "total_to_wallet_usd": round(self._total_to_cold, 4),
            "total_to_stock_fund_usd": round(self._total_to_stock, 4),
            "recent_events": self._events[-10:] if self._events else [],
        }
