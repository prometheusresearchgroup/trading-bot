"""
Long-Term Fund — lending-first state machine

Default state: LENDING_SOL
  All fund capital held as JupSOL (SOL staked via Jupiter LST, ~7.5% APY).
  In paper mode, virtual JupSOL balance accrues daily yield automatically.

On strong-sell signal (composite score ≥ strong_sell threshold):
  • Exit JupSOL → USDC  (log LENDING_WITHDRAWAL tax event)
  • Park USDC in Drift lending vault (~5% APY)
  • State → LENDING_USDC (still earning yield; waiting for re-entry)

On strong-buy signal (composite score ≤ strong_buy threshold):
  • Exit Drift vault → USDC  (log LENDING_WITHDRAWAL tax event)
  • Buy SOL and stake to JupSOL  (log BUY + LENDING_DEPOSIT tax events)
  • State → LENDING_SOL

Yield accrual (paper mode only, called by scheduler daily):
  • LENDING_SOL  → daily_yield = jupsol_value * SOL_APR / 365
  • LENDING_USDC → daily_yield = vault_usdc * USDC_APR / 365
  • Yield credited to paper_portfolio.virtual_balance
  • Logged as YIELD_EARNED tax event (ordinary income, US tax)

Signal intervals and position checks are inherited from BaseFund.
Signals run every 4 hours; positions checked every 30 minutes.
"""

import logging
import os
from datetime import datetime, timezone
from typing import Optional

from funds.base_fund import BaseFund
from funds.position_manager import PositionManager

logger = logging.getLogger(__name__)

# APY rates for paper simulation
SOL_APR_PCT  = float(os.getenv("LONG_SOL_APR_PCT",  "7.5"))
USDC_APR_PCT = float(os.getenv("LONG_USDC_APR_PCT", "5.0"))

# State machine values
STATE_LENDING_SOL  = "LENDING_SOL"
STATE_LENDING_USDC = "LENDING_USDC"
STATE_TRADING      = "TRADING"          # intermediate while entering/exiting positions


class LongTermFund(BaseFund):
    """
    Lending-first long-term fund.

    Default state: LENDING_SOL — capital earns ~7.5% APY via JupSOL.
    Exits to USDC (Drift vault, ~5% APY) on strong-sell signals.
    Re-enters SOL/JupSOL on strong-buy signals.

    Signal recalc: every 4 hours.
    Position check: every 30 minutes.
    Yield accrual: called daily by scheduler.
    """

    def __init__(self, position_manager: PositionManager, live_trader=None,
                 tax_tracker=None):
        super().__init__(position_manager, live_trader)
        self._tax = tax_tracker           # TaxTracker instance (injected by scheduler)
        self._lending_state: str = STATE_LENDING_SOL
        self._jupsol_value_usd: float = 0.0  # USD value of JupSOL holding
        self._vault_usdc: float = 0.0         # USDC in Drift vault
        self._last_yield_date: Optional[str] = None  # ISO date of last yield accrual
        # Initialise: put starting capital into JupSOL (USD value)
        self._enter_jupsol(self.paper.virtual_balance)

    # ─── BaseFund abstract properties ─────────────────────────────────────────

    @property
    def fund_name(self) -> str:
        return "long"

    @property
    def signal_interval_seconds(self) -> int:
        """Adaptive signal interval — learned from trade outcomes."""
        try:
            from engine.adaptive_params import get_adaptive_manager
            return get_adaptive_manager().get_signal_interval("long")
        except Exception:
            return 4 * 60 * 60   # 4 hours default

    @property
    def position_check_interval_seconds(self) -> int:
        return 30 * 60        # 30 minutes

    # ─── Lending state machine ────────────────────────────────────────────────

    @property
    def lending_state(self) -> str:
        return self._lending_state

    def on_signal(self, signal_label: str, sol_price_usd: float) -> Optional[str]:
        """
        React to a composite signal label.
        Called from run_once() after signal generation.
        Returns a state-transition description or None.
        """
        if self._lending_state == STATE_LENDING_SOL:
            if signal_label in ("STRONG_BEAR",):
                return self._transition_to_usdc(sol_price_usd)

        elif self._lending_state == STATE_LENDING_USDC:
            if signal_label in ("STRONG_BULL",):
                return self._transition_to_sol(sol_price_usd)

        return None  # No transition

    def _transition_to_usdc(self, sol_price_usd: float) -> str:
        """Exit JupSOL → stake USDC in Drift vault on STRONG_BEAR signal."""
        usdc_value = round(self._jupsol_value_usd, 4)
        sol_qty = round(usdc_value / sol_price_usd, 6) if sol_price_usd > 0 else 0.0
        logger.info("[long] STRONG_BEAR: exiting JupSOL $%.2f → $%.2f USDC → Drift vault",
                    usdc_value, usdc_value)

        if self._tax:
            self._tax.record_lending_withdrawal(
                asset="JupSOL", quantity=sol_qty, price_usd=sol_price_usd,
                fund="long", notes="Exit JupSOL on STRONG_BEAR signal")
            self._tax.record_sell(
                asset="SOL", quantity=sol_qty, price_usd=sol_price_usd,
                event_type="SELL", fund="long", notes="SOL → USDC on STRONG_BEAR")
            self._tax.record_lending_deposit(
                asset="USDC", quantity=usdc_value, price_usd=1.0,
                fund="long", notes="USDC → Drift vault")

        self._jupsol_value_usd = 0.0
        self._vault_usdc = usdc_value
        self.paper.virtual_balance = usdc_value
        self._lending_state = STATE_LENDING_USDC
        return f"Transitioned to {STATE_LENDING_USDC}: ${usdc_value:.2f} USDC in Drift vault"

    def _transition_to_sol(self, sol_price_usd: float) -> str:
        """Exit Drift vault USDC → buy SOL → stake JupSOL on STRONG_BULL signal."""
        sol_qty = round(self._vault_usdc / sol_price_usd, 6) if sol_price_usd > 0 else 0.0
        usd_value = round(self._vault_usdc, 4)
        logger.info("[long] STRONG_BULL: exiting Drift vault $%.2f USDC → JupSOL",
                    self._vault_usdc)

        if self._tax:
            self._tax.record_lending_withdrawal(
                asset="USDC", quantity=self._vault_usdc, price_usd=1.0,
                fund="long", notes="Exit Drift vault on STRONG_BULL signal")
            self._tax.record_buy(
                asset="SOL", quantity=sol_qty, price_usd=sol_price_usd,
                fund="long", notes="USDC → SOL on STRONG_BULL")
            self._tax.record_lending_deposit(
                asset="JupSOL", quantity=sol_qty, price_usd=sol_price_usd,
                fund="long", notes="SOL staked to JupSOL")

        self._vault_usdc = 0.0
        self._enter_jupsol(usd_value)
        return f"Transitioned to {STATE_LENDING_SOL}: ${self._jupsol_value_usd:.2f} JupSOL"

    def _enter_jupsol(self, usd_value: float) -> None:
        """Set JupSOL holding by USD value (paper mode: track USD, not SOL units)."""
        self._jupsol_value_usd = round(usd_value, 4)
        self._lending_state = STATE_LENDING_SOL

    # ─── Daily yield accrual ──────────────────────────────────────────────────

    def accrue_daily_yield(self, sol_price_usd: float) -> float:
        """
        Credit one day of staking/vault yield to the paper portfolio.
        Called by scheduler at midnight UTC.
        Returns USD amount accrued.
        """
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self._last_yield_date == today:
            return 0.0  # Already accrued today

        daily_yield_usd = 0.0

        if self._lending_state == STATE_LENDING_SOL and self._jupsol_value_usd > 0:
            daily_yield_usd = round(self._jupsol_value_usd * (SOL_APR_PCT / 100) / 365, 6)
            yield_sol = daily_yield_usd / sol_price_usd if sol_price_usd > 0 else 0.0
            self._jupsol_value_usd = round(self._jupsol_value_usd + daily_yield_usd, 4)
            self.paper.accrue_yield(daily_yield_usd, asset="JupSOL",
                                    notes=f"{SOL_APR_PCT}% APY stake yield")
            if self._tax:
                self._tax.record_yield(
                    asset="JupSOL", quantity=yield_sol, price_usd=sol_price_usd,
                    fund="long", notes=f"JupSOL staking yield {today}")

        elif self._lending_state == STATE_LENDING_USDC and self._vault_usdc > 0:
            daily_yield_usd = round(self._vault_usdc * (USDC_APR_PCT / 100) / 365, 6)
            self._vault_usdc = round(self._vault_usdc + daily_yield_usd, 6)
            self.paper.accrue_yield(daily_yield_usd, asset="USDC_vault",
                                    notes=f"{USDC_APR_PCT}% APY Drift vault yield")
            if self._tax:
                self._tax.record_yield(
                    asset="USDC", quantity=daily_yield_usd, price_usd=1.0,
                    fund="long", notes=f"Drift vault yield {today}")

        self._last_yield_date = today
        logger.info("[long] Daily yield accrued: +$%.4f (%s)", daily_yield_usd, self._lending_state)
        return daily_yield_usd

    # ─── Overridden run_once to wire in lending state transitions ─────────────

    async def run_once(self) -> dict:
        """Extended run_once that reacts to signals for lending state transitions."""
        events = await super().run_once()

        # If a signal was generated, check for lending state transition
        signal_label = events.get("signal")
        price = events.get("price")
        if signal_label and price and signal_label != "NEUTRAL":
            transition = self.on_signal(signal_label, price)
            if transition:
                events["lending_transition"] = transition
                logger.info("[long] Lending state → %s", self._lending_state)

        return events

    # ─── Status ───────────────────────────────────────────────────────────────

    def lending_status(self) -> dict:
        return {
            "state": self._lending_state,
            "jupsol_value_usd": self._jupsol_value_usd,
            "drift_vault_usdc": self._vault_usdc,
            "sol_apr_pct": SOL_APR_PCT,
            "usdc_apr_pct": USDC_APR_PCT,
            "total_yield_earned_usd": self.paper.total_yield_earned_usd,
            "last_yield_date": self._last_yield_date,
        }

    def status(self) -> dict:
        base = super().status()
        base["lending"] = self.lending_status()
        return base

    def describe(self) -> str:
        return (
            f"Long-Term Fund | Signal: 4h | Check: 30min | "
            f"State: {self._lending_state} | "
            f"JupSOL: ${self._jupsol_value_usd:.2f} | Vault USDC: ${self._vault_usdc:.2f} | "
            f"SOL APY: {SOL_APR_PCT}% | USDC APY: {USDC_APR_PCT}%"
        )
