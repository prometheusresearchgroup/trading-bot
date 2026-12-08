"""
JitoSOL Lending Vault — Leveraged staking yield on Drift Protocol.

Receives USDC profit allocations from trade wins.
Executes: USDC → JitoSOL (Jupiter) → Deposit JitoSOL (Drift sub-account 2)
         → Borrow USDC → Buy more JitoSOL → Deposit again (2 loops max)

Paper mode: simulated balances and yield accrual.
Live mode: on-chain via Jupiter + Drift SDK.

Persistence: logs/lending_vault_state.json
"""

import os
import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────

JITOSOL_MINT = "J1toso1uCk3RLmjorhTtrVwY9HJ7X8V9yYac6Y7kGCPn"
JITOSOL_SPOT_MARKET_INDEX = 6
USDC_SPOT_MARKET_INDEX = 0
JITOSOL_DECIMALS = 9
USDC_DECIMALS = 6

DRIFT_LENDING_SUB_ACCOUNT = int(os.getenv("LENDING_VAULT_DRIFT_SUB_ACCOUNT", "2"))
MAX_LOOPS = int(os.getenv("LENDING_VAULT_MAX_LOOPS", "2"))
HEALTH_WARNING_PCT = float(os.getenv("LENDING_VAULT_HEALTH_WARNING_PCT", "55"))
HEALTH_DELEVERAGE_PCT = float(os.getenv("LENDING_VAULT_HEALTH_DELEVERAGE_PCT", "50"))
BORROW_LTV_TARGET = float(os.getenv("LENDING_VAULT_BORROW_LTV_TARGET", "0.50"))
MIN_DEPLOY_USD = float(os.getenv("LENDING_VAULT_MIN_DEPLOY_USD", "5.0"))

JITOSOL_STAKING_APY = float(os.getenv("JITOSOL_STAKING_APY", "7.5"))
DRIFT_LENDING_BONUS_APY = float(os.getenv("DRIFT_LENDING_BONUS_APY", "3.0"))
USDC_BORROW_APR = float(os.getenv("USDC_BORROW_APR", "5.0"))

STATE_FILE = os.path.join(os.path.dirname(__file__), "../logs/lending_vault_state.json")


# ─── State ────────────────────────────────────────────────────────────────────

@dataclass
class LendingVaultState:
    jitosol_balance: float = 0.0
    jitosol_value_usd: float = 0.0
    usdc_borrowed: float = 0.0
    total_deposited_usd: float = 0.0
    loops_executed: int = 0
    health_ratio_pct: float = 100.0
    total_yield_earned: float = 0.0
    last_yield_date: str = ""
    pending_usdc: float = 0.0
    status: str = "idle"
    created_at: str = ""
    updated_at: str = ""
    deposit_history: list = field(default_factory=list)


# ─── Vault ────────────────────────────────────────────────────────────────────

class LendingVault:
    """JitoSOL lending vault with leveraged staking on Drift."""

    def __init__(self, jupiter_client=None, drift_client=None,
                 solana_client=None, tax_tracker=None, mode: str = "paper"):
        self._jupiter = jupiter_client
        self._drift = drift_client
        self._solana = solana_client
        self._tax = tax_tracker
        self._mode = mode
        self._state = LendingVaultState()
        self._load()

    # ─── Public API ───────────────────────────────────────────────────────────

    async def receive_usdc(self, amount: float, source: str) -> dict:
        """Accept USDC from profit splits. Accumulates in pending_usdc."""
        self._state.pending_usdc += amount
        self._state.updated_at = datetime.now(timezone.utc).isoformat()
        if not self._state.created_at:
            self._state.created_at = self._state.updated_at
        self._save()
        logger.info("[LendingVault] Received $%.2f from %s (pending: $%.2f)",
                    amount, source, self._state.pending_usdc)
        return {"received": amount, "source": source,
                "pending_total": round(self._state.pending_usdc, 2)}

    async def deploy_pending(self) -> dict:
        """Deploy accumulated USDC into JitoSOL lending loop."""
        usdc = self._state.pending_usdc
        if usdc < MIN_DEPLOY_USD:
            return {"deployed": False, "reason": "below_minimum",
                    "pending": round(usdc, 2), "min": MIN_DEPLOY_USD}

        self._state.pending_usdc = 0.0
        results = []

        for loop_i in range(MAX_LOOPS + 1):  # initial + N loops
            if usdc < 0.50:
                break

            if self._mode == "paper":
                result = await self._paper_execute_loop(usdc, loop_i)
            else:
                result = await self._live_execute_loop(usdc, loop_i)

            results.append(result)

            if result.get("error"):
                logger.error("[LendingVault] Loop %d failed: %s", loop_i, result["error"])
                break

            # Check health after each loop
            health = self._state.health_ratio_pct
            if health < HEALTH_WARNING_PCT:
                logger.warning("[LendingVault] Health %.1f%% after loop %d — stopping",
                               health, loop_i)
                break

            # Next loop uses borrowed USDC (last loop doesn't borrow)
            if loop_i < MAX_LOOPS:
                usdc = result.get("borrowed_usdc", 0)
            else:
                usdc = 0

        self._state.loops_executed = len(results)
        self._state.status = "active" if self._state.jitosol_value_usd > 0 else "idle"
        self._state.updated_at = datetime.now(timezone.utc).isoformat()
        self._state.deposit_history.append({
            "timestamp": self._state.updated_at,
            "loops": len(results),
            "total_deployed": sum(r.get("usdc_in", 0) for r in results),
        })
        self._save()
        return {"deployed": True, "loops": results,
                "total_jitosol_usd": round(self._state.jitosol_value_usd, 2),
                "health": round(self._state.health_ratio_pct, 1)}

    async def check_health(self) -> dict:
        """Check lending vault health ratio."""
        if self._mode == "live" and self._drift:
            try:
                health = await self._drift.get_user_health(
                    sub_account_id=DRIFT_LENDING_SUB_ACCOUNT)
                self._state.health_ratio_pct = health
            except Exception as e:
                logger.debug("[LendingVault] Live health check error: %s", e)
        else:
            self._state.health_ratio_pct = self._calculate_paper_health()

        return {
            "health_pct": round(self._state.health_ratio_pct, 1),
            "jitosol_value_usd": round(self._state.jitosol_value_usd, 2),
            "usdc_borrowed": round(self._state.usdc_borrowed, 2),
            "status": self._state.status,
            "warning": self._state.health_ratio_pct < HEALTH_WARNING_PCT,
            "deleverage_needed": self._state.health_ratio_pct < HEALTH_DELEVERAGE_PCT,
        }

    async def deleverage(self, target_health_pct: float = 60.0) -> dict:
        """Reduce borrow to raise health. Sells some JitoSOL to repay USDC borrow."""
        if self._state.usdc_borrowed <= 0:
            return {"action": "none", "reason": "no_borrows"}

        if self._mode == "paper":
            return self._paper_deleverage(target_health_pct)

        # Live mode — repay 30% of outstanding borrow
        repay_amount = self._state.usdc_borrowed * 0.30
        # TODO: Live deleverage implementation
        # 1. Withdraw JitoSOL from Drift sub 2
        # 2. Swap JitoSOL → USDC via Jupiter
        # 3. Deposit USDC back to repay borrow
        logger.warning("[LendingVault] Live deleverage not yet implemented — paper only")
        return self._paper_deleverage(target_health_pct)

    async def deleverage_full(self) -> dict:
        """Emergency: fully unwind all lending vault positions."""
        if self._mode == "paper":
            recovered = self._state.jitosol_value_usd - self._state.usdc_borrowed
            self._state.jitosol_balance = 0.0
            self._state.jitosol_value_usd = 0.0
            self._state.usdc_borrowed = 0.0
            self._state.loops_executed = 0
            self._state.health_ratio_pct = 100.0
            self._state.status = "idle"
            self._state.pending_usdc += max(0, recovered)
            self._save()
            return {"action": "full_deleverage", "recovered_usdc": round(recovered, 2)}

        # Live: close everything on Drift sub 2
        logger.warning("[LendingVault] Live full deleverage not yet implemented")
        return {"action": "full_deleverage", "error": "live_not_implemented"}

    def accrue_daily_yield(self, sol_price: float) -> float:
        """Daily yield: staking + lending - borrow cost."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self._state.last_yield_date == today:
            return 0.0
        if self._state.jitosol_value_usd <= 0:
            self._state.last_yield_date = today
            return 0.0

        # Update JitoSOL value based on current SOL price
        jitosol_price = sol_price * 1.07
        self._state.jitosol_value_usd = self._state.jitosol_balance * jitosol_price

        # Gross yield: staking + lending on total JitoSOL value
        gross_daily = self._state.jitosol_value_usd * (
            (JITOSOL_STAKING_APY + DRIFT_LENDING_BONUS_APY) / 100 / 365
        )

        # Borrow cost
        borrow_cost = self._state.usdc_borrowed * (USDC_BORROW_APR / 100 / 365)

        net_yield = round(gross_daily - borrow_cost, 6)
        if net_yield > 0:
            self._state.jitosol_value_usd += net_yield
            self._state.total_yield_earned += net_yield

        # Recalculate health with updated value
        self._state.health_ratio_pct = self._calculate_paper_health()
        self._state.last_yield_date = today
        self._save()

        logger.info("[LendingVault] Daily yield: +$%.4f (gross $%.4f - borrow $%.4f) | "
                    "JitoSOL $%.2f, borrowed $%.2f, health %.1f%%",
                    net_yield, gross_daily, borrow_cost,
                    self._state.jitosol_value_usd, self._state.usdc_borrowed,
                    self._state.health_ratio_pct)
        return net_yield

    def status(self) -> dict:
        """Dashboard-ready status."""
        net_apy = 0.0
        if self._state.jitosol_value_usd > 0 and self._state.total_deposited_usd > 0:
            leverage_ratio = self._state.jitosol_value_usd / (
                self._state.jitosol_value_usd - self._state.usdc_borrowed
            ) if self._state.jitosol_value_usd > self._state.usdc_borrowed else 1.0
            net_apy = (JITOSOL_STAKING_APY + DRIFT_LENDING_BONUS_APY) * leverage_ratio - \
                      USDC_BORROW_APR * (leverage_ratio - 1)

        return {
            "mode": self._mode,
            "status": self._state.status,
            "jitosol_balance": round(self._state.jitosol_balance, 6),
            "jitosol_value_usd": round(self._state.jitosol_value_usd, 2),
            "usdc_borrowed": round(self._state.usdc_borrowed, 2),
            "net_equity_usd": round(
                self._state.jitosol_value_usd - self._state.usdc_borrowed, 2),
            "health_ratio_pct": round(self._state.health_ratio_pct, 1),
            "total_deposited_usd": round(self._state.total_deposited_usd, 2),
            "total_yield_earned": round(self._state.total_yield_earned, 4),
            "estimated_net_apy": round(net_apy, 1),
            "loops_executed": self._state.loops_executed,
            "pending_usdc": round(self._state.pending_usdc, 2),
            "deposits": len(self._state.deposit_history),
        }

    # ─── Paper mode simulation ────────────────────────────────────────────────

    async def _paper_execute_loop(self, usdc_amount: float, loop_index: int) -> dict:
        """Simulate one loop: USDC → JitoSOL → deposit → borrow USDC."""
        sol_price = await self._get_sol_price()
        jitosol_price = sol_price * 1.07  # JitoSOL staking premium

        # Simulate swap with 0.3% slippage
        effective_usdc = usdc_amount * 0.997
        jitosol_qty = effective_usdc / jitosol_price

        # Add to state
        self._state.jitosol_balance += jitosol_qty
        self._state.jitosol_value_usd += effective_usdc
        self._state.total_deposited_usd += usdc_amount

        # Calculate borrowable (only if not the last loop)
        borrowed_usdc = 0.0
        if loop_index < MAX_LOOPS:
            max_borrow = self._state.jitosol_value_usd * BORROW_LTV_TARGET
            available_to_borrow = max_borrow - self._state.usdc_borrowed
            borrowed_usdc = max(0, available_to_borrow)
            self._state.usdc_borrowed += borrowed_usdc

        # Recalculate health
        self._state.health_ratio_pct = self._calculate_paper_health()

        return {
            "loop": loop_index,
            "mode": "paper",
            "usdc_in": round(usdc_amount, 2),
            "jitosol_received": round(jitosol_qty, 6),
            "jitosol_price": round(jitosol_price, 2),
            "borrowed_usdc": round(borrowed_usdc, 2),
            "health_after": round(self._state.health_ratio_pct, 1),
        }

    async def _live_execute_loop(self, usdc_amount: float, loop_index: int) -> dict:
        """Execute one loop on-chain: USDC → JitoSOL (Jupiter) → Deposit (Drift) → Borrow."""
        if not self._jupiter or not self._drift or not self._solana:
            return {"loop": loop_index, "error": "clients_not_initialized"}

        try:
            from trading.solana_client import USDC_MINT
            from solders.pubkey import Pubkey as SoldersPubkey
            from spl.token.constants import ASSOCIATED_TOKEN_PROGRAM_ID, TOKEN_PROGRAM_ID

            # 1. Jupiter swap: USDC → JitoSOL
            tx = await self._jupiter.swap(
                input_mint=USDC_MINT,
                output_mint=JITOSOL_MINT,
                amount=usdc_amount,
                input_decimals=USDC_DECIMALS,
            )
            if not tx:
                return {"loop": loop_index, "error": "swap_failed"}

            # 2. Get resulting JitoSOL balance
            jitosol_balance = await self._solana.get_token_balance(JITOSOL_MINT)

            # 3. Derive JitoSOL ATA
            jitosol_mint_pk = SoldersPubkey.from_string(JITOSOL_MINT)
            wallet_pk = SoldersPubkey.from_string(self._solana.pubkey)
            jitosol_ata, _ = SoldersPubkey.find_program_address(
                [bytes(wallet_pk), bytes(TOKEN_PROGRAM_ID), bytes(jitosol_mint_pk)],
                ASSOCIATED_TOKEN_PROGRAM_ID,
            )

            # 4. Deposit JitoSOL into Drift sub-account
            deposit_tx = await self._drift.deposit_spot(
                amount=jitosol_balance,
                market_index=JITOSOL_SPOT_MARKET_INDEX,
                user_token_account=jitosol_ata,
                decimals=JITOSOL_DECIMALS,
                sub_account_id=DRIFT_LENDING_SUB_ACCOUNT,
            )
            if not deposit_tx:
                return {"loop": loop_index, "error": "deposit_failed"}

            # 5. Borrow USDC (only if not last loop)
            borrowed_usdc = 0.0
            if loop_index < MAX_LOOPS:
                free_collateral = await self._drift.get_free_collateral(
                    sub_account_id=DRIFT_LENDING_SUB_ACCOUNT)
                borrow_amount = free_collateral * 0.90  # 10% safety margin

                usdc_mint_pk = SoldersPubkey.from_string(USDC_MINT)
                usdc_ata, _ = SoldersPubkey.find_program_address(
                    [bytes(wallet_pk), bytes(TOKEN_PROGRAM_ID), bytes(usdc_mint_pk)],
                    ASSOCIATED_TOKEN_PROGRAM_ID,
                )

                if borrow_amount > 0.50:
                    borrow_tx = await self._drift.borrow_spot(
                        amount=borrow_amount,
                        market_index=USDC_SPOT_MARKET_INDEX,
                        user_token_account=usdc_ata,
                        decimals=USDC_DECIMALS,
                        sub_account_id=DRIFT_LENDING_SUB_ACCOUNT,
                    )
                    if borrow_tx:
                        borrowed_usdc = borrow_amount

            # 6. Query health
            health = await self._drift.get_user_health(
                sub_account_id=DRIFT_LENDING_SUB_ACCOUNT)

            # Update paper state to mirror live
            sol_price = await self._get_sol_price()
            jitosol_price = sol_price * 1.07
            self._state.jitosol_balance += jitosol_balance
            self._state.jitosol_value_usd = self._state.jitosol_balance * jitosol_price
            self._state.usdc_borrowed += borrowed_usdc
            self._state.total_deposited_usd += usdc_amount
            self._state.health_ratio_pct = health
            self._save()

            return {
                "loop": loop_index,
                "mode": "live",
                "usdc_in": round(usdc_amount, 2),
                "jitosol_deposited": round(jitosol_balance, 6),
                "borrowed_usdc": round(borrowed_usdc, 2),
                "health_after": round(health, 1),
                "swap_tx": str(tx),
                "deposit_tx": str(deposit_tx),
            }

        except Exception as e:
            logger.error("[LendingVault] Live loop %d error: %s", loop_index, e)
            return {"loop": loop_index, "error": str(e)}

    def _paper_deleverage(self, target_health_pct: float) -> dict:
        """Paper mode: repay borrow to raise health."""
        if self._state.usdc_borrowed <= 0:
            return {"action": "none", "reason": "no_borrows"}

        current_health = self._state.health_ratio_pct
        if current_health >= target_health_pct:
            return {"action": "none", "reason": "health_ok",
                    "health": round(current_health, 1)}

        # Repay 30% of borrow
        repay = self._state.usdc_borrowed * 0.30
        jitosol_to_sell_value = repay  # Sell JitoSOL worth the repay amount

        if jitosol_to_sell_value > self._state.jitosol_value_usd:
            jitosol_to_sell_value = self._state.jitosol_value_usd

        ratio = jitosol_to_sell_value / self._state.jitosol_value_usd \
            if self._state.jitosol_value_usd > 0 else 0
        jitosol_sold = self._state.jitosol_balance * ratio

        self._state.jitosol_balance -= jitosol_sold
        self._state.jitosol_value_usd -= jitosol_to_sell_value
        self._state.usdc_borrowed -= repay
        self._state.usdc_borrowed = max(0, self._state.usdc_borrowed)
        self._state.health_ratio_pct = self._calculate_paper_health()
        self._save()

        return {
            "action": "deleveraged",
            "repaid": round(repay, 2),
            "jitosol_sold_value": round(jitosol_to_sell_value, 2),
            "health_after": round(self._state.health_ratio_pct, 1),
        }

    def _calculate_paper_health(self) -> float:
        """Paper health ratio: (collateral - borrows) / collateral * 100."""
        if self._state.jitosol_value_usd <= 0:
            return 100.0
        net = self._state.jitosol_value_usd - self._state.usdc_borrowed
        return max(0, (net / self._state.jitosol_value_usd) * 100)

    async def _get_sol_price(self) -> float:
        """Fetch current SOL price."""
        try:
            from funds.base_fund import fetch_sol_price
            price = await fetch_sol_price()
            return price or 80.0
        except Exception:
            return 80.0

    # ─── Persistence ──────────────────────────────────────────────────────────

    def _save(self):
        try:
            with open(STATE_FILE, "w") as f:
                json.dump(asdict(self._state), f, indent=2)
        except Exception as e:
            logger.error("[LendingVault] Save failed: %s", e)

    def _load(self):
        try:
            if os.path.exists(STATE_FILE):
                with open(STATE_FILE) as f:
                    data = json.load(f)
                self._state = LendingVaultState(**{
                    k: v for k, v in data.items()
                    if k in LendingVaultState.__dataclass_fields__
                })
                logger.info("[LendingVault] Loaded state: $%.2f JitoSOL, $%.2f borrowed, "
                            "health %.1f%%", self._state.jitosol_value_usd,
                            self._state.usdc_borrowed, self._state.health_ratio_pct)
        except Exception as e:
            logger.debug("[LendingVault] Load failed (starting fresh): %s", e)
