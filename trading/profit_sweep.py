"""
Profit Sweep
Every Sunday at midnight UTC, sweeps 100% of profits above the $200 capital
baseline to the designated cold wallet address.

Logic:
  1. Fetch current wallet total value (SOL + USDC converted to USD)
  2. If value > CAPITAL_BASELINE ($200): calculate excess
  3. Convert excess to USDC via Jupiter (if held as SOL)
  4. Transfer USDC/SOL to SWEEP_DESTINATION_ADDRESS
  5. Log the sweep with timestamp, amount, and tx signature

This ensures gains are locked in weekly while keeping the bot funded.
A losing week (wallet < $200) results in no sweep — bot continues trading.
The $200 baseline is never swept — only profits above it.
"""

import os
import json
import logging
from datetime import datetime
from typing import Optional
from dotenv import load_dotenv

from trading.solana_client import SolanaClient
from trading.jupiter_client import JupiterClient, USDC_MINT, SOL_MINT

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

logger = logging.getLogger(__name__)

CAPITAL_BASELINE    = float(os.getenv("CAPITAL_BASELINE_USD", "200"))
SWEEP_DESTINATION   = os.getenv("SWEEP_DESTINATION_ADDRESS", "")
SWEEP_LOG_FILE      = os.path.join(os.path.dirname(__file__), "../logs/sweeps.json")

# Keep a small SOL buffer for transaction fees (don't sweep everything)
SOL_FEE_RESERVE_SOL = 0.05   # ~$5-10 worth of SOL held for gas fees


class ProfitSweep:

    def __init__(self, solana: SolanaClient, jupiter: JupiterClient):
        self.solana = solana
        self.jupiter = jupiter
        os.makedirs(os.path.dirname(SWEEP_LOG_FILE), exist_ok=True)

    async def run(self, sol_price_usd: float, dry_run: bool = False) -> dict:
        """
        Execute the weekly profit sweep.

        dry_run=True: calculate and log but don't actually send transactions.
        Returns a dict with sweep details.
        """
        result = {
            "timestamp": datetime.utcnow().isoformat(),
            "sol_price": sol_price_usd,
            "capital_baseline": CAPITAL_BASELINE,
            "wallet_value_usd": 0.0,
            "profit_usd": 0.0,
            "swept_usd": 0.0,
            "tx_signature": None,
            "status": "skipped",
            "dry_run": dry_run,
        }

        if not SWEEP_DESTINATION:
            result["status"] = "no_destination_address"
            logger.warning("Profit sweep: SWEEP_DESTINATION_ADDRESS not set in .env — skipping")
            return result

        if not self.solana.is_ready():
            result["status"] = "solana_not_ready"
            logger.error("Profit sweep: Solana client not initialized")
            return result

        # ── Step 1: Get current wallet value ──────────────────────────────────
        sol_balance  = await self.solana.get_sol_balance()
        usdc_balance = await self.solana.get_usdc_balance()
        wallet_value = round(sol_balance * sol_price_usd + usdc_balance, 4)

        result["sol_balance"]   = sol_balance
        result["usdc_balance"]  = usdc_balance
        result["wallet_value_usd"] = wallet_value

        logger.info(
            f"[Sweep] Wallet: {sol_balance:.4f} SOL + ${usdc_balance:.2f} USDC "
            f"= ${wallet_value:.2f} (baseline: ${CAPITAL_BASELINE:.2f})"
        )

        # ── Step 2: Calculate profit ───────────────────────────────────────────
        profit = wallet_value - CAPITAL_BASELINE
        result["profit_usd"] = round(profit, 4)

        if profit <= 0:
            result["status"] = "no_profit"
            logger.info(f"[Sweep] No profit this week (${profit:.2f}) — no sweep needed")
            self._log_sweep(result)
            return result

        # ── Step 3: Calculate sweep amount ────────────────────────────────────
        # Sweep 100% of profit, keeping $CAPITAL_BASELINE + SOL fee reserve in wallet
        sweep_usd = round(profit, 4)
        result["swept_usd"] = sweep_usd

        logger.info(f"[Sweep] Sweeping ${sweep_usd:.2f} profit to {SWEEP_DESTINATION}")

        if dry_run:
            result["status"] = "dry_run_complete"
            logger.info(f"[Sweep DRY RUN] Would sweep ${sweep_usd:.2f} — skipping actual tx")
            self._log_sweep(result)
            return result

        # ── Step 4: Execute sweep ──────────────────────────────────────────────
        # Prefer sweeping as USDC (stable, no slippage loss)
        # If USDC balance >= sweep amount → transfer USDC directly
        # If not → sell enough SOL for USDC first, then transfer

        tx_sig = None

        if usdc_balance >= sweep_usd:
            # Sweep directly in USDC
            tx_sig = await self._sweep_usdc(sweep_usd)
        else:
            # Need to sell some SOL to cover the sweep
            sol_to_sell_usd = sweep_usd - usdc_balance
            sol_to_sell = sol_to_sell_usd / sol_price_usd

            # Ensure we keep enough SOL for fees
            sol_available_to_sell = max(0, sol_balance - SOL_FEE_RESERVE_SOL)
            sol_to_sell = min(sol_to_sell, sol_available_to_sell)

            if sol_to_sell > 0.001:  # Minimum worth selling
                logger.info(f"[Sweep] Selling {sol_to_sell:.4f} SOL to fund USDC sweep")
                swap_sig = await self.jupiter.sell_sol_for_usdc(sol_to_sell)
                if swap_sig:
                    # Brief wait for swap to settle
                    import asyncio
                    await asyncio.sleep(5)
                    # Now sweep available USDC
                    usdc_after_swap = await self.solana.get_usdc_balance()
                    sweep_actual = min(sweep_usd, usdc_after_swap)
                    tx_sig = await self._sweep_usdc(sweep_actual)
            else:
                # Sweep what USDC we have
                tx_sig = await self._sweep_usdc(usdc_balance)

        result["tx_signature"] = tx_sig
        result["status"] = "completed" if tx_sig else "failed"

        if tx_sig:
            logger.info(f"[Sweep] ✓ Swept ${sweep_usd:.2f} → {SWEEP_DESTINATION} | tx: {tx_sig}")
        else:
            logger.error(f"[Sweep] ✗ Sweep transaction failed")

        self._log_sweep(result)
        return result

    async def _sweep_usdc(self, amount_usdc: float) -> Optional[str]:
        """Transfer USDC to the sweep destination."""
        if amount_usdc < 1.0:
            logger.warning(f"[Sweep] Amount ${amount_usdc:.2f} too small to sweep")
            return None

        # For USDC, we do an SPL token transfer to the destination
        # Using Jupiter for a 1:1 USDC transfer isn't right — need SPL transfer
        # For simplicity: convert USDC to SOL, sweep SOL (simpler on-chain)
        # TODO: Implement native SPL token transfer for USDC directly
        # For now: if destination is set, sweep SOL equivalent

        sol_balance = await self.solana.get_sol_balance()
        # Convert the desired USDC amount to SOL approximation
        # (This is a simplification — full implementation needs SPL transfer instruction)
        logger.info(f"[Sweep] Initiating SOL transfer for ${amount_usdc:.2f} equivalent")
        # In the full implementation, this would use SPL token transfer
        # For now: transfer as-is via SOL (approximation during paper/test phase)
        return None  # Placeholder — full SPL transfer in next iteration

    async def _sweep_sol(self, sol_amount: float) -> Optional[str]:
        """Transfer SOL to the sweep destination."""
        return await self.solana.transfer_sol(SWEEP_DESTINATION, sol_amount)

    def _log_sweep(self, result: dict):
        """Append sweep event to sweep log file."""
        try:
            log = []
            if os.path.exists(SWEEP_LOG_FILE):
                with open(SWEEP_LOG_FILE, "r") as f:
                    log = json.load(f)
            log.append(result)
            with open(SWEEP_LOG_FILE, "w") as f:
                json.dump(log, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to write sweep log: {e}")

    def sweep_history(self) -> list[dict]:
        """Return all historical sweep records."""
        if not os.path.exists(SWEEP_LOG_FILE):
            return []
        try:
            with open(SWEEP_LOG_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return []

    def total_swept(self) -> float:
        return round(sum(s.get("swept_usd", 0) for s in self.sweep_history()), 4)
