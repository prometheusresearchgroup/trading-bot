"""
Jupiter Client
Spot trading via the Jupiter aggregator — best price routing across all Solana DEXs.
Jupiter v6 API is free, no API key required.

Flow:
  1. GET /quote — find best swap route and price impact
  2. POST /swap — build the swap transaction
  3. Sign with wallet keypair → send via Solana RPC

Supports any SPL token pair. Default trading pair: SOL ↔ USDC.
Slippage is configurable (default 0.5% — tighter for liquid pairs).
"""

import os
import logging
import base64
import aiohttp
from typing import Optional
from dotenv import load_dotenv

from trading.solana_client import SolanaClient, SOL_MINT, USDC_MINT

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

logger = logging.getLogger(__name__)

JUPITER_QUOTE_URL = "https://quote-api.jup.ag/v6/quote"
JUPITER_SWAP_URL  = "https://quote-api.jup.ag/v6/swap"

# Slippage in basis points (50 = 0.5%)
DEFAULT_SLIPPAGE_BPS = 50


class JupiterClient:
    """
    Handles spot swaps on Solana via Jupiter aggregator.
    """

    def __init__(self, solana: SolanaClient):
        self.solana = solana

    # ─── Quote ────────────────────────────────────────────────────────────────

    async def get_quote(
        self,
        input_mint: str,
        output_mint: str,
        amount_lamports: int,
        slippage_bps: int = DEFAULT_SLIPPAGE_BPS,
    ) -> Optional[dict]:
        """
        Get a swap quote from Jupiter.
        amount_lamports: input amount in base units (lamports for SOL, 6-decimal for USDC).
        """
        params = {
            "inputMint":        input_mint,
            "outputMint":       output_mint,
            "amount":           str(amount_lamports),
            "slippageBps":      str(slippage_bps),
            "onlyDirectRoutes": "false",
            "asLegacyTransaction": "false",
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(JUPITER_QUOTE_URL, params=params,
                                        timeout=aiohttp.ClientTimeout(total=15)) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    text = await resp.text()
                    logger.error(f"Jupiter quote failed [{resp.status}]: {text[:200]}")
        except Exception as e:
            logger.error(f"Jupiter quote error: {e}")
        return None

    # ─── Swap transaction ─────────────────────────────────────────────────────

    async def get_swap_transaction(self, quote: dict) -> Optional[bytes]:
        """
        Build the swap transaction from a Jupiter quote.
        Returns serialized transaction bytes ready to sign and send.
        """
        if not self.solana.pubkey:
            logger.error("Jupiter swap: wallet not initialized")
            return None

        payload = {
            "quoteResponse":             quote,
            "userPublicKey":             self.solana.pubkey,
            "wrapAndUnwrapSol":          True,
            "dynamicComputeUnitLimit":   True,
            "prioritizationFeeLamports": "auto",
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(JUPITER_SWAP_URL, json=payload,
                                         timeout=aiohttp.ClientTimeout(total=20)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        tx_b64 = data.get("swapTransaction", "")
                        if tx_b64:
                            return base64.b64decode(tx_b64)
                    text = await resp.text()
                    logger.error(f"Jupiter swap build failed [{resp.status}]: {text[:200]}")
        except Exception as e:
            logger.error(f"Jupiter swap transaction error: {e}")
        return None

    # ─── High-level swap methods ──────────────────────────────────────────────

    async def buy_sol_with_usdc(self, usdc_amount: float,
                                  slippage_bps: int = DEFAULT_SLIPPAGE_BPS) -> Optional[str]:
        """
        Swap USDC → SOL (enter long position).
        usdc_amount: amount in USDC (e.g. 50.0 = $50 USDC).
        Returns transaction signature or None.
        """
        # USDC has 6 decimals
        amount_units = int(usdc_amount * 1_000_000)

        logger.info(f"[Jupiter] Buying SOL with ${usdc_amount:.2f} USDC")

        quote = await self.get_quote(
            input_mint=USDC_MINT,
            output_mint=SOL_MINT,
            amount_lamports=amount_units,
            slippage_bps=slippage_bps,
        )
        if not quote:
            return None

        out_amount = int(quote.get("outAmount", 0)) / 1e9
        price_impact = float(quote.get("priceImpactPct", 0))
        logger.info(f"[Jupiter] Quote: ${usdc_amount:.2f} USDC → {out_amount:.4f} SOL "
                    f"(price impact: {price_impact:.3f}%)")

        if price_impact > 1.0:
            logger.warning(f"[Jupiter] Price impact {price_impact:.2f}% is high — skipping swap")
            return None

        raw_tx = await self.get_swap_transaction(quote)
        if not raw_tx:
            return None

        return await self.solana.send_raw_transaction(raw_tx)

    async def sell_sol_for_usdc(self, sol_amount: float,
                                  slippage_bps: int = DEFAULT_SLIPPAGE_BPS) -> Optional[str]:
        """
        Swap SOL → USDC (exit long / enter short exposure).
        sol_amount: amount in SOL (e.g. 1.5).
        Returns transaction signature or None.
        """
        # SOL has 9 decimals (lamports)
        amount_lamports = int(sol_amount * 1_000_000_000)

        logger.info(f"[Jupiter] Selling {sol_amount:.4f} SOL for USDC")

        quote = await self.get_quote(
            input_mint=SOL_MINT,
            output_mint=USDC_MINT,
            amount_lamports=amount_lamports,
            slippage_bps=slippage_bps,
        )
        if not quote:
            return None

        out_usdc = int(quote.get("outAmount", 0)) / 1e6
        price_impact = float(quote.get("priceImpactPct", 0))
        logger.info(f"[Jupiter] Quote: {sol_amount:.4f} SOL → ${out_usdc:.2f} USDC "
                    f"(price impact: {price_impact:.3f}%)")

        if price_impact > 1.0:
            logger.warning(f"[Jupiter] Price impact {price_impact:.2f}% is high — skipping")
            return None

        raw_tx = await self.get_swap_transaction(quote)
        if not raw_tx:
            return None

        return await self.solana.send_raw_transaction(raw_tx)

    async def swap(self, input_mint: str, output_mint: str,
                    amount: float, input_decimals: int = 6) -> Optional[str]:
        """
        Generic swap for any SPL token pair (e.g. SOL ecosystem tokens).
        amount: human-readable amount in input token units.
        input_decimals: decimals for input token (USDC=6, SOL=9, most SPL=6 or 9).
        """
        amount_units = int(amount * (10 ** input_decimals))
        quote = await self.get_quote(input_mint, output_mint, amount_units)
        if not quote:
            return None
        raw_tx = await self.get_swap_transaction(quote)
        if not raw_tx:
            return None
        return await self.solana.send_raw_transaction(raw_tx)
