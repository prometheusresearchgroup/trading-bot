"""
SolanaTrader
Unified execution interface used by BaseFund for live trading.

Routes signals to the correct execution engine:
  - leverage == 1 → spot swap via Jupiter (buy/sell SOL with USDC)
  - leverage >= 2  → perp position via Drift Protocol

Handles position tracking for live mode, ensuring SL/TP orders are placed
on Drift immediately after a perp position is opened.
"""

import logging
import asyncio
from typing import Optional

from trading.solana_client import SolanaClient
from trading.jupiter_client import JupiterClient
from trading.drift_client import DriftClient
from funds.position_manager import Position, PositionManager

logger = logging.getLogger(__name__)


class SolanaTrader:
    """
    Unified live execution interface.
    Instantiated once at startup, shared between both funds.
    """

    def __init__(
        self,
        solana: SolanaClient,
        jupiter: JupiterClient,
        drift: DriftClient,
        position_manager: PositionManager,
    ):
        self.solana = solana
        self.jupiter = jupiter
        self.drift = drift
        self.pm = position_manager

    # ─── Execute a new signal ─────────────────────────────────────────────────

    async def execute_signal(
        self,
        signal,          # TradingSignal from engine/signal_generator.py
        current_price: float,
        fund: str = "short",
    ) -> Optional[Position]:
        """
        Open a new live position based on the generated signal.
        Returns the created Position object or None on failure.
        """
        if signal.action not in ("buy", "sell"):
            return None

        direction = signal.direction  # "long" or "short"
        size_usd  = signal.position_size_usd
        leverage  = signal.leverage

        logger.info(
            f"[Trader][{fund}] Executing LIVE {direction.upper()} | "
            f"${size_usd:.2f} x{leverage} @ ${current_price:.4f} | "
            f"SL: ${signal.sl_price:.4f} | TP: ${signal.tp_price:.4f}"
        )

        tx_sig = None

        # ── Spot via Jupiter (leverage = 1) ────────────────────────────────
        if leverage <= 1:
            tx_sig = await self._execute_spot(direction, size_usd, current_price)

        # ── Perps via Drift (leverage >= 2) ───────────────────────────────
        else:
            tx_sig = await self._execute_perp(
                direction, size_usd, leverage, current_price, signal
            )

        if not tx_sig:
            logger.error(f"[Trader][{fund}] Execution failed — no tx signature returned")
            return None

        # ── Record live position ───────────────────────────────────────────
        pos = self.pm.open_position(
            fund=fund,
            mode="live",
            direction=direction,
            symbol="SOL/USDC",
            entry_price=current_price,
            size_usd=size_usd,
            leverage=leverage,
            sl_price=signal.sl_price,
            tp_price=signal.tp_price,
            tp2_price=signal.tp2_price,
            liquidation_price=signal.liquidation_price,
            open_tx=tx_sig,
        )

        logger.info(f"[Trader][{fund}] Position opened: {pos.id} | tx: {tx_sig}")
        return pos

    # ─── Close an existing position ───────────────────────────────────────────

    async def close_position(
        self,
        position: Position,
        current_price: float,
        reason: str = "signal",
    ) -> bool:
        """
        Close a live position.
        Returns True if close succeeded.
        """
        logger.info(
            f"[Trader] Closing position {position.id} ({position.direction}) "
            f"@ ${current_price:.4f} | reason: {reason}"
        )

        tx_sig = None

        if position.leverage <= 1:
            # Spot: reverse the position
            tx_sig = await self._close_spot(position, current_price)
        else:
            # Perp: close via Drift
            tx_sig = await self._close_perp(position)

        if not tx_sig:
            logger.error(f"[Trader] Failed to close position {position.id}")
            return False

        pnl = self._calculate_pnl(position, current_price)
        self.pm.close_position(
            position_id=position.id,
            exit_price=current_price,
            pnl=pnl,
            reason=reason,
            close_tx=tx_sig,
        )

        logger.info(
            f"[Trader] Position {position.id} closed | "
            f"P&L: ${pnl:+.2f} | reason: {reason} | tx: {tx_sig}"
        )
        return True

    # ─── Spot execution ───────────────────────────────────────────────────────

    async def _execute_spot(
        self, direction: str, size_usd: float, price: float
    ) -> Optional[str]:
        """
        Spot swap via Jupiter.
        Long  → buy SOL with USDC.
        Short → sell SOL for USDC (reduce exposure).
        """
        if direction == "long":
            return await self.jupiter.buy_sol_with_usdc(size_usd)
        else:
            # Selling SOL: convert USD size to SOL amount
            sol_amount = size_usd / price
            return await self.jupiter.sell_sol_for_usdc(sol_amount)

    async def _close_spot(self, position: Position, price: float) -> Optional[str]:
        """Reverse a spot position to close it."""
        if position.direction == "long":
            # Close long: sell the SOL we bought
            sol_amount = position.size_usd / position.entry_price
            return await self.jupiter.sell_sol_for_usdc(sol_amount)
        else:
            # Close short: buy back SOL with USDC
            return await self.jupiter.buy_sol_with_usdc(position.size_usd)

    # ─── Perp execution ───────────────────────────────────────────────────────

    async def _execute_perp(
        self,
        direction: str,
        size_usd: float,
        leverage: int,
        price: float,
        signal,
    ) -> Optional[str]:
        """
        Open a leveraged perp position on Drift.
        Deposits USDC as collateral if needed, then places SL and TP orders.
        """
        if not self.drift.is_ready():
            logger.error("[Trader] Drift not initialized — cannot open perp position")
            return None

        # Ensure sufficient collateral in Drift account
        await self._ensure_drift_collateral(size_usd)

        # Open the position
        if direction == "long":
            tx_sig = await self.drift.open_long(size_usd, leverage, price)
        else:
            tx_sig = await self.drift.open_short(size_usd, leverage, price)

        if not tx_sig:
            return None

        # Brief pause for position to settle on-chain
        await asyncio.sleep(3)

        # Place stop loss
        sl_sig = await self.drift.place_stop_loss(
            direction=direction,
            trigger_price=signal.sl_price,
            size_usd=size_usd,
            entry_price=price,
            leverage=leverage,
        )
        if sl_sig:
            logger.info(f"[Trader] Stop loss placed @ ${signal.sl_price:.4f}")
        else:
            logger.warning("[Trader] Stop loss order failed — position unprotected!")

        # Place take profit (TP1 = full close)
        tp_sig = await self.drift.place_take_profit(
            direction=direction,
            trigger_price=signal.tp_price,
            size_usd=size_usd,
            entry_price=price,
            leverage=leverage,
            partial_pct=1.0,
        )
        if tp_sig:
            logger.info(f"[Trader] Take profit placed @ ${signal.tp_price:.4f}")

        # Place TP2 if defined (partial close at halfway)
        if signal.tp2_price:
            tp2_sig = await self.drift.place_take_profit(
                direction=direction,
                trigger_price=signal.tp2_price,
                size_usd=size_usd,
                entry_price=price,
                leverage=leverage,
                partial_pct=0.5,
            )
            if tp2_sig:
                logger.info(f"[Trader] TP2 (50%) placed @ ${signal.tp2_price:.4f}")

        return tx_sig

    async def _close_perp(self, position: Position) -> Optional[str]:
        """Close a Drift perp position at market."""
        return await self.drift.close_position()

    # ─── Collateral management ────────────────────────────────────────────────

    async def _ensure_drift_collateral(self, required_usd: float):
        """
        Deposit USDC into Drift if the collateral balance is insufficient.
        Adds 20% buffer to cover fees.
        """
        current_collateral = await self.drift.get_drift_collateral()
        needed = required_usd * 1.20  # 20% buffer

        if current_collateral < needed:
            shortfall = needed - current_collateral
            usdc_balance = await self.solana.get_usdc_balance()

            if usdc_balance >= shortfall:
                logger.info(
                    f"[Trader] Depositing ${shortfall:.2f} USDC into Drift "
                    f"(current collateral: ${current_collateral:.2f})"
                )
                await self.drift.deposit_usdc(shortfall)
                await asyncio.sleep(3)  # Wait for deposit to confirm
            else:
                logger.warning(
                    f"[Trader] Insufficient USDC for Drift deposit: "
                    f"need ${shortfall:.2f}, have ${usdc_balance:.2f}"
                )

    # ─── P&L calculation ──────────────────────────────────────────────────────

    def _calculate_pnl(self, position: Position, exit_price: float) -> float:
        """Calculate realized P&L for a position."""
        if position.entry_price == 0:
            return 0.0

        price_change_pct = (exit_price - position.entry_price) / position.entry_price

        if position.direction == "short":
            price_change_pct = -price_change_pct

        notional = position.size_usd * position.leverage
        pnl = notional * price_change_pct
        return round(pnl, 4)

    # ─── Status ───────────────────────────────────────────────────────────────

    async def get_wallet_summary(self, sol_price_usd: float) -> dict:
        """Return current wallet + Drift collateral snapshot."""
        sol_bal  = await self.solana.get_sol_balance()
        usdc_bal = await self.solana.get_usdc_balance()
        drift_col = await self.drift.get_drift_collateral() if self.drift.is_ready() else 0.0

        wallet_usd = round(sol_bal * sol_price_usd + usdc_bal, 2)
        total_usd  = round(wallet_usd + drift_col, 2)

        return {
            "sol_balance":        sol_bal,
            "usdc_balance":       usdc_bal,
            "drift_collateral":   drift_col,
            "wallet_value_usd":   wallet_usd,
            "total_value_usd":    total_usd,
            "sol_price":          sol_price_usd,
        }
