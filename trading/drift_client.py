"""
Drift Protocol Client
Leverage trading via Drift perpetuals on Solana.
Uses the official `driftpy` Python SDK.

Capabilities:
  - Open long/short perp positions on SOL-PERP
  - Set stop loss and take profit orders natively on Drift
  - Close positions fully or partially
  - Query current positions, funding rates, and OI
  - Liquidation price calculation for entered positions

Prerequisites:
  - USDC must be deposited into Drift user account before trading
  - Bot deposits USDC into Drift on first run if balance > 0 in wallet
  - driftpy SDK must be installed: pip install driftpy


RPC Resilience:
  All RPC-calling methods use _rpc_retry() for automatic retry with exponential backoff.
  This handles Solana public RPC 429 rate limits and transient network errors.
"""

import os
import logging
import asyncio
from typing import Optional
from dotenv import load_dotenv

from trading.solana_client import SolanaClient

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

logger = logging.getLogger(__name__)

# SOL-PERP market index on Drift Protocol
SOL_PERP_MARKET_INDEX = 0

# RPC retry config
RPC_MAX_ATTEMPTS = 3
RPC_BASE_DELAY = 1.0  # seconds — backoff: 1s, 2s, 4s

try:
    from driftpy.drift_client import DriftClient as _DriftSDKClient
    from driftpy.account_subscription_config import AccountSubscriptionConfig
    from driftpy.accounts.bulk_account_loader import BulkAccountLoader
    from driftpy.types import (
        PositionDirection,
        OrderType,
        OrderParams,
        PostOnlyParams,
        MarketType,
    )
    from driftpy.constants.numeric_constants import BASE_PRECISION, PRICE_PRECISION
    from base64 import b64decode
    from driftpy.accounts.bulk_account_loader import BufferAndSlot
    from solders.pubkey import Pubkey as _Pubkey
    DRIFT_SDK_AVAILABLE = True
except ImportError:
    DRIFT_SDK_AVAILABLE = False
    logger.warning(
        "driftpy not installed. Run: pip install driftpy\n"
        "Leverage trading via Drift will be disabled."
    )

# Polling interval for Drift account data (seconds).
# Public RPC rate-limits WebSocket connections aggressively (HTTP 429).
# Polling mode uses HTTP getMultipleAccounts on a timer — far more reliable.
DRIFT_POLL_INTERVAL = float(os.getenv("DRIFT_POLL_INTERVAL", "10"))


class _NonBatchAccountLoader(BulkAccountLoader):
    """BulkAccountLoader that sends individual RPC requests instead of batches.

    Helius free tier returns 403 on JSON-RPC batch requests.
    This subclass sends one getMultipleAccounts call at a time.
    """

    async def load_chunk(self, chunk):
        if not chunk:
            return

        for accounts_to_load in chunk:
            pubkeys = [_Pubkey.from_string(str(a.pubkey)) for a in accounts_to_load]
            try:
                resp = await asyncio.wait_for(
                    self.connection.get_multiple_accounts(
                        pubkeys,
                        encoding="base64",
                        commitment=self.commitment,
                    ),
                    timeout=10,
                )
            except asyncio.TimeoutError:
                logger.warning("[Drift] getMultipleAccounts timed out")
                continue
            except Exception as e:
                logger.warning("[Drift] getMultipleAccounts failed: %s", e)
                continue

            slot = resp.context.slot
            for i, account_to_load in enumerate(accounts_to_load):
                pubkey_str = str(account_to_load.pubkey)
                old = self.buffer_and_slot_map.get(pubkey_str)
                if old is not None and slot < old.slot:
                    continue

                account_info = resp.value[i]
                new_buffer = None
                if account_info is not None:
                    new_buffer = account_info.data

                if old is None or new_buffer != old.buffer:
                    self.handle_callbacks(account_to_load, new_buffer, slot)
                    self.buffer_and_slot_map[pubkey_str] = BufferAndSlot(slot, new_buffer)


async def _rpc_retry(fn, label: str, max_attempts: int = RPC_MAX_ATTEMPTS,
                     base_delay: float = RPC_BASE_DELAY):
    """
    Retry an async RPC call with exponential backoff.
    Handles 429 rate limits and transient Solana RPC errors.
    """
    last_err = None
    for attempt in range(max_attempts):
        try:
            return await fn()
        except Exception as e:
            last_err = e
            err_str = str(e).lower()
            is_rate_limit = "429" in err_str or "rate" in err_str or "too many" in err_str
            is_transient = "timeout" in err_str or "connection" in err_str

            if attempt < max_attempts - 1 and (is_rate_limit or is_transient):
                delay = base_delay * (2 ** attempt)
                logger.warning("[Drift] %s attempt %d/%d failed (retrying in %.1fs): %s",
                               label, attempt + 1, max_attempts, delay, e)
                await asyncio.sleep(delay)
            else:
                raise last_err
    raise last_err  # Should never reach here


class DriftClient:
    """
    Interface to Drift Protocol perpetuals.
    All amounts are in USD unless otherwise noted.
    Supports sub-accounts for cell division and hedge-pair trading.
    """

    # Class-level lock: only one DriftClient subscribes at a time.
    # Prevents two clients from bursting RPC calls simultaneously,
    # which would exceed Solana public RPC rate limits.
    _subscribe_lock = asyncio.Lock()
    # Cooldown: don't retry subscription for 5 minutes after all attempts fail.
    _subscribe_cooldown_until = 0.0  # epoch timestamp, class-level shared

    def __init__(self, solana: SolanaClient, sub_account_ids: list[int] = None):
        self.solana = solana
        self.sub_account_ids = sub_account_ids or [0]
        self._drift: Optional[object] = None
        self._initialized = False
        self._subscribed = False

    async def initialize(self) -> bool:
        """Connect to Drift Protocol using the loaded keypair. Initializes sub-accounts.

        NOTE: Does NOT call subscribe() — subscription is deferred to first trade
        to avoid overwhelming the public Solana RPC with polling requests at startup.
        Call ensure_subscribed() before any operation that needs account data.
        """
        if not DRIFT_SDK_AVAILABLE:
            logger.error("Cannot initialize Drift — driftpy not installed")
            return False
        if not self.solana.is_ready():
            logger.error("Cannot initialize Drift — Solana client not ready")
            return False

        try:
            # Use polling mode with non-batch loader.
            # BulkAccountLoader sends JSON-RPC batch requests — blocked on Helius free tier.
            # _NonBatchAccountLoader sends individual calls instead.
            bulk_loader = _NonBatchAccountLoader(
                self.solana.rpc, commitment="confirmed",
                frequency=DRIFT_POLL_INTERVAL,
            )
            sub_config = AccountSubscriptionConfig(
                "polling", bulk_account_loader=bulk_loader,
            )
            self._drift = _DriftSDKClient(
                self.solana.rpc,
                self.solana.keypair,
                env="mainnet",
                active_sub_account_id=self.sub_account_ids[0],
                sub_account_ids=self.sub_account_ids,
                account_subscription=sub_config,
                perp_market_indexes=[SOL_PERP_MARKET_INDEX],  # Only SOL-PERP
                spot_market_indexes=[0],  # Only USDC (needed for deposits)
            )
            # Initialize each sub-account (idempotent if already exists on-chain)
            for sub_id in self.sub_account_ids:
                try:
                    await self._drift.initialize_user(sub_account_id=sub_id)
                except Exception as e:
                    err_str = str(e).lower()
                    # "already" = account exists, safe to skip
                    # "0x0" or "custom program error" with known codes = already initialized
                    if "already" not in err_str and sub_id == 0:
                        pass  # Sub 0 always exists
                    elif "already" not in err_str:
                        logger.warning("[Drift] Sub-account %d init note: %s", sub_id, e)
            # Deferred: subscribe() called lazily on first trade via ensure_subscribed()
            self._initialized = True
            logger.info("Drift client initialized (sub-accounts: %s) — subscription deferred", self.sub_account_ids)
            return True
        except Exception as e:
            logger.error(f"Drift initialization failed: {e}")
            return False

    def _stop_bulk_loader(self):
        """Cancel ALL BulkAccountLoader polling loop tasks if running.

        The loader starts an asyncio.create_task loop the first time an account
        is added, and never stops on its own. If subscribe() fails after the
        loader started, this perpetual loop keeps hitting the RPC every 60s,
        extending the rate-limit ban indefinitely.

        Both the main account_subscriber and individual user subscribers
        may have their own bulk_account_loader references.
        """
        stopped = 0
        # Collect all BulkAccountLoaders to stop
        loaders = []
        try:
            sub = getattr(self._drift, "account_subscriber", None)
            if sub:
                bl = getattr(sub, "bulk_account_loader", None)
                if bl:
                    loaders.append(bl)
        except Exception:
            pass
        # Also check user subscribers
        try:
            users = getattr(self._drift, "users", {})
            for user in users.values():
                usub = getattr(user, "account_subscriber", None)
                if usub:
                    ubl = getattr(usub, "bulk_account_loader", None)
                    if ubl and ubl not in loaders:
                        loaders.append(ubl)
        except Exception:
            pass
        for bl in loaders:
            try:
                if bl.task and not bl.task.done():
                    bl.task.cancel()
                    bl.task = None
                    bl.accounts_to_load.clear()
                    stopped += 1
            except Exception:
                pass
        if stopped:
            logger.info("[Drift] Stopped %d BulkAccountLoader polling loop(s)", stopped)

    async def ensure_subscribed(self) -> bool:
        """Lazily subscribe to Drift account data with retry.

        Uses a class-level lock so only one DriftClient subscribes at a time,
        preventing concurrent RPC bursts that exceed rate limits.
        Retries up to 3 times with 15s/45s backoff.
        After all attempts fail, enters a 5-minute cooldown to let the
        RPC rate limit clear before trying again.
        On failure, cancels the BulkAccountLoader's polling task to prevent
        perpetual 429s that keep the IP banned.
        """
        if self._subscribed:
            return True
        if not self._initialized or not self._drift:
            return False
        import time
        # Respect cooldown — don't hammer RPC after repeated failures
        now = time.time()
        if now < DriftClient._subscribe_cooldown_until:
            remaining = int(DriftClient._subscribe_cooldown_until - now)
            logger.debug("[Drift] Subscription cooldown active (%ds remaining)", remaining)
            return False
        logger.info("[Drift] ensure_subscribed() called — attempting subscription...")
        async with DriftClient._subscribe_lock:
            # Re-check after acquiring lock
            if self._subscribed:
                return True
            if time.time() < DriftClient._subscribe_cooldown_until:
                return False
            for attempt in range(3):
                try:
                    # Timeout: subscribe() can hang forever in its
                    # while-not-ready loop when RPC returns 429s.
                    await asyncio.wait_for(self._drift.subscribe(), timeout=90)
                    self._subscribed = True
                    logger.info("[Drift] Subscription activated (polling every %ds)", DRIFT_POLL_INTERVAL)
                    return True
                except (Exception, asyncio.TimeoutError) as e:
                    # Kill the polling loop so it doesn't keep hammering the RPC
                    self._stop_bulk_loader()
                    try:
                        await self._drift.unsubscribe()
                    except Exception:
                        pass
                    label = "timeout" if isinstance(e, asyncio.TimeoutError) else str(e) or "(empty error)"
                    if attempt < 2:
                        delay = 15 * (3 ** attempt)  # 15s, 45s
                        logger.warning("[Drift] Subscription failed (retry %d/3 in %ds): %s",
                                       attempt + 1, delay, label)
                        await asyncio.sleep(delay)
                    else:
                        # Cooldown: wait 5 minutes before trying again
                        DriftClient._subscribe_cooldown_until = time.time() + 300
                        logger.error("[Drift] Subscription failed after 3 attempts — cooldown 5min: %s", label)
                        return False
        return False

    def is_ready(self) -> bool:
        return self._initialized and DRIFT_SDK_AVAILABLE

    # ─── Lazy sub-account creation (for cell division) ────────────────────────

    async def ensure_sub_account(self, sub_account_id: int) -> bool:
        """
        Create a sub-account on-chain if it doesn't exist yet.
        Used by cell_manager during division to lazily create new sub-accounts.
        Returns True if sub-account is ready (created or already exists).
        """
        if not self.is_ready():
            return False
        if not await self.ensure_subscribed():
            return False
        try:
            await _rpc_retry(
                lambda: self._drift.initialize_user(sub_account_id=sub_account_id),
                f"ensure_sub_account({sub_account_id})",
            )
            if sub_account_id not in self.sub_account_ids:
                self.sub_account_ids.append(sub_account_id)
            logger.info("[Drift] Sub-account %d created on-chain", sub_account_id)
            return True
        except Exception as e:
            err_str = str(e).lower()
            if "already" in err_str or "0x0" in err_str:
                if sub_account_id not in self.sub_account_ids:
                    self.sub_account_ids.append(sub_account_id)
                return True
            logger.error("[Drift] Failed to create sub-account %d: %s", sub_account_id, e)
            return False

    # ─── Deposit ──────────────────────────────────────────────────────────────

    async def deposit_usdc(self, amount_usdc: float,
                           sub_account_id: int = 0) -> Optional[str]:
        """
        Deposit USDC from wallet into Drift account as collateral.
        Must be done before opening any leveraged position.
        """
        if not self.is_ready():
            return None
        if not await self.ensure_subscribed():
            logger.error("[Drift] Cannot deposit — subscription failed")
            return None
        try:
            from solders.pubkey import Pubkey as SoldersPubkey
            from spl.token.constants import ASSOCIATED_TOKEN_PROGRAM_ID, TOKEN_PROGRAM_ID
            USDC_MINT_PK = SoldersPubkey.from_string("EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v")
            amount_scaled = int(amount_usdc * 1_000_000)  # USDC 6 decimals
            wallet_pubkey = SoldersPubkey.from_string(self.solana.pubkey)
            # Derive the wallet's USDC associated token account
            usdc_ata, _ = SoldersPubkey.find_program_address(
                [bytes(wallet_pubkey), bytes(TOKEN_PROGRAM_ID), bytes(USDC_MINT_PK)],
                ASSOCIATED_TOKEN_PROGRAM_ID,
            )
            sig = await _rpc_retry(
                lambda: self._drift.deposit(
                    amount_scaled, 0, usdc_ata, sub_account_id=sub_account_id),
                f"deposit_usdc(${amount_usdc:.2f}, sub={sub_account_id})",
            )
            logger.info(f"Deposited ${amount_usdc:.2f} USDC into Drift sub={sub_account_id}: {sig}")
            return str(sig)
        except Exception as e:
            logger.error(f"Drift deposit failed: {e}")
            return None

    # ─── Withdraw ─────────────────────────────────────────────────────────────

    async def withdraw_usdc(self, amount_usdc: float,
                            sub_account_id: int = 0) -> Optional[str]:
        """
        Withdraw USDC from Drift account back to wallet.
        amount_usdc: dollar amount to withdraw.
        """
        if not self.is_ready():
            return None
        if not await self.ensure_subscribed():
            logger.error("[Drift] Cannot withdraw — subscription failed")
            return None
        try:
            from solders.pubkey import Pubkey as SoldersPubkey
            from spl.token.constants import ASSOCIATED_TOKEN_PROGRAM_ID, TOKEN_PROGRAM_ID
            USDC_MINT_PK = SoldersPubkey.from_string("EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v")
            amount_scaled = int(amount_usdc * 1_000_000)  # USDC 6 decimals
            wallet_pubkey = SoldersPubkey.from_string(self.solana.pubkey)
            usdc_ata, _ = SoldersPubkey.find_program_address(
                [bytes(wallet_pubkey), bytes(TOKEN_PROGRAM_ID), bytes(USDC_MINT_PK)],
                ASSOCIATED_TOKEN_PROGRAM_ID,
            )
            sig = await _rpc_retry(
                lambda: self._drift.withdraw(
                    amount_scaled, 0, usdc_ata, sub_account_id=sub_account_id),
                f"withdraw_usdc(${amount_usdc:.2f}, sub={sub_account_id})",
            )
            logger.info(f"Withdrew ${amount_usdc:.2f} USDC from Drift sub={sub_account_id}: {sig}")
            return str(sig)
        except Exception as e:
            logger.error(f"Drift withdraw failed: {e}")
            return None

    # ─── Open position ─────────────────────────────────────────────────────────

    async def open_long(self, size_usd: float, leverage: int,
                         entry_price: float,
                         sub_account_id: int = 0) -> Optional[str]:
        """
        Open a leveraged long on SOL-PERP.
        size_usd: dollar amount of collateral to use.
        leverage: multiplier.
        sub_account_id: Drift sub-account.
        """
        return await self._open_position("long", size_usd, leverage, entry_price, sub_account_id)

    async def open_short(self, size_usd: float, leverage: int,
                          entry_price: float,
                          sub_account_id: int = 0) -> Optional[str]:
        """Open a leveraged short on SOL-PERP."""
        return await self._open_position("short", size_usd, leverage, entry_price, sub_account_id)

    async def _open_position(self, direction: str, size_usd: float,
                               leverage: int, entry_price: float,
                               sub_account_id: int = 0) -> Optional[str]:
        if not self.is_ready():
            logger.error("Drift not initialized — cannot open position")
            return None
        if not await self.ensure_subscribed():
            logger.error("[Drift] Cannot open position — subscription failed")
            return None

        try:
            notional = size_usd * leverage
            # Convert to base asset amount (SOL units)
            base_asset_amount = int((notional / entry_price) * BASE_PRECISION)
            drift_direction = (
                PositionDirection.Long() if direction == "long"
                else PositionDirection.Short()
            )

            order_params = OrderParams(
                order_type=OrderType.Market(),
                market_index=SOL_PERP_MARKET_INDEX,
                market_type=MarketType.Perp(),
                direction=drift_direction,
                base_asset_amount=base_asset_amount,
                reduce_only=False,
            )

            sig = await _rpc_retry(
                lambda: self._drift.place_perp_order(order_params, sub_account_id=sub_account_id),
                f"open_{direction}(${size_usd:.2f}x{leverage}, sub={sub_account_id})",
            )
            tx_sig = str(sig)
            logger.info(
                f"[Drift] Opened {direction} sub={sub_account_id}: "
                f"${size_usd:.2f} x{leverage} ({notional:.2f} notional) "
                f"@ ~${entry_price:.4f} | tx: {tx_sig}"
            )
            return tx_sig
        except Exception as e:
            logger.error(f"[Drift] Open {direction} sub={sub_account_id} failed: {e}")
            return None

    # ─── Close position ───────────────────────────────────────────────────────

    async def close_position(self, market_index: int = SOL_PERP_MARKET_INDEX,
                              sub_account_id: int = 0) -> Optional[str]:
        """Close the full perp position for a given market on a sub-account."""
        if not self.is_ready():
            return None
        if not await self.ensure_subscribed():
            logger.error("[Drift] Cannot close position — subscription failed")
            return None
        try:
            sig = await _rpc_retry(
                lambda: self._drift.close_position(market_index, sub_account_id=sub_account_id),
                f"close_position(market={market_index}, sub={sub_account_id})",
            )
            logger.info(f"[Drift] Closed position on market {market_index} sub={sub_account_id}: {sig}")
            return str(sig)
        except Exception as e:
            logger.error(f"[Drift] Close position sub={sub_account_id} failed: {e}")
            return None

    # ─── Stop loss / Take profit orders ───────────────────────────────────────

    async def place_stop_loss(self, direction: str, trigger_price: float,
                               size_usd: float, entry_price: float,
                               leverage: int,
                               sub_account_id: int = 0) -> Optional[str]:
        """
        Place a stop-loss order on Drift.
        direction: the direction of the POSITION (not the SL order direction).
        """
        if not self.is_ready():
            return None
        if not await self.ensure_subscribed():
            return None
        try:
            notional = size_usd * leverage
            base_amount = int((notional / entry_price) * BASE_PRECISION)
            trigger_scaled = int(trigger_price * PRICE_PRECISION)

            # SL order is opposite direction to close the position
            sl_direction = (
                PositionDirection.Short() if direction == "long"
                else PositionDirection.Long()
            )

            order_params = OrderParams(
                order_type=OrderType.TriggerMarket(),
                market_index=SOL_PERP_MARKET_INDEX,
                market_type=MarketType.Perp(),
                direction=sl_direction,
                base_asset_amount=base_amount,
                trigger_price=trigger_scaled,
                trigger_condition=1 if direction == "long" else 0,  # Below for long SL
                reduce_only=True,
            )

            sig = await _rpc_retry(
                lambda: self._drift.place_perp_order(order_params, sub_account_id=sub_account_id),
                f"place_stop_loss(${trigger_price:.2f}, sub={sub_account_id})",
            )
            logger.info(f"[Drift] Stop loss placed @ ${trigger_price:.4f} sub={sub_account_id}: {sig}")
            return str(sig)
        except Exception as e:
            logger.error(f"[Drift] Stop loss placement failed: {e}")
            return None

    async def place_take_profit(self, direction: str, trigger_price: float,
                                  size_usd: float, entry_price: float,
                                  leverage: int, partial_pct: float = 1.0,
                                  sub_account_id: int = 0) -> Optional[str]:
        """
        Place a take-profit order.
        partial_pct: fraction of position to close (1.0=full, 0.5=half for TP2).
        """
        if not self.is_ready():
            return None
        if not await self.ensure_subscribed():
            return None
        try:
            notional = size_usd * leverage * partial_pct
            base_amount = int((notional / entry_price) * BASE_PRECISION)
            trigger_scaled = int(trigger_price * PRICE_PRECISION)

            tp_direction = (
                PositionDirection.Short() if direction == "long"
                else PositionDirection.Long()
            )

            order_params = OrderParams(
                order_type=OrderType.TriggerMarket(),
                market_index=SOL_PERP_MARKET_INDEX,
                market_type=MarketType.Perp(),
                direction=tp_direction,
                base_asset_amount=base_amount,
                trigger_price=trigger_scaled,
                trigger_condition=0 if direction == "long" else 1,  # Above for long TP
                reduce_only=True,
            )

            sig = await _rpc_retry(
                lambda: self._drift.place_perp_order(order_params, sub_account_id=sub_account_id),
                f"place_take_profit(${trigger_price:.2f}, sub={sub_account_id})",
            )
            logger.info(f"[Drift] Take profit ({partial_pct:.0%}) placed @ ${trigger_price:.4f} sub={sub_account_id}: {sig}")
            return str(sig)
        except Exception as e:
            logger.error(f"[Drift] Take profit placement failed: {e}")
            return None

    # ─── Position query ───────────────────────────────────────────────────────

    async def get_perp_position(self, market_index: int = SOL_PERP_MARKET_INDEX,
                                sub_account_id: int = 0) -> Optional[dict]:
        """Get current perp position details from Drift for a sub-account."""
        if not self.is_ready():
            return None
        if not await self.ensure_subscribed():
            return None
        try:
            user = await self._drift.get_user(sub_account_id=sub_account_id)
            pos = user.get_perp_position(market_index)
            if pos is None:
                return None
            return {
                "base_asset_amount": pos.base_asset_amount / BASE_PRECISION,
                "quote_asset_amount": pos.quote_asset_amount / 1e6,
                "entry_price": abs(pos.quote_asset_amount / pos.base_asset_amount) * 1e3
                               if pos.base_asset_amount != 0 else 0,
                "direction": "long" if pos.base_asset_amount > 0 else "short",
                "sub_account_id": sub_account_id,
            }
        except Exception as e:
            logger.error(f"[Drift] Failed to get position sub={sub_account_id}: {e}")
            return None

    async def get_drift_collateral(self, sub_account_id: int = 0) -> float:
        """Get total collateral balance in Drift account (USDC) for a sub-account."""
        if not self.is_ready():
            return 0.0
        if not await self.ensure_subscribed():
            return 0.0
        try:
            user = await self._drift.get_user(sub_account_id=sub_account_id)
            total_collateral = user.get_total_collateral() / 1e6
            return float(total_collateral)
        except Exception as e:
            logger.error(f"[Drift] Failed to get collateral sub={sub_account_id}: {e}")
            return 0.0

    # ─── Oracle price ──────────────────────────────────────────────────────

    async def get_oracle_price(self, market_index: int = SOL_PERP_MARKET_INDEX) -> Optional[float]:
        """Get real-time oracle price (Pyth) for a perp market. Returns USD price."""
        if not self.is_ready():
            return None
        if not await self.ensure_subscribed():
            return None
        try:
            oracle_data = self._drift.get_oracle_price_data_for_perp_market(market_index)
            if oracle_data and oracle_data.price:
                return float(oracle_data.price) / PRICE_PRECISION
        except Exception as e:
            logger.debug(f"[Drift] Oracle price fetch failed: {e}")
        return None

    # ─── Spot lending / borrowing ────────────────────────────────────────────

    async def deposit_spot(self, amount: float, market_index: int,
                           user_token_account, decimals: int = 6,
                           sub_account_id: int = 0) -> Optional[str]:
        """Deposit any spot asset into Drift account (for lending/collateral)."""
        if not self.is_ready():
            return None
        if not await self.ensure_subscribed():
            return None
        try:
            amount_scaled = int(amount * (10 ** decimals))
            sig = await _rpc_retry(
                lambda: self._drift.deposit(
                    amount_scaled, market_index, user_token_account,
                    sub_account_id=sub_account_id),
                f"deposit_spot(market={market_index}, sub={sub_account_id})",
            )
            logger.info(f"[Drift] Spot deposit market={market_index} amount={amount:.6f} "
                        f"sub={sub_account_id}: {sig}")
            return str(sig)
        except Exception as e:
            logger.error(f"[Drift] Spot deposit failed: {e}")
            return None

    async def borrow_spot(self, amount: float, market_index: int,
                          user_token_account, decimals: int = 6,
                          sub_account_id: int = 0) -> Optional[str]:
        """Borrow a spot asset from Drift lending pool (withdraw with reduce_only=False)."""
        if not self.is_ready():
            return None
        if not await self.ensure_subscribed():
            return None
        try:
            amount_scaled = int(amount * (10 ** decimals))
            sig = await _rpc_retry(
                lambda: self._drift.withdraw(
                    amount_scaled, market_index, user_token_account,
                    reduce_only=False,
                    sub_account_id=sub_account_id),
                f"borrow_spot(market={market_index}, sub={sub_account_id})",
            )
            logger.info(f"[Drift] Spot borrow market={market_index} amount={amount:.6f} "
                        f"sub={sub_account_id}: {sig}")
            return str(sig)
        except Exception as e:
            logger.error(f"[Drift] Spot borrow failed: {e}")
            return None

    async def repay_borrow(self, amount: float, market_index: int,
                           user_token_account, decimals: int = 6,
                           sub_account_id: int = 0) -> Optional[str]:
        """Repay borrowed spot asset (deposit to reduce borrow)."""
        return await self.deposit_spot(amount, market_index, user_token_account,
                                       decimals, sub_account_id)

    async def get_user_health(self, sub_account_id: int = 0) -> float:
        """Get account health ratio (0-100%) for a sub-account."""
        if not self.is_ready():
            return 100.0
        if not await self.ensure_subscribed():
            return 100.0
        try:
            user = self._drift.get_user(sub_account_id=sub_account_id)
            return float(user.get_health())
        except Exception as e:
            logger.error(f"[Drift] Health query failed sub={sub_account_id}: {e}")
            return 100.0

    async def get_free_collateral(self, sub_account_id: int = 0) -> float:
        """Get free (unencumbered) collateral in USDC terms."""
        if not self.is_ready():
            return 0.0
        if not await self.ensure_subscribed():
            return 0.0
        try:
            user = self._drift.get_user(sub_account_id=sub_account_id)
            return float(user.get_free_collateral()) / 1e6
        except Exception as e:
            logger.error(f"[Drift] Free collateral query failed sub={sub_account_id}: {e}")
            return 0.0

    async def get_spot_position(self, market_index: int,
                                sub_account_id: int = 0) -> Optional[dict]:
        """Get spot position (deposit or borrow) for a market on a sub-account."""
        if not self.is_ready():
            return None
        if not await self.ensure_subscribed():
            return None
        try:
            user = self._drift.get_user(sub_account_id=sub_account_id)
            pos = user.get_spot_position(market_index)
            if pos is None:
                return None
            return {
                "market_index": market_index,
                "scaled_balance": pos.scaled_balance,
                "sub_account_id": sub_account_id,
            }
        except Exception as e:
            logger.error(f"[Drift] Spot position query failed: {e}")
            return None

    # ─── Cleanup ─────────────────────────────────────────────────────────────

    async def close(self):
        if self._drift:
            try:
                await self._drift.unsubscribe()
            except Exception:
                pass
