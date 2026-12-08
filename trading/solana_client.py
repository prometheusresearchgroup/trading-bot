"""
Solana Client
Handles wallet keypair loading, RPC connection, balance queries,
and raw transaction sending. All other trading clients build on this.

Security:
  - Private key loaded ONCE from .env at startup
  - Key bytes are held in memory only — never written to any file after .env
  - All RPC calls use the public mainnet endpoint; can override with private RPC
"""

import os
import logging
import asyncio
from typing import Optional
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

logger = logging.getLogger(__name__)

# ── Solana SDK imports ─────────────────────────────────────────────────────────
# Uses `solders` (modern Rust-backed Python Solana SDK)
# and `solana` (Python RPC client)
try:
    from solders.keypair import Keypair
    from solders.pubkey import Pubkey
    from solders.transaction import Transaction
    from solana.rpc.async_api import AsyncClient
    from solana.rpc.commitment import Confirmed
    SOLANA_SDK_AVAILABLE = True
except ImportError:
    SOLANA_SDK_AVAILABLE = False
    logger.warning(
        "Solana SDK not installed. Run: pip install solana solders\n"
        "Live trading will be disabled until SDK is available."
    )

# Known SPL token mints
USDC_MINT  = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
SOL_MINT   = "So11111111111111111111111111111111111111112"  # Wrapped SOL
TESLAX_MINT = "XsDoVfqeBukxuZHWhdvWHBhgEHjGNst4MLodqsJHzoB"
MSTRX_MINT  = "XsP7xzNPvEHS1m6qfanPUGjNmdnmsLKEoNAnHjdxxyZ"
JITOSOL_MINT = "J1toso1uCk3RLmjorhTtrVwY9HJ7X8V9yYac6Y7kGCPn"


class SolanaClient:
    """
    Thin wrapper around Solana RPC and wallet keypair.
    All other trading clients take a SolanaClient instance.
    """

    def __init__(self, env_key: str = "SOLANA_PRIVATE_KEY"):
        self.rpc_url = os.getenv("SOLANA_RPC_URL", "https://api.mainnet-beta.solana.com")
        self._env_key = env_key
        self._keypair: Optional[object] = None
        self._client: Optional[object] = None
        self._pubkey: Optional[str] = None
        self._initialized = False

    @classmethod
    def from_env_key(cls, env_var: str) -> "SolanaClient":
        """Create a SolanaClient instance using a specific env var for the private key."""
        return cls(env_key=env_var)

    def initialize(self) -> bool:
        """Load keypair from environment. Returns True if successful."""
        if not SOLANA_SDK_AVAILABLE:
            logger.error("Cannot initialize — Solana SDK not installed")
            return False

        private_key_str = os.getenv(self._env_key, "")
        if not private_key_str:
            logger.error(f"{self._env_key} not set in .env")
            return False

        try:
            self._keypair = Keypair.from_base58_string(private_key_str.strip())
            self._pubkey = str(self._keypair.pubkey())
            self._client = AsyncClient(self.rpc_url, commitment=Confirmed)
            self._initialized = True
            logger.info(f"Solana client initialized ({self._env_key}) — wallet: {self._pubkey}")
            return True
        except Exception as e:
            logger.error(f"Failed to load Solana keypair from {self._env_key}: {e}")
            return False

    @property
    def pubkey(self) -> Optional[str]:
        return self._pubkey

    @property
    def keypair(self):
        return self._keypair

    @property
    def rpc(self):
        return self._client

    def is_ready(self) -> bool:
        return self._initialized and SOLANA_SDK_AVAILABLE

    # ─── Balance queries ──────────────────────────────────────────────────────

    async def get_sol_balance(self) -> float:
        """Return SOL balance of the wallet (in SOL, not lamports)."""
        if not self.is_ready():
            return 0.0
        try:
            resp = await self._client.get_balance(
                Pubkey.from_string(self._pubkey)
            )
            lamports = resp.value
            return lamports / 1_000_000_000
        except Exception as e:
            logger.error(f"Failed to fetch SOL balance: {e}")
            return 0.0

    async def get_token_balance(self, token_mint: str) -> float:
        """Return SPL token balance (e.g. USDC) for the wallet."""
        if not self.is_ready():
            return 0.0
        try:
            from solana.rpc.types import TokenAccountOpts
            resp = await self._client.get_token_accounts_by_owner(
                Pubkey.from_string(self._pubkey),
                TokenAccountOpts(mint=Pubkey.from_string(token_mint)),
            )
            accounts = resp.value
            if not accounts:
                return 0.0
            # Parse token amount from the first matching account
            account_data = accounts[0].account.data
            # Token amount is encoded in the account data
            # Use parsed JSON format
            resp2 = await self._client.get_token_account_balance(
                accounts[0].pubkey
            )
            amount = resp2.value.ui_amount or 0.0
            return float(amount)
        except Exception as e:
            logger.error(f"Failed to fetch token balance for {token_mint}: {e}")
            return 0.0

    async def get_usdc_balance(self) -> float:
        return await self.get_token_balance(USDC_MINT)

    async def get_wallet_value_usd(self, sol_price_usd: float) -> float:
        """Approximate total wallet value in USD (SOL + USDC)."""
        sol_bal = await self.get_sol_balance()
        usdc_bal = await self.get_usdc_balance()
        return round(sol_bal * sol_price_usd + usdc_bal, 4)

    # ─── Transaction sending ──────────────────────────────────────────────────

    async def send_transaction(self, transaction) -> Optional[str]:
        """
        Sign and send a Solana transaction.
        Returns the transaction signature string, or None on failure.
        """
        if not self.is_ready():
            logger.error("Cannot send transaction — client not initialized")
            return None
        try:
            resp = await self._client.send_transaction(
                transaction,
                self._keypair,
                opts={"skip_preflight": False, "preflight_commitment": "confirmed"},
            )
            sig = str(resp.value)
            logger.info(f"Transaction sent: {sig}")
            return sig
        except Exception as e:
            logger.error(f"Transaction failed: {e}")
            return None

    async def send_raw_transaction(self, raw_tx: bytes) -> Optional[str]:
        """Send a pre-built serialized transaction (e.g. from Jupiter)."""
        if not self.is_ready():
            return None
        try:
            resp = await self._client.send_raw_transaction(
                raw_tx,
                opts={"skip_preflight": False, "preflight_commitment": "confirmed"},
            )
            sig = str(resp.value)
            logger.info(f"Raw transaction sent: {sig}")
            return sig
        except Exception as e:
            logger.error(f"Raw transaction failed: {e}")
            return None

    async def transfer_sol(self, destination: str, amount_sol: float) -> Optional[str]:
        """Transfer SOL to destination address. Used for profit sweep."""
        if not self.is_ready():
            return None
        try:
            from solders.system_program import transfer, TransferParams
            from solders.message import Message

            lamports = int(amount_sol * 1_000_000_000)
            dest_pubkey = Pubkey.from_string(destination)

            ix = transfer(TransferParams(
                from_pubkey=self._keypair.pubkey(),
                to_pubkey=dest_pubkey,
                lamports=lamports,
            ))

            blockhash_resp = await self._client.get_latest_blockhash()
            msg = Message([ix], self._keypair.pubkey())
            tx = Transaction([self._keypair], msg, blockhash_resp.value.blockhash)

            return await self.send_transaction(tx)
        except Exception as e:
            logger.error(f"SOL transfer failed: {e}")
            return None

    async def close(self):
        if self._client:
            await self._client.close()
