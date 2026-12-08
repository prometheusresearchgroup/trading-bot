"""
Bot Scheduler — Main Entry Point
Runs funds on their own tick intervals, performs profit management, and exposes a dashboard API.

Supports two modes:
  ACTIVE_FUNDS=both/short/long  → legacy single-direction funds
  ACTIVE_FUNDS=hedge            → new hedge-pair dual-bot system (scalper + longterm)

Run:
  python -m scheduler.main

Environment:
  BOT_MODE=paper   → paper trading only (default, safe)
  BOT_MODE=live    → live on-chain trading
  ACTIVE_FUNDS=both / short / long / hedge

Schedule (hedge mode):
  Scalper bot  → every 60s (position check) / 15 min (signal)
  Longterm bot → every 30 min (position check) / 4 hours (signal)
  Profit cycle → every 60s (check 30-day cycle state)
  Fee reserve  → every 60 min (SOL balance check)
  Learning     → every 2 hours (pull lessons from Memory Cortex, adjust confidence)
  Heartbeat    → every 10 min (liveness log)
  Report cron  → every 2 hours (external: ww-trading-report publishes activity summary)
"""

import os
import sys
import asyncio
import logging
import threading
from pathlib import Path
from datetime import datetime, timezone
from dotenv import load_dotenv

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

# ── Logging setup ─────────────────────────────────────────────────────────────
LOG_DIR = os.path.join(os.path.dirname(__file__), "../logs")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(LOG_DIR, "bot.log"), encoding="utf-8"),
    ],
)
logger = logging.getLogger("scheduler")

# ── Config ────────────────────────────────────────────────────────────────────
BOT_MODE     = os.getenv("BOT_MODE", "paper").lower()
ACTIVE_FUNDS = os.getenv("ACTIVE_FUNDS", "both").lower()
SOL_TX_FEE_RESERVE = float(os.getenv("SOL_TX_FEE_RESERVE", "0.10"))
CELL_DIVISION_ENABLED = os.getenv("CELL_DIVISION_ENABLED", "false").lower() == "true"


# ── Lazy imports after path setup ─────────────────────────────────────────────

def _import_components():
    """Import all bot components (deferred so logging is set up first)."""
    from trading.solana_client import SolanaClient
    from trading.jupiter_client import JupiterClient
    from trading.drift_client import DriftClient
    from trading.tax_tracker import TaxTracker
    from trading.profit_allocator import ProfitAllocator
    from trading.trader import SolanaTrader
    from funds.position_manager import PositionManager
    from funds.short_term_fund import ShortTermFund
    from funds.long_term_fund import LongTermFund
    return (
        SolanaClient, JupiterClient, DriftClient,
        TaxTracker, ProfitAllocator, SolanaTrader,
        PositionManager, ShortTermFund, LongTermFund,
    )


def _import_directional_components():
    """Import directional trading components."""
    from trading.position_executor import PositionExecutor
    from trading.profit_cycle import ScalperProfitCycle, LongtermProfitManager
    from trading.profit_reset import ProfitSkimManager
    from trading.lending_vault import LendingVault
    from trading.stock_fund import StockFundManager
    from funds.scalper_bot import ScalperBot
    from funds.longterm_bot import LongtermBot
    return (PositionExecutor, ScalperProfitCycle, LongtermProfitManager,
            ProfitSkimManager, LendingVault, StockFundManager, ScalperBot, LongtermBot)


class BotScheduler:
    """
    Orchestrates startup, per-fund tick loops, daily allocation/yield, and shutdown.
    """

    def __init__(self):
        self.running  = False
        self.solana   = None
        self.solana_longterm = None
        self.jupiter  = None
        self.drift    = None
        self.drift_longterm = None
        self.tax      = None
        self.allocator = None
        self.trader   = None
        self.pm       = None
        self.funds    = []
        self._long_fund = None
        # Directional mode components
        self._scalper_bot = None
        self._longterm_bot = None
        self._scalper_executor = None
        self._longterm_executor = None
        self._scalper_executor_live = None
        self._longterm_executor_live = None
        self._profit_cycle = None         # Legacy 30-day cycle (deactivated)
        self._longterm_profit = None      # Legacy per-trade settlement (deactivated)
        self._profit_reset = None         # New: per-win profit extraction
        self._lending_vault = None        # New: JitoSOL lending vault
        self._stock_fund = None
        self._scalper_cell_mgr = None    # R14: cell division managers
        self._longterm_cell_mgr = None

    # ─── Startup ──────────────────────────────────────────────────────────────

    async def startup(self) -> bool:
        """Initialize all clients and fund instances."""
        logger.info("=" * 60)
        logger.info(f"  Wiggleworm Trading Bot  |  mode: {BOT_MODE.upper()}")
        logger.info(f"  Funds: {ACTIVE_FUNDS}   |  {datetime.now(timezone.utc).isoformat()} UTC")
        logger.info("=" * 60)

        (
            SolanaClient, JupiterClient, DriftClient,
            TaxTracker, ProfitAllocator, SolanaTrader,
            PositionManager, ShortTermFund, LongTermFund,
        ) = _import_components()

        # ── Solana wallet (primary) ────────────────────────────────────────
        self.solana = SolanaClient()
        if not self.solana.initialize():
            logger.error("Failed to initialize Solana client — check .env SOLANA_PRIVATE_KEY")
            if BOT_MODE == "live":
                return False
            logger.warning("Continuing in paper mode without live wallet")

        # ── Jupiter (spot swaps) ───────────────────────────────────────────
        self.jupiter = JupiterClient(self.solana)

        # ── Drift (perps / leverage) ───────────────────────────────────────
        # Drift requires sequential sub-account IDs (0,1,2,3...).
        # Scalper wallet: sub 2 reserved for lending vault.
        # Cell sub-accounts for scalper: [0, 1, 3, 4] (skip 2).
        # NOTE: Only subscribe to sub-account 0 at startup to avoid RPC rate limits.
        # Cell division lazily creates additional sub-accounts when capital > threshold.
        scalper_sub_ids = [0]
        self.drift = DriftClient(self.solana, sub_account_ids=scalper_sub_ids)
        if BOT_MODE in ("live", "dual") and self.solana.is_ready():
            drift_ok = await self.drift.initialize()
            if not drift_ok:
                logger.warning("Drift initialization failed — leverage trading disabled")

        # Wire Drift oracle into price feed (primary price source)
        from funds.base_fund import set_drift_client
        set_drift_client(self.drift)

        # ── Tax tracker + profit allocator ──────────────────────────────────
        self.tax = TaxTracker()
        self.allocator = ProfitAllocator(self.tax)

        # ── Position manager (shared log) ──────────────────────────────────
        self.pm = PositionManager()

        # ── Live trader ─────────────────────────────────────────────────────
        self.trader = SolanaTrader(self.solana, self.jupiter, self.drift, self.pm)

        # ── Fund instances ──────────────────────────────────────────────────
        live_trader = self.trader if BOT_MODE in ("live", "dual") else None

        if ACTIVE_FUNDS == "hedge":
            # ── Directional dual-bot system (scalper + longterm) ──────────
            ok = await self._init_directional_funds(SolanaClient, DriftClient, live_trader)
            if not ok:
                return False
        else:
            # ── Legacy single-direction funds ───────────────────────────────
            if ACTIVE_FUNDS in ("both", "short"):
                short = ShortTermFund(live_trader=live_trader, position_manager=self.pm)
                self.funds.append(short)
                logger.info("Short-term fund: initialized (tiers: scalp/intraday/swing)")

            if ACTIVE_FUNDS in ("both", "long"):
                long_fund = LongTermFund(
                    live_trader=live_trader,
                    position_manager=self.pm,
                    tax_tracker=self.tax,
                )
                self.funds.append(long_fund)
                self._long_fund = long_fund
                logger.info("Long-term fund:  initialized (state: %s)", long_fund.lending_state)

        if not self.funds:
            logger.error(f"No funds loaded — check ACTIVE_FUNDS env var: '{ACTIVE_FUNDS}'")
            return False

        # ── Dashboard API server (background thread) ────────────────────────
        self._start_dashboard()

        # ── Memory push stream consumer (cross-pollination insights) ─────
        try:
            from memory_bridge import start_push_consumer
            start_push_consumer()
        except Exception as e:
            logger.warning("Memory push consumer failed to start: %s", e)

        logger.info(f"Bot startup complete — {len(self.funds)} fund(s) active")
        return True

    async def _init_directional_funds(self, SolanaClient, DriftClient, live_trader):
        """Initialize directional dual-bot system (scalper + longterm)."""
        (
            PositionExecutor, ScalperProfitCycle, LongtermProfitManager,
            ProfitSkimManager, LendingVault, StockFundManager,
            ScalperBot, LongtermBot,
        ) = _import_directional_components()
        from funds.paper_portfolio import PaperPortfolio

        # ── Second Solana wallet for longterm bot ───────────────────────────
        self.solana_longterm = SolanaClient.from_env_key("SOLANA_PRIVATE_KEY_LONGTERM")
        if not self.solana_longterm.initialize():
            logger.warning("Longterm wallet not initialized — using primary wallet for both")
            self.solana_longterm = self.solana

        # ── Second Drift client for longterm bot ────────────────────────────
        # Only subscribe to sub-account 0 at startup — cell division creates more lazily.
        longterm_sub_ids = [0]
        self.drift_longterm = DriftClient(self.solana_longterm, sub_account_ids=longterm_sub_ids)
        if BOT_MODE in ("live", "dual") and self.solana_longterm.is_ready():
            # Retry with backoff — public RPC rate-limits back-to-back Drift inits
            for attempt in range(3):
                delay = 15 + attempt * 15  # 15s, 30s, 45s
                await asyncio.sleep(delay)
                drift_ok = await self.drift_longterm.initialize()
                if drift_ok:
                    break
                logger.warning("Longterm Drift init attempt %d/3 failed — retrying in %ds",
                               attempt + 1, 10 + (attempt + 1) * 10)
            else:
                logger.warning("Longterm Drift init failed after 3 attempts — leverage disabled for longterm")

        # ── Profit managers ─────────────────────────────────────────────────
        scalper_capital = float(os.getenv("SCALPER_STARTING_CAPITAL", "200"))

        # Legacy profit cycle (deactivated — code preserved in profit_cycle.py)
        # self._profit_cycle = ScalperProfitCycle(starting_capital=scalper_capital)
        # self._longterm_profit = LongtermProfitManager()

        # New: JitoSOL lending vault (receives 60% of win profits)
        self._lending_vault = LendingVault(
            jupiter_client=self.jupiter,
            drift_client=self.drift,  # Uses sub-account 2 (isolated from trading)
            mode=BOT_MODE,
        )

        # ── Load strategy configs ─────────────────────────────────────────────
        from engine.weights import load_strategy
        scalper_strategy = load_strategy("scalper")
        longterm_strategy = load_strategy("longterm")
        scalper_trail_cfg = scalper_strategy.get("trailing_tp", {})
        longterm_trail_cfg = longterm_strategy.get("trailing_tp", {})

        # ── Paper executors (always created) ──────────────────────────────────
        scalper_live_executor = None
        scalper_live_paper = None
        longterm_live_executor = None
        longterm_live_paper = None

        # ── Live executors (only for live/dual mode) ──────────────────────────
        if BOT_MODE in ("live", "dual"):
            live_scalper_capital = float(os.getenv("LIVE_SCALPER_CAPITAL", "50"))
            live_longterm_capital = float(os.getenv("LIVE_LONGTERM_CAPITAL", "50"))

            # Live capital trackers (PaperPortfolio used purely for balance tracking)
            scalper_live_paper = PaperPortfolio(
                "scalper", self.pm, starting_capital=live_scalper_capital, mode="live")
            longterm_live_paper = PaperPortfolio(
                "longterm", self.pm, starting_capital=live_longterm_capital, mode="live")

            scalper_live_executor = PositionExecutor(
                drift_client=self.drift,
                position_manager=self.pm,
                paper_portfolio=scalper_live_paper,
                fund="scalper",
                mode="live",
                trailing_tp_config=scalper_trail_cfg,
            )
            longterm_live_executor = PositionExecutor(
                drift_client=self.drift_longterm,
                position_manager=self.pm,
                paper_portfolio=longterm_live_paper,
                fund="longterm",
                mode="live",
                trailing_tp_config=longterm_trail_cfg,
            )

            self._scalper_executor_live = scalper_live_executor
            self._longterm_executor_live = longterm_live_executor

            # ── Deposit USDC into Drift accounts as collateral ──────────────
            # Cell 0 always uses sub-account 0 (the default for both wallets)
            deposit_pairs = [
                ("scalper", self.drift, self.solana, live_scalper_capital, 0),
                ("longterm", self.drift_longterm, self.solana_longterm, live_longterm_capital, 0),
            ]
            for idx, (label, drift, solana, cap, sub_id) in enumerate(deposit_pairs):
                if drift and drift.is_ready():
                    if idx > 0:
                        await asyncio.sleep(5)  # Avoid RPC rate limit between deposits
                    try:
                        wallet_usdc = await solana.get_usdc_balance()
                        if wallet_usdc >= 1.0:
                            deposit_amt = min(wallet_usdc, cap)
                            tx = await drift.deposit_usdc(deposit_amt, sub_account_id=sub_id)
                            if tx:
                                logger.info("[%s] Deposited $%.2f USDC into Drift sub=%d",
                                            label, deposit_amt, sub_id)
                            else:
                                logger.warning("[%s] Drift USDC deposit returned no tx", label)
                        else:
                            logger.info("[%s] Wallet USDC=$%.2f — skip deposit (already in Drift or empty)",
                                        label, wallet_usdc)
                    except Exception as e:
                        logger.warning("[%s] Drift deposit failed: %s", label, e)

            logger.info("Live executors initialized: scalper $%.2f, longterm $%.2f",
                        live_scalper_capital, live_longterm_capital)

        # ── Scalper bot ──────────────────────────────────────────────────────
        paper_mode = "paper" if BOT_MODE == "dual" else BOT_MODE
        self._scalper_bot = ScalperBot(
            position_manager=self.pm,
            executor=None,  # Set below after paper portfolio exists
            live_trader=live_trader,
            starting_capital=scalper_capital,
            live_executor=scalper_live_executor,
            live_paper=scalper_live_paper,
        )
        self._scalper_executor = PositionExecutor(
            drift_client=self.drift,
            position_manager=self.pm,
            paper_portfolio=self._scalper_bot.paper,
            fund="scalper",
            mode="paper",
            trailing_tp_config=scalper_trail_cfg,
        )
        self._scalper_bot._executor = self._scalper_executor

        # ── Longterm bot ──────────────────────────────────────────────────────
        longterm_capital = float(os.getenv("LONGTERM_STARTING_CAPITAL", "200"))
        self._longterm_bot = LongtermBot(
            position_manager=self.pm,
            executor=None,  # Set below
            live_trader=live_trader,
            starting_capital=longterm_capital,
            live_executor=longterm_live_executor,
            live_paper=longterm_live_paper,
        )
        self._longterm_executor = PositionExecutor(
            drift_client=self.drift_longterm,
            position_manager=self.pm,
            paper_portfolio=self._longterm_bot.paper,
            fund="longterm",
            mode="paper",
            trailing_tp_config=longterm_trail_cfg,
        )
        self._longterm_bot._executor = self._longterm_executor

        # ── Cell Division (R14: automatic capital splitting) ──────────────
        if CELL_DIVISION_ENABLED:
            from funds.cell_manager import FundCellManager

            scalper_div_threshold = float(os.getenv("SCALPER_DIVISION_THRESHOLD", "250"))
            longterm_div_threshold = float(os.getenv("LONGTERM_DIVISION_THRESHOLD", "250"))
            scalper_max_cells = int(os.getenv("SCALPER_MAX_CELLS", "4"))
            longterm_max_cells = int(os.getenv("LONGTERM_MAX_CELLS", "4"))

            # Scalper cells: [0, 1, 3, 4] — skip sub-account 2 (lending vault)
            scalper_cell_subs = [i for i in range(scalper_max_cells + 1) if i != 2][:scalper_max_cells]
            self._scalper_cell_mgr = FundCellManager(
                fund="scalper",
                drift_client=self.drift,
                position_manager=self.pm,
                trailing_tp_config=scalper_trail_cfg,
                mode=BOT_MODE,
                starting_capital=scalper_capital,
                division_threshold=scalper_div_threshold,
                max_cells=scalper_max_cells,
                cell_sub_accounts=scalper_cell_subs,
                live_drift_client=self.drift if BOT_MODE in ("live", "dual") else None,
                live_starting_capital=float(os.getenv("LIVE_SCALPER_CAPITAL", "50")),
            )
            # Longterm cells: [0, 1, 2, 3] — no reserved sub-accounts
            longterm_cell_subs = list(range(longterm_max_cells))
            self._longterm_cell_mgr = FundCellManager(
                fund="longterm",
                drift_client=self.drift_longterm,
                position_manager=self.pm,
                trailing_tp_config=longterm_trail_cfg,
                mode=BOT_MODE,
                starting_capital=longterm_capital,
                division_threshold=longterm_div_threshold,
                max_cells=longterm_max_cells,
                cell_sub_accounts=longterm_cell_subs,
                live_drift_client=self.drift_longterm if BOT_MODE in ("live", "dual") else None,
                live_starting_capital=float(os.getenv("LIVE_LONGTERM_CAPITAL", "50")),
            )
            self._scalper_bot._cell_manager = self._scalper_cell_mgr
            self._longterm_bot._cell_manager = self._longterm_cell_mgr

            logger.info("Cell division ENABLED: scalper (threshold=$%.0f, max=%d), "
                        "longterm (threshold=$%.0f, max=%d)",
                        scalper_div_threshold, scalper_max_cells,
                        longterm_div_threshold, longterm_max_cells)

        # ── Stock Fund Manager ──────────────────────────────────────────────
        self._stock_fund = StockFundManager(
            jupiter_client=self.jupiter,
            tax_tracker=self.tax,
            mode=BOT_MODE,
        )

        # ── Profit Skim Manager (CHAMPION_NOTRAIL: 10% per win, R6 tested) ─
        # Scalper skims → withdraw USDC from Drift → wallet
        # Longterm skims → stock fund (MSTRx / TESLAx)
        self._profit_reset = ProfitSkimManager(
            stock_fund=self._stock_fund,
            drift_client_scalper=self.drift if BOT_MODE in ("live", "dual") else None,
            drift_client_longterm=self.drift_longterm if BOT_MODE in ("live", "dual") else None,
        )

        self.funds.append(self._scalper_bot)
        self.funds.append(self._longterm_bot)

        logger.info("Directional system initialized: scalper (20x) + longterm (20x)")
        logger.info("  Profit reset: per-win extraction → lending vault + fund injection")
        logger.info("  Paper: scalper $%.2f | longterm $%.2f", scalper_capital, longterm_capital)
        if BOT_MODE in ("live", "dual"):
            logger.info("  Live:  scalper $%.2f | longterm $%.2f",
                        float(os.getenv("LIVE_SCALPER_CAPITAL", "50")),
                        float(os.getenv("LIVE_LONGTERM_CAPITAL", "50")))
        return True

    # ─── Main loop ────────────────────────────────────────────────────────────

    async def run(self):
        """Start all concurrent loops and block until shutdown."""
        if not await self.startup():
            logger.critical("Startup failed — exiting")
            return

        self.running = True

        tasks = []

        for fund in self.funds:
            tasks.append(asyncio.create_task(self._fund_loop(fund)))

        # Daily allocation + yield at midnight UTC (legacy funds)
        if ACTIVE_FUNDS != "hedge":
            tasks.append(asyncio.create_task(self._daily_loop()))

        # Hedge-mode specific loops
        if ACTIVE_FUNDS == "hedge":
            tasks.append(asyncio.create_task(self._profit_reset_loop()))
            tasks.append(asyncio.create_task(self._lending_vault_loop()))
            tasks.append(asyncio.create_task(self._fee_reserve_loop()))
            if self._stock_fund:
                tasks.append(asyncio.create_task(self._stock_fund_loop()))
            if self._scalper_cell_mgr or self._longterm_cell_mgr:
                tasks.append(asyncio.create_task(self._cell_division_loop()))

        # Live learning loop (refreshes from memory every 2h)
        tasks.append(asyncio.create_task(self._learning_loop()))

        # Prediction evaluation loop (evaluates predictions every 20 min)
        tasks.append(asyncio.create_task(self._prediction_eval_loop()))

        # Heartbeat logger
        tasks.append(asyncio.create_task(self._heartbeat_loop()))

        logger.info("All loops started — bot is running. Press Ctrl+C to stop.")

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            pass
        finally:
            await self.shutdown()

    # ─── Dashboard ────────────────────────────────────────────────────────────

    def _start_dashboard(self):
        """Launch FastAPI dashboard in a daemon thread on port 8080."""
        dashboard_port = int(os.getenv("DASHBOARD_PORT", "8080"))
        try:
            import uvicorn
            from dashboard.api_server import app, inject_state

            fund_map = {getattr(f, "fund_name", f"fund_{i}"): f
                        for i, f in enumerate(self.funds)}
            inject_state(
                position_manager=self.pm,
                funds=fund_map,
                solana=self.solana,
                tax_tracker=self.tax,
                profit_allocator=self.allocator,
                scalper_executor=self._scalper_executor,
                longterm_executor=self._longterm_executor,
                scalper_executor_live=self._scalper_executor_live,
                longterm_executor_live=self._longterm_executor_live,
                profit_cycle=self._profit_cycle,
                longterm_profit=self._longterm_profit,
                stock_fund=self._stock_fund,
                drift_client=self.drift,
                drift_client_longterm=self.drift_longterm,
                profit_reset=self._profit_reset,
                lending_vault=self._lending_vault,
                scalper_cell_mgr=self._scalper_cell_mgr,
                longterm_cell_mgr=self._longterm_cell_mgr,
            )

            config = uvicorn.Config(
                app,
                host="0.0.0.0",
                port=dashboard_port,
                log_level="warning",
                loop="none",
            )
            server = uvicorn.Server(config)

            def _run():
                import asyncio as _asyncio
                _asyncio.run(server.serve())

            thread = threading.Thread(target=_run, daemon=True, name="dashboard")
            thread.start()
            logger.info(f"Dashboard API running on port {dashboard_port}")
        except ImportError:
            logger.warning("uvicorn/fastapi not installed — dashboard disabled")
        except Exception as e:
            logger.warning(f"Dashboard failed to start: {e}")

    # ─── Fund tick loop ───────────────────────────────────────────────────────

    def _is_degraded(self) -> bool:
        """Check if watchdog has flagged degraded mode (connectivity failure)."""
        flag_path = Path(__file__).resolve().parent.parent / "logs" / "degraded_mode.flag"
        return flag_path.exists()

    async def _fund_loop(self, fund):
        """Run a single fund's tick at its check interval."""
        fund_name = getattr(fund, "fund_name", "unknown")
        check_interval = getattr(fund, "position_check_interval_seconds", 300)
        logger.info(f"[{fund_name}] Loop started — tick every {check_interval}s")

        while self.running:
            try:
                if self._is_degraded():
                    # DEGRADED MODE: skip new position opening, allow closes only
                    logger.warning(f"[{fund_name}] DEGRADED MODE — skipping tick (close-only)")
                    # Still update dashboard so the UI shows degraded status
                    self._update_dashboard_state(fund, fund_name)
                else:
                    result = await fund.run_once()
                    # Push signal + indicator data into dashboard state
                    self._update_dashboard_state(fund, fund_name)
            except Exception as e:
                logger.error(f"[{fund_name}] Uncaught error in run_once(): {e}", exc_info=True)
            await asyncio.sleep(check_interval)

    def _update_dashboard_state(self, fund, fund_name: str):
        """Push latest signal + indicator data into the dashboard _state dict."""
        try:
            from dashboard.api_server import _state

            # Push latest signal
            sig = getattr(fund, "_last_signal", None)
            if sig is not None:
                _state["last_signals"][fund_name] = {
                    "fund": fund_name,
                    "action": sig.action,
                    "direction": getattr(sig, "direction", None),
                    "signal_label": sig.signal_label,
                    "composite_score": sig.composite_score,
                    "composite_confidence": getattr(sig, "composite_confidence", None),
                    "entry_price": getattr(sig, "entry_price", None),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }

            # Push latest indicator contributions
            comp = getattr(fund, "_last_composite", None)
            if comp is not None:
                contributions = {}
                for c in getattr(comp, "contributions", []):
                    contributions[c.name] = {
                        "score": c.raw_score,
                        "confidence": c.confidence,
                        "weight": c.weight,
                        "effective_weight": c.effective_weight,
                        "weighted_contribution": c.weighted_contribution,
                    }
                _state["last_indicators"][fund_name] = {
                    "composite_score": comp.composite_score,
                    "composite_confidence": comp.composite_confidence,
                    "indicators": contributions,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
        except Exception as e:
            logger.debug("Failed to update dashboard state: %s", e)

    # ─── Profit reset loop (hedge mode) ──────────────────────────────────────

    async def _profit_reset_loop(self):
        """Consume PnL events every 60s, skim 10% of wins (R6 tested strategy).

        Paper: virtual balance adjustment + lending vault tracking.
        Live: same + actual USDC withdrawal from Drift → wallet.
        """
        if not self._profit_reset:
            return

        while self.running:
            try:
                if self._scalper_cell_mgr or self._longterm_cell_mgr:
                    # Cell division mode: consume from all cells
                    for mgr, fund in [
                        (self._scalper_cell_mgr, "scalper"),
                        (self._longterm_cell_mgr, "longterm"),
                    ]:
                        if not mgr:
                            continue
                        for cell, evt in mgr.consume_all_pnl_events():
                            if evt["pnl_usd"] == 0:
                                continue
                            mode = evt.get("mode", "paper")
                            if mode == "live":
                                await self._profit_reset.process_live_pnl(
                                    evt, cell.live_paper, fund)
                            else:
                                self._profit_reset.process_pnl(
                                    evt, cell.paper, fund)
                else:
                    # Legacy single-executor mode
                    # Consume scalper PnL events — paper
                    if self._scalper_executor:
                        for evt in self._scalper_executor.consume_pnl_events():
                            if evt["pnl_usd"] != 0:
                                self._profit_reset.process_pnl(
                                    evt, self._scalper_bot.paper, "scalper")

                    # Consume scalper PnL events — live (withdraws USDC from Drift)
                    if self._scalper_executor_live:
                        for evt in self._scalper_executor_live.consume_pnl_events():
                            if evt["pnl_usd"] != 0:
                                await self._profit_reset.process_live_pnl(
                                    evt, self._scalper_bot._live_paper, "scalper")

                    # Consume longterm PnL events — paper
                    if self._longterm_executor:
                        for evt in self._longterm_executor.consume_pnl_events():
                            if evt["pnl_usd"] != 0:
                                self._profit_reset.process_pnl(
                                    evt, self._longterm_bot.paper, "longterm")

                    # Consume longterm PnL events — live (withdraws USDC from Drift)
                    if self._longterm_executor_live:
                        for evt in self._longterm_executor_live.consume_pnl_events():
                            if evt["pnl_usd"] != 0:
                                await self._profit_reset.process_live_pnl(
                                    evt, self._longterm_bot._live_paper, "longterm")

            except Exception as e:
                logger.error("[ProfitSkim] Error: %s", e, exc_info=True)

            await asyncio.sleep(60)

    # ─── Cell division loop (R14) ────────────────────────────────────────────

    async def _cell_division_loop(self):
        """Check for cell division eligibility every 5 minutes."""
        logger.info("[CellDivision] Loop started — check every 5 min")
        while self.running:
            await asyncio.sleep(300)
            try:
                for mgr, label in [
                    (self._scalper_cell_mgr, "scalper"),
                    (self._longterm_cell_mgr, "longterm"),
                ]:
                    if not mgr:
                        continue
                    new_cell = await mgr.check_division()
                    if new_cell:
                        logger.info("[CellDivision|%s] New cell %d created (sub_account=%d, gen=%d)",
                                    label, new_cell.cell_id, new_cell.sub_account_id,
                                    new_cell.generation)
            except Exception as e:
                logger.error("[CellDivision] Error: %s", e, exc_info=True)

    # ─── Lending vault loop (hedge mode) ──────────────────────────────────────

    async def _lending_vault_loop(self):
        """Deploy pending USDC, monitor health, accrue daily yield."""
        if not self._lending_vault:
            return

        logger.info("[LendingVault] Loop started — check every 60s")

        while self.running:
            try:
                # Deploy pending USDC if above threshold
                deploy_result = await self._lending_vault.deploy_pending()
                if deploy_result:
                    logger.info("[LendingVault] Deployed: %s", deploy_result)

                # Health monitoring
                health_result = await self._lending_vault.check_health()
                if health_result and health_result.get("action"):
                    logger.warning("[LendingVault] Health action: %s", health_result)

                # Daily yield accrual (date-guarded inside)
                sol_price = await self._fetch_sol_price()
                self._lending_vault.accrue_daily_yield(sol_price)

            except Exception as e:
                logger.error("[LendingVault] Loop error: %s", e, exc_info=True)

            await asyncio.sleep(60)

    # ─── Fee reserve loop (hedge mode) ────────────────────────────────────────

    async def _fee_reserve_loop(self):
        """Check SOL balance hourly, warn if below reserve threshold."""
        while self.running:
            await asyncio.sleep(3600)
            try:
                if self.solana and self.solana.is_ready():
                    sol_bal = await self.solana.get_sol_balance()
                    if sol_bal < 0.05:
                        logger.warning(
                            "[FeeReserve] SOL balance LOW: %.4f SOL (threshold: 0.05)",
                            sol_bal)
                    else:
                        logger.debug("[FeeReserve] SOL balance OK: %.4f SOL", sol_bal)
            except Exception as e:
                logger.error("[FeeReserve] Error checking balance: %s", e)

    # ─── Daily loop: allocation + yield (legacy mode) ─────────────────────────

    async def _daily_loop(self):
        """
        At midnight UTC:
          1. Profit allocation: split realized P&L 60/40 (reserve/reinvest)
          2. Long fund yield: accrue JupSOL / Drift vault daily interest
        """
        last_run_date: str = ""

        while self.running:
            now = datetime.now(timezone.utc)
            today = now.strftime("%Y-%m-%d")

            # Trigger in the first minute of midnight UTC
            if now.hour == 0 and now.minute == 0 and today != last_run_date:
                logger.info("[Daily] Midnight UTC — running allocation + yield")

                # 1. Profit allocation
                try:
                    net_pnl = self.pm.total_pnl(mode="paper") if BOT_MODE == "paper" \
                        else self.pm.total_pnl(mode="live")
                    # Use only P&L since last allocation
                    prev_allocated = self.allocator.total_reinvested() + self.allocator.usdc_reserve
                    incremental_pnl = max(0.0, net_pnl - prev_allocated)
                    result = self.allocator.run_daily_allocation(
                        incremental_pnl,
                        notes=f"Daily allocation {today}",
                    )
                    logger.info("[Daily] Allocation: reserve=%.2f reinvest=%.2f",
                                result["reserve_added_usd"], result["reinvest_usd"])
                except Exception as e:
                    logger.error("[Daily] Allocation error: %s", e, exc_info=True)

                # 2. Long fund yield
                if self._long_fund is not None:
                    try:
                        sol_price = await self._fetch_sol_price()
                        yield_usd = self._long_fund.accrue_daily_yield(sol_price)
                        logger.info("[Daily] Long fund yield: +$%.4f", yield_usd)
                    except Exception as e:
                        logger.error("[Daily] Yield accrual error: %s", e, exc_info=True)

                last_run_date = today

            # Check every 30 seconds for the midnight trigger
            await asyncio.sleep(30)

    # ─── Stock Fund loop (hedge mode) ──────────────────────────────────────

    async def _stock_fund_loop(self):
        """Check stock fund signals every STOCK_FUND_CHECK_INTERVAL_SEC (default 4h)."""
        interval = int(os.getenv("STOCK_FUND_CHECK_INTERVAL_SEC", "14400"))
        logger.info("[StockFund] Loop started — tick every %ds", interval)

        while self.running:
            try:
                # 1. Consume staged funds from LongtermProfitManager (legacy path)
                # New path: ProfitResetManager routes directly to stock_fund.consume_staged_funds()
                if self._longterm_profit:
                    consumed = self._longterm_profit.consume_stock_fund()
                    if consumed > 0:
                        self._stock_fund.consume_staged_funds(consumed)

                # 2. Fetch BTC price for MSTRx evaluation
                btc_price = await self._fetch_btc_price()

                # 3. Evaluate signals and trade
                result = self._stock_fund.check_signals_and_trade(btc_price)
                logger.info("[StockFund] Check complete: %s", result)

                # 4. Accrue idle yield (daily, date-guarded inside)
                self._stock_fund.accrue_idle_yield()

            except Exception as e:
                logger.error("[StockFund] Loop error: %s", e, exc_info=True)

            await asyncio.sleep(interval)

    async def _fetch_btc_price(self) -> float:
        """Fetch BTC/USD price from Binance (already used for hedge pairs)."""
        try:
            import aiohttp
            url = "https://api.binance.com/api/v3/ticker/price"
            params = {"symbol": "BTCUSDT"}
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params,
                                       timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return float(data["price"])
        except Exception as e:
            logger.error("[StockFund] Failed to fetch BTC price: %s", e)
        return 60000.0  # Safe fallback

    # ─── Heartbeat ────────────────────────────────────────────────────────────

    async def _heartbeat_loop(self):
        """Log a liveness heartbeat every 10 minutes."""
        while self.running:
            await asyncio.sleep(600)
            open_positions = self.pm.get_open_positions() if self.pm else []
            reserve = self.allocator.usdc_reserve if self.allocator else 0.0

            # Include position counts in heartbeat
            pos_info = ""
            if self._scalper_executor:
                paper_info = (
                    f" | paper: s={self._scalper_executor.active_count()}"
                    f" l={self._longterm_executor.active_count() if self._longterm_executor else 0}"
                )
                live_info = ""
                if self._scalper_executor_live:
                    live_info = (
                        f" | live: s={self._scalper_executor_live.active_count()}"
                        f" l={self._longterm_executor_live.active_count() if self._longterm_executor_live else 0}"
                    )
                pos_info = paper_info + live_info

            logger.info(
                "[Heartbeat] %s UTC | mode: %s | open positions: %d | USDC reserve: $%.2f%s",
                datetime.now(timezone.utc).isoformat(), BOT_MODE,
                len(open_positions), reserve, pos_info,
            )

    # ─── Live learning loop ──────────────────────────────────────────────────

    async def _learning_loop(self):
        """Refresh trading lessons from Memory Cortex every 2 hours.

        Runs in-process so the live bot picks up lessons without restart.
        First refresh after 5 minutes (let indicators warm up), then every 2h.
        Uses asyncio.to_thread() to avoid blocking the event loop.
        """
        await asyncio.sleep(300)  # Wait 5 min for startup
        while self.running:
            try:
                from engine.live_learner import async_refresh_from_memory
                result = await async_refresh_from_memory()
                if result.get("error"):
                    logger.warning("[Learning] Refresh error: %s", result["error"])
                elif not result.get("skipped"):
                    logger.info("[Learning] Refreshed — lessons=%s outcomes=%s adj=%s",
                                result.get("lessons_found", 0),
                                result.get("outcomes_found", 0),
                                result.get("adjustments_made", 0))
            except Exception as e:
                logger.warning("[Learning] Loop error: %s", e)
            await asyncio.sleep(7200)  # 2 hours

    # ─── Prediction evaluation loop ────────────────────────────────────────────

    async def _prediction_eval_loop(self):
        """Evaluate predictions vs actual prices every 20 min.

        Aligned with the living brain's learning cycles:
        - Every 20 min: evaluate pending predictions, push stats to dashboard
        - Daily: publish learning rate insight to Memory Cortex
        """
        await asyncio.sleep(120)  # 2-min startup delay
        interval = 1200  # 20 minutes

        while self.running:
            try:
                from engine.prediction_logger import get_logger as _get_pred_logger
                pred_logger = _get_pred_logger()

                # Fetch current SOL price for comparison
                sol_price = await self._fetch_sol_price()
                if sol_price:
                    evaluated = pred_logger.evaluate_pending(sol_price)
                    if evaluated > 0:
                        logger.info("[PredictionEval] Evaluated %d predictions", evaluated)

                # Always push stats to dashboard (even without price)
                stats = pred_logger.compute_stats()
                from dashboard.api_server import _state
                _state["prediction_stats"] = stats

                # Daily learning rate insight to Memory Cortex
                if sol_price:
                    pred_logger.maybe_publish_daily_insight()

            except Exception as e:
                logger.warning("[PredictionEval] Error: %s", e)

            await asyncio.sleep(interval)

    # ─── Helpers ──────────────────────────────────────────────────────────────

    async def _fetch_sol_price(self) -> float:
        try:
            import aiohttp
            url = "https://api.coingecko.com/api/v3/simple/price"
            params = {"ids": "solana", "vs_currencies": "usd"}
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params,
                                       timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return float(data["solana"]["usd"])
        except Exception as e:
            logger.error(f"Failed to fetch SOL price: {e}")
        return 150.0

    # ─── Shutdown ─────────────────────────────────────────────────────────────

    async def shutdown(self):
        logger.info("Shutting down bot...")
        self.running = False
        try:
            if self.drift:
                await self.drift.close()
            if self.drift_longterm and self.drift_longterm != self.drift:
                await self.drift_longterm.close()
            if self.solana:
                await self.solana.close()
            if self.solana_longterm and self.solana_longterm != self.solana:
                await self.solana_longterm.close()
        except Exception as e:
            logger.error(f"Error during shutdown: {e}")
        logger.info("Bot stopped cleanly.")


# ── Entry point ───────────────────────────────────────────────────────────────

async def main():
    scheduler = BotScheduler()
    try:
        await scheduler.run()
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received — stopping bot")
        scheduler.running = False


if __name__ == "__main__":
    asyncio.run(main())
