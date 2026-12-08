"""
Base Fund
Shared run-loop logic for both short-term and long-term funds.
Each fund subclass defines its signal interval and strategy name.

Run loop:
  1. Fetch current SOL price
  2. Update trailing stop-losses for all open positions
  3. Check all open positions (SL/TP/expiry)
  4. If signal interval elapsed → run composite scorer → generate signal
  5. If signal is actionable → attempt tier-capped Kelly-sized entry
  6. Log everything

Position sizing:
  Uses half-Kelly criterion. Win rate bootstrapped from live paper data;
  falls back to backtest baseline (53.5%) until 10+ paper trades are recorded.
  Hard cap: 20% of current fund capital per position.

Capital allocation:
  Both funds draw from the shared PositionManager.
  Max simultaneous risk is capped at MAX_PORTFOLIO_RISK_PCT of fund capital.
"""

import os
import asyncio
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Optional

import aiohttp
from dotenv import load_dotenv

from engine.composite_score import run_all_indicators, CompositeResult
from engine.signal_generator import generate_signal, TradingSignal
from funds.position_manager import PositionManager, Position
from funds.paper_portfolio import PaperPortfolio

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

logger = logging.getLogger(__name__)

BOT_MODE = os.getenv("BOT_MODE", "paper").lower()
CAPITAL_BASELINE = float(os.getenv("CAPITAL_BASELINE_USD", "200"))
MAX_PORTFOLIO_RISK_PCT = float(os.getenv("MAX_PORTFOLIO_RISK_PCT", "0.50"))
BACKTEST_WIN_RATE = 0.535   # R7 short fund baseline; used until live data accumulates
MIN_KELLY_USD = 5.0         # Below this, skip the trade
KELLY_MIN_TRADES = 10       # Use live win rate only after this many paper trades


# ── Global Drift client ref (set by scheduler on init) ──────────────────────
_drift_client = None
_price_source_counts = {"drift_oracle": 0, "jupiter": 0, "coingecko": 0, "failed": 0}


def set_drift_client(client):
    """Called by scheduler to provide Drift client for oracle pricing."""
    global _drift_client
    _drift_client = client


def get_price_source_stats() -> dict:
    """Return price source usage counts for monitoring."""
    return dict(_price_source_counts)


async def _fetch_drift_oracle_price() -> Optional[float]:
    """Primary: Drift Pyth oracle — same price the exchange uses."""
    if _drift_client is None:
        return None
    try:
        price = await _drift_client.get_oracle_price()
        if price and price > 0:
            return price
    except Exception as e:
        logger.debug(f"Drift oracle price failed: {e}")
    return None


async def _fetch_jupiter_price() -> Optional[float]:
    """Fallback: Jupiter quote API — real-time swap pricing."""
    # SOL mint, USDC mint, 1 SOL in lamports
    url = "https://quote-api.jup.ag/v6/quote"
    params = {
        "inputMint": "So11111111111111111111111111111111111111112",
        "outputMint": "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
        "amount": "1000000000",  # 1 SOL = 1e9 lamports
        "slippageBps": "50",
    }
    try:
        async with aiohttp.ClientSession() as s:
            async with s.get(url, params=params,
                             timeout=aiohttp.ClientTimeout(total=5)) as r:
                if r.status == 200:
                    data = await r.json()
                    out_amount = int(data.get("outAmount", 0))
                    if out_amount > 0:
                        return out_amount / 1e6  # USDC has 6 decimals
    except Exception as e:
        logger.debug(f"Jupiter price failed: {e}")
    return None


async def _fetch_coingecko_price() -> Optional[float]:
    """Last resort: CoinGecko free tier (~5-15s latency)."""
    url = "https://api.coingecko.com/api/v3/simple/price"
    params = {"ids": "solana", "vs_currencies": "usd"}
    try:
        async with aiohttp.ClientSession() as s:
            async with s.get(url, params=params,
                             timeout=aiohttp.ClientTimeout(total=10)) as r:
                if r.status == 200:
                    data = await r.json()
                    return float(data["solana"]["usd"])
    except Exception as e:
        logger.debug(f"CoinGecko price failed: {e}")
    return None


async def fetch_sol_price() -> Optional[float]:
    """Tiered price feed: Drift oracle → Jupiter quote → CoinGecko."""
    import time

    t0 = time.monotonic()

    # Try Drift oracle first (sub-second, same price exchange uses)
    price = await _fetch_drift_oracle_price()
    if price:
        ms = (time.monotonic() - t0) * 1000
        _price_source_counts["drift_oracle"] += 1
        logger.debug(f"SOL price ${price:.2f} (drift_oracle, {ms:.0f}ms)")
        return price

    # Try Jupiter quote (real-time swap pricing)
    price = await _fetch_jupiter_price()
    if price:
        ms = (time.monotonic() - t0) * 1000
        _price_source_counts["jupiter"] += 1
        logger.info(f"SOL price ${price:.2f} (jupiter, {ms:.0f}ms) — drift oracle unavailable")
        return price

    # Last resort: CoinGecko
    price = await _fetch_coingecko_price()
    if price:
        ms = (time.monotonic() - t0) * 1000
        _price_source_counts["coingecko"] += 1
        logger.warning(f"SOL price ${price:.2f} (coingecko, {ms:.0f}ms) — drift+jupiter unavailable")
        return price

    _price_source_counts["failed"] += 1
    logger.error("All price feeds failed (drift, jupiter, coingecko)")
    return None


class BaseFund(ABC):
    """
    Abstract base for all fund types (legacy short/long + new scalper/longterm).
    Hedge-mode subclasses override run_once() entirely.
    """

    def __init__(self, position_manager: PositionManager, live_trader=None):
        self.pm = position_manager
        self.live_trader = live_trader
        self.paper = PaperPortfolio(self.fund_name, position_manager)
        self.mode = BOT_MODE
        self._last_signal_time: Optional[datetime] = None
        self._last_composite: Optional[CompositeResult] = None
        self._last_signal: Optional[TradingSignal] = None

    @property
    @abstractmethod
    def fund_name(self) -> str:
        """'short' or 'long'"""

    @property
    @abstractmethod
    def signal_interval_seconds(self) -> int:
        """How often to recalculate the composite signal."""

    @property
    @abstractmethod
    def position_check_interval_seconds(self) -> int:
        """How often to check open positions for SL/TP."""

    # ─── Run loop ─────────────────────────────────────────────────────────────

    async def run_once(self) -> dict:
        """
        Execute one full tick of the fund.
        Returns event dict for logging/dashboard.
        """
        events = {
            "fund": self.fund_name,
            "timestamp": datetime.utcnow().isoformat(),
            "mode": self.mode,
            "price": None,
            "position_events": [],
            "signal": None,
            "action": None,
        }

        current_price = await fetch_sol_price()
        events["price"] = current_price

        if current_price is None:
            logger.warning(f"[{self.fund_name}] Could not fetch SOL price — skipping tick")
            return events

        # ── Step 1: Update trailing stop-losses ───────────────────────────────
        self._update_trailing_sl(current_price)

        # ── Step 2: Check open positions (SL / TP / expiry) ──────────────────
        position_events = self.paper.check_positions(current_price)
        events["position_events"] = position_events

        if self.mode == "live" and self.live_trader:
            await self._check_live_positions(current_price)

        # ── Step 2b: Trigger adaptive parameter learning ──────────────────
        if position_events:
            self._trigger_adaptive_learning()

        # ── Step 3: Should we generate a new signal? ──────────────────────────
        if not self._should_run_signal():
            logger.debug(f"[{self.fund_name}] Signal interval not elapsed — skipping")
            return events

        # ── Step 4: Run composite scorer ──────────────────────────────────────
        logger.info(f"[{self.fund_name}] Running composite scorer...")
        composite = await run_all_indicators(fund=self.fund_name)
        self._last_composite = composite
        self._last_signal_time = datetime.utcnow()

        # ── Step 5: Generate trading signal ───────────────────────────────────
        signal = generate_signal(composite, current_price)
        self._last_signal = signal
        events["signal"] = signal.signal_label

        # ── Step 6: Execute signal ────────────────────────────────────────────
        if signal.action != "HOLD":
            events["action"] = signal.action
            if self.mode == "paper":
                pos = self._try_open_position(signal, current_price)
                if pos:
                    logger.info(f"[{self.fund_name}|PAPER] Opened {pos.id} tier={pos.tier}")
            elif self.mode == "live" and self.live_trader:
                await self._execute_live_signal(signal, current_price)
        else:
            logger.info(f"[{self.fund_name}] HOLD — no trade this tick")

        return events

    def _should_run_signal(self) -> bool:
        if self._last_signal_time is None:
            return True
        elapsed = (datetime.utcnow() - self._last_signal_time).total_seconds()
        return elapsed >= self.signal_interval_seconds

    # ─── Kelly-sized, tier-capped position entry ──────────────────────────────

    def _try_open_position(self, signal: TradingSignal,
                           current_price: float) -> Optional[Position]:
        """
        Attempt to open a position applying tier caps and Kelly sizing.

        For the long fund (no tier), uses signal's pre-computed size.
        For the short fund, determines tier, applies concurrent cap,
        computes Kelly size, and sets tier-specific SL/TP.

        Uses ADAPTIVE tier parameters (hold time, concurrent limits)
        learned from trade outcomes.
        """
        from funds.position_tier import kelly_size, get_adaptive_tiers

        tier = getattr(signal, "tier", None)

        if tier is None:
            # Long fund: use signal's size as-is (strategy JSON governs SL/TP)
            return self.paper.execute_signal(signal, current_price, tier_name="")

        # Get adaptive tiers (with learned hold times and concurrent limits)
        adaptive_tiers = get_adaptive_tiers(self.fund_name)

        # Map signal's tier to the adaptive version
        adaptive_tier = next((t for t in adaptive_tiers if t.name == tier.name), tier)

        # ── Tier cap check ────────────────────────────────────────────────────
        open_positions = self.pm.get_open_positions(fund=self.fund_name, mode="paper")
        open_tier_names = [p.tier for p in open_positions]

        effective_tier = adaptive_tier
        if open_tier_names.count(adaptive_tier.name) >= adaptive_tier.max_concurrent:
            # Tier at capacity — try fallback to lower-priority tier
            logger.debug("[%s] %s tier at capacity (%d/%d) — trying lower tier",
                         self.fund_name, adaptive_tier.name,
                         open_tier_names.count(adaptive_tier.name),
                         adaptive_tier.max_concurrent)
            effective_tier = None
            for fallback in adaptive_tiers:  # SWING → INTRADAY → SCALP
                if (fallback.name != adaptive_tier.name
                        and signal.composite_confidence >= fallback.min_confidence
                        and open_tier_names.count(fallback.name) < fallback.max_concurrent):
                    effective_tier = fallback
                    break
            if effective_tier is None:
                logger.info("[%s] All eligible tiers at capacity — skipping", self.fund_name)
                return None

        # ── Portfolio risk cap ────────────────────────────────────────────────
        available_capital = self.paper.virtual_balance
        at_risk = self.pm.capital_at_risk(fund=self.fund_name, mode="paper")
        total_capital = available_capital + at_risk
        if total_capital > 0 and at_risk / total_capital >= MAX_PORTFOLIO_RISK_PCT:
            logger.info("[%s] Max portfolio risk %.0f%% reached — not opening",
                        self.fund_name, MAX_PORTFOLIO_RISK_PCT * 100)
            return None

        # ── Kelly sizing ──────────────────────────────────────────────────────
        win_rate = self._live_win_rate()
        bankroll = self.paper.virtual_balance
        position_usd = kelly_size(win_rate, effective_tier, bankroll)

        # ── Session filter (SCALP only) ───────────────────────────────────────
        if effective_tier.name == "scalp":
            from funds.session_filter import scalp_kelly_multiplier, get_session
            session = get_session()
            multiplier = scalp_kelly_multiplier()
            if multiplier == 0.0:
                logger.info("[%s] Scalp blocked — session=%s (dead zone / low volume)",
                            self.fund_name, session)
                return None
            if multiplier < 1.0:
                logger.info("[%s] Scalp session=%s Kelly x%.2f ($%.2f -> $%.2f)",
                            self.fund_name, session, multiplier,
                            position_usd, position_usd * multiplier)
                position_usd *= multiplier

        if position_usd < MIN_KELLY_USD:
            logger.debug("[%s] Kelly size $%.2f below minimum — skipping",
                         self.fund_name, position_usd)
            return None

        # ── Override signal SL / TP / hold time with tier params ─────────────
        signal.position_size_usd = round(position_usd, 2)
        signal.tier = effective_tier
        if current_price and current_price > 0:
            if signal.direction == "long":
                signal.stop_loss_price = round(
                    current_price * (1 - effective_tier.sl_pct / 100), 6)
                signal.take_profit_price = round(
                    current_price * (1 + effective_tier.tp_pct / 100), 6)
            else:
                signal.stop_loss_price = round(
                    current_price * (1 + effective_tier.sl_pct / 100), 6)
                signal.take_profit_price = round(
                    current_price * (1 - effective_tier.tp_pct / 100), 6)
            signal.take_profit_2_price = None
        signal.valid_until = datetime.utcnow() + timedelta(
            minutes=effective_tier.max_hold_minutes)

        return self.paper.execute_signal(
            signal, current_price, tier_name=effective_tier.name)

    def _live_win_rate(self) -> float:
        """Return live paper win rate if enough trades; else backtest baseline."""
        from funds.position_manager import Position
        closed = [
            p for p in self.pm.get_all_positions(fund=self.fund_name)
            if p.status == "closed" and p.mode == "paper" and p.pnl_usd is not None
        ]
        if len(closed) >= KELLY_MIN_TRADES:
            wins = sum(1 for p in closed if p.pnl_usd > 0)
            return wins / len(closed)
        return BACKTEST_WIN_RATE

    # ─── Adaptive parameter learning ────────────────────────────────────────────

    def _trigger_adaptive_learning(self):
        """
        Trigger adaptive parameter learning after positions close.
        Runs at most once per hour (throttled inside the manager).
        """
        try:
            from engine.adaptive_params import get_adaptive_manager
            manager = get_adaptive_manager()
            if not manager.should_adapt():
                return

            all_positions = self.pm.get_all_positions(fund=self.fund_name)
            closed = [p for p in all_positions if p.status == "closed"]
            if manager.adapt(self.fund_name, closed):
                logger.info("[%s] Adaptive parameters updated", self.fund_name)
        except Exception as e:
            logger.debug("[%s] Adaptive learning unavailable: %s", self.fund_name, e)

    # ─── Trailing stop-loss ────────────────────────────────────────────────────

    def _update_trailing_sl(self, current_price: float) -> None:
        """
        Advance the trailing stop-loss for each open tiered position.

        Once the position's unrealised gain passes `trail_trigger_pct`,
        the SL is ratcheted up (long) or down (short) to lock in profits.
        """
        from funds.position_tier import get_adaptive_tiers
        adaptive_tiers = get_adaptive_tiers(self.fund_name)
        open_pos = self.pm.get_open_positions(fund=self.fund_name, mode="paper")
        updated = False
        for pos in open_pos:
            if not pos.tier:
                continue
            tier_def = next((t for t in adaptive_tiers if t.name == pos.tier), None)
            if tier_def is None:
                continue

            trigger_pct = tier_def.trail_trigger_pct / 100
            sl_pct = tier_def.sl_pct / 100

            if pos.direction == "long":
                gain_pct = (current_price - pos.entry_price) / pos.entry_price
                if gain_pct >= trigger_pct:
                    pos.trailing_active = True
                    if current_price > pos.trail_high_water:
                        pos.trail_high_water = current_price
                    new_sl = round(pos.trail_high_water * (1 - sl_pct), 6)
                    if new_sl > pos.stop_loss_price:
                        logger.debug("[%s] Trail SL ratchet %s: %.4f → %.4f",
                                     self.fund_name, pos.id, pos.stop_loss_price, new_sl)
                        pos.stop_loss_price = new_sl
                        pos.trail_stop_loss = new_sl
                        updated = True
            else:  # short
                gain_pct = (pos.entry_price - current_price) / pos.entry_price
                if gain_pct >= trigger_pct:
                    pos.trailing_active = True
                    if pos.trail_high_water == 0.0 or current_price < pos.trail_high_water:
                        pos.trail_high_water = current_price
                    new_sl = round(pos.trail_high_water * (1 + sl_pct), 6)
                    if new_sl < pos.stop_loss_price:
                        logger.debug("[%s] Trail SL ratchet %s: %.4f → %.4f",
                                     self.fund_name, pos.id, pos.stop_loss_price, new_sl)
                        pos.stop_loss_price = new_sl
                        pos.trail_stop_loss = new_sl
                        updated = True

        if updated:
            self.pm._save()

    # ─── Live execution hooks ──────────────────────────────────────────────────

    async def _execute_live_signal(self, signal: TradingSignal, price: float):
        if self.live_trader is None:
            logger.error(f"[{self.fund_name}] Live mode but no trader configured!")
            return
        try:
            await self.live_trader.execute_signal(signal, price, fund=self.fund_name)
        except Exception as e:
            logger.error(f"[{self.fund_name}] Live execution failed: {e}")

    async def _check_live_positions(self, price: float):
        if self.live_trader is None:
            return
        open_pos = self.pm.get_open_positions(fund=self.fund_name, mode="live")
        for pos in open_pos:
            if pos.is_sl_hit(price):
                logger.warning(f"[{self.fund_name}|LIVE] SL hit for {pos.id} @ ${price}")
                await self.live_trader.close_position(pos, price, "sl")
            elif pos.is_tp_hit(price):
                logger.info(f"[{self.fund_name}|LIVE] TP hit for {pos.id} @ ${price}")
                await self.live_trader.close_position(pos, price, "tp1")
            elif pos.is_expired():
                logger.info(f"[{self.fund_name}|LIVE] Position {pos.id} expired")
                await self.live_trader.close_position(pos, price, "expired")

    # ─── Status ───────────────────────────────────────────────────────────────

    def status(self) -> dict:
        return {
            "fund": self.fund_name,
            "mode": self.mode,
            "last_signal_time": self._last_signal_time.isoformat() if self._last_signal_time else None,
            "last_signal_label": self._last_signal.signal_label if self._last_signal else None,
            "last_composite_score": self._last_composite.composite_score if self._last_composite else None,
            "open_positions": len(self.pm.get_open_positions(fund=self.fund_name)),
            "live_win_rate": self._live_win_rate(),
            "paper_report": self.paper.report(),
        }
