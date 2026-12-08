"""
Stock Fund Manager — TESLAx & MSTRx via Jupiter

Manages capital allocated from LongtermProfitManager's 40% stock fund staging.
Swing-trades TESLAx (mean-reversion) and MSTRx (mNAV ratio) on Solana via Jupiter.
Idle USDC earns simulated yield (JLP lending APY).

Paper mode: virtual holdings tracked in JSON.
Live mode:  actual Jupiter swaps (USDC ↔ xStock SPL tokens).

Persistence: logs/stock_fund_state.json  (portfolio)
             logs/stock_fund_trades.json (trade history)
"""

import json
import logging
import os
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional

from trading.solana_client import USDC_MINT, TESLAX_MINT, MSTRX_MINT
from trading.stock_signals import evaluate_teslax, evaluate_mstrx, StockSignal

logger = logging.getLogger(__name__)

LOGS_DIR = os.path.join(os.path.dirname(__file__), "../logs")
STATE_FILE = os.path.join(LOGS_DIR, "stock_fund_state.json")
TRADES_FILE = os.path.join(LOGS_DIR, "stock_fund_trades.json")

IDLE_APY_PCT = float(os.getenv("STOCK_FUND_IDLE_APY_PCT", "15.0"))

# Token metadata
TOKENS = {
    "TESLAx": {"mint": TESLAX_MINT, "decimals": 6},
    "MSTRx":  {"mint": MSTRX_MINT,  "decimals": 6},
}


@dataclass
class StockHolding:
    token: str
    mint: str
    quantity_tokens: float = 0.0
    cost_basis_usd: float = 0.0
    avg_entry_price: float = 0.0
    buy_tranches_filled: int = 0
    sell_tranches_filled: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "StockHolding":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class StockTrade:
    trade_id: str
    timestamp: str
    token: str
    action: str          # BUY / SELL
    quantity: float
    price: float
    total_usd: float
    reason: str
    tx_hash: Optional[str] = None
    mode: str = "paper"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "StockTrade":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class StockFundManager:
    """
    Manages the stock fund portfolio: TESLAx and MSTRx holdings + idle USDC yield.

    Called by the scheduler every STOCK_FUND_CHECK_INTERVAL_SEC (default 4h).
    """

    def __init__(self, jupiter_client=None, tax_tracker=None, mode: str = "paper"):
        self._jupiter = jupiter_client
        self._tax = tax_tracker
        self._mode = mode

        self.usdc_balance: float = 0.0
        self.holdings: dict[str, StockHolding] = {}
        self._trades: list[StockTrade] = []
        self._last_yield_date: Optional[str] = None
        self._last_signals: dict[str, dict] = {}
        self._total_yield_earned: float = 0.0
        self._total_consumed: float = 0.0

        os.makedirs(LOGS_DIR, exist_ok=True)
        self._load_state()
        self._load_trades()
        logger.info("[StockFund] Initialized: USDC=$%.2f, holdings=%d, trades=%d, mode=%s",
                    self.usdc_balance, len(self.holdings), len(self._trades), self._mode)

    # ── Persistence ──────────────────────────────────────────────────────────

    def _load_state(self):
        if not os.path.exists(STATE_FILE):
            return
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
            self.usdc_balance = data.get("usdc_balance", 0.0)
            self._last_yield_date = data.get("last_yield_date")
            self._total_yield_earned = data.get("total_yield_earned", 0.0)
            self._total_consumed = data.get("total_consumed", 0.0)
            for name, h in data.get("holdings", {}).items():
                self.holdings[name] = StockHolding.from_dict(h)
        except Exception as e:
            logger.error("[StockFund] State load failed: %s", e)

    def _save_state(self):
        try:
            data = {
                "usdc_balance": round(self.usdc_balance, 4),
                "last_yield_date": self._last_yield_date,
                "total_yield_earned": round(self._total_yield_earned, 4),
                "total_consumed": round(self._total_consumed, 4),
                "holdings": {name: h.to_dict() for name, h in self.holdings.items()},
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            with open(STATE_FILE, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error("[StockFund] State save failed: %s", e)

    def _load_trades(self):
        if not os.path.exists(TRADES_FILE):
            return
        try:
            with open(TRADES_FILE, "r") as f:
                self._trades = [StockTrade.from_dict(t) for t in json.load(f)]
        except Exception as e:
            logger.error("[StockFund] Trades load failed: %s", e)

    def _save_trades(self):
        try:
            with open(TRADES_FILE, "w") as f:
                json.dump([t.to_dict() for t in self._trades], f, indent=2)
        except Exception as e:
            logger.error("[StockFund] Trades save failed: %s", e)

    # ── Capital intake ───────────────────────────────────────────────────────

    def consume_staged_funds(self, amount_usd: float):
        """Accept capital from LongtermProfitManager stock fund staging."""
        if amount_usd <= 0:
            return
        self.usdc_balance = round(self.usdc_balance + amount_usd, 4)
        self._total_consumed = round(self._total_consumed + amount_usd, 4)
        self._save_state()
        logger.info("[StockFund] Consumed $%.4f staged funds → USDC balance $%.4f",
                    amount_usd, self.usdc_balance)

    # ── Main entry point ─────────────────────────────────────────────────────

    def check_signals_and_trade(self, btc_price_usd: float) -> dict:
        """
        Evaluate TESLAx and MSTRx signals, execute trades if warranted.
        Returns summary dict for logging.
        """
        results = {}

        # ── TESLAx ───────────────────────────────────────────────────────
        teslax_h = self.holdings.get("TESLAx", StockHolding("TESLAx", TESLAX_MINT))
        teslax_value = teslax_h.quantity_tokens * teslax_h.avg_entry_price if teslax_h.quantity_tokens > 0 else 0.0

        teslax_signal = evaluate_teslax(
            holdings_usd=teslax_value,
            available_usdc=self.usdc_balance,
            buy_tranches_filled=teslax_h.buy_tranches_filled,
            sell_tranches_filled=teslax_h.sell_tranches_filled,
        )
        self._last_signals["TESLAx"] = {
            "action": teslax_signal.action,
            "strength": teslax_signal.strength,
            "reason": teslax_signal.reason,
            "raw_data": teslax_signal.raw_data,
        }
        results["teslax"] = self._process_signal("TESLAx", teslax_signal)

        # ── MSTRx ────────────────────────────────────────────────────────
        mstrx_h = self.holdings.get("MSTRx", StockHolding("MSTRx", MSTRX_MINT))
        mstrx_value = mstrx_h.quantity_tokens * mstrx_h.avg_entry_price if mstrx_h.quantity_tokens > 0 else 0.0

        mstrx_signal = evaluate_mstrx(
            holdings_usd=mstrx_value,
            available_usdc=self.usdc_balance,
            btc_price_usd=btc_price_usd,
        )
        self._last_signals["MSTRx"] = {
            "action": mstrx_signal.action,
            "strength": mstrx_signal.strength,
            "reason": mstrx_signal.reason,
            "raw_data": mstrx_signal.raw_data,
        }
        results["mstrx"] = self._process_signal("MSTRx", mstrx_signal)

        logger.info("[StockFund] Signals: TESLAx=%s MSTRx=%s | USDC=$%.2f",
                    teslax_signal.action, mstrx_signal.action, self.usdc_balance)
        return results

    def _process_signal(self, token_name: str, signal: StockSignal) -> dict:
        """Execute a trade based on signal, return result summary."""
        if signal.action == "BUY":
            return self._execute_buy(token_name, TOKENS[token_name]["mint"], signal)
        elif signal.action == "SELL":
            return self._execute_sell(token_name, TOKENS[token_name]["mint"], signal)
        return {"action": "HOLD", "reason": signal.reason}

    # ── Buy ──────────────────────────────────────────────────────────────────

    def _execute_buy(self, token_name: str, mint: str, signal: StockSignal) -> dict:
        """Buy token with USDC. Paper: virtual. Live: Jupiter swap."""
        usdc_to_spend = round(self.usdc_balance * signal.pct_of_capital, 4)
        if usdc_to_spend < 1.0:
            return {"action": "BUY_SKIPPED", "reason": "Amount too small"}

        # Get token price (use yfinance price as proxy for paper mode)
        price = self._get_token_price_paper(token_name)
        if price is None or price <= 0:
            return {"action": "BUY_FAILED", "reason": "Could not determine token price"}

        quantity = round(usdc_to_spend / price, 6)
        tx_hash = None

        if self._mode == "live" and self._jupiter:
            # Live mode: actual Jupiter swap USDC → token
            import asyncio
            try:
                loop = asyncio.get_event_loop()
                tx_hash = loop.run_until_complete(
                    self._jupiter.swap(USDC_MINT, mint, usdc_to_spend, input_decimals=6)
                )
                if not tx_hash:
                    return {"action": "BUY_FAILED", "reason": "Jupiter swap failed"}
            except Exception as e:
                logger.error("[StockFund] Live buy failed for %s: %s", token_name, e)
                return {"action": "BUY_FAILED", "reason": str(e)}

        # Update balances
        self.usdc_balance = round(self.usdc_balance - usdc_to_spend, 4)

        holding = self.holdings.get(token_name, StockHolding(token_name, mint))
        old_cost = holding.cost_basis_usd
        old_qty = holding.quantity_tokens
        holding.quantity_tokens = round(old_qty + quantity, 6)
        holding.cost_basis_usd = round(old_cost + usdc_to_spend, 4)
        holding.avg_entry_price = round(
            holding.cost_basis_usd / holding.quantity_tokens, 6
        ) if holding.quantity_tokens > 0 else 0.0
        holding.buy_tranches_filled += 1
        # Reset sell tranches when adding to position
        holding.sell_tranches_filled = 0
        self.holdings[token_name] = holding

        # Record trade
        trade = StockTrade(
            trade_id=str(uuid.uuid4())[:8],
            timestamp=datetime.now(timezone.utc).isoformat(),
            token=token_name,
            action="BUY",
            quantity=quantity,
            price=price,
            total_usd=usdc_to_spend,
            reason=signal.reason,
            tx_hash=tx_hash,
            mode=self._mode,
        )
        self._trades.append(trade)

        # Tax tracking
        if self._tax:
            self._tax.record_buy(
                asset=token_name, quantity=quantity, price_usd=price,
                fund="stock_fund", notes=signal.reason,
            )

        self._save_state()
        self._save_trades()

        logger.info("[StockFund] BUY %s: %.6f @ $%.2f = $%.2f (tranche %d)",
                    token_name, quantity, price, usdc_to_spend,
                    holding.buy_tranches_filled)

        return {
            "action": "BUY",
            "token": token_name,
            "quantity": quantity,
            "price": price,
            "total_usd": usdc_to_spend,
            "tx_hash": tx_hash,
        }

    # ── Sell ─────────────────────────────────────────────────────────────────

    def _execute_sell(self, token_name: str, mint: str, signal: StockSignal) -> dict:
        """Sell token for USDC. Paper: virtual. Live: Jupiter swap."""
        holding = self.holdings.get(token_name)
        if not holding or holding.quantity_tokens <= 0:
            return {"action": "SELL_SKIPPED", "reason": "No holdings"}

        qty_to_sell = round(holding.quantity_tokens * signal.pct_of_holdings, 6)
        if qty_to_sell <= 0:
            return {"action": "SELL_SKIPPED", "reason": "Sell quantity zero"}

        price = self._get_token_price_paper(token_name)
        if price is None or price <= 0:
            return {"action": "SELL_FAILED", "reason": "Could not determine token price"}

        usdc_received = round(qty_to_sell * price, 4)
        tx_hash = None

        if self._mode == "live" and self._jupiter:
            import asyncio
            try:
                loop = asyncio.get_event_loop()
                tx_hash = loop.run_until_complete(
                    self._jupiter.swap(mint, USDC_MINT, qty_to_sell,
                                       input_decimals=TOKENS[token_name]["decimals"])
                )
                if not tx_hash:
                    return {"action": "SELL_FAILED", "reason": "Jupiter swap failed"}
            except Exception as e:
                logger.error("[StockFund] Live sell failed for %s: %s", token_name, e)
                return {"action": "SELL_FAILED", "reason": str(e)}

        # Update balances
        self.usdc_balance = round(self.usdc_balance + usdc_received, 4)

        # Cost basis for sold portion (proportional)
        sold_cost_basis = round(
            holding.cost_basis_usd * (qty_to_sell / holding.quantity_tokens), 4
        ) if holding.quantity_tokens > 0 else 0.0

        holding.quantity_tokens = round(holding.quantity_tokens - qty_to_sell, 6)
        holding.cost_basis_usd = round(holding.cost_basis_usd - sold_cost_basis, 4)
        holding.sell_tranches_filled += 1

        # Reset tranches when position fully closed
        if holding.quantity_tokens < 0.001:
            holding.quantity_tokens = 0.0
            holding.cost_basis_usd = 0.0
            holding.avg_entry_price = 0.0
            holding.buy_tranches_filled = 0
            holding.sell_tranches_filled = 0

        self.holdings[token_name] = holding

        # Record trade
        trade = StockTrade(
            trade_id=str(uuid.uuid4())[:8],
            timestamp=datetime.now(timezone.utc).isoformat(),
            token=token_name,
            action="SELL",
            quantity=qty_to_sell,
            price=price,
            total_usd=usdc_received,
            reason=signal.reason,
            tx_hash=tx_hash,
            mode=self._mode,
        )
        self._trades.append(trade)

        # Tax tracking (FIFO cost basis handled internally by tax_tracker)
        pnl = round(usdc_received - sold_cost_basis, 4)
        if self._tax:
            self._tax.record_sell(
                asset=token_name, quantity=qty_to_sell, price_usd=price,
                fund="stock_fund", notes=signal.reason,
            )

        self._save_state()
        self._save_trades()

        logger.info("[StockFund] SELL %s: %.6f @ $%.2f = $%.2f (P&L $%+.2f, tranche %d)",
                    token_name, qty_to_sell, price, usdc_received, pnl,
                    holding.sell_tranches_filled)

        return {
            "action": "SELL",
            "token": token_name,
            "quantity": qty_to_sell,
            "price": price,
            "total_usd": usdc_received,
            "pnl": pnl,
            "tx_hash": tx_hash,
        }

    # ── Token price ──────────────────────────────────────────────────────────

    def _get_token_price_paper(self, token_name: str) -> Optional[float]:
        """Get token price via yfinance (TSLA/MSTR share price as proxy)."""
        ticker_map = {"TESLAx": "TSLA", "MSTRx": "MSTR"}
        ticker = ticker_map.get(token_name)
        if not ticker:
            return None
        try:
            from indicators.stock_market import fetch_ticker_closes
            closes = fetch_ticker_closes(ticker, "5d")
            return closes[-1] if closes else None
        except Exception:
            return None

    # ── Idle USDC yield ──────────────────────────────────────────────────────

    def accrue_idle_yield(self) -> float:
        """
        Accrue daily yield on idle USDC balance (JLP/USDC lending simulation).
        Returns yield amount. Date-guarded to run once per day.
        """
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self._last_yield_date == today:
            return 0.0

        if self.usdc_balance <= 0.01:
            self._last_yield_date = today
            return 0.0

        daily_yield = round(self.usdc_balance * (IDLE_APY_PCT / 100) / 365, 6)
        self.usdc_balance = round(self.usdc_balance + daily_yield, 4)
        self._total_yield_earned = round(self._total_yield_earned + daily_yield, 4)
        self._last_yield_date = today

        if self._tax:
            self._tax.record_yield(
                asset="USDC", quantity=daily_yield, price_usd=1.0,
                fund="stock_fund",
                notes=f"JLP idle yield {IDLE_APY_PCT}% APY {today}",
            )

        self._save_state()
        logger.info("[StockFund] Idle yield: +$%.4f (%.1f%% APY on $%.2f)",
                    daily_yield, IDLE_APY_PCT, self.usdc_balance)
        return daily_yield

    # ── Dashboard API helpers ────────────────────────────────────────────────

    def status(self) -> dict:
        """Portfolio summary for dashboard."""
        holdings_summary = {}
        total_holdings_usd = 0.0
        for name, h in self.holdings.items():
            current_price = self._get_token_price_paper(name)
            market_value = round(h.quantity_tokens * current_price, 2) if current_price else 0.0
            unrealized_pnl = round(market_value - h.cost_basis_usd, 2) if current_price else 0.0
            total_holdings_usd += market_value
            holdings_summary[name] = {
                "quantity": h.quantity_tokens,
                "cost_basis_usd": h.cost_basis_usd,
                "avg_entry_price": h.avg_entry_price,
                "current_price": current_price,
                "market_value_usd": market_value,
                "unrealized_pnl_usd": unrealized_pnl,
                "buy_tranches": h.buy_tranches_filled,
                "sell_tranches": h.sell_tranches_filled,
            }

        return {
            "usdc_balance": round(self.usdc_balance, 4),
            "holdings": holdings_summary,
            "total_holdings_usd": round(total_holdings_usd, 2),
            "total_portfolio_usd": round(self.usdc_balance + total_holdings_usd, 2),
            "total_consumed": round(self._total_consumed, 4),
            "total_yield_earned": round(self._total_yield_earned, 4),
            "idle_apy_pct": IDLE_APY_PCT,
            "last_yield_date": self._last_yield_date,
            "trade_count": len(self._trades),
            "mode": self._mode,
        }

    def trade_history(self, limit: int = 50) -> list[dict]:
        """Recent trades, newest first."""
        trades = sorted(self._trades, key=lambda t: t.timestamp, reverse=True)
        return [t.to_dict() for t in trades[:limit]]

    def last_signals(self) -> dict:
        """Cached signal evaluations from last check."""
        return self._last_signals
