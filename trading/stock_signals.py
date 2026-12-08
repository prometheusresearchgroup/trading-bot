"""
Stock Signal Generators — TESLAx & MSTRx

Pure computation, no execution. Each evaluator returns a StockSignal
describing the recommended action, capital %, and reasoning.

TESLAx: Mean-reversion swing trades based on RSI + SMA(200) discount.
MSTRx: BTC-cost-basis ratio (mNAV) relative to threshold.
"""

import os
import logging
import asyncio
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from indicators.stock_market import fetch_ticker_closes
from indicators.technical import rsi, bollinger_position

logger = logging.getLogger(__name__)

# ── MSTR BTC holdings (updated quarterly from public filings) ─────────────
MSTR_BTC_HOLDINGS = int(os.getenv("MSTR_BTC_HOLDINGS", "500000"))
MSTR_MNAV_BUY = float(os.getenv("MSTR_MNAV_BUY_THRESHOLD", "1.0"))
MSTR_MNAV_SELL = float(os.getenv("MSTR_MNAV_SELL_THRESHOLD", "0.8"))


@dataclass
class StockSignal:
    ticker: str
    action: str           # BUY / SELL / HOLD
    strength: float       # 0.0–1.0
    pct_of_capital: float # fraction of available USDC to deploy (buys)
    pct_of_holdings: float  # fraction of holdings to exit (sells)
    reason: str
    raw_data: dict = field(default_factory=dict)


# ── TESLAx ────────────────────────────────────────────────────────────────────

def _sma(prices: list[float], period: int) -> Optional[float]:
    if len(prices) < period:
        return None
    return float(np.mean(prices[-period:]))


def evaluate_teslax(
    holdings_usd: float,
    available_usdc: float,
    buy_tranches_filled: int,
    sell_tranches_filled: int,
) -> StockSignal:
    """
    Mean-reversion swing strategy for TSLA / TESLAx.

    Buy: RSI oversold + price below SMA(200) by >10%.  Staged entry (3 tranches).
    Sell: RSI overbought + price above SMA(200) by >10%.  Staged exit (3 tranches).
    """
    raw: dict = {}

    # Fetch 6 months of TSLA closes via yfinance (synchronous, run in scheduler thread)
    closes = fetch_ticker_closes("TSLA", "6mo")
    if len(closes) < 201:
        return StockSignal("TESLAx", "HOLD", 0.0, 0.0, 0.0,
                           f"Insufficient TSLA data ({len(closes)} bars)", raw)

    current_price = closes[-1]
    rsi_val = rsi(closes, 14)
    sma200 = _sma(closes, 200)
    bb_pos = bollinger_position(closes, 20, 2.0)

    raw["price"] = round(current_price, 2)
    raw["rsi_14"] = round(rsi_val, 2) if rsi_val else None
    raw["sma_200"] = round(sma200, 2) if sma200 else None
    raw["bb_position"] = round(bb_pos, 3) if bb_pos else None

    if rsi_val is None or sma200 is None:
        return StockSignal("TESLAx", "HOLD", 0.0, 0.0, 0.0,
                           "Indicators not computable", raw)

    sma_discount_pct = (current_price - sma200) / sma200 * 100
    raw["sma_discount_pct"] = round(sma_discount_pct, 2)

    # ── Buy logic (staged tranches) ─────────────────────────────────────────
    if sma_discount_pct < -10 and available_usdc > 1.0:
        if rsi_val < 25 and buy_tranches_filled < 3:
            return StockSignal("TESLAx", "BUY", 0.9, 0.34, 0.0,
                               f"RSI {rsi_val:.1f} < 25, {sma_discount_pct:.1f}% below SMA200 — tranche 3",
                               raw)
        if rsi_val < 30 and buy_tranches_filled < 2:
            return StockSignal("TESLAx", "BUY", 0.7, 0.33, 0.0,
                               f"RSI {rsi_val:.1f} < 30, {sma_discount_pct:.1f}% below SMA200 — tranche 2",
                               raw)
        if rsi_val < 35 and buy_tranches_filled < 1:
            return StockSignal("TESLAx", "BUY", 0.5, 0.33, 0.0,
                               f"RSI {rsi_val:.1f} < 35, {sma_discount_pct:.1f}% below SMA200 — tranche 1",
                               raw)

    # ── Sell logic (staged exits) ───────────────────────────────────────────
    if sma_discount_pct > 10 and holdings_usd > 1.0:
        if rsi_val > 75 and sell_tranches_filled < 3:
            return StockSignal("TESLAx", "SELL", 0.9, 0.0, 0.34,
                               f"RSI {rsi_val:.1f} > 75, {sma_discount_pct:.1f}% above SMA200 — tranche 3",
                               raw)
        if rsi_val > 70 and sell_tranches_filled < 2:
            return StockSignal("TESLAx", "SELL", 0.7, 0.0, 0.33,
                               f"RSI {rsi_val:.1f} > 70, {sma_discount_pct:.1f}% above SMA200 — tranche 2",
                               raw)
        if rsi_val > 65 and sell_tranches_filled < 1:
            return StockSignal("TESLAx", "SELL", 0.5, 0.0, 0.33,
                               f"RSI {rsi_val:.1f} > 65, {sma_discount_pct:.1f}% above SMA200 — tranche 1",
                               raw)

    return StockSignal("TESLAx", "HOLD", 0.0, 0.0, 0.0,
                       f"RSI {rsi_val:.1f}, SMA200 discount {sma_discount_pct:.1f}% — neutral zone",
                       raw)


# ── MSTRx ─────────────────────────────────────────────────────────────────────

def evaluate_mstrx(
    holdings_usd: float,
    available_usdc: float,
    btc_price_usd: float,
) -> StockSignal:
    """
    BTC cost-basis ratio (mNAV) strategy for MSTR / MSTRx.

    mNAV = market_cap / (BTC_holdings x BTC_price)
    Buy when mNAV >= buy threshold (favorable BTC exposure).
    Sell when mNAV < sell threshold (unfavorable).
    """
    raw: dict = {}
    try:
        import yfinance as yf
        info = yf.Ticker("MSTR").info
        market_cap = info.get("marketCap", 0)
        share_price = info.get("currentPrice") or info.get("regularMarketPrice", 0)
    except Exception as e:
        logger.warning("[StockSignals] MSTR fetch failed: %s", e)
        return StockSignal("MSTRx", "HOLD", 0.0, 0.0, 0.0,
                           f"MSTR data unavailable: {e}", raw)

    if not market_cap or btc_price_usd <= 0:
        return StockSignal("MSTRx", "HOLD", 0.0, 0.0, 0.0,
                           "Missing market cap or BTC price", raw)

    btc_value = MSTR_BTC_HOLDINGS * btc_price_usd
    mnav = market_cap / btc_value if btc_value > 0 else 0.0

    raw["mstr_price"] = share_price
    raw["market_cap"] = market_cap
    raw["btc_holdings"] = MSTR_BTC_HOLDINGS
    raw["btc_price"] = round(btc_price_usd, 2)
    raw["btc_value"] = round(btc_value, 2)
    raw["mnav"] = round(mnav, 4)
    raw["buy_threshold"] = MSTR_MNAV_BUY
    raw["sell_threshold"] = MSTR_MNAV_SELL

    if mnav >= MSTR_MNAV_BUY and available_usdc > 1.0:
        # Scale size: mNAV 1.0→50%, 1.5→80%
        pct = min(0.80, 0.50 + (mnav - MSTR_MNAV_BUY) * 0.60)
        return StockSignal("MSTRx", "BUY", min(1.0, mnav / 2), pct, 0.0,
                           f"mNAV {mnav:.3f} >= {MSTR_MNAV_BUY} — favorable BTC exposure",
                           raw)

    if mnav < MSTR_MNAV_SELL and holdings_usd > 1.0:
        return StockSignal("MSTRx", "SELL", 0.8, 0.0, 0.80,
                           f"mNAV {mnav:.3f} < {MSTR_MNAV_SELL} — unfavorable, exit 80%",
                           raw)

    return StockSignal("MSTRx", "HOLD", 0.0, 0.0, 0.0,
                       f"mNAV {mnav:.3f} — neutral zone ({MSTR_MNAV_SELL}–{MSTR_MNAV_BUY})",
                       raw)
