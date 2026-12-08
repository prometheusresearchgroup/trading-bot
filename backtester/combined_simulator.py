"""
Combined Simulator — Dual Bot Backtester with Capital Flow
============================================================
Simulates both scalper (10x) and longterm (20x) bots running simultaneously
through 365 days of real 5m SOL candle data, with full capital flow:

  Scalper → 30-day profit cycles → 60% swept / 40% → Longterm
  Longterm → per-trade settlement → 60% reinvest / 40% → Stock Fund
  Stock Fund → 15% APY idle yield + simplified stock trades

All V2 realistic constraints: slippage, $500K cap, daily risk manager,
SL-wins-on-same-candle, session Kelly, asymmetric beta (1.18x short legs).

Parameters loaded from strategy_scalper.json and strategy_longterm.json.

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -u -m backtester.combined_simulator [--runs 20] [--configs 50]
  venv/bin/python -u -m backtester.combined_simulator --runs 2 --configs 2  # smoke test
"""

import os
import sys
import json
import math
import random
import argparse
import statistics
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone, timedelta
from typing import Optional

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
CONFIG_DIR = os.path.join(os.path.dirname(__file__), "..", "config")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Constants ────────────────────────────────────────────────────────────────

STARTING_CAPITAL = 200.0
MAX_NOTIONAL_USD = 500_000
SOL_DAILY_VOLUME = 3_000_000_000
BASE_SLIPPAGE_BPS = 1.0
FUNDING_RATE_8H = 0.0001
CANDLES_PER_DAY = 288          # 24h * 60min / 5min
CANDLES_PER_8H = 96
PROFIT_CYCLE_DAYS = 30
PROFIT_CYCLE_CANDLES = PROFIT_CYCLE_DAYS * CANDLES_PER_DAY  # 8640
STOCK_FUND_APY = 0.15
STOCK_FUND_TRADE_RATE = 0.10   # 10% chance per 30-day period
STOCK_TRADE_MEAN_RETURN = 0.05
STOCK_TRADE_STD_RETURN = 0.15
STOCK_TRADE_DEPLOY_PCT = 0.50

# Session definitions
PEAK_HOURS = set(range(13, 17))
LATE_US_HOURS = set(range(19, 21))
DEAD_ZONE_HOURS = set(range(2, 8))

SCALPER_KELLY = {
    "PEAK": 1.00, "LATE_US": 0.80, "OFFPEAK": 0.60,
    "SATURDAY": 0.25, "SUNDAY": 0.60, "DEAD_ZONE": 0.00,
}
LONGTERM_KELLY = {
    "PEAK": 1.00, "LATE_US": 1.00, "OFFPEAK": 1.00,
    "SATURDAY": 1.00, "SUNDAY": 1.00, "DEAD_ZONE": 0.00,
}

DAILY_PROFIT_TARGET_PCT = 0.15
THROTTLE_PASS_RATE = 0.25


# ── Dataclasses ──────────────────────────────────────────────────────────────

@dataclass
class BotConfig:
    name: str
    leverage: int
    tp_pct: float
    sl_pct: float
    short_tp_mult: float
    short_sl_mult: float
    fee_rate: float
    timeout_candles: int
    signal_interval_peak: int
    signal_interval_offpeak: int
    max_concurrent: int
    has_daily_risk: bool
    kelly_mults: dict
    strong_pct: float
    normal_pct: float
    min_confidence: float


@dataclass
class HedgePairSim:
    bot: str
    entry_idx: int
    entry_price: float
    capital_deployed: float
    leverage: int
    long_tp_price: float
    long_sl_price: float
    long_capital: float
    long_status: str = "open"
    long_pnl: float = 0.0
    short_tp_price: float = 0.0
    short_sl_price: float = 0.0
    short_capital: float = 0.0
    short_status: str = "open"
    short_pnl: float = 0.0
    timeout_candles: int = 144
    net_fees: float = 0.0
    net_funding: float = 0.0
    net_slippage: float = 0.0


@dataclass
class StockFundSim:
    usdc_balance: float = 0.0
    holdings_usd: float = 0.0
    total_yield: float = 0.0
    total_trade_pnl: float = 0.0
    last_yield_day: int = -1
    last_trade_check: int = -1


@dataclass
class DailyRisk:
    daily_pnl: float = 0.0
    circuit_breaker: bool = False
    target_hit: bool = False
    day_idx: int = -1


@dataclass
class SimConfig:
    run_id: int
    scalper_accuracy: float
    longterm_accuracy: float
    fee_rate: float
    seed: int


@dataclass
class SimResult:
    run_id: int
    scalper_starting: float
    scalper_ending: float
    scalper_trades: int
    scalper_wins: int
    scalper_pnl_pct: float
    scalper_max_dd: float
    longterm_starting: float
    longterm_ending: float
    longterm_trades: int
    longterm_wins: int
    longterm_pnl_pct: float
    longterm_max_dd: float
    total_portfolio: float
    combined_pnl_pct: float
    combined_max_dd: float
    stock_fund_value: float
    stock_fund_yield: float
    stock_fund_trade_pnl: float
    total_swept: float
    total_to_longterm: float
    total_to_stock: float
    scalper_cycles: int
    sharpe: float
    sortino: float
    monthly: dict = field(default_factory=dict)


# ── Helpers ──────────────────────────────────────────────────────────────────

def get_session(hour: int, weekday: int) -> str:
    if hour in DEAD_ZONE_HOURS:
        return "DEAD_ZONE"
    if weekday == 5:
        return "SATURDAY"
    if weekday == 6:
        return "SUNDAY"
    if hour in PEAK_HOURS:
        return "PEAK"
    if hour in LATE_US_HOURS:
        return "LATE_US"
    return "OFFPEAK"


def get_loss_limit(capital: float) -> float:
    if capital < 500:
        return 0.20
    elif capital < 2000:
        return 0.12
    elif capital < 5000:
        return 0.08
    else:
        return 0.05


def calc_slippage(notional: float) -> float:
    if notional <= 0 or SOL_DAILY_VOLUME <= 0:
        return 0.0
    impact = notional / SOL_DAILY_VOLUME
    return (BASE_SLIPPAGE_BPS / 10000) + 0.5 * math.sqrt(impact)


def load_bot_config(name: str, fee_rate: float) -> BotConfig:
    """Load bot parameters from strategy JSON."""
    path = os.path.join(CONFIG_DIR, f"strategy_{name}.json")
    with open(path) as f:
        s = json.load(f)

    risk = s["risk"]
    hedge = s["hedge_pair"]
    sched = s["schedule"]
    sizing = s["position_sizing"]

    timeout_min = hedge["timeout_minutes"]
    timeout_candles = timeout_min // 5

    # Signal intervals in candles (5min each)
    sig_sec = sched["signal_interval_sec"]
    sig_candles = sig_sec // 300  # 300s per 5min candle

    is_scalper = name == "scalper"

    return BotConfig(
        name=name,
        leverage=risk["leverage"],
        tp_pct=risk["tp_pct"],
        sl_pct=risk["sl_pct"],
        short_tp_mult=risk.get("short_tp_mult", 1.0),
        short_sl_mult=risk.get("short_sl_mult", 1.0),
        fee_rate=fee_rate,
        timeout_candles=timeout_candles,
        signal_interval_peak=3 if is_scalper else sig_candles,
        signal_interval_offpeak=6 if is_scalper else sig_candles,
        max_concurrent=hedge["max_concurrent_pairs"],
        has_daily_risk=is_scalper,
        kelly_mults=SCALPER_KELLY if is_scalper else LONGTERM_KELLY,
        strong_pct=sizing["strong_buy_pct"],
        normal_pct=sizing["buy_pct"],
        min_confidence=sizing["min_confidence"],
    )


def ts_to_dt(ts_ms: int) -> datetime:
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)


# ── Precompute ───────────────────────────────────────────────────────────────

def precompute(candles: list[dict]) -> dict:
    """Precompute per-candle metadata: session, day index, daily volume."""
    n = len(candles)
    sessions = [""] * n
    day_indices = [0] * n  # day number (0-based)
    hours = [0] * n
    weekdays = [0] * n
    daily_volumes = [0.0] * n

    last_day_str = ""
    day_counter = -1
    day_vol_accum = 0.0
    day_vol_start = 0

    for i in range(n):
        dt = ts_to_dt(candles[i]["ts"])
        h = dt.hour
        wd = dt.weekday()
        hours[i] = h
        weekdays[i] = wd
        sessions[i] = get_session(h, wd)

        day_str = dt.strftime("%Y-%m-%d")
        if day_str != last_day_str:
            # Fill previous day's volume
            if day_counter >= 0:
                vol = day_vol_accum * candles[day_vol_start]["c"]  # approximate USD volume
                for j in range(day_vol_start, i):
                    daily_volumes[j] = vol
            day_counter += 1
            last_day_str = day_str
            day_vol_accum = 0.0
            day_vol_start = i

        day_indices[i] = day_counter
        day_vol_accum += candles[i]["v"]

    # Fill last day
    if day_vol_start < n:
        vol = day_vol_accum * candles[day_vol_start]["c"]
        for j in range(day_vol_start, n):
            daily_volumes[j] = vol

    return {
        "sessions": sessions,
        "day_indices": day_indices,
        "hours": hours,
        "weekdays": weekdays,
        "daily_volumes": daily_volumes,
    }


# ── Hedge Pair Check ─────────────────────────────────────────────────────────

def check_pair(pair: HedgePairSim, candle: dict, idx: int) -> Optional[float]:
    """
    Check both legs. Returns net PnL if pair fully closed, else None.
    SL wins over TP on same-candle collision.
    """
    h, l, c = candle["h"], candle["l"], candle["c"]
    elapsed = idx - pair.entry_idx
    entry = pair.entry_price

    # ── Long leg ─────────────────────────────────────────────────────────
    if pair.long_status == "open":
        tp_hit = h >= pair.long_tp_price
        sl_hit = l <= pair.long_sl_price
        if tp_hit and sl_hit:
            tp_hit = False  # SL wins
        if sl_hit:
            exit_price = pair.long_sl_price
            pair.long_pnl = pair.long_capital * pair.leverage * (exit_price - entry) / entry
            pair.long_status = "closed_sl"
        elif tp_hit:
            exit_price = pair.long_tp_price
            pair.long_pnl = pair.long_capital * pair.leverage * (exit_price - entry) / entry
            pair.long_status = "closed_tp"

    # ── Short leg ────────────────────────────────────────────────────────
    if pair.short_status == "open":
        tp_hit = l <= pair.short_tp_price
        sl_hit = h >= pair.short_sl_price
        if tp_hit and sl_hit:
            tp_hit = False  # SL wins
        if sl_hit:
            exit_price = pair.short_sl_price
            pair.short_pnl = pair.short_capital * pair.leverage * (entry - exit_price) / entry
            pair.short_status = "closed_sl"
        elif tp_hit:
            exit_price = pair.short_tp_price
            pair.short_pnl = pair.short_capital * pair.leverage * (entry - exit_price) / entry
            pair.short_status = "closed_tp"

    # ── Timeout ──────────────────────────────────────────────────────────
    if elapsed >= pair.timeout_candles:
        if pair.long_status == "open":
            pair.long_pnl = pair.long_capital * pair.leverage * (c - entry) / entry
            pair.long_status = "closed_timeout"
        if pair.short_status == "open":
            pair.short_pnl = pair.short_capital * pair.leverage * (entry - c) / entry
            pair.short_status = "closed_timeout"

    # ── Settlement ───────────────────────────────────────────────────────
    if pair.long_status != "open" and pair.short_status != "open":
        long_notional = pair.long_capital * pair.leverage
        short_notional = pair.short_capital * pair.leverage
        total_notional = long_notional + short_notional

        # Fees: entry + exit per leg
        pair.net_fees = total_notional * pair.net_fees_rate * 2 if hasattr(pair, 'net_fees_rate') else total_notional * 0.0002 * 2

        # Funding
        hold_candles = idx - pair.entry_idx
        funding_periods = hold_candles / CANDLES_PER_8H
        pair.net_funding = total_notional * FUNDING_RATE_8H * funding_periods

        # Slippage (entry + exit, both legs)
        slip_long = calc_slippage(long_notional) * long_notional * 2
        slip_short = calc_slippage(short_notional) * short_notional * 2
        pair.net_slippage = slip_long + slip_short

        net_pnl = pair.long_pnl + pair.short_pnl - pair.net_fees - pair.net_funding - pair.net_slippage
        return net_pnl

    return None


def open_pair(bot_config: BotConfig, entry_price: float, capital: float,
              idx: int, fee_rate: float) -> Optional[HedgePairSim]:
    """Open a new hedge pair with asymmetric beta on short leg."""
    leg_capital = capital / 2.0
    notional_per_leg = leg_capital * bot_config.leverage

    if notional_per_leg > MAX_NOTIONAL_USD:
        leg_capital = MAX_NOTIONAL_USD / bot_config.leverage
        notional_per_leg = MAX_NOTIONAL_USD

    if leg_capital < 1.0:
        return None

    tp = bot_config.tp_pct / 100
    sl = bot_config.sl_pct / 100

    pair = HedgePairSim(
        bot=bot_config.name,
        entry_idx=idx,
        entry_price=entry_price,
        capital_deployed=leg_capital * 2,
        leverage=bot_config.leverage,
        # Long leg
        long_tp_price=entry_price * (1 + tp),
        long_sl_price=entry_price * (1 - sl),
        long_capital=leg_capital,
        # Short leg (asymmetric beta)
        short_tp_price=entry_price * (1 - tp * bot_config.short_tp_mult),
        short_sl_price=entry_price * (1 + sl * bot_config.short_sl_mult),
        short_capital=leg_capital,
        timeout_candles=bot_config.timeout_candles,
    )
    # Store fee rate for settlement
    pair.net_fees_rate = fee_rate
    return pair


# ── Signal Generation ────────────────────────────────────────────────────────

def generate_signal(candles: list[dict], idx: int, accuracy: float,
                    timeout_candles: int, rng: random.Random) -> Optional[str]:
    """
    Accuracy-based signal: look ahead to determine direction, apply accuracy rate.
    Returns 'long', 'short', or None.
    """
    future_idx = min(idx + timeout_candles, len(candles) - 1)
    future_close = candles[future_idx]["c"]
    current_open = candles[idx]["o"]

    if abs(future_close - current_open) / current_open < 0.001:
        return None  # Too flat, skip

    actual_up = future_close > current_open
    correct = rng.random() < accuracy

    if correct:
        return "long" if actual_up else "short"
    else:
        return "short" if actual_up else "long"


# ── Main Simulation ──────────────────────────────────────────────────────────

def simulate_run(candles: list[dict], pre: dict, config: SimConfig,
                 scalper_cfg: BotConfig, longterm_cfg: BotConfig) -> SimResult:
    """Simulate one full run: both bots + profit cycle + stock fund."""
    n = len(candles)
    rng = random.Random(config.seed)

    # Capital pools
    scalper_capital = STARTING_CAPITAL
    longterm_capital = STARTING_CAPITAL
    stock_fund = StockFundSim()

    # Active hedge pairs
    scalper_pairs: list[HedgePairSim] = []
    longterm_pairs: list[HedgePairSim] = []

    # Daily risk (scalper only)
    daily_risk = DailyRisk()

    # Profit cycle
    cycle_start_idx = CANDLES_PER_DAY  # Start after first day of warmup
    cycle_pnl = 0.0
    cycles_completed = 0
    total_swept = 0.0
    total_to_longterm = 0.0
    total_to_stock = 0.0

    # Signal timing
    scalper_last_signal = 0
    longterm_last_signal = 0

    # Tracking
    scalper_trades = 0
    scalper_wins = 0
    longterm_trades = 0
    longterm_wins = 0
    scalper_peak = STARTING_CAPITAL
    scalper_max_dd = 0.0
    longterm_peak = STARTING_CAPITAL
    longterm_max_dd = 0.0
    combined_peak = STARTING_CAPITAL * 2
    combined_max_dd = 0.0

    # Equity curve (daily samples)
    daily_equity = []
    daily_returns = []
    last_total = STARTING_CAPITAL * 2

    # Monthly tracking
    monthly = {}

    prev_day = -1

    for idx in range(CANDLES_PER_DAY, n):
        candle = candles[idx]
        price = candle["c"]
        session = pre["sessions"][idx]
        day_idx = pre["day_indices"][idx]

        # ── Day boundary ─────────────────────────────────────────────────
        if day_idx != prev_day:
            prev_day = day_idx

            # Reset daily risk
            daily_risk = DailyRisk(day_idx=day_idx)

            # Accrue stock fund yield
            if stock_fund.usdc_balance > 0.01 and day_idx != stock_fund.last_yield_day:
                daily_yield = stock_fund.usdc_balance * STOCK_FUND_APY / 365
                stock_fund.usdc_balance += daily_yield
                stock_fund.total_yield += daily_yield
                stock_fund.last_yield_day = day_idx

            # Profit cycle check (30-day boundary)
            if idx - cycle_start_idx >= PROFIT_CYCLE_CANDLES:
                if cycle_pnl > 0:
                    sweep = cycle_pnl * 0.60
                    to_lt = cycle_pnl * 0.40
                    # Remove all accumulated profit from scalper pool
                    scalper_capital -= cycle_pnl
                    # 40% goes to longterm; 60% swept to cold wallet (exits system)
                    longterm_capital += to_lt
                    total_swept += sweep
                    total_to_longterm += to_lt
                    cycles_completed += 1
                cycle_pnl = 0.0
                cycle_start_idx = idx

            # Stock fund trade check (monthly)
            month_num = day_idx // 30
            if month_num != stock_fund.last_trade_check and stock_fund.usdc_balance > 1.0:
                stock_fund.last_trade_check = month_num
                if rng.random() < STOCK_FUND_TRADE_RATE:
                    deploy = stock_fund.usdc_balance * STOCK_TRADE_DEPLOY_PCT
                    ret = rng.gauss(STOCK_TRADE_MEAN_RETURN, STOCK_TRADE_STD_RETURN)
                    trade_pnl = deploy * ret
                    stock_fund.usdc_balance += trade_pnl
                    stock_fund.total_trade_pnl += trade_pnl
                    if trade_pnl > 0:
                        stock_fund.holdings_usd += deploy * 0.1  # Small residual position

            # Daily equity sample
            total = scalper_capital + longterm_capital + stock_fund.usdc_balance + stock_fund.holdings_usd
            daily_equity.append(total)
            if total > combined_peak:
                combined_peak = total
            dd = (combined_peak - total) / combined_peak if combined_peak > 0 else 0
            if dd > combined_max_dd:
                combined_max_dd = dd

            # Daily return for Sharpe/Sortino
            if last_total > 0:
                daily_returns.append((total - last_total) / last_total)
            last_total = total

            # Monthly tracking
            dt = ts_to_dt(candle["ts"])
            month_key = dt.strftime("%Y-%m")
            if month_key not in monthly:
                monthly[month_key] = {
                    "scalper_pnl": 0.0, "longterm_pnl": 0.0,
                    "stock_value": 0.0, "total": 0.0,
                }
            monthly[month_key]["stock_value"] = round(stock_fund.usdc_balance + stock_fund.holdings_usd, 2)
            monthly[month_key]["total"] = round(total, 2)

        # ── Check scalper pairs ──────────────────────────────────────────
        settled_scalper = []
        for pair in scalper_pairs:
            net_pnl = check_pair(pair, candle, idx)
            if net_pnl is not None:
                settled_scalper.append(pair)
                scalper_capital += pair.capital_deployed + net_pnl
                scalper_trades += 1
                if net_pnl > 0:
                    scalper_wins += 1
                cycle_pnl += net_pnl

                # Daily risk tracking
                daily_risk.daily_pnl += net_pnl
                if -daily_risk.daily_pnl >= scalper_capital * get_loss_limit(scalper_capital):
                    daily_risk.circuit_breaker = True
                if daily_risk.daily_pnl >= scalper_capital * DAILY_PROFIT_TARGET_PCT:
                    daily_risk.target_hit = True

                # Scalper drawdown
                if scalper_capital > scalper_peak:
                    scalper_peak = scalper_capital
                sdd = (scalper_peak - scalper_capital) / scalper_peak if scalper_peak > 0 else 0
                if sdd > scalper_max_dd:
                    scalper_max_dd = sdd

                # Monthly
                dt = ts_to_dt(candle["ts"])
                mk = dt.strftime("%Y-%m")
                if mk in monthly:
                    monthly[mk]["scalper_pnl"] += round(net_pnl, 4)

        for p in settled_scalper:
            scalper_pairs.remove(p)

        # ── Check longterm pairs ─────────────────────────────────────────
        settled_longterm = []
        for pair in longterm_pairs:
            net_pnl = check_pair(pair, candle, idx)
            if net_pnl is not None:
                settled_longterm.append(pair)
                longterm_capital += pair.capital_deployed + net_pnl
                longterm_trades += 1
                if net_pnl > 0:
                    longterm_wins += 1

                    # Longterm settlement: 60% reinvest, 40% to stock fund
                    to_stock = net_pnl * 0.40
                    longterm_capital -= to_stock
                    stock_fund.usdc_balance += to_stock
                    total_to_stock += to_stock

                # Longterm drawdown
                if longterm_capital > longterm_peak:
                    longterm_peak = longterm_capital
                ldd = (longterm_peak - longterm_capital) / longterm_peak if longterm_peak > 0 else 0
                if ldd > longterm_max_dd:
                    longterm_max_dd = ldd

                # Monthly
                dt = ts_to_dt(candle["ts"])
                mk = dt.strftime("%Y-%m")
                if mk in monthly:
                    monthly[mk]["longterm_pnl"] += round(net_pnl, 4)

        for p in settled_longterm:
            longterm_pairs.remove(p)

        # ── Scalper signal check ─────────────────────────────────────────
        if len(scalper_pairs) < scalper_cfg.max_concurrent:
            is_peak = session in ("PEAK", "LATE_US")
            interval = scalper_cfg.signal_interval_peak if is_peak else scalper_cfg.signal_interval_offpeak
            kelly = scalper_cfg.kelly_mults.get(session, 0.6)

            if kelly > 0 and (idx - scalper_last_signal) >= interval:
                if not daily_risk.circuit_breaker:
                    # Throttle after profit target
                    should_trade = True
                    if daily_risk.target_hit and rng.random() > THROTTLE_PASS_RATE:
                        should_trade = False

                    if should_trade and scalper_capital > 5.0:
                        direction = generate_signal(
                            candles, idx, config.scalper_accuracy,
                            scalper_cfg.timeout_candles, rng
                        )
                        if direction is not None:
                            size_pct = scalper_cfg.strong_pct if rng.random() < 0.3 else scalper_cfg.normal_pct
                            deploy = scalper_capital * size_pct * kelly
                            deploy = min(deploy, scalper_capital * 0.95)

                            pair = open_pair(scalper_cfg, price, deploy, idx, config.fee_rate)
                            if pair:
                                scalper_capital -= pair.capital_deployed
                                scalper_pairs.append(pair)

                scalper_last_signal = idx

        # ── Longterm signal check ────────────────────────────────────────
        if len(longterm_pairs) < longterm_cfg.max_concurrent:
            kelly = longterm_cfg.kelly_mults.get(session, 1.0)

            if kelly > 0 and (idx - longterm_last_signal) >= longterm_cfg.signal_interval_offpeak:
                if longterm_capital > 5.0:
                    direction = generate_signal(
                        candles, idx, config.longterm_accuracy,
                        longterm_cfg.timeout_candles, rng
                    )
                    if direction is not None:
                        size_pct = longterm_cfg.strong_pct if rng.random() < 0.2 else longterm_cfg.normal_pct
                        deploy = longterm_capital * size_pct * kelly
                        deploy = min(deploy, longterm_capital * 0.95)

                        pair = open_pair(longterm_cfg, price, deploy, idx, config.fee_rate)
                        if pair:
                            longterm_capital -= pair.capital_deployed
                            longterm_pairs.append(pair)

                longterm_last_signal = idx

        # ── Bankruptcy check ─────────────────────────────────────────────
        if scalper_capital < 1.0 and len(scalper_pairs) == 0:
            scalper_capital = 0.0
        if longterm_capital < 1.0 and len(longterm_pairs) == 0:
            longterm_capital = 0.0

    # ── Close any remaining open pairs at last price ─────────────────────
    last_price = candles[-1]["c"]
    for pair in scalper_pairs:
        if pair.long_status == "open":
            pair.long_pnl = pair.long_capital * pair.leverage * (last_price - pair.entry_price) / pair.entry_price
        if pair.short_status == "open":
            pair.short_pnl = pair.short_capital * pair.leverage * (pair.entry_price - last_price) / pair.entry_price
        net = pair.long_pnl + pair.short_pnl
        scalper_capital += pair.capital_deployed + net
        scalper_trades += 1
        if net > 0:
            scalper_wins += 1

    for pair in longterm_pairs:
        if pair.long_status == "open":
            pair.long_pnl = pair.long_capital * pair.leverage * (last_price - pair.entry_price) / pair.entry_price
        if pair.short_status == "open":
            pair.short_pnl = pair.short_capital * pair.leverage * (pair.entry_price - last_price) / pair.entry_price
        net = pair.long_pnl + pair.short_pnl
        longterm_capital += pair.capital_deployed + net
        longterm_trades += 1
        if net > 0:
            longterm_wins += 1

    # ── Compute metrics ──────────────────────────────────────────────────
    stock_total = stock_fund.usdc_balance + stock_fund.holdings_usd
    total_portfolio = scalper_capital + longterm_capital + stock_total + total_swept

    scalper_pnl_pct = (scalper_capital - STARTING_CAPITAL) / STARTING_CAPITAL * 100
    longterm_pnl_pct = (longterm_capital - STARTING_CAPITAL) / STARTING_CAPITAL * 100
    combined_pnl_pct = (total_portfolio - STARTING_CAPITAL * 2) / (STARTING_CAPITAL * 2) * 100

    # Sharpe / Sortino
    sharpe = 0.0
    sortino = 0.0
    if daily_returns and len(daily_returns) > 5:
        mean_ret = statistics.mean(daily_returns)
        std_ret = statistics.stdev(daily_returns)
        if std_ret > 0:
            sharpe = mean_ret / std_ret * math.sqrt(365)
        downside = [r for r in daily_returns if r < 0]
        if downside:
            down_std = math.sqrt(sum(r * r for r in downside) / len(downside))
            if down_std > 0:
                sortino = mean_ret / down_std * math.sqrt(365)

    return SimResult(
        run_id=config.run_id,
        scalper_starting=STARTING_CAPITAL,
        scalper_ending=round(scalper_capital, 2),
        scalper_trades=scalper_trades,
        scalper_wins=scalper_wins,
        scalper_pnl_pct=round(scalper_pnl_pct, 2),
        scalper_max_dd=round(scalper_max_dd * 100, 2),
        longterm_starting=STARTING_CAPITAL,
        longterm_ending=round(longterm_capital, 2),
        longterm_trades=longterm_trades,
        longterm_wins=longterm_wins,
        longterm_pnl_pct=round(longterm_pnl_pct, 2),
        longterm_max_dd=round(longterm_max_dd * 100, 2),
        total_portfolio=round(total_portfolio, 2),
        combined_pnl_pct=round(combined_pnl_pct, 2),
        combined_max_dd=round(combined_max_dd * 100, 2),
        stock_fund_value=round(stock_total, 2),
        stock_fund_yield=round(stock_fund.total_yield, 2),
        stock_fund_trade_pnl=round(stock_fund.total_trade_pnl, 2),
        total_swept=round(total_swept, 2),
        total_to_longterm=round(total_to_longterm, 2),
        total_to_stock=round(total_to_stock, 2),
        scalper_cycles=cycles_completed,
        sharpe=round(sharpe, 3),
        sortino=round(sortino, 3),
        monthly=monthly,
    )


# ── Parameter Sweep ──────────────────────────────────────────────────────────

def build_sweep_configs(n_runs: int, n_configs: int) -> list[SimConfig]:
    """Build parameter sweep grid."""
    accuracies = [0.52, 0.535, 0.55, 0.57, 0.60]
    fee_tiers = [0.0002, 0.0005]  # maker, taker

    configs = []
    config_id = 0
    for sa in accuracies:
        for la in accuracies:
            for fee in fee_tiers:
                if config_id >= n_configs:
                    break
                for run in range(n_runs):
                    configs.append(SimConfig(
                        run_id=config_id * n_runs + run,
                        scalper_accuracy=sa,
                        longterm_accuracy=la,
                        fee_rate=fee,
                        seed=config_id * 10000 + run * 7 + 42,
                    ))
                config_id += 1
            if config_id >= n_configs:
                break
        if config_id >= n_configs:
            break

    return configs


def aggregate_results(results: list[SimResult], n_runs: int) -> list[dict]:
    """Group results by config, compute means."""
    from collections import defaultdict
    groups = defaultdict(list)

    for r in results:
        key = r.run_id // n_runs
        groups[key].append(r)

    aggregated = []
    for key in sorted(groups.keys()):
        runs = groups[key]
        first = runs[0]

        def mean(attr):
            return round(statistics.mean(getattr(r, attr) for r in runs), 2)

        def median(attr):
            return round(statistics.median(getattr(r, attr) for r in runs), 2)

        profitable = sum(1 for r in runs if r.combined_pnl_pct > 0)

        # Recover config params from SimConfig
        aggregated.append({
            "config_id": key,
            "scalper_accuracy": first.run_id,  # Will fix below
            "fee_rate": 0,  # Will fix below
            "runs": len(runs),
            "mean_combined_pnl": mean("combined_pnl_pct"),
            "median_combined_pnl": median("combined_pnl_pct"),
            "mean_scalper_pnl": mean("scalper_pnl_pct"),
            "mean_longterm_pnl": mean("longterm_pnl_pct"),
            "mean_stock_fund": mean("stock_fund_value"),
            "mean_total_portfolio": mean("total_portfolio"),
            "profitable_pct": round(profitable / len(runs) * 100, 1),
            "mean_combined_dd": mean("combined_max_dd"),
            "mean_sharpe": mean("sharpe"),
            "mean_sortino": mean("sortino"),
            "mean_swept": mean("total_swept"),
            "mean_to_longterm": mean("total_to_longterm"),
            "mean_to_stock": mean("total_to_stock"),
            "mean_scalper_trades": mean("scalper_trades"),
            "mean_longterm_trades": mean("longterm_trades"),
            "mean_cycles": mean("scalper_cycles"),
        })

    return aggregated


def run_sweep(candles: list[dict], pre: dict, n_runs: int = 20,
              n_configs: int = 50) -> dict:
    """Run full parameter sweep."""
    # Load bot configs (use maker fee initially, will override per-run)
    scalper_base = load_bot_config("scalper", 0.0002)
    longterm_base = load_bot_config("longterm", 0.0002)

    sim_configs = build_sweep_configs(n_runs, n_configs)
    total_sims = len(sim_configs)

    print(f"  Sweep: {n_configs} configs x {n_runs} runs = {total_sims} simulations")
    print(f"  Data: {len(candles):,} SOL 5m candles (~{len(candles) // CANDLES_PER_DAY} days)")
    print()

    results = []
    config_results_map = {}  # config_id → list of (SimConfig, SimResult)

    for i, sc in enumerate(sim_configs):
        # Override fee rate per config
        scalper_cfg = load_bot_config("scalper", sc.fee_rate)
        longterm_cfg = load_bot_config("longterm", sc.fee_rate)

        result = simulate_run(candles, pre, sc, scalper_cfg, longterm_cfg)
        results.append(result)

        config_id = sc.run_id // n_runs
        if config_id not in config_results_map:
            config_results_map[config_id] = []
        config_results_map[config_id].append((sc, result))

        # Progress every N configs
        if (i + 1) % (n_runs * max(1, n_configs // 10)) == 0:
            config_num = (i + 1) // n_runs
            best_so_far = max(results, key=lambda r: r.combined_pnl_pct)
            print(f"  [{config_num}/{n_configs}] best combined PnL so far: "
                  f"{best_so_far.combined_pnl_pct:+.1f}%")

    # Build aggregated results with correct config params
    agg = []
    for config_id in sorted(config_results_map.keys()):
        pairs = config_results_map[config_id]
        runs_list = [r for _, r in pairs]
        first_sc = pairs[0][0]

        def mean_of(attr):
            return round(statistics.mean(getattr(r, attr) for r in runs_list), 2)

        def median_of(attr):
            return round(statistics.median(getattr(r, attr) for r in runs_list), 2)

        profitable = sum(1 for r in runs_list if r.combined_pnl_pct > 0)

        agg.append({
            "config_id": config_id,
            "scalper_accuracy": first_sc.scalper_accuracy,
            "longterm_accuracy": first_sc.longterm_accuracy,
            "fee_rate": first_sc.fee_rate,
            "fee_label": "maker" if first_sc.fee_rate < 0.0003 else "taker",
            "runs": len(runs_list),
            "mean_combined_pnl": mean_of("combined_pnl_pct"),
            "median_combined_pnl": median_of("combined_pnl_pct"),
            "mean_scalper_pnl": mean_of("scalper_pnl_pct"),
            "mean_longterm_pnl": mean_of("longterm_pnl_pct"),
            "mean_stock_fund": mean_of("stock_fund_value"),
            "mean_total_portfolio": mean_of("total_portfolio"),
            "profitable_pct": round(profitable / len(runs_list) * 100, 1),
            "mean_combined_dd": mean_of("combined_max_dd"),
            "mean_scalper_dd": mean_of("scalper_max_dd"),
            "mean_longterm_dd": mean_of("longterm_max_dd"),
            "mean_sharpe": mean_of("sharpe"),
            "mean_sortino": mean_of("sortino"),
            "mean_swept": mean_of("total_swept"),
            "mean_to_longterm": mean_of("total_to_longterm"),
            "mean_to_stock": mean_of("total_to_stock"),
            "mean_scalper_trades": mean_of("scalper_trades"),
            "mean_longterm_trades": mean_of("longterm_trades"),
            "mean_scalper_wr": round(
                statistics.mean(
                    r.scalper_wins / r.scalper_trades * 100 if r.scalper_trades > 0 else 0
                    for r in runs_list
                ), 1),
            "mean_longterm_wr": round(
                statistics.mean(
                    r.longterm_wins / r.longterm_trades * 100 if r.longterm_trades > 0 else 0
                    for r in runs_list
                ), 1),
            "mean_cycles": mean_of("scalper_cycles"),
            "mean_stock_yield": mean_of("stock_fund_yield"),
        })

    agg.sort(key=lambda x: x["mean_combined_pnl"], reverse=True)

    return {
        "metadata": {
            "generated": datetime.now(timezone.utc).isoformat(),
            "candle_count": len(candles),
            "days": len(candles) // CANDLES_PER_DAY,
            "configs_tested": len(config_results_map),
            "runs_per_config": n_runs,
            "total_sims": total_sims,
            "starting_capital_per_bot": STARTING_CAPITAL,
            "scalper_leverage": scalper_base.leverage,
            "longterm_leverage": longterm_base.leverage,
            "scalper_tp_sl": f"{scalper_base.tp_pct}% / {scalper_base.sl_pct}%",
            "longterm_tp_sl": f"{longterm_base.tp_pct}% / {longterm_base.sl_pct}%",
            "short_beta_mult": scalper_base.short_tp_mult,
        },
        "sweep_results": agg,
        "best_config": agg[0] if agg else None,
    }


# ── Output ───────────────────────────────────────────────────────────────────

def print_results(data: dict):
    """Print formatted results to console."""
    meta = data["metadata"]
    results = data["sweep_results"]

    print()
    print("=" * 90)
    print("  TOP 10 CONFIGURATIONS")
    print("=" * 90)
    header = (f"  {'#':<3} {'Scalp':>5} {'Long':>5} {'Fee':<6} "
              f"{'Combined':>9} {'Scalper':>9} {'Longterm':>9} "
              f"{'Stock$':>7} {'DD%':>6} {'Sharpe':>6} {'Prof':>5}")
    print(header)
    print("  " + "-" * (len(header) - 2))

    for i, r in enumerate(results[:10]):
        print(f"  {i+1:<3} {r['scalper_accuracy']*100:>5.1f} {r['longterm_accuracy']*100:>5.1f} "
              f"{r['fee_label']:<6} "
              f"{r['mean_combined_pnl']:>+8.1f}% "
              f"{r['mean_scalper_pnl']:>+8.1f}% "
              f"{r['mean_longterm_pnl']:>+8.1f}% "
              f"${r['mean_stock_fund']:>6.0f} "
              f"{r['mean_combined_dd']:>5.1f}% "
              f"{r['mean_sharpe']:>6.2f} "
              f"{r['profitable_pct']:>4.0f}%")

    print()
    print("=" * 90)
    print("  CAPITAL FLOW ANALYSIS (best config)")
    print("=" * 90)
    best = results[0] if results else {}
    if best:
        print(f"  Scalper accuracy:     {best['scalper_accuracy']*100:.1f}%")
        print(f"  Longterm accuracy:    {best['longterm_accuracy']*100:.1f}%")
        print(f"  Fee tier:             {best['fee_label']}")
        print(f"  Avg scalper trades:   {best['mean_scalper_trades']:.0f} "
              f"(WR: {best['mean_scalper_wr']:.1f}%)")
        print(f"  Avg longterm trades:  {best['mean_longterm_trades']:.0f} "
              f"(WR: {best['mean_longterm_wr']:.1f}%)")
        print(f"  Avg profit cycles:    {best['mean_cycles']:.1f}")
        print(f"  Avg swept (cold):     ${best['mean_swept']:.2f}")
        print(f"  Avg scalper→longterm: ${best['mean_to_longterm']:.2f}")
        print(f"  Avg longterm→stock:   ${best['mean_to_stock']:.2f}")
        print(f"  Avg stock fund yield: ${best['mean_stock_yield']:.2f}")
        print(f"  Avg total portfolio:  ${best['mean_total_portfolio']:.2f}")

    print()
    print("=" * 90)
    print("  ACCURACY SENSITIVITY (maker fees, averaged across longterm accuracies)")
    print("=" * 90)
    # Group by scalper accuracy for maker fee tier
    from collections import defaultdict
    by_scalp_acc = defaultdict(list)
    for r in results:
        if r["fee_label"] == "maker":
            by_scalp_acc[r["scalper_accuracy"]].append(r)

    print(f"  {'Scalp Acc':<10} {'Avg Combined':<13} {'Avg Scalper':<12} {'Avg Longterm':<13} {'Avg DD%':<8}")
    print("  " + "-" * 54)
    for acc in sorted(by_scalp_acc.keys()):
        rs = by_scalp_acc[acc]
        avg_comb = statistics.mean(r["mean_combined_pnl"] for r in rs)
        avg_s = statistics.mean(r["mean_scalper_pnl"] for r in rs)
        avg_l = statistics.mean(r["mean_longterm_pnl"] for r in rs)
        avg_dd = statistics.mean(r["mean_combined_dd"] for r in rs)
        print(f"  {acc*100:<10.1f} {avg_comb:>+12.1f}% {avg_s:>+11.1f}% "
              f"{avg_l:>+12.1f}% {avg_dd:>7.1f}%")

    print()

    # Bottom 3
    if len(results) >= 3:
        print("  WORST 3:")
        for r in results[-3:]:
            print(f"    Scalp {r['scalper_accuracy']*100:.1f}% / Long {r['longterm_accuracy']*100:.1f}% "
                  f"/ {r['fee_label']}: {r['mean_combined_pnl']:+.1f}% "
                  f"(DD: {r['mean_combined_dd']:.1f}%)")
    print()


# ── Entry Point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Combined Dual-Bot Simulator")
    parser.add_argument("--runs", type=int, default=20, help="Runs per config (default: 20)")
    parser.add_argument("--configs", type=int, default=50, help="Max configs to test (default: 50)")
    args = parser.parse_args()

    print()
    print("=" * 90)
    print("  COMBINED SIMULATOR — DUAL BOT + STOCK FUND")
    print("  Scalper 10x + Longterm 20x | $200 each | Profit Cycle + Stock Fund")
    print("=" * 90)
    print()

    # Load candle data
    candle_file = os.path.join(CACHE_DIR, "klines_5m_sol.json")
    print(f"  Loading candle data from {candle_file}...")
    with open(candle_file) as f:
        candles = json.load(f)
    print(f"  Loaded {len(candles):,} candles")

    # Load strategy configs (for display)
    scalper_cfg = load_bot_config("scalper", 0.0002)
    longterm_cfg = load_bot_config("longterm", 0.0002)
    print(f"  Scalper:  {scalper_cfg.leverage}x | TP {scalper_cfg.tp_pct}% / SL {scalper_cfg.sl_pct}% "
          f"| beta {scalper_cfg.short_tp_mult}x | timeout {scalper_cfg.timeout_candles * 5 // 60}h")
    print(f"  Longterm: {longterm_cfg.leverage}x | TP {longterm_cfg.tp_pct}% / SL {longterm_cfg.sl_pct}% "
          f"| beta {longterm_cfg.short_tp_mult}x | timeout {longterm_cfg.timeout_candles * 5 // 60}h")
    print()

    # Precompute
    print("  Precomputing candle metadata...", end=" ", flush=True)
    pre = precompute(candles)
    print("done")
    print()

    # Run sweep
    import time
    t0 = time.time()
    data = run_sweep(candles, pre, n_runs=args.runs, n_configs=args.configs)
    elapsed = time.time() - t0

    print(f"\n  Completed in {elapsed:.1f}s ({len(data['sweep_results'])} configs)")

    # Print results
    print_results(data)

    # Save JSON
    out_path = os.path.join(RESULTS_DIR, "combined_simulator.json")
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"  Results saved to: {out_path}")
    print()


if __name__ == "__main__":
    main()
