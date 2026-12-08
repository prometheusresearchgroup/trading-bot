"""
Strategy Optimizer V3 — Real Signals, Directional Trading, Regime-Aware
=========================================================================
Replaces V2's Monte Carlo signal generation with REAL historical indicator
signals from compute_all_historical(). All identified exploitable edges
incorporated: volume anomaly regime gating, BTC-SOL edge triggers,
setup-triggered entries, regime-adaptive weights, derivatives-heavy
selective trading.

Key differences from V2:
  - Signal source: real historical indicator composites (no Monte Carlo)
  - Trading mode: directional-only (no hedge pairs)
  - Regime awareness: classify_regime() per day, weight switching
  - Volume anomaly: SNR 19.6 lead indicator, computed from 5m candles
  - BTC-SOL edges: large move follow, divergence reversal, spread z
  - Setup patterns: squeeze, cascade, accumulation, distribution
  - Weight profiles: 4 profiles (R7, regime-adaptive, deriv-heavy, selective)
  - Leverage range: 3x, 5x, 7x (V2 proved 5x optimal)

Three-phase pipeline:
  Phase 1: Build daily signal table (compute once, ~15s)
  Phase 2: Parameter sweep (192 configs × 3 runs = 576 sims, ~4 min)
  Phase 3: Output analysis + JSON results

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -u -m backtester.strategy_optimizer_v3
  venv/bin/python -u -m backtester.strategy_optimizer_v3 --runs 1 --configs 4  # smoke test
"""

import os
import sys
import json
import math
import random
import statistics
import argparse
from datetime import datetime, date, timezone, timedelta
from dataclasses import dataclass, field, asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indicators.base import IndicatorResult, neutral_result, clamp
from backtester.data_cache import (
    load_all, build_close_map, build_volume_map,
    build_high_map, build_low_map, get_closes_up_to,
)
from backtester.intraday_cache import load_5m
from backtester.historical_indicators import compute_all_historical
from backtester.walk_forward_learner import classify_regime
from backtester.setup_library import scan_all_setups, Setup
from backtester.regime_replay import (
    R7_WEIGHTS, REGIME_WEIGHTS, BEST_PAIR_WEIGHTS,
    dampen_weight, compute_composite_with_weights, signal_direction,
)

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── Dataclasses ──────────────────────────────────────────────────────────────

@dataclass
class DailySignalRow:
    """Pre-computed signals for one calendar day."""
    date_str: str
    regime: str                       # trending_up, trending_down, choppy, unknown
    indicator_results: dict           # {name: IndicatorResult}
    setups: list                      # list of Setup objects active this day
    btc_large_move: float             # BTC daily return if |return| > 2%, else 0
    btc_divergence_long: bool         # BTC>2% AND SOL<-1% → long SOL signal
    spread_z: float                   # SOL/BTC ratio z-score vs 30d rolling
    vol_anomaly_hours: set            # set of hours with volume > 2× 24h avg


@dataclass
class CompositeSignal:
    """Processed daily trading signal."""
    direction: str      # "long", "short", "none"
    score: float        # 0.0-1.0
    confidence: float   # 0.0-1.0
    label: str          # STRONG_BULL, BULL, NEUTRAL, BEAR, STRONG_BEAR
    source: str         # "indicator", "btc_large_move", "btc_divergence"


@dataclass
class SweepConfig:
    """One parameter combination to simulate."""
    name: str
    leverage: int
    tp_pct: float
    sl_pct: float
    fee_rate: float
    weight_profile: str        # "static_R7", "regime_adaptive", "derivatives_heavy", "selective"
    regime_gate: bool          # suppress trading in choppy regimes
    btc_edge_on: bool          # enable BTC-SOL edge triggers
    confidence_leverage: bool  # scale leverage by signal confidence tier


@dataclass
class TradeRecord:
    """One completed trade."""
    entry_idx: int
    entry_price: float
    entry_date: str
    direction: str
    trade_capital: float
    notional: float
    exit_reason: str = ""      # TP, SL, TIMEOUT
    pnl_usd: float = 0.0
    regime: str = ""
    source: str = "indicator"  # indicator, btc_large_move, btc_divergence
    setup_active: str = ""     # setup type if active, else ""
    vol_anomaly_active: bool = False


# ── V2 Cost Model (ported exactly) ──────────────────────────────────────────

MAX_NOTIONAL_USD = 500_000
STARTING_CAPITAL = 200.0
SOL_DAILY_VOLUME = 3_000_000_000
BASE_SLIPPAGE_BPS = 1.0
SLIPPAGE_SCALE = 0.5
FUNDING_RATE_8H = 0.0001

LOSS_TIERS = [
    (500,   0.20),
    (2000,  0.12),
    (5000,  0.08),
    (float("inf"), 0.05),
]
DAILY_PROFIT_TARGET_PCT = 0.15
MIN_CONFIDENCE = 0.55


def get_session(hour: int, weekday: int) -> str:
    if 2 <= hour < 8:
        return "DEAD_ZONE"
    if weekday == 5:
        return "SATURDAY"
    if weekday == 6:
        return "SUNDAY"
    if 13 <= hour < 17:
        return "PEAK"
    if 19 <= hour < 21:
        return "LATE_US"
    return "OFFPEAK"


KELLY_MULT = {
    "PEAK": 1.00, "LATE_US": 0.80, "OFFPEAK": 0.60,
    "SATURDAY": 0.25, "SUNDAY": 0.60, "DEAD_ZONE": 0.00,
}


def get_loss_limit(capital: float) -> float:
    for threshold, limit_pct in LOSS_TIERS:
        if capital < threshold:
            return limit_pct
    return LOSS_TIERS[-1][1]


def calc_slippage(notional: float) -> float:
    market_impact = notional / SOL_DAILY_VOLUME
    return BASE_SLIPPAGE_BPS / 10000 + SLIPPAGE_SCALE * math.sqrt(market_impact)


# ── Weight Profiles ──────────────────────────────────────────────────────────

WEIGHT_PROFILES = {
    "static_R7": {
        "weights": R7_WEIGHTS,
        "regime_aware": False,
    },
    "regime_adaptive": {
        "weights": REGIME_WEIGHTS,  # dict of {regime: weights}
        "regime_aware": True,
    },
    "derivatives_heavy": {
        "weights": {
            "technical": 0.0,
            "derivatives": 0.50,
            "rangefinder": 0.0,
            "sentiment_grok": 0.0,
            "stock_market": 0.30,
            "qqq": 0.0,
            "domestic_market": 0.20,
        },
        "regime_aware": False,
    },
    "selective": {
        "weights": {
            "technical": 0.0,
            "derivatives": 0.40,
            "rangefinder": 0.40,
            "sentiment_grok": 0.10,
            "stock_market": 0.0,
            "qqq": 0.0,
            "domestic_market": 0.10,
        },
        "regime_aware": False,
    },
}

# Signal thresholds (match production strategy_scalper.json)
SIGNAL_THRESHOLDS = {
    "strong_buy": 0.78,
    "buy": 0.62,
    "neutral_low": 0.42,
    "sell": 0.28,
}

# Position sizing (edge-based from V2)
POSITION_SIZE = 0.10  # 10% of capital per trade

# Confidence-tiered leverage multipliers
# When confidence_leverage is ON, scale leverage based on signal strength:
#   STRONG_BULL/BEAR (score > 0.78 or < 0.22): full multiplier
#   BULL/BEAR (score > 0.62 or < 0.38): base leverage
#   Weak signals: reduced leverage
CONFIDENCE_LEVERAGE_TIERS = {
    "STRONG_BULL": 2.0,    # 2× base leverage on highest conviction
    "STRONG_BEAR": 2.0,
    "BULL": 1.0,           # base leverage
    "BEAR": 1.0,
    "btc_divergence": 1.5, # 1.5× for 83.3% accuracy BTC divergence
    "btc_large_move": 1.0, # base for 57.1% accuracy BTC follow
}
MAX_CONFIDENCE_LEVERAGE = 30  # absolute cap regardless of multiplier


# ── Phase 1: Build Daily Signal Table ────────────────────────────────────────

def compute_hourly_volume_anomaly(candles_5m: list[dict], day_str: str) -> set:
    """
    Aggregate 5m volumes into hourly buckets for a given day.
    Flag hours where volume > 2× trailing 24h average.
    Returns set of anomaly hour integers (0-23).

    Implements the SNR 19.6 lead indicator from lead_indicators.json.
    """
    # Find this day's candles and preceding 24h for baseline
    day_date = datetime.strptime(day_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    day_start_ms = int(day_date.timestamp() * 1000)
    day_end_ms = day_start_ms + 86400 * 1000
    baseline_start_ms = day_start_ms - 86400 * 1000

    # Build hourly volume buckets for baseline (prior 24h)
    baseline_hourly = {}
    for c in candles_5m:
        ts = c["ts"]
        if ts < baseline_start_ms or ts >= day_start_ms:
            continue
        dt = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
        h = dt.hour
        baseline_hourly[h] = baseline_hourly.get(h, 0) + c["v"] * c["c"]

    if not baseline_hourly:
        return set()

    avg_hourly_baseline = sum(baseline_hourly.values()) / max(len(baseline_hourly), 1)
    if avg_hourly_baseline <= 0:
        return set()

    # Build hourly volume for this day
    day_hourly = {}
    for c in candles_5m:
        ts = c["ts"]
        if ts < day_start_ms or ts >= day_end_ms:
            continue
        dt = datetime.fromtimestamp(ts / 1000, tz=timezone.utc)
        h = dt.hour
        day_hourly[h] = day_hourly.get(h, 0) + c["v"] * c["c"]

    anomaly_hours = set()
    for h, vol in day_hourly.items():
        if vol > 2.0 * avg_hourly_baseline:
            anomaly_hours.add(h)

    return anomaly_hours


def compute_btc_edge_signals(
    day_str: str,
    sol_close_map: dict,
    btc_close_map: dict,
) -> tuple[float, bool, float]:
    """
    Compute three BTC-SOL edge signals for a given day:
    1. BTC large move follow (57.1% acc, n=196): |BTC daily return| > 2%
    2. Divergence reversal (83.3% acc, n=6): BTC>2% AND SOL<-1%
    3. Spread z-score: SOL/BTC ratio z vs 30-day rolling

    Returns (btc_large_move, btc_divergence_long, spread_z).
    """
    target_date = date.fromisoformat(day_str)
    prev_date = (target_date - timedelta(days=1)).isoformat()

    btc_today = btc_close_map.get(day_str, 0)
    btc_prev = btc_close_map.get(prev_date, 0)
    sol_today = sol_close_map.get(day_str, 0)
    sol_prev = sol_close_map.get(prev_date, 0)

    # BTC daily return
    btc_ret = 0.0
    if btc_prev > 0:
        btc_ret = (btc_today - btc_prev) / btc_prev * 100

    # SOL daily return
    sol_ret = 0.0
    if sol_prev > 0:
        sol_ret = (sol_today - sol_prev) / sol_prev * 100

    # 1. BTC large move
    btc_large_move = btc_ret if abs(btc_ret) > 2.0 else 0.0

    # 2. Divergence reversal: BTC up >2%, SOL down >1%
    btc_divergence_long = btc_ret > 2.0 and sol_ret < -1.0

    # 3. Spread z-score (SOL/BTC ratio vs 30-day rolling)
    spread_z = 0.0
    if btc_today > 0 and sol_today > 0:
        current_ratio = sol_today / btc_today

        # Get 30-day rolling ratios
        ratios = []
        for i in range(30):
            d = (target_date - timedelta(days=i + 1)).isoformat()
            s = sol_close_map.get(d, 0)
            b = btc_close_map.get(d, 0)
            if s > 0 and b > 0:
                ratios.append(s / b)

        if len(ratios) >= 10:
            mean_r = statistics.mean(ratios)
            std_r = statistics.stdev(ratios) if len(ratios) > 1 else 0.001
            if std_r > 0:
                spread_z = (current_ratio - mean_r) / std_r

    return btc_large_move, btc_divergence_long, spread_z


def build_daily_signal_table(
    daily_cache: dict,
    candles_5m_sol: list[dict],
) -> dict[str, DailySignalRow]:
    """
    Phase 1: Build the daily signal table.
    For each calendar day in the candle data, compute:
      - All 7 historical indicator results
      - Regime classification
      - Active setups
      - BTC-SOL edge signals
      - Volume anomaly hours

    Returns dict keyed by date string "YYYY-MM-DD".
    """
    print("  Phase 1: Building daily signal table...")

    # Build maps from cache
    sol_ohlcv = daily_cache["sol"]
    sol_close_map = {r["date"]: r["close"] for r in sol_ohlcv}
    sol_vol_map = {r["date"]: r.get("volume", 0) for r in sol_ohlcv}
    btc_close_map = {r["date"]: r["close"] for r in daily_cache["btc"]}
    deriv_map = {r["date"]: r for r in daily_cache.get("deriv_sol", [])}

    # Determine date range from 5m candle data
    first_ts = candles_5m_sol[0]["ts"]
    last_ts = candles_5m_sol[-1]["ts"]
    first_date = datetime.fromtimestamp(first_ts / 1000, tz=timezone.utc).date()
    last_date = datetime.fromtimestamp(last_ts / 1000, tz=timezone.utc).date()

    # Build date range (skip first 60 days for indicator warmup)
    all_dates = []
    d = first_date + timedelta(days=60)
    while d <= last_date:
        all_dates.append(d)
        d += timedelta(days=1)

    print(f"    Date range: {all_dates[0]} → {all_dates[-1]} ({len(all_dates)} days)")

    # Pre-scan all setups
    setup_date_range = [d for d in all_dates if d.isoformat() in sol_close_map]
    all_setups = scan_all_setups(sol_close_map, sol_vol_map, btc_close_map,
                                  deriv_map, setup_date_range)
    setups_by_date = {}
    for s in all_setups:
        setups_by_date.setdefault(s.date, []).append(s)

    print(f"    Setups found: {len(all_setups)} across {len(setups_by_date)} days")

    # Build 5m candle index by day for volume anomaly
    candles_by_day_range = {}
    for c in candles_5m_sol:
        day = datetime.fromtimestamp(c["ts"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        if day not in candles_by_day_range:
            candles_by_day_range[day] = []
        candles_by_day_range[day].append(c)

    # Process each day
    table = {}
    regime_counts = {"trending_up": 0, "trending_down": 0, "choppy": 0, "unknown": 0}
    indicator_count = 0
    btc_edge_count = 0
    vol_anomaly_days = 0

    for i, target_date in enumerate(all_dates):
        day_str = target_date.isoformat()

        # Skip if no price data
        if day_str not in sol_close_map:
            continue

        # 1. Indicator results
        try:
            indicator_results = compute_all_historical(target_date, "SOL", daily_cache)
            indicator_count += 1
        except Exception:
            continue

        # 2. Regime classification
        sol_closes = get_closes_up_to(sol_close_map, target_date, 60)
        regime = classify_regime(sol_closes)
        regime_counts[regime] += 1

        # 3. BTC-SOL edge signals
        btc_large_move, btc_div_long, spread_z = compute_btc_edge_signals(
            day_str, sol_close_map, btc_close_map)
        if btc_large_move != 0 or btc_div_long:
            btc_edge_count += 1

        # 4. Volume anomaly hours (from 5m candles)
        # Use the day's 5m candles + prior day for baseline
        day_candles = candles_by_day_range.get(day_str, [])
        prev_day_str = (target_date - timedelta(days=1)).isoformat()
        prev_candles = candles_by_day_range.get(prev_day_str, [])
        combined_candles = prev_candles + day_candles
        vol_anomaly_hours = compute_hourly_volume_anomaly(combined_candles, day_str)
        if vol_anomaly_hours:
            vol_anomaly_days += 1

        # 5. Setups
        day_setups = setups_by_date.get(day_str, [])

        table[day_str] = DailySignalRow(
            date_str=day_str,
            regime=regime,
            indicator_results=indicator_results,
            setups=day_setups,
            btc_large_move=btc_large_move,
            btc_divergence_long=btc_div_long,
            spread_z=spread_z,
            vol_anomaly_hours=vol_anomaly_hours,
        )

        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(all_dates)} days processed...")

    print(f"    Done: {len(table)} days with valid signals")
    print(f"    Indicators computed: {indicator_count}")
    print(f"    Regimes: {regime_counts}")
    print(f"    BTC edge trigger days: {btc_edge_count}")
    print(f"    Volume anomaly days: {vol_anomaly_days}")

    return table


# ── Phase 2: Simulation Loop ────────────────────────────────────────────────

def get_daily_signal(
    row: DailySignalRow,
    config: SweepConfig,
    noise_rng: random.Random,
    noise_sigma: float,
) -> CompositeSignal:
    """
    Compute the trading signal for a given day based on the daily signal row
    and the sweep configuration's weight profile.

    Returns CompositeSignal with direction, score, confidence, label, source.
    """
    profile = WEIGHT_PROFILES[config.weight_profile]

    # Select weights
    if profile["regime_aware"]:
        weights = profile["weights"].get(row.regime, R7_WEIGHTS)
    else:
        weights = profile["weights"]

    # Compute composite via regime_replay's function
    composite = compute_composite_with_weights(
        row.indicator_results, weights, SIGNAL_THRESHOLDS
    )

    score = composite["score"]
    confidence = composite["confidence"]
    label = composite["signal_label"]

    # Add small noise for robustness testing
    if noise_sigma > 0:
        score = clamp(score + noise_rng.gauss(0, noise_sigma))
        # Re-derive label from noisy score
        if score >= SIGNAL_THRESHOLDS["strong_buy"]:
            label = "STRONG_BULL"
        elif score >= SIGNAL_THRESHOLDS["buy"]:
            label = "BULL"
        elif score >= SIGNAL_THRESHOLDS["neutral_low"]:
            label = "NEUTRAL"
        elif score >= SIGNAL_THRESHOLDS["sell"]:
            label = "BEAR"
        else:
            label = "STRONG_BEAR"

    direction = signal_direction({"signal_label": label, "score": score, "confidence": confidence})
    source = "indicator"

    # Regime gate: suppress trading in choppy regimes
    if config.regime_gate and row.regime == "choppy":
        return CompositeSignal("none", score, confidence, label, "regime_gated")

    # Selective profile: require higher confidence
    if config.weight_profile == "selective" and confidence < 0.60:
        return CompositeSignal("none", score, confidence, label, "low_confidence")

    # If no directional signal from indicators, check BTC edge triggers
    if direction == "none" and config.btc_edge_on:
        # BTC divergence reversal (83.3% accuracy)
        if row.btc_divergence_long:
            return CompositeSignal("long", 0.65, 0.60, "BULL", "btc_divergence")

        # BTC large move follow (57.1% accuracy)
        if row.btc_large_move != 0:
            btc_dir = "long" if row.btc_large_move > 0 else "short"
            return CompositeSignal(btc_dir, 0.57, 0.55, "BULL" if btc_dir == "long" else "BEAR",
                                   "btc_large_move")

    # Setup boost: if aligned setup is active, boost confidence
    if direction != "none" and row.setups:
        for setup in row.setups:
            aligned = False
            if direction == "long" and setup.setup_type in ("SHORT_SQUEEZE_SETUP", "ACCUMULATION",
                                                              "BTC_DIVERGENCE_SOL_WEAK"):
                aligned = True
            elif direction == "short" and setup.setup_type in ("LONG_SQUEEZE_SETUP", "DISTRIBUTION",
                                                                 "BTC_DIVERGENCE_SOL_STRONG"):
                aligned = True
            if aligned:
                confidence = min(1.0, confidence + 0.05 * setup.strength)

    # Spread z-score modifier: if SOL overextended relative to BTC, reduce confidence for longs
    if direction == "long" and row.spread_z > 1.5:
        confidence *= 0.85  # reduce confidence when SOL is overextended vs BTC
    elif direction == "short" and row.spread_z < -1.5:
        confidence *= 0.85

    return CompositeSignal(direction, score, confidence, label, source)


def simulate_run(
    candles: list[dict],
    pre: dict,
    daily_table: dict[str, DailySignalRow],
    config: SweepConfig,
    seed: int,
    noise_sigma: float = 0.02,
) -> dict:
    """
    Phase 2: Simulate one run through all candles with the given config.
    Uses real daily signals from the pre-computed table.
    Directional-only trading (no hedge pairs).
    V2's exact cost model preserved.
    """
    noise_rng = random.Random(seed)
    sessions = pre["sessions"]
    vol_blocked = pre["vol_blocked"]
    candle_day_strs = pre["candle_day_strs"]

    capital = STARTING_CAPITAL
    peak_capital = capital
    max_drawdown = 0.0
    trades_list: list[TradeRecord] = []
    pnl_history = []

    # Daily risk tracking
    current_day = ""
    daily_pnl = 0.0
    daily_circuit_breaker = False
    daily_target_hit = False

    # Cached daily signal
    last_signal_date = ""
    cached_signal: CompositeSignal | None = None

    last_signal_idx = -6
    in_trade = False
    trade_entry_idx = 0
    trade_entry_price = 0.0
    trade_direction = ""
    trade_source = ""
    trade_setup = ""
    trade_vol_anomaly = False
    trade_regime = ""
    trade_leverage = config.leverage  # may be scaled by confidence

    n = len(candles)

    for idx in range(288, n):
        candle = candles[idx]
        session = sessions[idx]
        kelly = KELLY_MULT.get(session, 0)
        day_str = candle_day_strs[idx]

        # Daily reset
        if day_str != current_day:
            current_day = day_str
            daily_pnl = 0.0
            daily_circuit_breaker = False
            daily_target_hit = False

        # ── Check active trade ──────────────────────────────────────────────
        if in_trade:
            elapsed = idx - trade_entry_idx
            entry_price = trade_entry_price
            high = candle["h"]
            low = candle["l"]
            close_price = candle["c"]

            if trade_direction == "long":
                up_move = (high - entry_price) / entry_price * 100
                down_move = (entry_price - low) / entry_price * 100
            else:
                up_move = (entry_price - low) / entry_price * 100
                down_move = (high - entry_price) / entry_price * 100

            tp_hit = up_move >= config.tp_pct
            sl_hit = down_move >= config.sl_pct

            # Timeout: derive from TP (wider TP = longer timeout)
            timeout_candles = int(12 * config.tp_pct / 0.85)
            timeout = elapsed >= timeout_candles

            # SL priority over TP on same candle (conservative)
            if tp_hit and sl_hit:
                tp_hit = False

            if tp_hit or sl_hit or timeout:
                trade_capital_used = POSITION_SIZE * capital * kelly
                if trade_capital_used <= 0:
                    in_trade = False
                    continue

                # Use the per-trade leverage (may be confidence-scaled)
                effective_lev = trade_leverage

                raw_notional = trade_capital_used * effective_lev
                notional = min(raw_notional, MAX_NOTIONAL_USD)
                if raw_notional > MAX_NOTIONAL_USD:
                    trade_capital_used = MAX_NOTIONAL_USD / effective_lev

                # Fees (entry + exit)
                fee = notional * config.fee_rate * 2

                # Slippage
                slip = calc_slippage(notional) * notional * 2

                # Funding cost
                funding_periods = elapsed / 96
                funding = notional * FUNDING_RATE_8H * funding_periods

                # P&L — directional only (no hedge)
                if tp_hit:
                    raw_pnl = config.tp_pct / 100 * effective_lev * trade_capital_used
                    exit_reason = "TP"
                elif sl_hit:
                    raw_pnl = -config.sl_pct / 100 * effective_lev * trade_capital_used
                    exit_reason = "SL"
                else:  # Timeout
                    if trade_direction == "long":
                        move = (close_price - entry_price) / entry_price
                    else:
                        move = (entry_price - close_price) / entry_price
                    raw_pnl = move * effective_lev * trade_capital_used
                    exit_reason = "TIMEOUT"

                net_pnl = raw_pnl - fee - funding - slip
                capital += net_pnl
                pnl_history.append(net_pnl)
                daily_pnl += net_pnl

                trades_list.append(TradeRecord(
                    entry_idx=trade_entry_idx,
                    entry_price=trade_entry_price,
                    entry_date=candle_day_strs[trade_entry_idx],
                    direction=trade_direction,
                    trade_capital=trade_capital_used,
                    notional=notional,
                    exit_reason=exit_reason,
                    pnl_usd=net_pnl,
                    regime=trade_regime,
                    source=trade_source,
                    setup_active=trade_setup,
                    vol_anomaly_active=trade_vol_anomaly,
                ))

                in_trade = False

                # Daily risk checks
                loss_limit = capital * get_loss_limit(capital)
                if daily_pnl <= -loss_limit:
                    daily_circuit_breaker = True
                if not daily_target_hit and daily_pnl >= capital * DAILY_PROFIT_TARGET_PCT:
                    daily_target_hit = True

                # Drawdown tracking
                if capital > peak_capital:
                    peak_capital = capital
                dd = (peak_capital - capital) / peak_capital * 100 if peak_capital > 0 else 0
                max_drawdown = max(max_drawdown, dd)

                if capital <= 0:
                    capital = 0
                    break

        # ── Check for new entry ──────────────────────────────────────────────
        dynamic_interval = 3 if session in ("PEAK", "LATE_US") else 6
        if (not in_trade
                and kelly > 0
                and not vol_blocked[idx]
                and not daily_circuit_breaker
                and idx - last_signal_idx >= dynamic_interval
                and capital > 5.0):

            # After profit target: skip most signals
            if daily_target_hit:
                if noise_rng.random() > 0.25:
                    last_signal_idx = idx
                    continue

            last_signal_idx = idx

            # Get daily signal (compute once per day)
            if day_str != last_signal_date:
                row = daily_table.get(day_str)
                if row is None:
                    last_signal_date = day_str
                    cached_signal = None
                    continue
                cached_signal = get_daily_signal(row, config, noise_rng, noise_sigma)
                last_signal_date = day_str

            if cached_signal is None or cached_signal.direction == "none":
                continue

            # Confidence gate
            if cached_signal.confidence < MIN_CONFIDENCE:
                continue

            trade_capital_used = POSITION_SIZE * capital * kelly
            if trade_capital_used < 2.0:
                continue

            # Volume anomaly timing: check if current hour is an anomaly hour
            row = daily_table.get(day_str)
            current_hour = pre["hours"][idx]
            vol_anomaly = row is not None and current_hour in row.vol_anomaly_hours

            # Compute effective leverage (confidence-tiered if enabled)
            if config.confidence_leverage:
                lev_mult = CONFIDENCE_LEVERAGE_TIERS.get(
                    cached_signal.source if cached_signal.source.startswith("btc_") else cached_signal.label,
                    1.0,
                )
                trade_leverage = min(int(config.leverage * lev_mult), MAX_CONFIDENCE_LEVERAGE)
            else:
                trade_leverage = config.leverage

            # Enter trade
            trade_direction = cached_signal.direction
            trade_entry_price = candle["o"]
            trade_entry_idx = idx
            trade_source = cached_signal.source
            trade_regime = row.regime if row else "unknown"
            trade_setup = ""
            trade_vol_anomaly = vol_anomaly

            # Track setup type if active
            if row and row.setups:
                setup_types = [s.setup_type for s in row.setups]
                trade_setup = setup_types[0] if setup_types else ""

            in_trade = True

    # ── Compute summary metrics ──────────────────────────────────────────────
    total_pnl_pct = (capital - STARTING_CAPITAL) / STARTING_CAPITAL * 100
    wins = sum(1 for t in trades_list if t.pnl_usd > 0)
    losses = sum(1 for t in trades_list if t.pnl_usd <= 0)
    total_trades = len(trades_list)
    win_rate = wins / total_trades * 100 if total_trades > 0 else 0

    if len(pnl_history) > 1:
        avg_pnl = statistics.mean(pnl_history)
        std_pnl = statistics.stdev(pnl_history)
        sharpe = avg_pnl / std_pnl * math.sqrt(len(pnl_history)) if std_pnl > 0 else 0
    else:
        sharpe = 0

    total_fees = sum(t.notional * config.fee_rate * 2 for t in trades_list)
    total_slippage = sum(calc_slippage(t.notional) * t.notional * 2 for t in trades_list)

    # Regime breakdown
    regime_pnl = {}
    regime_trades_count = {}
    regime_wins = {}
    for t in trades_list:
        r = t.regime
        regime_pnl[r] = regime_pnl.get(r, 0) + t.pnl_usd
        regime_trades_count[r] = regime_trades_count.get(r, 0) + 1
        if t.pnl_usd > 0:
            regime_wins[r] = regime_wins.get(r, 0) + 1

    # Source breakdown
    source_pnl = {}
    source_count = {}
    source_wins = {}
    for t in trades_list:
        s = t.source
        source_pnl[s] = source_pnl.get(s, 0) + t.pnl_usd
        source_count[s] = source_count.get(s, 0) + 1
        if t.pnl_usd > 0:
            source_wins[s] = source_wins.get(s, 0) + 1

    # Setup vs regular trade comparison
    setup_trades = [t for t in trades_list if t.setup_active]
    regular_trades = [t for t in trades_list if not t.setup_active]
    setup_pnl = sum(t.pnl_usd for t in setup_trades)
    regular_pnl = sum(t.pnl_usd for t in regular_trades)
    setup_wr = sum(1 for t in setup_trades if t.pnl_usd > 0) / len(setup_trades) * 100 if setup_trades else 0
    regular_wr = sum(1 for t in regular_trades if t.pnl_usd > 0) / len(regular_trades) * 100 if regular_trades else 0

    # Volume anomaly effectiveness
    vol_anomaly_trades = [t for t in trades_list if t.vol_anomaly_active]
    non_vol_trades = [t for t in trades_list if not t.vol_anomaly_active]
    vol_anomaly_wr = sum(1 for t in vol_anomaly_trades if t.pnl_usd > 0) / len(vol_anomaly_trades) * 100 if vol_anomaly_trades else 0
    non_vol_wr = sum(1 for t in non_vol_trades if t.pnl_usd > 0) / len(non_vol_trades) * 100 if non_vol_trades else 0

    return {
        "total_pnl_pct": round(total_pnl_pct, 2),
        "ending_capital": round(capital, 2),
        "trades": total_trades,
        "win_rate": round(win_rate, 1),
        "max_drawdown": round(max_drawdown, 2),
        "sharpe": round(sharpe, 3),
        "total_fees": round(total_fees, 2),
        "total_slippage": round(total_slippage, 2),
        "bankrupt": capital <= 0,
        # Regime breakdown
        "regime_pnl": {k: round(v, 2) for k, v in regime_pnl.items()},
        "regime_trades": regime_trades_count,
        "regime_wins": regime_wins,
        # Source breakdown
        "source_pnl": {k: round(v, 2) for k, v in source_pnl.items()},
        "source_count": source_count,
        "source_wins": source_wins,
        # Setup vs regular
        "setup_trades": len(setup_trades),
        "setup_pnl": round(setup_pnl, 2),
        "setup_wr": round(setup_wr, 1),
        "regular_trades": len(regular_trades),
        "regular_pnl": round(regular_pnl, 2),
        "regular_wr": round(regular_wr, 1),
        # Volume anomaly
        "vol_anomaly_trades": len(vol_anomaly_trades),
        "vol_anomaly_wr": round(vol_anomaly_wr, 1),
        "non_vol_trades": len(non_vol_trades),
        "non_vol_wr": round(non_vol_wr, 1),
    }


def precompute_candle_data(candles: list[dict]) -> dict:
    """Pre-compute hour/weekday/session/vol_gate/day_str for all candles."""
    n = len(candles)
    hours = [0] * n
    weekdays = [0] * n
    sessions = [""] * n
    vol_blocked = [False] * n
    candle_day_strs = [""] * n

    for i, c in enumerate(candles):
        dt = datetime.fromtimestamp(c["ts"] / 1000, tz=timezone.utc)
        hours[i] = dt.hour
        weekdays[i] = dt.weekday()
        sessions[i] = get_session(hours[i], weekdays[i])
        candle_day_strs[i] = dt.strftime("%Y-%m-%d")

    # Vol gate (same as V2)
    for i in range(288, n):
        price = candles[i]["c"]
        if price <= 0:
            vol_blocked[i] = True
            continue

        trs = []
        for j in range(i - 288, i):
            h = candles[j + 1]["h"]
            l = candles[j + 1]["l"]
            pc = candles[j]["c"]
            tr = max(h - l, abs(h - pc), abs(l - pc))
            trs.append(tr)

        atr_short = sum(trs[-12:]) / 12
        atr_long = sum(trs) / 288
        atr_pct = atr_short / price * 100

        if atr_pct < 0.15 or (atr_short / atr_long if atr_long > 0 else 1) > 2.5:
            vol_blocked[i] = True

    blocked_pct = sum(vol_blocked) / n * 100
    print(f"  Vol gate: {blocked_pct:.1f}% candles blocked")

    return {
        "hours": hours, "weekdays": weekdays, "sessions": sessions,
        "vol_blocked": vol_blocked, "candle_day_strs": candle_day_strs,
    }


# ── Sweep Config Generator ──────────────────────────────────────────────────

def generate_sweep_configs(max_configs: int = 0, mode: str = "full") -> list[SweepConfig]:
    """
    Generate parameter sweep configurations.

    mode="full": Original 384 configs (3 lev × 4 TP × 2 fee × 4 prof × 2 rg × 2 btc)
    mode="high_leverage": Focus on higher leverages with confidence scaling.
        Tests 5x/7x/10x/15x/20x base leverage with confidence_leverage ON/OFF,
        locked to best V3 findings: maker fees, BTC edge ON, wider TP/SL.
    """
    configs = []

    if mode == "high_leverage":
        # High-leverage experiment: lock to best settings, vary leverage + confidence scaling
        for leverage in [5, 7, 10, 15, 20]:
            for tp, sl in [(1.5, 1.05), (2.0, 1.4), (3.0, 2.1)]:
                for profile in ["static_R7", "regime_adaptive", "selective"]:
                    for conf_lev in [True, False]:
                        name = (f"{profile}|{leverage}x|TP{tp}|maker"
                                f"|btcY|clev{'Y' if conf_lev else 'N'}")
                        configs.append(SweepConfig(
                            name=name,
                            leverage=leverage,
                            tp_pct=tp,
                            sl_pct=sl,
                            fee_rate=0.0002,  # maker only (proven best)
                            weight_profile=profile,
                            regime_gate=False,  # proven marginal
                            btc_edge_on=True,   # proven +60% alpha
                            confidence_leverage=conf_lev,
                        ))
    else:
        # Full sweep (original V3)
        for leverage in [3, 5, 7]:
            for tp, sl in [(0.7, 0.49), (1.0, 0.7), (1.5, 1.05), (2.0, 1.4)]:
                for fee_name, fee in [("maker", 0.0002), ("taker", 0.0005)]:
                    for profile in ["static_R7", "regime_adaptive", "derivatives_heavy", "selective"]:
                        for regime_gate in [True, False]:
                            for btc_edge in [True, False]:
                                name = (f"{profile}|{leverage}x|TP{tp}|{fee_name}"
                                        f"|rg{'Y' if regime_gate else 'N'}"
                                        f"|btc{'Y' if btc_edge else 'N'}")
                                configs.append(SweepConfig(
                                    name=name,
                                    leverage=leverage,
                                    tp_pct=tp,
                                    sl_pct=sl,
                                    fee_rate=fee,
                                    weight_profile=profile,
                                    regime_gate=regime_gate,
                                    btc_edge_on=btc_edge,
                                    confidence_leverage=False,
                                ))

    if max_configs > 0:
        configs = configs[:max_configs]

    return configs


# ── Phase 3: Results & Analysis ──────────────────────────────────────────────

def print_results(all_results: list[dict], configs: list[SweepConfig]):
    """Print ranked results + 5 analysis sections."""

    ranked = sorted(all_results, key=lambda r: r["mean_pnl"], reverse=True)

    # ── Top 20 ranked table ──────────────────────────────────────────────────
    print(f"\n{'='*110}")
    print(f"  V3 STRATEGY OPTIMIZER — TOP 20 CONFIGS (${STARTING_CAPITAL:.0f} start, directional-only)")
    print(f"{'='*110}")
    print(f"  {'#':<4} {'Profile':<18} {'Lev':>4} {'TP%':>5} {'Fee':>6} {'RG':>3} {'BTC':>4} {'CL':>3} "
          f"{'Mean PnL':>10} {'End$':>8} {'Trades':>7} {'WR%':>5} {'DD%':>6} {'Sharpe':>7}")
    print(f"  {'-'*105}")

    for i, r in enumerate(ranked[:20]):
        fee_label = "maker" if r["fee_rate"] < 0.0003 else "taker"
        rg = "Y" if r["regime_gate"] else "N"
        btc = "Y" if r["btc_edge"] else "N"
        cl = "Y" if r.get("conf_lev") else "N"
        print(f"  {i+1:<4} {r['profile']:<18} {r['leverage']:>3}x {r['tp_pct']:>4.1f}% "
              f"{fee_label:>6} {rg:>3} {btc:>4} {cl:>3} "
              f"{r['mean_pnl']:>+9.1f}% ${r['avg_ending']:>7.0f} "
              f"{r['avg_trades']:>7.0f} {r['avg_wr']:>4.1f}% "
              f"{r['avg_dd']:>5.1f}% {r['avg_sharpe']:>6.3f}")

    # ── Bottom 5 ─────────────────────────────────────────────────────────────
    print(f"\n  BOTTOM 5:")
    for i, r in enumerate(ranked[-5:]):
        fee_label = "maker" if r["fee_rate"] < 0.0003 else "taker"
        rg = "Y" if r["regime_gate"] else "N"
        btc = "Y" if r["btc_edge"] else "N"
        cl = "Y" if r.get("conf_lev") else "N"
        print(f"  {len(ranked)-4+i:<4} {r['profile']:<18} {r['leverage']:>3}x {r['tp_pct']:>4.1f}% "
              f"{fee_label:>6} {rg:>3} {btc:>4} {cl:>3} "
              f"{r['mean_pnl']:>+9.1f}% ${r['avg_ending']:>7.0f}")

    # ── Analysis by dimension ────────────────────────────────────────────────
    print(f"\n{'='*110}")
    print(f"  ANALYSIS BY DIMENSION")
    print(f"{'='*110}")

    for dim_name, dim_key in [("Weight Profile", "profile"), ("Leverage", "leverage"),
                               ("Take Profit", "tp_pct"), ("Fee Tier", "fee_rate"),
                               ("Regime Gate", "regime_gate"), ("BTC Edge", "btc_edge"),
                               ("Confidence Leverage", "conf_lev")]:
        print(f"\n  By {dim_name}:")
        values = sorted(set(r[dim_key] for r in ranked))
        for val in values:
            subset = [r for r in ranked if r[dim_key] == val]
            avg_pnl = statistics.mean(r["mean_pnl"] for r in subset)
            avg_end = statistics.mean(r["avg_ending"] for r in subset)
            avg_trades = statistics.mean(r["avg_trades"] for r in subset)
            avg_wr = statistics.mean(r["avg_wr"] for r in subset)

            if dim_key == "fee_rate":
                label = "maker 0.02%" if val < 0.0003 else "taker 0.05%"
            elif dim_key == "leverage":
                label = f"{val}x"
            elif dim_key == "tp_pct":
                label = f"TP {val:.1f}%"
            elif dim_key in ("regime_gate", "btc_edge", "conf_lev"):
                label = "ON" if val else "OFF"
            else:
                label = str(val)
            print(f"    {label:<20}: Mean {avg_pnl:>+8.1f}%  End$ ${avg_end:>8.0f}  "
                  f"Trades {avg_trades:>5.0f}  WR {avg_wr:>5.1f}%")

    # ── Regime P&L breakdown (aggregate across best 10 configs) ──────────────
    print(f"\n{'='*110}")
    print(f"  REGIME PERFORMANCE (Top 10 configs)")
    print(f"{'='*110}")

    top10 = ranked[:10]
    all_regimes = set()
    for r in top10:
        all_regimes.update(r.get("regime_pnl", {}).keys())

    for regime in sorted(all_regimes):
        pnls = [r.get("regime_pnl", {}).get(regime, 0) for r in top10]
        trades_counts = [r.get("regime_trades", {}).get(regime, 0) for r in top10]
        wins_counts = [r.get("regime_wins", {}).get(regime, 0) for r in top10]
        avg_pnl = statistics.mean(pnls) if pnls else 0
        avg_trades = statistics.mean(trades_counts) if trades_counts else 0
        total_wins = sum(wins_counts)
        total_trades_r = sum(trades_counts)
        wr = total_wins / total_trades_r * 100 if total_trades_r > 0 else 0
        print(f"  {regime:<18} Avg PnL: ${avg_pnl:>+8.2f}  Avg trades: {avg_trades:>5.0f}  WR: {wr:>5.1f}%")

    # ── BTC edge trigger performance ─────────────────────────────────────────
    print(f"\n{'='*110}")
    print(f"  BTC EDGE TRIGGER PERFORMANCE (Top 10 configs)")
    print(f"{'='*110}")

    all_sources = set()
    for r in top10:
        all_sources.update(r.get("source_count", {}).keys())

    for src in sorted(all_sources):
        pnls = [r.get("source_pnl", {}).get(src, 0) for r in top10]
        counts = [r.get("source_count", {}).get(src, 0) for r in top10]
        wins_s = [r.get("source_wins", {}).get(src, 0) for r in top10]
        avg_pnl = statistics.mean(pnls) if pnls else 0
        avg_count = statistics.mean(counts) if counts else 0
        total_wins_s = sum(wins_s)
        total_count_s = sum(counts)
        wr = total_wins_s / total_count_s * 100 if total_count_s > 0 else 0
        print(f"  {src:<20} Avg PnL: ${avg_pnl:>+8.2f}  Avg count: {avg_count:>5.0f}  WR: {wr:>5.1f}%")

    # ── Setup vs regular trade comparison ────────────────────────────────────
    print(f"\n{'='*110}")
    print(f"  SETUP-TRIGGERED vs REGULAR TRADES (Top 10 configs)")
    print(f"{'='*110}")

    setup_pnls = [r.get("setup_pnl", 0) for r in top10]
    setup_counts = [r.get("setup_trades", 0) for r in top10]
    setup_wrs = [r.get("setup_wr", 0) for r in top10]
    reg_pnls = [r.get("regular_pnl", 0) for r in top10]
    reg_counts = [r.get("regular_trades", 0) for r in top10]
    reg_wrs = [r.get("regular_wr", 0) for r in top10]

    print(f"  Setup trades:   Avg PnL ${statistics.mean(setup_pnls):>+8.2f}  "
          f"Count {statistics.mean(setup_counts):>5.0f}  WR {statistics.mean(setup_wrs):>5.1f}%")
    print(f"  Regular trades: Avg PnL ${statistics.mean(reg_pnls):>+8.2f}  "
          f"Count {statistics.mean(reg_counts):>5.0f}  WR {statistics.mean(reg_wrs):>5.1f}%")

    # ── Volume anomaly effectiveness ─────────────────────────────────────────
    print(f"\n{'='*110}")
    print(f"  VOLUME ANOMALY GATE EFFECTIVENESS (Top 10 configs)")
    print(f"{'='*110}")

    va_counts = [r.get("vol_anomaly_trades", 0) for r in top10]
    va_wrs = [r.get("vol_anomaly_wr", 0) for r in top10]
    nva_counts = [r.get("non_vol_trades", 0) for r in top10]
    nva_wrs = [r.get("non_vol_wr", 0) for r in top10]

    print(f"  During vol anomaly:    Count {statistics.mean(va_counts):>5.0f}  WR {statistics.mean(va_wrs):>5.1f}%")
    print(f"  Normal volume:         Count {statistics.mean(nva_counts):>5.0f}  WR {statistics.mean(nva_wrs):>5.1f}%")

    # ── Optimal config ───────────────────────────────────────────────────────
    best = ranked[0]
    print(f"\n{'='*110}")
    print(f"  OPTIMAL CONFIGURATION")
    print(f"{'='*110}")
    print(f"  Profile:    {best['profile']}")
    print(f"  Leverage:   {best['leverage']}x")
    print(f"  TP/SL:      {best['tp_pct']}% / {best['sl_pct']}%")
    print(f"  Fee tier:   {'maker' if best['fee_rate'] < 0.0003 else 'taker'}")
    print(f"  Regime gate: {'ON' if best['regime_gate'] else 'OFF'}")
    print(f"  BTC edge:   {'ON' if best['btc_edge'] else 'OFF'}")
    print(f"  Conf leverage: {'ON' if best.get('conf_lev') else 'OFF'}")
    print(f"  Mean PnL:   {best['mean_pnl']:+.1f}% (${STARTING_CAPITAL:.0f} → ${best['avg_ending']:,.0f})")
    print(f"  Avg trades: {best['avg_trades']:.0f}")
    print(f"  Win rate:   {best['avg_wr']:.1f}%")
    print(f"  Max DD:     {best['avg_dd']:.1f}%")
    print(f"  Sharpe:     {best['avg_sharpe']:.3f}")
    print()


def run_sweep(
    candles: list[dict],
    daily_table: dict[str, DailySignalRow],
    configs: list[SweepConfig],
    n_runs: int = 3,
    noise_sigma: float = 0.02,
) -> list[dict]:
    """Run the full parameter sweep."""
    pre = precompute_candle_data(candles)

    print(f"\n  Phase 2: Parameter sweep")
    print(f"  {len(configs)} configs × {n_runs} runs = {len(configs) * n_runs} simulations")
    print(f"  Starting capital: ${STARTING_CAPITAL:.0f}")
    print(f"  Noise sigma: {noise_sigma}")
    print(f"  Max notional: ${MAX_NOTIONAL_USD:,.0f}\n")

    results = []
    best_pnl = -999
    best_name = ""

    for i, config in enumerate(configs):
        run_pnls = []
        run_results = []

        for run in range(n_runs):
            r = simulate_run(candles, pre, daily_table, config,
                             seed=run * 10000 + i, noise_sigma=noise_sigma)
            run_pnls.append(r["total_pnl_pct"])
            run_results.append(r)

        mean_pnl = statistics.mean(run_pnls)
        avg_trades = statistics.mean(r["trades"] for r in run_results)
        avg_wr = statistics.mean(r["win_rate"] for r in run_results)
        avg_dd = statistics.mean(r["max_drawdown"] for r in run_results)
        avg_sharpe = statistics.mean(r["sharpe"] for r in run_results)
        avg_ending = statistics.mean(r["ending_capital"] for r in run_results)
        profitable = sum(1 for p in run_pnls if p > 0) / n_runs * 100

        # Aggregate regime/source/setup/vol_anomaly from runs
        agg_regime_pnl = {}
        agg_regime_trades = {}
        agg_regime_wins = {}
        agg_source_pnl = {}
        agg_source_count = {}
        agg_source_wins = {}

        for r in run_results:
            for k, v in r.get("regime_pnl", {}).items():
                agg_regime_pnl[k] = agg_regime_pnl.get(k, 0) + v / n_runs
            for k, v in r.get("regime_trades", {}).items():
                agg_regime_trades[k] = agg_regime_trades.get(k, 0) + v / n_runs
            for k, v in r.get("regime_wins", {}).items():
                agg_regime_wins[k] = agg_regime_wins.get(k, 0) + v / n_runs
            for k, v in r.get("source_pnl", {}).items():
                agg_source_pnl[k] = agg_source_pnl.get(k, 0) + v / n_runs
            for k, v in r.get("source_count", {}).items():
                agg_source_count[k] = agg_source_count.get(k, 0) + v / n_runs
            for k, v in r.get("source_wins", {}).items():
                agg_source_wins[k] = agg_source_wins.get(k, 0) + v / n_runs

        result_row = {
            "name": config.name,
            "profile": config.weight_profile,
            "leverage": config.leverage,
            "tp_pct": config.tp_pct,
            "sl_pct": config.sl_pct,
            "fee_rate": config.fee_rate,
            "regime_gate": config.regime_gate,
            "btc_edge": config.btc_edge_on,
            "conf_lev": config.confidence_leverage,
            "mean_pnl": round(mean_pnl, 2),
            "profitable_pct": round(profitable, 1),
            "avg_ending": round(avg_ending, 2),
            "avg_trades": round(avg_trades),
            "avg_wr": round(avg_wr, 1),
            "avg_dd": round(avg_dd, 2),
            "avg_sharpe": round(avg_sharpe, 3),
            # Regime breakdown
            "regime_pnl": {k: round(v, 2) for k, v in agg_regime_pnl.items()},
            "regime_trades": {k: round(v) for k, v in agg_regime_trades.items()},
            "regime_wins": {k: round(v) for k, v in agg_regime_wins.items()},
            # Source breakdown
            "source_pnl": {k: round(v, 2) for k, v in agg_source_pnl.items()},
            "source_count": {k: round(v) for k, v in agg_source_count.items()},
            "source_wins": {k: round(v) for k, v in agg_source_wins.items()},
            # Setup vs regular (averaged)
            "setup_trades": round(statistics.mean(r["setup_trades"] for r in run_results)),
            "setup_pnl": round(statistics.mean(r["setup_pnl"] for r in run_results), 2),
            "setup_wr": round(statistics.mean(r["setup_wr"] for r in run_results), 1),
            "regular_trades": round(statistics.mean(r["regular_trades"] for r in run_results)),
            "regular_pnl": round(statistics.mean(r["regular_pnl"] for r in run_results), 2),
            "regular_wr": round(statistics.mean(r["regular_wr"] for r in run_results), 1),
            # Volume anomaly (averaged)
            "vol_anomaly_trades": round(statistics.mean(r["vol_anomaly_trades"] for r in run_results)),
            "vol_anomaly_wr": round(statistics.mean(r["vol_anomaly_wr"] for r in run_results), 1),
            "non_vol_trades": round(statistics.mean(r["non_vol_trades"] for r in run_results)),
            "non_vol_wr": round(statistics.mean(r["non_vol_wr"] for r in run_results), 1),
        }
        results.append(result_row)

        if mean_pnl > best_pnl:
            best_pnl = mean_pnl
            best_name = config.name

        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(configs)}] best so far: {best_pnl:+.1f}% ({best_name})")

    return results


# ── Main Entry Point ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="V3 Strategy Optimizer")
    parser.add_argument("--runs", type=int, default=3, help="Runs per config (default: 3)")
    parser.add_argument("--configs", type=int, default=0, help="Max configs to test (0 = all)")
    parser.add_argument("--sigma", type=float, default=0.02, help="Noise sigma (default: 0.02)")
    parser.add_argument("--mode", type=str, default="full",
                        choices=["full", "high_leverage"],
                        help="Sweep mode: 'full' (384 configs) or 'high_leverage' (90 configs, 5-20x)")
    args = parser.parse_args()

    print(f"\n{'='*110}")
    print(f"  STRATEGY OPTIMIZER V3 — REAL SIGNALS, DIRECTIONAL-ONLY, REGIME-AWARE")
    print(f"  ${STARTING_CAPITAL:.0f} start | No hedge pairs | Volume anomaly gate | BTC-SOL edges | Setup detection")
    print(f"{'='*110}\n")

    # Load data
    print("  Loading daily indicator cache...")
    daily_cache = load_all()
    print(f"  Daily cache: SOL {len(daily_cache['sol'])} days, BTC {len(daily_cache['btc'])} days")

    print("  Loading 5m candles...")
    candles = load_5m("klines_5m_sol")
    print(f"  5m candles: {len(candles):,}")

    # Also load BTC 5m for potential future use
    # (currently BTC edges use daily data only)

    # Phase 1: Build daily signal table
    daily_table = build_daily_signal_table(daily_cache, candles)

    # Generate sweep configs
    configs = generate_sweep_configs(max_configs=args.configs, mode=args.mode)
    print(f"\n  Sweep configs: {len(configs)}")

    # Phase 2: Run sweep
    import time
    t0 = time.time()
    results = run_sweep(candles, daily_table, configs,
                        n_runs=args.runs, noise_sigma=args.sigma)
    elapsed = time.time() - t0
    print(f"\n  Completed in {elapsed:.1f}s ({len(configs)} configs × {args.runs} runs)")

    # Phase 3: Output
    print_results(results, configs)

    # Save JSON
    out_path = os.path.join(RESULTS_DIR, "strategy_optimizer_v3.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to {out_path}\n")


if __name__ == "__main__":
    main()
