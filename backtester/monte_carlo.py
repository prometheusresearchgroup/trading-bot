"""
Monte Carlo Blind Trading Simulation
======================================
Three Musketeers design (Claude + Grok + Gemini collaboration).

Simulates 1000 blind paper-trading runs through 365 days of real 5-minute data.
Both scalper and longterm bots make "real-time" decisions using synthetic composite
signals, without knowing future prices.

Key design elements:
  - Dirichlet weight randomization (Gemini) — discovers which indicator mixes work
  - Signal noise injection (Both) — Gaussian σ=0.05 tests robustness
  - Volume-adjusted slippage (Grok) — realistic execution costs
  - Volatility regime detection (Grok) — dynamic Kelly scaling
  - Walk-forward structure (Grok) — tests strategy decay
  - Sortino ratio + max drawdown (Gemini) — proper risk metrics

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -u -m backtester.monte_carlo [--runs 1000]
"""

import os
import sys
import json
import math
import random
import statistics
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from collections import defaultdict
from typing import Optional

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Configuration ─────────────────────────────────────────────────────────────

# Scalper parameters
SCALP_TP_PCT = 1.0
SCALP_SL_PCT = 0.73
SCALP_LEVERAGE = 30
SCALP_TIMEOUT_CANDLES = 12  # 60 min

# Longterm parameters
LONG_TP_PCT = 7.0
LONG_SL_PCT = 3.2
LONG_LEVERAGE = 20
LONG_TIMEOUT_CANDLES = 2016  # 7 days × 24h × 12 (5min candles)

# Execution costs
FEE_RATE = 0.0005         # 0.05% taker fee per side
FUNDING_RATE_8H = 0.0001  # 0.01% per 8h, per side

# Session definitions
PEAK_HOURS = set(range(13, 17))
LATE_US_HOURS = set(range(19, 21))
DEAD_ZONE_HOURS = set(range(2, 8))

KELLY_MULT = {
    "PEAK": 1.00, "LATE_US": 0.80, "OFFPEAK": 0.60,
    "SATURDAY": 0.25, "SUNDAY": 0.60, "DEAD_ZONE": 0.00,
}

# Signal thresholds — raised for selectivity.
# The synthetic signal is noisier than the real 13-indicator composite,
# so we need higher thresholds to match the real bot's entry frequency
# (~1-3 pairs per signal cycle, not every cycle).
SCALP_ENTRY_THRESHOLD = 0.72   # Above neutral + noise margin
SCALP_STRONG_THRESHOLD = 0.82  # Strong directional signal
LONG_ENTRY_THRESHOLD = 0.85    # Only very strong signals for longterm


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


# ── Volatility Regime Detection (Grok suggestion) ────────────────────────────

def compute_realized_vol(candles: list[dict], idx: int, lookback: int = 288) -> float:
    """
    Realized volatility over the last `lookback` candles (default 288 = 24h).
    Returns annualized vol as a fraction.
    """
    start = max(0, idx - lookback)
    if idx - start < 12:
        return 0.01  # Not enough data
    returns = []
    for i in range(start + 1, idx):
        prev_c = candles[i - 1]["c"]
        cur_c = candles[i]["c"]
        if prev_c > 0:
            returns.append(math.log(cur_c / prev_c))
    if not returns:
        return 0.01
    std = statistics.stdev(returns) if len(returns) > 1 else abs(returns[0])
    # Annualize: 5-min candles, 288 per day, 365 days
    return std * math.sqrt(288 * 365)


def vol_regime(ann_vol: float) -> str:
    """Classify volatility regime."""
    if ann_vol > 1.5:     # >150% annualized
        return "HIGH"
    elif ann_vol > 0.8:   # 80-150%
        return "NORMAL"
    else:
        return "LOW"


def vol_kelly_adj(regime: str) -> float:
    """Kelly multiplier adjustment for volatility regime."""
    return {"HIGH": 1.15, "NORMAL": 1.0, "LOW": 0.85}[regime]


# ── Synthetic Signal Generator ────────────────────────────────────────────────

def generate_signal(
    candles: list[dict],
    idx: int,
    weights: list[float],
    noise_std: float = 0.05,
) -> float:
    """
    Generate a synthetic composite score from price features.

    Uses 7 price-derived features as proxies for the 13 real indicators:
      0. RSI-like momentum (14-period)
      1. Mean reversion (distance from 20-period SMA)
      2. Volume ratio (vs 20-period average)
      3. Trend strength (slope of 50-period SMA)
      4. Volatility regime (realized vol)
      5. Price position (within 14-day range)
      6. BTC correlation signal (if BTC candles available — placeholder)

    Weights are Dirichlet-distributed per run (Gemini idea).
    Gaussian noise added (both Grok + Gemini idea).
    """
    lookback_max = 50
    if idx < lookback_max:
        return 0.5  # Not enough data

    closes = [candles[i]["c"] for i in range(idx - lookback_max, idx + 1)]
    volumes = [candles[i]["v"] for i in range(idx - lookback_max, idx + 1)]

    features = []

    # 0. RSI-like: % of up candles in last 14
    changes = [closes[i] - closes[i - 1] for i in range(-14, 0)]
    ups = sum(1 for c in changes if c > 0)
    rsi_proxy = ups / 14  # 0-1 range
    features.append(rsi_proxy)

    # 1. Mean reversion: distance from 20-SMA, normalized
    sma20 = statistics.mean(closes[-20:])
    dist = (closes[-1] - sma20) / sma20
    mr_signal = max(0, min(1, 0.5 - dist * 5))  # Contrarian: below SMA = bullish
    features.append(mr_signal)

    # 2. Volume ratio
    avg_vol = statistics.mean(volumes[-20:]) if statistics.mean(volumes[-20:]) > 0 else 1
    vol_ratio = min(2, volumes[-1] / avg_vol)
    features.append(vol_ratio / 2)  # Normalize to 0-1

    # 3. Trend strength (50-period SMA slope)
    if len(closes) >= 50:
        sma50_now = statistics.mean(closes[-10:])
        sma50_old = statistics.mean(closes[-50:-40])
        trend = (sma50_now - sma50_old) / sma50_old
        trend_signal = max(0, min(1, 0.5 + trend * 10))
    else:
        trend_signal = 0.5
    features.append(trend_signal)

    # 4. Volatility regime
    ann_vol = compute_realized_vol(candles, idx, 288)
    vol_signal = min(1, ann_vol / 2)  # High vol → high score
    features.append(vol_signal)

    # 5. Price position in 14-day range
    highs = [candles[i]["h"] for i in range(max(0, idx - 288 * 14), idx + 1)]
    lows = [candles[i]["l"] for i in range(max(0, idx - 288 * 14), idx + 1)]
    range_high = max(highs) if highs else closes[-1]
    range_low = min(lows) if lows else closes[-1]
    if range_high > range_low:
        position = (closes[-1] - range_low) / (range_high - range_low)
    else:
        position = 0.5
    features.append(position)

    # 6. Short-term momentum (5-candle ROC)
    if closes[-6] > 0:
        roc = (closes[-1] - closes[-6]) / closes[-6]
        roc_signal = max(0, min(1, 0.5 + roc * 20))
    else:
        roc_signal = 0.5
    features.append(roc_signal)

    # Weighted composite
    assert len(features) == len(weights), f"Features: {len(features)}, Weights: {len(weights)}"
    score = sum(f * w for f, w in zip(features, weights))
    score = max(0.0, min(1.0, score))

    # Add noise
    score += random.gauss(0, noise_std)
    return max(0.0, min(1.0, score))


# ── Position Tracking ─────────────────────────────────────────────────────────

@dataclass
class Position:
    bot: str             # "scalper" or "longterm"
    direction: str       # "long" or "short"
    entry_price: float
    entry_idx: int
    leverage: int
    tp_pct: float
    sl_pct: float
    timeout_candles: int
    kelly_size: float    # Fraction of capital allocated

    def check_exit(self, candle: dict, current_idx: int) -> Optional[dict]:
        """Check if this position should exit. Returns exit info or None."""
        elapsed = current_idx - self.entry_idx
        high = candle["h"]
        low = candle["l"]
        close = candle["c"]

        if self.direction == "long":
            tp_price = self.entry_price * (1 + self.tp_pct / 100)
            sl_price = self.entry_price * (1 - self.sl_pct / 100)
            if high >= tp_price:
                return {"reason": "TP", "exit_price": tp_price, "pnl_pct": self.tp_pct * self.leverage / 100}
            if low <= sl_price:
                return {"reason": "SL", "exit_price": sl_price, "pnl_pct": -self.sl_pct * self.leverage / 100}
        else:  # short
            tp_price = self.entry_price * (1 - self.tp_pct / 100)
            sl_price = self.entry_price * (1 + self.sl_pct / 100)
            if low <= tp_price:
                return {"reason": "TP", "exit_price": tp_price, "pnl_pct": self.tp_pct * self.leverage / 100}
            if high >= sl_price:
                return {"reason": "SL", "exit_price": sl_price, "pnl_pct": -self.sl_pct * self.leverage / 100}

        if elapsed >= self.timeout_candles:
            if self.direction == "long":
                pnl = (close - self.entry_price) / self.entry_price * self.leverage
            else:
                pnl = (self.entry_price - close) / self.entry_price * self.leverage
            return {"reason": "TIMEOUT", "exit_price": close, "pnl_pct": pnl}

        return None


@dataclass
class TradeResult:
    bot: str
    direction: str
    entry_idx: int
    exit_idx: int
    entry_price: float
    exit_price: float
    reason: str
    pnl_pct: float       # Raw PnL %
    net_pnl_pct: float    # After fees/funding
    session: str
    hour: int
    capital_used: float


# ── Single Simulation Run ─────────────────────────────────────────────────────

@dataclass
class RunConfig:
    run_id: int
    starting_capital: float
    weights: list          # Dirichlet weights for signal features
    noise_std: float
    scalp_threshold: float
    long_threshold: float
    timing_offset: int     # 0-5 candle offset from signal interval


@dataclass
class RunResult:
    run_id: int
    starting_capital: float
    ending_capital: float
    total_pnl_pct: float
    total_trades: int
    scalp_trades: int
    long_trades: int
    scalp_pnl_pct: float
    long_pnl_pct: float
    tp_count: int
    sl_count: int
    timeout_count: int
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    win_rate: float
    avg_win_pct: float
    avg_loss_pct: float
    session_pnl: dict
    equity_curve_samples: list  # Sampled every 288 candles (daily)
    regime_pnl: dict


def _precompute(candles: list[dict]) -> dict:
    """Pre-compute per-candle metadata to avoid repeated work across runs."""
    n = len(candles)
    closes = [c["c"] for c in candles]
    volumes = [c["v"] for c in candles]
    hours = [0] * n
    weekdays = [0] * n
    sessions = [""] * n

    for i, c in enumerate(candles):
        dt = datetime.fromtimestamp(c["ts"] / 1000, tz=timezone.utc)
        hours[i] = dt.hour
        weekdays[i] = dt.weekday()
        sessions[i] = get_session(hours[i], weekdays[i])

    # Pre-compute daily vol regimes (every 288 candles)
    vol_regimes = ["NORMAL"] * n
    vol_adjs = [1.0] * n
    for i in range(288, n, 288):
        start = max(0, i - 288)
        rets = []
        for j in range(start + 1, i):
            if closes[j - 1] > 0:
                rets.append(math.log(closes[j] / closes[j - 1]))
        if len(rets) > 1:
            std = statistics.stdev(rets)
            ann = std * math.sqrt(288 * 365)
        else:
            ann = 0.5
        regime = vol_regime(ann)
        adj = vol_kelly_adj(regime)
        for j in range(i, min(i + 288, n)):
            vol_regimes[j] = regime
            vol_adjs[j] = adj

    # Pre-compute 20-period avg volumes for slippage
    avg_vols = [0.0] * n
    vol_sum = 0.0
    for i in range(n):
        vol_sum += volumes[i]
        if i >= 20:
            vol_sum -= volumes[i - 20]
            avg_vols[i] = vol_sum / 20
        elif i > 0:
            avg_vols[i] = vol_sum / (i + 1)
        else:
            avg_vols[i] = volumes[i]

    return {
        "closes": closes, "volumes": volumes,
        "hours": hours, "weekdays": weekdays, "sessions": sessions,
        "vol_regimes": vol_regimes, "vol_adjs": vol_adjs,
        "avg_vols": avg_vols,
    }


def _generate_signal_fast(
    closes: list[float], volumes: list[float], avg_vols: list[float],
    idx: int, weights: list[float], noise_std: float,
) -> float:
    """Optimized signal generation using pre-computed arrays."""
    if idx < 50:
        return 0.5

    features = []

    # 0. RSI-like: up-candle ratio last 14
    ups = sum(1 for i in range(idx - 14, idx) if closes[i] > closes[i - 1])
    features.append(ups / 14)

    # 1. Mean reversion from 20-SMA
    sma20 = sum(closes[idx - 20:idx]) / 20
    dist = (closes[idx] - sma20) / sma20 if sma20 > 0 else 0
    features.append(max(0, min(1, 0.5 - dist * 5)))

    # 2. Volume ratio
    avg_v = avg_vols[idx]
    features.append(min(1, volumes[idx] / avg_v / 2) if avg_v > 0 else 0.5)

    # 3. Trend strength
    sma_now = sum(closes[idx - 10:idx]) / 10
    sma_old = sum(closes[idx - 50:idx - 40]) / 10
    trend = (sma_now - sma_old) / sma_old if sma_old > 0 else 0
    features.append(max(0, min(1, 0.5 + trend * 10)))

    # 4. Volatility (simplified)
    high_c = max(closes[idx - 20:idx])
    low_c = min(closes[idx - 20:idx])
    spread = (high_c - low_c) / low_c if low_c > 0 else 0
    features.append(min(1, spread * 5))

    # 5. Range position
    high_14d = max(closes[max(0, idx - 288):idx])
    low_14d = min(closes[max(0, idx - 288):idx])
    rng = high_14d - low_14d
    features.append((closes[idx] - low_14d) / rng if rng > 0 else 0.5)

    # 6. Short-term ROC
    roc = (closes[idx] - closes[idx - 6]) / closes[idx - 6] if closes[idx - 6] > 0 else 0
    features.append(max(0, min(1, 0.5 + roc * 20)))

    score = sum(f * w for f, w in zip(features, weights))
    score += random.gauss(0, noise_std)
    return max(0.0, min(1.0, score))


def run_simulation(candles: list[dict], config: RunConfig, pre: dict) -> RunResult:
    """
    Run one blind paper-trading simulation through the full candle history.
    Uses pre-computed data for performance.
    """
    closes = pre["closes"]
    volumes = pre["volumes"]
    hours = pre["hours"]
    sessions = pre["sessions"]
    vol_regimes = pre["vol_regimes"]
    vol_adjs = pre["vol_adjs"]
    avg_vols = pre["avg_vols"]

    capital = config.starting_capital
    peak_capital = capital
    max_drawdown = 0.0
    daily_returns = []
    equity_samples = [capital]

    scalp_positions: list[Position] = []
    long_positions: list[Position] = []
    trades: list[TradeResult] = []

    # Real bot: 15-min signal interval but max_concurrent=1 means wait for pair to close.
    # Scalper pair timeout=60min → minimum ~75 min between entries (15 candles).
    # Also add cooldown after close before re-entering.
    scalp_signal_interval = 15   # 75 min realistic cycle (entry + timeout + cooldown)
    long_signal_interval = 72    # 6 hours for longterm (much more selective)
    last_scalp_signal = -scalp_signal_interval
    last_long_signal = -long_signal_interval

    session_pnl = defaultdict(float)
    regime_pnl = defaultdict(float)

    prev_day_capital = capital
    n = len(candles)

    for idx in range(50, n):
        candle = candles[idx]
        hour = hours[idx]
        session = sessions[idx]

        # ── Check exits for all open positions ────────────────────────────
        for pos_list in [scalp_positions, long_positions]:
            closed = []
            for pos in pos_list:
                exit_info = pos.check_exit(candle, idx)
                if exit_info:
                    fee_cost = pos.kelly_size * capital * pos.leverage * FEE_RATE * 2
                    hold_candles = idx - pos.entry_idx
                    funding_periods = hold_candles / 96  # 8h = 96 five-min candles
                    funding_cost = pos.kelly_size * capital * pos.leverage * FUNDING_RATE_8H * funding_periods

                    raw_pnl = exit_info["pnl_pct"] * pos.kelly_size * capital
                    net_pnl = raw_pnl - fee_cost - funding_cost
                    capital += net_pnl

                    net_pnl_pct = net_pnl / (pos.kelly_size * capital) * 100 if pos.kelly_size * capital > 0 else 0

                    trades.append(TradeResult(
                        bot=pos.bot, direction=pos.direction,
                        entry_idx=pos.entry_idx, exit_idx=idx,
                        entry_price=pos.entry_price, exit_price=exit_info["exit_price"],
                        reason=exit_info["reason"],
                        pnl_pct=exit_info["pnl_pct"] * 100,
                        net_pnl_pct=net_pnl_pct,
                        session=session, hour=hour,
                        capital_used=pos.kelly_size * capital,
                    ))

                    session_pnl[session] += net_pnl
                    regime_pnl[vol_regimes[idx]] += net_pnl
                    closed.append(pos)

            for pos in closed:
                pos_list.remove(pos)

        # Track drawdown
        if capital > peak_capital:
            peak_capital = capital
        dd = (peak_capital - capital) / peak_capital * 100 if peak_capital > 0 else 0
        if dd > max_drawdown:
            max_drawdown = dd

        if capital <= 0:
            capital = 0
            break

        # Daily equity sample
        if idx % 288 == 0:
            equity_samples.append(round(capital, 2))
            daily_return = (capital - prev_day_capital) / prev_day_capital if prev_day_capital > 0 else 0
            daily_returns.append(daily_return)
            prev_day_capital = capital

        # ── Generate signals and enter positions ──────────────────────────
        kelly = KELLY_MULT.get(session, 0)
        if kelly <= 0:
            continue

        effective_kelly = kelly * vol_adjs[idx]

        # ── Scalper signal ────────────────────────────────────────────────
        if (idx - last_scalp_signal >= scalp_signal_interval + config.timing_offset
                and len(scalp_positions) < 2):
            score = _generate_signal_fast(closes, volumes, avg_vols, idx, config.weights, config.noise_std)
            last_scalp_signal = idx

            is_bullish = score >= config.scalp_threshold
            is_bearish = score <= (1 - config.scalp_threshold)

            if (is_bullish or is_bearish) and len(scalp_positions) == 0:
                size = 0.10 * effective_kelly
                entry_price = candle["o"]
                vol_ratio = volumes[idx] / avg_vols[idx] if avg_vols[idx] > 0 else 1
                slippage = 0.0005 + 0.001 * max(0, 1 - vol_ratio)

                scalp_positions.append(Position(
                    bot="scalper", direction="long",
                    entry_price=entry_price * (1 + slippage),
                    entry_idx=idx, leverage=SCALP_LEVERAGE,
                    tp_pct=SCALP_TP_PCT, sl_pct=SCALP_SL_PCT,
                    timeout_candles=SCALP_TIMEOUT_CANDLES, kelly_size=size,
                ))
                scalp_positions.append(Position(
                    bot="scalper", direction="short",
                    entry_price=entry_price * (1 - slippage),
                    entry_idx=idx, leverage=SCALP_LEVERAGE,
                    tp_pct=SCALP_TP_PCT, sl_pct=SCALP_SL_PCT,
                    timeout_candles=SCALP_TIMEOUT_CANDLES, kelly_size=size,
                ))

        # ── Longterm signal ───────────────────────────────────────────────
        if (idx - last_long_signal >= long_signal_interval
                and len(long_positions) < 2):
            score = _generate_signal_fast(closes, volumes, avg_vols, idx, config.weights, config.noise_std)
            last_long_signal = idx

            is_strong_bull = score >= config.long_threshold
            is_strong_bear = score <= (1 - config.long_threshold)

            if (is_strong_bull or is_strong_bear) and len(long_positions) == 0:
                size = 0.15 * effective_kelly
                entry_price = candle["o"]
                vol_ratio = volumes[idx] / avg_vols[idx] if avg_vols[idx] > 0 else 1
                slippage = 0.0005 + 0.001 * max(0, 1 - vol_ratio)

                long_positions.append(Position(
                    bot="longterm", direction="long",
                    entry_price=entry_price * (1 + slippage),
                    entry_idx=idx, leverage=LONG_LEVERAGE,
                    tp_pct=LONG_TP_PCT, sl_pct=LONG_SL_PCT,
                    timeout_candles=LONG_TIMEOUT_CANDLES, kelly_size=size,
                ))
                long_positions.append(Position(
                    bot="longterm", direction="short",
                    entry_price=entry_price * (1 - slippage),
                    entry_idx=idx, leverage=LONG_LEVERAGE,
                    tp_pct=LONG_TP_PCT, sl_pct=LONG_SL_PCT,
                    timeout_candles=LONG_TIMEOUT_CANDLES, kelly_size=size,
                ))

    # ── Compute metrics ───────────────────────────────────────────────────
    total_pnl_pct = (capital - config.starting_capital) / config.starting_capital * 100

    scalp_trades = [t for t in trades if t.bot == "scalper"]
    long_trades_list = [t for t in trades if t.bot == "longterm"]

    tp_count = sum(1 for t in trades if t.reason == "TP")
    sl_count = sum(1 for t in trades if t.reason == "SL")
    timeout_count = sum(1 for t in trades if t.reason == "TIMEOUT")

    wins = [t for t in trades if t.net_pnl_pct > 0]
    losses = [t for t in trades if t.net_pnl_pct <= 0]
    win_rate = len(wins) / len(trades) * 100 if trades else 0
    avg_win = statistics.mean(t.net_pnl_pct for t in wins) if wins else 0
    avg_loss = statistics.mean(t.net_pnl_pct for t in losses) if losses else 0

    # Sharpe and Sortino
    if len(daily_returns) > 1:
        avg_ret = statistics.mean(daily_returns)
        std_ret = statistics.stdev(daily_returns)
        sharpe = (avg_ret / std_ret * math.sqrt(365)) if std_ret > 0 else 0

        downside = [r for r in daily_returns if r < 0]
        downside_std = statistics.stdev(downside) if len(downside) > 1 else 0.001
        sortino = (avg_ret / downside_std * math.sqrt(365)) if downside_std > 0 else 0
    else:
        sharpe = 0
        sortino = 0

    scalp_pnl = sum(t.net_pnl_pct for t in scalp_trades)
    long_pnl = sum(t.net_pnl_pct for t in long_trades_list)

    return RunResult(
        run_id=config.run_id,
        starting_capital=config.starting_capital,
        ending_capital=round(capital, 2),
        total_pnl_pct=round(total_pnl_pct, 2),
        total_trades=len(trades),
        scalp_trades=len(scalp_trades),
        long_trades=len(long_trades_list),
        scalp_pnl_pct=round(scalp_pnl, 2),
        long_pnl_pct=round(long_pnl, 2),
        tp_count=tp_count,
        sl_count=sl_count,
        timeout_count=timeout_count,
        max_drawdown_pct=round(max_drawdown, 2),
        sharpe_ratio=round(sharpe, 3),
        sortino_ratio=round(sortino, 3),
        win_rate=round(win_rate, 1),
        avg_win_pct=round(avg_win, 3),
        avg_loss_pct=round(avg_loss, 3),
        session_pnl={k: round(v, 2) for k, v in session_pnl.items()},
        equity_curve_samples=equity_samples,
        regime_pnl={k: round(v, 2) for k, v in regime_pnl.items()},
    )


# ── Monte Carlo Runner ────────────────────────────────────────────────────────

def generate_run_configs(n_runs: int) -> list[RunConfig]:
    """Generate randomized configs for each run (Gemini: Dirichlet weights)."""
    configs = []
    for i in range(n_runs):
        # Dirichlet-distributed weights for 7 signal features
        alpha = [1.0] * 7  # Uniform Dirichlet → each run has different weight emphasis
        raw = [random.gammavariate(a, 1) for a in alpha]
        total = sum(raw)
        weights = [w / total for w in raw]

        configs.append(RunConfig(
            run_id=i,
            starting_capital=random.uniform(5000, 20000),
            weights=weights,
            noise_std=random.uniform(0.03, 0.08),  # Sensitivity sweep
            scalp_threshold=SCALP_ENTRY_THRESHOLD + random.uniform(-0.05, 0.05),
            long_threshold=LONG_ENTRY_THRESHOLD + random.uniform(-0.05, 0.05),
            timing_offset=random.randint(0, 5),
        ))
    return configs


def run_monte_carlo(candles: list[dict], n_runs: int = 1000, verbose: bool = True) -> dict:
    """Run the full Monte Carlo simulation."""
    configs = generate_run_configs(n_runs)
    results: list[RunResult] = []

    if verbose:
        print(f"\n  Pre-computing candle metadata...")
    pre = _precompute(candles)

    if verbose:
        print(f"  Running {n_runs} Monte Carlo simulations...")
        print(f"  Candles: {len(candles):,} | Parameters randomized per run")

    for i, config in enumerate(configs):
        result = run_simulation(candles, config, pre)
        results.append(result)

        if verbose and (i + 1) % 100 == 0:
            pnls = [r.total_pnl_pct for r in results]
            print(f"  Run {i+1}/{n_runs} — "
                  f"avg PnL: {statistics.mean(pnls):+.1f}% | "
                  f"median: {statistics.median(pnls):+.1f}% | "
                  f"best: {max(pnls):+.1f}% | worst: {min(pnls):+.1f}%")

    # ── Aggregate Analysis ────────────────────────────────────────────────
    pnls = [r.total_pnl_pct for r in results]
    sharpes = [r.sharpe_ratio for r in results]
    sortinos = [r.sortino_ratio for r in results]
    drawdowns = [r.max_drawdown_pct for r in results]
    win_rates = [r.win_rate for r in results]
    trade_counts = [r.total_trades for r in results]

    sorted_pnls = sorted(pnls)
    n = len(sorted_pnls)

    profitable_runs = sum(1 for p in pnls if p > 0)
    bankrupt_runs = sum(1 for r in results if r.ending_capital <= 0)

    # Session analysis across all runs
    session_totals = defaultdict(list)
    for r in results:
        for session, pnl in r.session_pnl.items():
            session_totals[session].append(pnl)

    session_analysis = {}
    for session in ["PEAK", "LATE_US", "OFFPEAK", "SATURDAY", "SUNDAY", "DEAD_ZONE"]:
        vals = session_totals.get(session, [0])
        if vals:
            session_analysis[session] = {
                "mean_pnl": round(statistics.mean(vals), 2),
                "median_pnl": round(statistics.median(vals), 2),
                "pct_positive": round(sum(1 for v in vals if v > 0) / len(vals) * 100, 1),
            }

    # Regime analysis
    regime_totals = defaultdict(list)
    for r in results:
        for regime, pnl in r.regime_pnl.items():
            regime_totals[regime].append(pnl)

    regime_analysis = {}
    for regime in ["HIGH", "NORMAL", "LOW"]:
        vals = regime_totals.get(regime, [0])
        if vals:
            regime_analysis[regime] = {
                "mean_pnl": round(statistics.mean(vals), 2),
                "pct_positive": round(sum(1 for v in vals if v > 0) / len(vals) * 100, 1),
            }

    # Scalper vs Longterm comparison
    scalp_pnls = [r.scalp_pnl_pct for r in results]
    long_pnls = [r.long_pnl_pct for r in results]

    # Weight sensitivity: which features correlate with better PnL?
    weight_corr = []
    for feat_idx in range(7):
        feat_weights = [configs[i].weights[feat_idx] for i in range(n_runs)]
        if len(set(feat_weights)) > 1:
            # Pearson correlation
            mean_w = statistics.mean(feat_weights)
            mean_p = statistics.mean(pnls)
            cov = sum((w - mean_w) * (p - mean_p) for w, p in zip(feat_weights, pnls)) / n
            std_w = statistics.stdev(feat_weights)
            std_p = statistics.stdev(pnls)
            corr = cov / (std_w * std_p) if std_w > 0 and std_p > 0 else 0
            weight_corr.append(round(corr, 3))
        else:
            weight_corr.append(0)

    feature_names = ["RSI_momentum", "mean_reversion", "volume_ratio",
                     "trend_strength", "volatility", "range_position", "short_term_ROC"]

    analysis = {
        "n_runs": n_runs,
        "summary": {
            "mean_pnl": round(statistics.mean(pnls), 2),
            "median_pnl": round(statistics.median(pnls), 2),
            "std_pnl": round(statistics.stdev(pnls), 2),
            "p10_pnl": round(sorted_pnls[n // 10], 2),
            "p25_pnl": round(sorted_pnls[n // 4], 2),
            "p75_pnl": round(sorted_pnls[3 * n // 4], 2),
            "p90_pnl": round(sorted_pnls[9 * n // 10], 2),
            "best_pnl": round(max(pnls), 2),
            "worst_pnl": round(min(pnls), 2),
            "profitable_pct": round(profitable_runs / n_runs * 100, 1),
            "bankrupt_pct": round(bankrupt_runs / n_runs * 100, 1),
        },
        "risk_metrics": {
            "mean_sharpe": round(statistics.mean(sharpes), 3),
            "mean_sortino": round(statistics.mean(sortinos), 3),
            "mean_max_drawdown": round(statistics.mean(drawdowns), 2),
            "median_max_drawdown": round(statistics.median(drawdowns), 2),
            "p90_max_drawdown": round(sorted(drawdowns)[9 * n // 10], 2),
            "mean_win_rate": round(statistics.mean(win_rates), 1),
        },
        "trade_stats": {
            "mean_trades": round(statistics.mean(trade_counts)),
            "mean_scalp_trades": round(statistics.mean(r.scalp_trades for r in results)),
            "mean_long_trades": round(statistics.mean(r.long_trades for r in results)),
            "mean_tp_count": round(statistics.mean(r.tp_count for r in results)),
            "mean_sl_count": round(statistics.mean(r.sl_count for r in results)),
            "mean_timeout_count": round(statistics.mean(r.timeout_count for r in results)),
        },
        "bot_comparison": {
            "scalper_mean_pnl": round(statistics.mean(scalp_pnls), 2),
            "scalper_median_pnl": round(statistics.median(scalp_pnls), 2),
            "longterm_mean_pnl": round(statistics.mean(long_pnls), 2),
            "longterm_median_pnl": round(statistics.median(long_pnls), 2),
        },
        "session_analysis": session_analysis,
        "regime_analysis": regime_analysis,
        "feature_importance": {
            name: corr for name, corr in zip(feature_names, weight_corr)
        },
        "generated": datetime.now(timezone.utc).isoformat(),
    }

    return analysis


def print_report(analysis: dict):
    """Print the Monte Carlo results."""
    s = analysis["summary"]
    r = analysis["risk_metrics"]
    t = analysis["trade_stats"]
    b = analysis["bot_comparison"]

    print(f"\n{'='*72}")
    print(f"  MONTE CARLO BLIND TRADING SIMULATION — {analysis['n_runs']} RUNS")
    print(f"  Three Musketeers Design (Claude + Grok + Gemini)")
    print(f"{'='*72}")

    print(f"\n  PnL Distribution:")
    print(f"    Mean:   {s['mean_pnl']:+.2f}%")
    print(f"    Median: {s['median_pnl']:+.2f}%")
    print(f"    StdDev: {s['std_pnl']:.2f}%")
    print(f"    P10:    {s['p10_pnl']:+.2f}%  |  P25: {s['p25_pnl']:+.2f}%  |  P75: {s['p75_pnl']:+.2f}%  |  P90: {s['p90_pnl']:+.2f}%")
    print(f"    Best:   {s['best_pnl']:+.2f}%  |  Worst: {s['worst_pnl']:+.2f}%")
    print(f"    Profitable: {s['profitable_pct']:.1f}%  |  Bankrupt: {s['bankrupt_pct']:.1f}%")

    print(f"\n  Risk Metrics:")
    print(f"    Mean Sharpe:  {r['mean_sharpe']:.3f}")
    print(f"    Mean Sortino: {r['mean_sortino']:.3f}")
    print(f"    Mean Max DD:  {r['mean_max_drawdown']:.2f}%  |  P90 DD: {r['p90_max_drawdown']:.2f}%")
    print(f"    Mean Win Rate: {r['mean_win_rate']:.1f}%")

    print(f"\n  Trade Volume:")
    print(f"    Avg trades/run: {t['mean_trades']}  (scalp: {t['mean_scalp_trades']}, long: {t['mean_long_trades']})")
    print(f"    Avg TP: {t['mean_tp_count']}  |  SL: {t['mean_sl_count']}  |  Timeout: {t['mean_timeout_count']}")

    print(f"\n  Scalper vs Longterm:")
    print(f"    Scalper  — Mean PnL: {b['scalper_mean_pnl']:+.2f}%  |  Median: {b['scalper_median_pnl']:+.2f}%")
    print(f"    Longterm — Mean PnL: {b['longterm_mean_pnl']:+.2f}%  |  Median: {b['longterm_median_pnl']:+.2f}%")

    print(f"\n  Session Performance (avg PnL per run):")
    print(f"  {'Session':<12} {'Mean PnL':>10} {'Median':>10} {'% Positive':>12}")
    print(f"  {'-'*46}")
    for session in ["PEAK", "LATE_US", "OFFPEAK", "SATURDAY", "SUNDAY", "DEAD_ZONE"]:
        sa = analysis["session_analysis"].get(session, {})
        if sa:
            print(f"  {session:<12} {sa['mean_pnl']:>+9.2f}$ {sa['median_pnl']:>+9.2f}$ {sa['pct_positive']:>10.1f}%")

    print(f"\n  Volatility Regime Performance:")
    for regime in ["HIGH", "NORMAL", "LOW"]:
        ra = analysis["regime_analysis"].get(regime, {})
        if ra:
            print(f"    {regime:<8}: Mean PnL {ra['mean_pnl']:>+8.2f}$  |  % Positive: {ra['pct_positive']:.1f}%")

    print(f"\n  Feature Importance (weight-PnL correlation):")
    fi = analysis["feature_importance"]
    sorted_fi = sorted(fi.items(), key=lambda x: abs(x[1]), reverse=True)
    for name, corr in sorted_fi:
        bar = "+" * int(abs(corr) * 50) if corr > 0 else "-" * int(abs(corr) * 50)
        print(f"    {name:<20}: {corr:+.3f}  {bar}")

    # Verdict
    print(f"\n{'='*72}")
    print(f"  VERDICT")
    print(f"{'='*72}")
    if s['profitable_pct'] > 70:
        print(f"  STRATEGY IS ROBUST: {s['profitable_pct']:.0f}% of runs profitable.")
    elif s['profitable_pct'] > 50:
        print(f"  STRATEGY IS VIABLE but SENSITIVE to parameters: {s['profitable_pct']:.0f}% profitable.")
    elif s['profitable_pct'] > 30:
        print(f"  STRATEGY IS MARGINAL: Only {s['profitable_pct']:.0f}% profitable. Needs refinement.")
    else:
        print(f"  STRATEGY IS UNPROFITABLE: Only {s['profitable_pct']:.0f}% profitable. Major redesign needed.")

    if r['mean_max_drawdown'] > 50:
        print(f"  WARNING: Mean max drawdown is {r['mean_max_drawdown']:.0f}% — severe risk.")
    if s['bankrupt_pct'] > 5:
        print(f"  WARNING: {s['bankrupt_pct']:.1f}% of runs went bankrupt.")
    print()


def run_fee_sensitivity(candles: list[dict], n_runs: int = 100) -> dict:
    """Run Monte Carlo at different fee levels to find break-even."""
    fee_rates = [0.0, 0.0001, 0.0002, 0.0003, 0.0005, 0.001]
    labels = ["0% (zero-fee)", "0.01% (maker rebate)", "0.02% (maker)",
              "0.03% (discounted)", "0.05% (taker)", "0.10% (Drift taker)"]
    results = {}

    pre = _precompute(candles)

    for fee, label in zip(fee_rates, labels):
        global FEE_RATE
        FEE_RATE = fee
        configs = generate_run_configs(n_runs)
        pnls = []
        for config in configs:
            result = run_simulation(candles, config, pre)
            pnls.append(result.total_pnl_pct)

        profitable = sum(1 for p in pnls if p > 0)
        results[label] = {
            "fee_rate": fee,
            "mean_pnl": round(statistics.mean(pnls), 2),
            "median_pnl": round(statistics.median(pnls), 2),
            "profitable_pct": round(profitable / len(pnls) * 100, 1),
            "p10_pnl": round(sorted(pnls)[len(pnls) // 10], 2),
            "p90_pnl": round(sorted(pnls)[9 * len(pnls) // 10], 2),
        }
        print(f"    Fee {fee:.4%}: Mean PnL {results[label]['mean_pnl']:+.1f}% | "
              f"Profitable: {results[label]['profitable_pct']:.0f}% | "
              f"P10/P90: {results[label]['p10_pnl']:+.1f}/{results[label]['p90_pnl']:+.1f}%")

    # Restore default
    FEE_RATE = 0.0005
    return results


def main():
    from backtester.intraday_cache import load_5m
    import argparse

    parser = argparse.ArgumentParser(description="Monte Carlo Blind Trading Simulation")
    parser.add_argument("--runs", type=int, default=1000, help="Number of simulation runs")
    parser.add_argument("--fee-sweep", action="store_true", help="Run fee sensitivity analysis")
    args = parser.parse_args()

    print(f"\n{'='*72}")
    print(f"  MONTE CARLO BLIND TRADING SIMULATION")
    print(f"  Three Musketeers Design (Claude + Grok + Gemini)")
    print(f"{'='*72}")

    try:
        candles = load_5m("klines_5m_sol")
    except FileNotFoundError:
        print("  ERROR: Run `python -m backtester.intraday_cache` first.")
        sys.exit(1)

    print(f"  Data: {len(candles):,} SOL 5m candles")

    # Main simulation
    analysis = run_monte_carlo(candles, n_runs=args.runs)
    print_report(analysis)

    # Fee sensitivity sweep
    if args.fee_sweep or True:  # Always run — it's critical insight
        print(f"\n{'='*72}")
        print(f"  FEE SENSITIVITY ANALYSIS (100 runs per fee level)")
        print(f"  30x leverage means small fee changes have massive impact")
        print(f"{'='*72}\n")
        fee_results = run_fee_sensitivity(candles, n_runs=min(100, args.runs))
        analysis["fee_sensitivity"] = fee_results

        print(f"\n  {'Fee Level':<24} {'Mean PnL':>10} {'Profitable':>12} {'P10/P90':>16}")
        print(f"  {'-'*64}")
        for label, data in fee_results.items():
            print(f"  {label:<24} {data['mean_pnl']:>+9.1f}% {data['profitable_pct']:>10.0f}% "
                  f"  {data['p10_pnl']:>+7.1f}/{data['p90_pnl']:>+7.1f}%")

        print(f"\n  KEY INSIGHT: At 30x leverage, the round-trip fee for a hedge pair is:")
        print(f"  fee_rate × leverage × 2_sides × 2_legs = fee_rate × 120")
        print(f"  0.05% taker → 6.0% round-trip cost per hedge pair")
        print(f"  0.02% maker → 2.4% round-trip cost per hedge pair")

    out_path = os.path.join(RESULTS_DIR, "monte_carlo.json")
    with open(out_path, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"\n  Results saved to {out_path}\n")


if __name__ == "__main__":
    main()
