"""
Strategy Optimizer V4 — Trailing Take-Profit, Staged Stop-Loss, Combined Dual-Bot
===================================================================================
Extends V3's proven directional-only strategy with:
  1. Trailing TP: trigger → high-water tracking → retrace exit (let winners run)
  2. Staged SL: multi-stage partial closes (reduce loss size)
  3. Combined dual-bot simulation: scalper + longterm with profit cascade

Reuses V3's daily signal table, cost model, and precomputed data.

V3 optimal baseline: 20x, 3.0% TP / 2.1% SL, R7 weights, BTC edge ON → +9580%

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -u -m backtester.strategy_optimizer_v4 --mode trailing
  venv/bin/python -u -m backtester.strategy_optimizer_v4 --mode staged_sl
  venv/bin/python -u -m backtester.strategy_optimizer_v4 --mode dual_bot
  venv/bin/python -u -m backtester.strategy_optimizer_v4 --mode full
  venv/bin/python -u -m backtester.strategy_optimizer_v4 --mode trailing --runs 1 --configs 4  # smoke test
"""

import os
import sys
import json
import math
import random
import statistics
import argparse
import time
from datetime import datetime, timezone
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtester.strategy_optimizer_v3 import (
    build_daily_signal_table, precompute_candle_data, get_daily_signal,
    DailySignalRow, CompositeSignal, SweepConfig, TradeRecord,
    calc_slippage, get_session, get_loss_limit,
    KELLY_MULT, STARTING_CAPITAL, MAX_NOTIONAL_USD, POSITION_SIZE,
    FUNDING_RATE_8H, DAILY_PROFIT_TARGET_PCT, MIN_CONFIDENCE,
    CONFIDENCE_LEVERAGE_TIERS, MAX_CONFIDENCE_LEVERAGE,
    WEIGHT_PROFILES, SIGNAL_THRESHOLDS, LOSS_TIERS,
)
from backtester.data_cache import load_all
from backtester.intraday_cache import load_5m

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── V4 Dataclasses ──────────────────────────────────────────────────────────

@dataclass
class TrailingConfig:
    """Trailing take-profit configuration."""
    trailing_enabled: bool = False
    trigger_pct: float = 2.0       # Price move % that activates trailing
    trail_distance_pct: float = 0.8 # Retrace from high-water that triggers exit
    extended_timeout_mult: float = 2.0  # Multiply timeout while trailing active


@dataclass
class StagedSLConfig:
    """Staged stop-loss configuration."""
    staged_sl_enabled: bool = False
    stage_1_pct: float = 1.0      # First partial close at this adverse move %
    stage_1_close_frac: float = 0.33  # Fraction of position to close at stage 1
    stage_2_pct: float = 1.5      # Second partial close trigger
    stage_2_close_frac: float = 0.50  # Fraction of REMAINING to close at stage 2
    final_sl_pct: float = 2.1     # Full close of remainder


@dataclass
class V4SweepConfig:
    """V4 sweep config = V3 base + trailing + staged SL."""
    name: str
    leverage: int
    tp_pct: float
    sl_pct: float
    fee_rate: float
    weight_profile: str
    regime_gate: bool
    btc_edge_on: bool
    confidence_leverage: bool
    trailing: TrailingConfig = field(default_factory=TrailingConfig)
    staged_sl: StagedSLConfig = field(default_factory=StagedSLConfig)

    def to_v3_config(self) -> SweepConfig:
        return SweepConfig(
            name=self.name, leverage=self.leverage,
            tp_pct=self.tp_pct, sl_pct=self.sl_pct,
            fee_rate=self.fee_rate, weight_profile=self.weight_profile,
            regime_gate=self.regime_gate, btc_edge_on=self.btc_edge_on,
            confidence_leverage=self.confidence_leverage,
        )


@dataclass
class V4TradeRecord:
    """Extended trade record with trailing/staged info."""
    entry_idx: int
    entry_price: float
    entry_date: str
    direction: str
    trade_capital: float
    notional: float
    exit_reason: str = ""       # FIXED_TP, TRAILING_TP, FIXED_SL, STAGED_SL, TIMEOUT
    pnl_usd: float = 0.0
    regime: str = ""
    source: str = "indicator"
    setup_active: str = ""
    vol_anomaly_active: bool = False
    trailing_activated: bool = False
    trail_high_water_pct: float = 0.0   # Max favorable move before exit
    staged_sl_stages_hit: int = 0       # 0, 1, 2, or 3
    exit_move_pct: float = 0.0          # Actual % move at exit


# ── V3 Optimal Baseline ─────────────────────────────────────────────────────

V3_OPTIMAL = {
    "leverage": 20,
    "tp_pct": 3.0,
    "sl_pct": 2.1,
    "fee_rate": 0.0002,
    "weight_profile": "static_R7",
    "regime_gate": False,
    "btc_edge_on": True,
    "confidence_leverage": False,
}


# ── Simulate Run V4 ─────────────────────────────────────────────────────────

def simulate_run_v4(
    candles: list[dict],
    pre: dict,
    daily_table: dict[str, DailySignalRow],
    config: V4SweepConfig,
    seed: int,
    noise_sigma: float = 0.02,
) -> dict:
    """
    V4 simulation loop with trailing TP and staged SL.

    Trailing TP: When price moves >= trigger_pct in our favor, start tracking
    high-water mark. Exit when price retraces trail_distance_pct from peak.
    Fixed SL remains as floor at all times.

    Staged SL: Close position in stages as price moves against us.
    Stage 1: close fraction at stage_1_pct adverse move.
    Stage 2: close fraction of remaining at stage_2_pct.
    Final: close all remaining at final_sl_pct (or config.sl_pct if not staged).
    """
    noise_rng = random.Random(seed)
    sessions = pre["sessions"]
    vol_blocked = pre["vol_blocked"]
    candle_day_strs = pre["candle_day_strs"]
    hours = pre["hours"]

    capital = STARTING_CAPITAL
    peak_capital = capital
    max_drawdown = 0.0
    trades_list: list[V4TradeRecord] = []
    pnl_history = []

    # Daily risk tracking
    current_day = ""
    daily_pnl = 0.0
    daily_circuit_breaker = False
    daily_target_hit = False

    # Cached daily signal
    last_signal_date = ""
    cached_signal: CompositeSignal | None = None
    v3_config = config.to_v3_config()

    last_signal_idx = -6
    in_trade = False
    trade_entry_idx = 0
    trade_entry_price = 0.0
    trade_direction = ""
    trade_source = ""
    trade_setup = ""
    trade_vol_anomaly = False
    trade_regime = ""
    trade_leverage = config.leverage
    trade_capital_at_entry = 0.0
    trade_kelly_at_entry = 0.0

    # Trailing TP state
    trailing_active = False
    trail_high_water = 0.0          # Best price seen (highest for long, lowest for short)
    trail_high_water_pct = 0.0      # Best % move in our favor

    # Staged SL state
    staged_sl_stage = 0             # 0 = no stages hit, 1 = stage 1 hit, 2 = stage 2 hit
    remaining_position_frac = 1.0   # Fraction of original position still open
    staged_partial_pnl = 0.0        # Accumulated P&L from partial closes

    n = len(candles)
    trail_cfg = config.trailing
    staged_cfg = config.staged_sl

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

            # Favorable and adverse moves
            if trade_direction == "long":
                favorable_pct = (high - entry_price) / entry_price * 100
                adverse_pct = (entry_price - low) / entry_price * 100
                current_move_pct = (close_price - entry_price) / entry_price * 100
            else:
                favorable_pct = (entry_price - low) / entry_price * 100
                adverse_pct = (high - entry_price) / entry_price * 100
                current_move_pct = (entry_price - close_price) / entry_price * 100

            # ── Staged SL checks (before full SL) ────────────────────────
            if staged_cfg.staged_sl_enabled and remaining_position_frac > 0:
                # Stage 1
                if staged_sl_stage == 0 and adverse_pct >= staged_cfg.stage_1_pct:
                    close_frac = staged_cfg.stage_1_close_frac
                    partial_capital = trade_capital_at_entry * close_frac * remaining_position_frac
                    eff_lev = trade_leverage
                    notional = min(partial_capital * eff_lev, MAX_NOTIONAL_USD)
                    raw_pnl = -staged_cfg.stage_1_pct / 100 * eff_lev * partial_capital
                    fee = notional * config.fee_rate
                    slip = calc_slippage(notional) * notional
                    partial_net = raw_pnl - fee - slip
                    staged_partial_pnl += partial_net
                    remaining_position_frac *= (1 - close_frac)
                    staged_sl_stage = 1

                # Stage 2
                if staged_sl_stage == 1 and adverse_pct >= staged_cfg.stage_2_pct:
                    close_frac = staged_cfg.stage_2_close_frac
                    partial_capital = trade_capital_at_entry * close_frac * remaining_position_frac
                    eff_lev = trade_leverage
                    notional = min(partial_capital * eff_lev, MAX_NOTIONAL_USD)
                    raw_pnl = -staged_cfg.stage_2_pct / 100 * eff_lev * partial_capital
                    fee = notional * config.fee_rate
                    slip = calc_slippage(notional) * notional
                    partial_net = raw_pnl - fee - slip
                    staged_partial_pnl += partial_net
                    remaining_position_frac *= (1 - close_frac)
                    staged_sl_stage = 2

            # ── Fixed SL check (always active as floor) ──────────────────
            final_sl = staged_cfg.final_sl_pct if staged_cfg.staged_sl_enabled else config.sl_pct
            sl_hit = adverse_pct >= final_sl

            # ── Trailing TP logic ─────────────────────────────────────────
            trailing_exit = False

            if trail_cfg.trailing_enabled:
                # Check if trailing should activate
                if not trailing_active and favorable_pct >= trail_cfg.trigger_pct:
                    trailing_active = True
                    trail_high_water_pct = favorable_pct
                    if trade_direction == "long":
                        trail_high_water = high
                    else:
                        trail_high_water = low

                # Update high-water mark
                if trailing_active:
                    if trade_direction == "long":
                        if high > trail_high_water:
                            trail_high_water = high
                            trail_high_water_pct = (high - entry_price) / entry_price * 100
                        # Check retrace from high-water
                        retrace_from_peak = (trail_high_water - low) / trail_high_water * 100
                    else:
                        if low < trail_high_water:
                            trail_high_water = low
                            trail_high_water_pct = (entry_price - low) / entry_price * 100
                        retrace_from_peak = (high - trail_high_water) / trail_high_water * 100

                    if retrace_from_peak >= trail_cfg.trail_distance_pct:
                        trailing_exit = True

                # Fixed TP only applies when trailing is OFF
                fixed_tp_hit = False
            else:
                # No trailing: use fixed TP
                fixed_tp_hit = favorable_pct >= config.tp_pct

            # ── Timeout ──────────────────────────────────────────────────
            base_timeout = int(12 * config.tp_pct / 0.85)
            if trail_cfg.trailing_enabled and trailing_active:
                timeout_candles = int(base_timeout * trail_cfg.extended_timeout_mult)
            else:
                timeout_candles = base_timeout
            timeout = elapsed >= timeout_candles

            # SL priority over TP on same candle (conservative)
            if sl_hit and (fixed_tp_hit or trailing_exit):
                fixed_tp_hit = False
                trailing_exit = False

            # ── Resolve trade exit ────────────────────────────────────────
            if fixed_tp_hit or trailing_exit or sl_hit or timeout:
                trade_capital_used = trade_capital_at_entry * remaining_position_frac
                if trade_capital_used <= 0:
                    in_trade = False
                    continue

                effective_lev = trade_leverage
                raw_notional = trade_capital_used * effective_lev
                notional = min(raw_notional, MAX_NOTIONAL_USD)
                if raw_notional > MAX_NOTIONAL_USD:
                    trade_capital_used = MAX_NOTIONAL_USD / effective_lev

                # Fees (exit only — entry fee accounted at open)
                fee = notional * config.fee_rate * 2
                slip = calc_slippage(notional) * notional * 2
                funding_periods = elapsed / 96
                funding = notional * FUNDING_RATE_8H * funding_periods

                # P&L calculation
                if trailing_exit:
                    # Exit at retrace from high-water
                    # Approximate exit price: high_water - trail_distance
                    exit_move_pct = trail_high_water_pct - trail_cfg.trail_distance_pct
                    raw_pnl = exit_move_pct / 100 * effective_lev * trade_capital_used
                    exit_reason = "TRAILING_TP"
                elif fixed_tp_hit:
                    raw_pnl = config.tp_pct / 100 * effective_lev * trade_capital_used
                    exit_move_pct = config.tp_pct
                    exit_reason = "FIXED_TP"
                elif sl_hit:
                    raw_pnl = -final_sl / 100 * effective_lev * trade_capital_used
                    exit_move_pct = -final_sl
                    exit_reason = "STAGED_SL" if staged_cfg.staged_sl_enabled else "FIXED_SL"
                else:  # Timeout
                    raw_pnl = current_move_pct / 100 * effective_lev * trade_capital_used
                    exit_move_pct = current_move_pct
                    exit_reason = "TIMEOUT"

                net_pnl = raw_pnl - fee - funding - slip + staged_partial_pnl
                capital += net_pnl
                pnl_history.append(net_pnl)
                daily_pnl += net_pnl

                trades_list.append(V4TradeRecord(
                    entry_idx=trade_entry_idx,
                    entry_price=trade_entry_price,
                    entry_date=candle_day_strs[trade_entry_idx],
                    direction=trade_direction,
                    trade_capital=trade_capital_at_entry,
                    notional=notional,
                    exit_reason=exit_reason,
                    pnl_usd=net_pnl,
                    regime=trade_regime,
                    source=trade_source,
                    setup_active=trade_setup,
                    vol_anomaly_active=trade_vol_anomaly,
                    trailing_activated=trailing_active,
                    trail_high_water_pct=trail_high_water_pct,
                    staged_sl_stages_hit=staged_sl_stage,
                    exit_move_pct=exit_move_pct,
                ))

                in_trade = False

                # Daily risk checks
                loss_limit = capital * get_loss_limit(capital)
                if daily_pnl <= -loss_limit:
                    daily_circuit_breaker = True
                if not daily_target_hit and daily_pnl >= capital * DAILY_PROFIT_TARGET_PCT:
                    daily_target_hit = True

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

            if daily_target_hit:
                if noise_rng.random() > 0.25:
                    last_signal_idx = idx
                    continue

            last_signal_idx = idx

            if day_str != last_signal_date:
                row = daily_table.get(day_str)
                if row is None:
                    last_signal_date = day_str
                    cached_signal = None
                    continue
                cached_signal = get_daily_signal(row, v3_config, noise_rng, noise_sigma)
                last_signal_date = day_str

            if cached_signal is None or cached_signal.direction == "none":
                continue

            if cached_signal.confidence < MIN_CONFIDENCE:
                continue

            trade_capital_used = POSITION_SIZE * capital * kelly
            if trade_capital_used < 2.0:
                continue

            row = daily_table.get(day_str)
            current_hour = hours[idx]
            vol_anomaly = row is not None and current_hour in row.vol_anomaly_hours

            if config.confidence_leverage:
                lev_mult = CONFIDENCE_LEVERAGE_TIERS.get(
                    cached_signal.source if cached_signal.source.startswith("btc_") else cached_signal.label,
                    1.0,
                )
                trade_leverage = min(int(config.leverage * lev_mult), MAX_CONFIDENCE_LEVERAGE)
            else:
                trade_leverage = config.leverage

            trade_direction = cached_signal.direction
            trade_entry_price = candle["o"]
            trade_entry_idx = idx
            trade_source = cached_signal.source
            trade_regime = row.regime if row else "unknown"
            trade_setup = ""
            trade_vol_anomaly = vol_anomaly
            trade_capital_at_entry = trade_capital_used
            trade_kelly_at_entry = kelly

            if row and row.setups:
                setup_types = [s.setup_type for s in row.setups]
                trade_setup = setup_types[0] if setup_types else ""

            # Reset trailing/staged state
            trailing_active = False
            trail_high_water = 0.0
            trail_high_water_pct = 0.0
            staged_sl_stage = 0
            remaining_position_frac = 1.0
            staged_partial_pnl = 0.0

            in_trade = True

    # ── Compute summary metrics ──────────────────────────────────────────────
    total_pnl_pct = (capital - STARTING_CAPITAL) / STARTING_CAPITAL * 100
    wins = sum(1 for t in trades_list if t.pnl_usd > 0)
    total_trades = len(trades_list)
    win_rate = wins / total_trades * 100 if total_trades > 0 else 0

    if len(pnl_history) > 1:
        avg_pnl = statistics.mean(pnl_history)
        std_pnl = statistics.stdev(pnl_history)
        sharpe = avg_pnl / std_pnl * math.sqrt(len(pnl_history)) if std_pnl > 0 else 0
    else:
        sharpe = 0

    # Exit type breakdown
    exit_types = {}
    for t in trades_list:
        exit_types[t.exit_reason] = exit_types.get(t.exit_reason, 0) + 1

    # Trailing analysis
    trail_trades = [t for t in trades_list if t.trailing_activated]
    trail_avg_hw = statistics.mean(t.trail_high_water_pct for t in trail_trades) if trail_trades else 0
    trail_avg_exit = statistics.mean(t.exit_move_pct for t in trail_trades) if trail_trades else 0
    trail_pnl = sum(t.pnl_usd for t in trail_trades)
    trail_wr = sum(1 for t in trail_trades if t.pnl_usd > 0) / len(trail_trades) * 100 if trail_trades else 0

    # Non-trailing trades (fixed TP exits)
    fixed_tp_trades = [t for t in trades_list if t.exit_reason == "FIXED_TP"]
    fixed_tp_pnl = sum(t.pnl_usd for t in fixed_tp_trades)

    # Staged SL analysis
    staged_trades = [t for t in trades_list if t.staged_sl_stages_hit > 0]
    staged_avg_loss = statistics.mean(t.pnl_usd for t in staged_trades) if staged_trades else 0
    fixed_sl_trades = [t for t in trades_list if t.exit_reason == "FIXED_SL"]
    fixed_sl_avg_loss = statistics.mean(t.pnl_usd for t in fixed_sl_trades) if fixed_sl_trades else 0

    # Avg win / avg loss
    winning_trades = [t for t in trades_list if t.pnl_usd > 0]
    losing_trades = [t for t in trades_list if t.pnl_usd <= 0]
    avg_win = statistics.mean(t.pnl_usd for t in winning_trades) if winning_trades else 0
    avg_loss = statistics.mean(t.pnl_usd for t in losing_trades) if losing_trades else 0

    return {
        "total_pnl_pct": round(total_pnl_pct, 2),
        "ending_capital": round(capital, 2),
        "trades": total_trades,
        "win_rate": round(win_rate, 1),
        "max_drawdown": round(max_drawdown, 2),
        "sharpe": round(sharpe, 3),
        "avg_win": round(avg_win, 2),
        "avg_loss": round(avg_loss, 2),
        "bankrupt": capital <= 0,
        # Exit type breakdown
        "exit_types": exit_types,
        # Trailing stats
        "trail_trades": len(trail_trades),
        "trail_pnl": round(trail_pnl, 2),
        "trail_wr": round(trail_wr, 1),
        "trail_avg_hw_pct": round(trail_avg_hw, 2),
        "trail_avg_exit_pct": round(trail_avg_exit, 2),
        "fixed_tp_trades": len(fixed_tp_trades),
        "fixed_tp_pnl": round(fixed_tp_pnl, 2),
        # Staged SL stats
        "staged_sl_trades": len(staged_trades),
        "staged_sl_avg_loss": round(staged_avg_loss, 2),
        "fixed_sl_trades": len(fixed_sl_trades),
        "fixed_sl_avg_loss": round(fixed_sl_avg_loss, 2),
    }


# ── Sweep Config Generators ─────────────────────────────────────────────────

def generate_trailing_configs(max_configs: int = 0) -> list[V4SweepConfig]:
    """Generate trailing TP sweep configs anchored to V3 optimal."""
    configs = []

    # Baseline: V3 fixed TP (no trailing)
    for sl_pct in [2.1, 3.0]:
        configs.append(V4SweepConfig(
            name=f"BASELINE|TP3.0|SL{sl_pct}|noTrail",
            trailing=TrailingConfig(trailing_enabled=False),
            staged_sl=StagedSLConfig(staged_sl_enabled=False),
            sl_pct=sl_pct,
            **{k: v for k, v in V3_OPTIMAL.items() if k != "sl_pct"},
        ))

    # Trailing TP sweep
    for trigger_pct in [1.5, 2.0, 2.5, 3.0]:
        for trail_dist in [0.5, 0.8, 1.0, 1.5]:
            for timeout_mult in [1.5, 2.0, 3.0]:
                for sl_pct in [2.1, 3.0]:
                    name = (f"trail|trig{trigger_pct}|dist{trail_dist}|"
                            f"tmult{timeout_mult}|SL{sl_pct}")
                    configs.append(V4SweepConfig(
                        name=name,
                        trailing=TrailingConfig(
                            trailing_enabled=True,
                            trigger_pct=trigger_pct,
                            trail_distance_pct=trail_dist,
                            extended_timeout_mult=timeout_mult,
                        ),
                        staged_sl=StagedSLConfig(staged_sl_enabled=False),
                        sl_pct=sl_pct,
                        **{k: v for k, v in V3_OPTIMAL.items() if k != "sl_pct"},
                    ))

    if max_configs > 0:
        configs = configs[:max_configs]
    return configs


def generate_staged_sl_configs(max_configs: int = 0) -> list[V4SweepConfig]:
    """Generate staged SL sweep configs anchored to V3 optimal."""
    configs = []

    # Baseline: V3 fixed SL (no staging)
    configs.append(V4SweepConfig(
        name="BASELINE|SL2.1|noStage",
        trailing=TrailingConfig(trailing_enabled=False),
        staged_sl=StagedSLConfig(staged_sl_enabled=False),
        **V3_OPTIMAL,
    ))

    # Staged SL sweep
    for s1_pct in [0.7, 1.0, 1.4]:
        for s1_frac in [0.25, 0.33, 0.50]:
            s2_pct = round(V3_OPTIMAL["sl_pct"] * 0.7, 2)
            for s2_frac in [0.50]:
                name = (f"staged|s1@{s1_pct}%×{s1_frac}|"
                        f"s2@{s2_pct}%×{s2_frac}|final@{V3_OPTIMAL['sl_pct']}%")
                configs.append(V4SweepConfig(
                    name=name,
                    trailing=TrailingConfig(trailing_enabled=False),
                    staged_sl=StagedSLConfig(
                        staged_sl_enabled=True,
                        stage_1_pct=s1_pct,
                        stage_1_close_frac=s1_frac,
                        stage_2_pct=s2_pct,
                        stage_2_close_frac=s2_frac,
                        final_sl_pct=V3_OPTIMAL["sl_pct"],
                    ),
                    **V3_OPTIMAL,
                ))

    if max_configs > 0:
        configs = configs[:max_configs]
    return configs


# ── Combined Dual-Bot Simulation ─────────────────────────────────────────────

def simulate_dual_bot(
    candles: list[dict],
    pre: dict,
    daily_table: dict[str, DailySignalRow],
    best_trailing: TrailingConfig,
    cascade_pct: float = 0.20,
    seed: int = 42,
    noise_sigma: float = 0.02,
) -> dict:
    """
    Run scalper + longterm bots on same candle stream with profit cascade.

    Scalper: 20x, TP 3.0%, SL 2.1%, signal every ~15min (3 candles)
    Longterm: 20x, TP 10.0%, SL 7.0%, signal every ~4h (48 candles)

    Profit cascade: each day, scalper_daily_profit × cascade_pct → longterm capital.
    Longterm profits accumulate as "safe reserve".
    """
    # Scalper config
    scalper_cfg = V4SweepConfig(
        name="scalper_dual",
        leverage=20, tp_pct=3.0, sl_pct=2.1,
        fee_rate=0.0002, weight_profile="static_R7",
        regime_gate=False, btc_edge_on=True, confidence_leverage=False,
        trailing=best_trailing,
        staged_sl=StagedSLConfig(staged_sl_enabled=False),
    )

    # Longterm config (same strategy, wider TP/SL for longer holds)
    longterm_cfg = V4SweepConfig(
        name="longterm_dual",
        leverage=20, tp_pct=10.0, sl_pct=7.0,
        fee_rate=0.0002, weight_profile="static_R7",
        regime_gate=False, btc_edge_on=True, confidence_leverage=False,
        trailing=TrailingConfig(
            trailing_enabled=best_trailing.trailing_enabled,
            trigger_pct=best_trailing.trigger_pct * (10.0 / 3.0),  # scale with TP ratio
            trail_distance_pct=best_trailing.trail_distance_pct * (10.0 / 3.0),
            extended_timeout_mult=best_trailing.extended_timeout_mult,
        ),
        staged_sl=StagedSLConfig(staged_sl_enabled=False),
    )

    noise_rng = random.Random(seed)
    sessions = pre["sessions"]
    vol_blocked = pre["vol_blocked"]
    candle_day_strs = pre["candle_day_strs"]
    hours_arr = pre["hours"]

    # Initialize both bots
    scalper_capital = STARTING_CAPITAL
    longterm_capital = STARTING_CAPITAL * 0.5  # Start smaller, grows from cascade
    safe_reserve = 0.0

    scalper_trades = []
    longterm_trades = []
    scalper_pnl_hist = []
    longterm_pnl_hist = []

    # Daily cascade tracking
    current_day = ""
    scalper_daily_pnl = 0.0
    longterm_daily_pnl = 0.0
    scalper_daily_cb = False
    longterm_daily_cb = False
    scalper_daily_target = False
    longterm_daily_target = False

    # Scalper trade state
    s_in_trade = False
    s_entry_idx = 0
    s_entry_price = 0.0
    s_direction = ""
    s_source = ""
    s_regime = ""
    s_leverage = 20
    s_capital_at_entry = 0.0
    s_last_signal_idx = -6
    s_last_signal_date = ""
    s_cached_signal = None
    s_trailing_active = False
    s_trail_hw = 0.0
    s_trail_hw_pct = 0.0

    # Longterm trade state
    l_in_trade = False
    l_entry_idx = 0
    l_entry_price = 0.0
    l_direction = ""
    l_source = ""
    l_regime = ""
    l_leverage = 20
    l_capital_at_entry = 0.0
    l_last_signal_idx = -48
    l_last_signal_date = ""
    l_cached_signal = None
    l_trailing_active = False
    l_trail_hw = 0.0
    l_trail_hw_pct = 0.0

    scalper_peak = scalper_capital
    longterm_peak = longterm_capital
    scalper_max_dd = 0.0
    longterm_max_dd = 0.0
    combined_equity_daily = []

    n = len(candles)

    for idx in range(288, n):
        candle = candles[idx]
        session = sessions[idx]
        kelly = KELLY_MULT.get(session, 0)
        day_str = candle_day_strs[idx]

        # Daily reset + profit cascade
        if day_str != current_day:
            if current_day != "":
                # Cascade: scalper profit → longterm
                if scalper_daily_pnl > 0:
                    cascade_amt = scalper_daily_pnl * cascade_pct
                    scalper_capital -= cascade_amt
                    longterm_capital += cascade_amt

                # Longterm profit → safe reserve
                if longterm_daily_pnl > 0:
                    reserve_amt = longterm_daily_pnl * 0.30
                    longterm_capital -= reserve_amt
                    safe_reserve += reserve_amt

                combined_equity_daily.append({
                    "date": current_day,
                    "scalper": round(scalper_capital, 2),
                    "longterm": round(longterm_capital, 2),
                    "reserve": round(safe_reserve, 2),
                    "total": round(scalper_capital + longterm_capital + safe_reserve, 2),
                })

            current_day = day_str
            scalper_daily_pnl = 0.0
            longterm_daily_pnl = 0.0
            scalper_daily_cb = False
            longterm_daily_cb = False
            scalper_daily_target = False
            longterm_daily_target = False

        high = candle["h"]
        low = candle["l"]
        close_price = candle["c"]

        # ── SCALPER TRADE CHECK ──────────────────────────────────────────
        if s_in_trade:
            elapsed = idx - s_entry_idx
            if s_direction == "long":
                fav = (high - s_entry_price) / s_entry_price * 100
                adv = (s_entry_price - low) / s_entry_price * 100
                cur_move = (close_price - s_entry_price) / s_entry_price * 100
            else:
                fav = (s_entry_price - low) / s_entry_price * 100
                adv = (high - s_entry_price) / s_entry_price * 100
                cur_move = (s_entry_price - close_price) / s_entry_price * 100

            sl_hit = adv >= scalper_cfg.sl_pct

            # Trailing TP
            s_trail_exit = False
            s_fixed_tp = False
            if scalper_cfg.trailing.trailing_enabled:
                if not s_trailing_active and fav >= scalper_cfg.trailing.trigger_pct:
                    s_trailing_active = True
                    s_trail_hw_pct = fav
                    s_trail_hw = high if s_direction == "long" else low
                if s_trailing_active:
                    if s_direction == "long":
                        if high > s_trail_hw:
                            s_trail_hw = high
                            s_trail_hw_pct = (high - s_entry_price) / s_entry_price * 100
                        retrace = (s_trail_hw - low) / s_trail_hw * 100
                    else:
                        if low < s_trail_hw:
                            s_trail_hw = low
                            s_trail_hw_pct = (s_entry_price - low) / s_entry_price * 100
                        retrace = (high - s_trail_hw) / s_trail_hw * 100
                    if retrace >= scalper_cfg.trailing.trail_distance_pct:
                        s_trail_exit = True
            else:
                s_fixed_tp = fav >= scalper_cfg.tp_pct

            base_to = int(12 * scalper_cfg.tp_pct / 0.85)
            if scalper_cfg.trailing.trailing_enabled and s_trailing_active:
                s_timeout = elapsed >= int(base_to * scalper_cfg.trailing.extended_timeout_mult)
            else:
                s_timeout = elapsed >= base_to

            if sl_hit and (s_fixed_tp or s_trail_exit):
                s_fixed_tp = False
                s_trail_exit = False

            if s_fixed_tp or s_trail_exit or sl_hit or s_timeout:
                tc = s_capital_at_entry
                notional = min(tc * s_leverage, MAX_NOTIONAL_USD)
                fee = notional * scalper_cfg.fee_rate * 2
                slip = calc_slippage(notional) * notional * 2
                funding = notional * FUNDING_RATE_8H * (elapsed / 96)

                if s_trail_exit:
                    exit_mv = s_trail_hw_pct - scalper_cfg.trailing.trail_distance_pct
                    raw = exit_mv / 100 * s_leverage * tc
                    reason = "TRAILING_TP"
                elif s_fixed_tp:
                    raw = scalper_cfg.tp_pct / 100 * s_leverage * tc
                    reason = "FIXED_TP"
                elif sl_hit:
                    raw = -scalper_cfg.sl_pct / 100 * s_leverage * tc
                    reason = "FIXED_SL"
                else:
                    raw = cur_move / 100 * s_leverage * tc
                    reason = "TIMEOUT"

                net = raw - fee - funding - slip
                scalper_capital += net
                scalper_daily_pnl += net
                scalper_pnl_hist.append(net)
                scalper_trades.append({"pnl": net, "reason": reason, "date": day_str})
                s_in_trade = False

                if scalper_capital > scalper_peak:
                    scalper_peak = scalper_capital
                dd = (scalper_peak - scalper_capital) / scalper_peak * 100 if scalper_peak > 0 else 0
                scalper_max_dd = max(scalper_max_dd, dd)

                loss_lim = scalper_capital * get_loss_limit(scalper_capital)
                if scalper_daily_pnl <= -loss_lim:
                    scalper_daily_cb = True
                if scalper_daily_pnl >= scalper_capital * DAILY_PROFIT_TARGET_PCT:
                    scalper_daily_target = True

                if scalper_capital <= 0:
                    scalper_capital = 0

        # ── LONGTERM TRADE CHECK ─────────────────────────────────────────
        if l_in_trade:
            elapsed = idx - l_entry_idx
            if l_direction == "long":
                fav = (high - l_entry_price) / l_entry_price * 100
                adv = (l_entry_price - low) / l_entry_price * 100
                cur_move = (close_price - l_entry_price) / l_entry_price * 100
            else:
                fav = (l_entry_price - low) / l_entry_price * 100
                adv = (high - l_entry_price) / l_entry_price * 100
                cur_move = (l_entry_price - close_price) / l_entry_price * 100

            sl_hit = adv >= longterm_cfg.sl_pct

            l_trail_exit = False
            l_fixed_tp = False
            if longterm_cfg.trailing.trailing_enabled:
                if not l_trailing_active and fav >= longterm_cfg.trailing.trigger_pct:
                    l_trailing_active = True
                    l_trail_hw_pct = fav
                    l_trail_hw = high if l_direction == "long" else low
                if l_trailing_active:
                    if l_direction == "long":
                        if high > l_trail_hw:
                            l_trail_hw = high
                            l_trail_hw_pct = (high - l_entry_price) / l_entry_price * 100
                        retrace = (l_trail_hw - low) / l_trail_hw * 100
                    else:
                        if low < l_trail_hw:
                            l_trail_hw = low
                            l_trail_hw_pct = (l_entry_price - low) / l_entry_price * 100
                        retrace = (high - l_trail_hw) / l_trail_hw * 100
                    if retrace >= longterm_cfg.trailing.trail_distance_pct:
                        l_trail_exit = True
            else:
                l_fixed_tp = fav >= longterm_cfg.tp_pct

            base_to = int(12 * longterm_cfg.tp_pct / 0.85)
            if longterm_cfg.trailing.trailing_enabled and l_trailing_active:
                l_timeout = elapsed >= int(base_to * longterm_cfg.trailing.extended_timeout_mult)
            else:
                l_timeout = elapsed >= base_to

            if sl_hit and (l_fixed_tp or l_trail_exit):
                l_fixed_tp = False
                l_trail_exit = False

            if l_fixed_tp or l_trail_exit or sl_hit or l_timeout:
                tc = l_capital_at_entry
                notional = min(tc * l_leverage, MAX_NOTIONAL_USD)
                fee = notional * longterm_cfg.fee_rate * 2
                slip = calc_slippage(notional) * notional * 2
                funding = notional * FUNDING_RATE_8H * (elapsed / 96)

                if l_trail_exit:
                    exit_mv = l_trail_hw_pct - longterm_cfg.trailing.trail_distance_pct
                    raw = exit_mv / 100 * l_leverage * tc
                    reason = "TRAILING_TP"
                elif l_fixed_tp:
                    raw = longterm_cfg.tp_pct / 100 * l_leverage * tc
                    reason = "FIXED_TP"
                elif sl_hit:
                    raw = -longterm_cfg.sl_pct / 100 * l_leverage * tc
                    reason = "FIXED_SL"
                else:
                    raw = cur_move / 100 * l_leverage * tc
                    reason = "TIMEOUT"

                net = raw - fee - funding - slip
                longterm_capital += net
                longterm_daily_pnl += net
                longterm_pnl_hist.append(net)
                longterm_trades.append({"pnl": net, "reason": reason, "date": day_str})
                l_in_trade = False

                if longterm_capital > longterm_peak:
                    longterm_peak = longterm_capital
                dd = (longterm_peak - longterm_capital) / longterm_peak * 100 if longterm_peak > 0 else 0
                longterm_max_dd = max(longterm_max_dd, dd)

                loss_lim = longterm_capital * get_loss_limit(longterm_capital)
                if longterm_daily_pnl <= -loss_lim:
                    longterm_daily_cb = True
                if longterm_daily_pnl >= longterm_capital * DAILY_PROFIT_TARGET_PCT:
                    longterm_daily_target = True

                if longterm_capital <= 0:
                    longterm_capital = 0

        # ── SCALPER NEW ENTRY ────────────────────────────────────────────
        s_interval = 3 if session in ("PEAK", "LATE_US") else 6
        if (not s_in_trade and kelly > 0 and not vol_blocked[idx]
                and not scalper_daily_cb and idx - s_last_signal_idx >= s_interval
                and scalper_capital > 5.0):

            if scalper_daily_target and noise_rng.random() > 0.25:
                s_last_signal_idx = idx
            else:
                s_last_signal_idx = idx
                if day_str != s_last_signal_date:
                    row = daily_table.get(day_str)
                    if row:
                        s_cached_signal = get_daily_signal(row, scalper_cfg.to_v3_config(), noise_rng, noise_sigma)
                    else:
                        s_cached_signal = None
                    s_last_signal_date = day_str

                if (s_cached_signal and s_cached_signal.direction != "none"
                        and s_cached_signal.confidence >= MIN_CONFIDENCE):
                    tc = POSITION_SIZE * scalper_capital * kelly
                    if tc >= 2.0:
                        s_direction = s_cached_signal.direction
                        s_entry_price = candle["o"]
                        s_entry_idx = idx
                        s_source = s_cached_signal.source
                        row = daily_table.get(day_str)
                        s_regime = row.regime if row else "unknown"
                        s_leverage = 20
                        s_capital_at_entry = tc
                        s_trailing_active = False
                        s_trail_hw = 0.0
                        s_trail_hw_pct = 0.0
                        s_in_trade = True

        # ── LONGTERM NEW ENTRY (every 48 candles = 4h) ───────────────────
        if (not l_in_trade and kelly > 0 and not vol_blocked[idx]
                and not longterm_daily_cb and idx - l_last_signal_idx >= 48
                and longterm_capital > 5.0):

            if longterm_daily_target and noise_rng.random() > 0.25:
                l_last_signal_idx = idx
            else:
                l_last_signal_idx = idx
                if day_str != l_last_signal_date:
                    row = daily_table.get(day_str)
                    if row:
                        l_cached_signal = get_daily_signal(row, longterm_cfg.to_v3_config(), noise_rng, noise_sigma)
                    else:
                        l_cached_signal = None
                    l_last_signal_date = day_str

                if (l_cached_signal and l_cached_signal.direction != "none"
                        and l_cached_signal.confidence >= MIN_CONFIDENCE):
                    tc = POSITION_SIZE * longterm_capital * kelly
                    if tc >= 2.0:
                        l_direction = l_cached_signal.direction
                        l_entry_price = candle["o"]
                        l_entry_idx = idx
                        l_source = l_cached_signal.source
                        row = daily_table.get(day_str)
                        l_regime = row.regime if row else "unknown"
                        l_leverage = 20
                        l_capital_at_entry = tc
                        l_trailing_active = False
                        l_trail_hw = 0.0
                        l_trail_hw_pct = 0.0
                        l_in_trade = True

    # Final cascade
    if scalper_daily_pnl > 0:
        cascade_amt = scalper_daily_pnl * cascade_pct
        scalper_capital -= cascade_amt
        longterm_capital += cascade_amt
    if longterm_daily_pnl > 0:
        reserve_amt = longterm_daily_pnl * 0.30
        longterm_capital -= reserve_amt
        safe_reserve += reserve_amt

    combined_equity_daily.append({
        "date": current_day,
        "scalper": round(scalper_capital, 2),
        "longterm": round(longterm_capital, 2),
        "reserve": round(safe_reserve, 2),
        "total": round(scalper_capital + longterm_capital + safe_reserve, 2),
    })

    total_combined = scalper_capital + longterm_capital + safe_reserve
    total_start = STARTING_CAPITAL + STARTING_CAPITAL * 0.5
    combined_pnl_pct = (total_combined - total_start) / total_start * 100

    # Scalper Sharpe
    if len(scalper_pnl_hist) > 1:
        s_sharpe = statistics.mean(scalper_pnl_hist) / statistics.stdev(scalper_pnl_hist) * math.sqrt(len(scalper_pnl_hist))
    else:
        s_sharpe = 0

    # Longterm Sharpe
    if len(longterm_pnl_hist) > 1:
        l_sharpe = statistics.mean(longterm_pnl_hist) / statistics.stdev(longterm_pnl_hist) * math.sqrt(len(longterm_pnl_hist))
    else:
        l_sharpe = 0

    return {
        "cascade_pct": cascade_pct,
        "scalper": {
            "starting_capital": STARTING_CAPITAL,
            "ending_capital": round(scalper_capital, 2),
            "pnl_pct": round((scalper_capital - STARTING_CAPITAL) / STARTING_CAPITAL * 100, 2),
            "trades": len(scalper_trades),
            "win_rate": round(sum(1 for t in scalper_trades if t["pnl"] > 0) / len(scalper_trades) * 100, 1) if scalper_trades else 0,
            "max_drawdown": round(scalper_max_dd, 2),
            "sharpe": round(s_sharpe, 3),
        },
        "longterm": {
            "starting_capital": round(STARTING_CAPITAL * 0.5, 2),
            "ending_capital": round(longterm_capital, 2),
            "pnl_pct": round((longterm_capital - STARTING_CAPITAL * 0.5) / (STARTING_CAPITAL * 0.5) * 100, 2),
            "trades": len(longterm_trades),
            "win_rate": round(sum(1 for t in longterm_trades if t["pnl"] > 0) / len(longterm_trades) * 100, 1) if longterm_trades else 0,
            "max_drawdown": round(longterm_max_dd, 2),
            "sharpe": round(l_sharpe, 3),
        },
        "safe_reserve": round(safe_reserve, 2),
        "combined": {
            "starting_capital": round(total_start, 2),
            "ending_capital": round(total_combined, 2),
            "pnl_pct": round(combined_pnl_pct, 2),
        },
        "equity_curve": combined_equity_daily[-10:],  # Last 10 days for preview
        "equity_curve_full_length": len(combined_equity_daily),
    }


# ── Run Sweep ────────────────────────────────────────────────────────────────

def run_v4_sweep(
    candles: list[dict],
    pre: dict,
    daily_table: dict[str, DailySignalRow],
    configs: list[V4SweepConfig],
    n_runs: int = 3,
    noise_sigma: float = 0.02,
) -> list[dict]:
    """Run V4 parameter sweep."""
    print(f"\n  V4 sweep: {len(configs)} configs × {n_runs} runs = {len(configs) * n_runs} sims")
    print(f"  Starting capital: ${STARTING_CAPITAL:.0f}, noise σ: {noise_sigma}\n")

    results = []
    best_pnl = -999
    best_name = ""

    for i, config in enumerate(configs):
        run_pnls = []
        run_results = []

        for run in range(n_runs):
            r = simulate_run_v4(candles, pre, daily_table, config,
                                seed=run * 10000 + i, noise_sigma=noise_sigma)
            run_pnls.append(r["total_pnl_pct"])
            run_results.append(r)

        mean_pnl = statistics.mean(run_pnls)
        avg_trades = statistics.mean(r["trades"] for r in run_results)
        avg_wr = statistics.mean(r["win_rate"] for r in run_results)
        avg_dd = statistics.mean(r["max_drawdown"] for r in run_results)
        avg_sharpe = statistics.mean(r["sharpe"] for r in run_results)
        avg_ending = statistics.mean(r["ending_capital"] for r in run_results)
        avg_win = statistics.mean(r["avg_win"] for r in run_results)
        avg_loss = statistics.mean(r["avg_loss"] for r in run_results)

        # Trailing stats
        avg_trail_trades = statistics.mean(r["trail_trades"] for r in run_results)
        avg_trail_pnl = statistics.mean(r["trail_pnl"] for r in run_results)
        avg_trail_wr = statistics.mean(r["trail_wr"] for r in run_results)
        avg_trail_hw = statistics.mean(r["trail_avg_hw_pct"] for r in run_results)
        avg_trail_exit = statistics.mean(r["trail_avg_exit_pct"] for r in run_results)

        # Exit type aggregation
        agg_exit = {}
        for r in run_results:
            for k, v in r["exit_types"].items():
                agg_exit[k] = agg_exit.get(k, 0) + v / n_runs

        # Staged SL stats
        avg_staged_trades = statistics.mean(r["staged_sl_trades"] for r in run_results)
        avg_staged_loss = statistics.mean(r["staged_sl_avg_loss"] for r in run_results)
        avg_fixed_sl_loss = statistics.mean(r["fixed_sl_avg_loss"] for r in run_results)

        # Extract trailing config for display
        trail_enabled = config.trailing.trailing_enabled
        staged_enabled = config.staged_sl.staged_sl_enabled

        result_row = {
            "name": config.name,
            "leverage": config.leverage,
            "tp_pct": config.tp_pct,
            "sl_pct": config.sl_pct,
            "trailing_enabled": trail_enabled,
            "trigger_pct": config.trailing.trigger_pct if trail_enabled else 0,
            "trail_dist_pct": config.trailing.trail_distance_pct if trail_enabled else 0,
            "timeout_mult": config.trailing.extended_timeout_mult if trail_enabled else 0,
            "staged_sl_enabled": staged_enabled,
            "mean_pnl": round(mean_pnl, 2),
            "avg_ending": round(avg_ending, 2),
            "avg_trades": round(avg_trades),
            "avg_wr": round(avg_wr, 1),
            "avg_dd": round(avg_dd, 2),
            "avg_sharpe": round(avg_sharpe, 3),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "exit_types": {k: round(v) for k, v in agg_exit.items()},
            "trail_trades": round(avg_trail_trades),
            "trail_pnl": round(avg_trail_pnl, 2),
            "trail_wr": round(avg_trail_wr, 1),
            "trail_avg_hw_pct": round(avg_trail_hw, 2),
            "trail_avg_exit_pct": round(avg_trail_exit, 2),
            "staged_sl_trades": round(avg_staged_trades),
            "staged_sl_avg_loss": round(avg_staged_loss, 2),
            "fixed_sl_avg_loss": round(avg_fixed_sl_loss, 2),
        }
        results.append(result_row)

        if mean_pnl > best_pnl:
            best_pnl = mean_pnl
            best_name = config.name

        if (i + 1) % 10 == 0 or i == len(configs) - 1:
            print(f"  [{i+1}/{len(configs)}] best: {best_pnl:+.1f}% ({best_name})")

    return results


# ── Results Output ───────────────────────────────────────────────────────────

def print_trailing_results(results: list[dict]):
    """Print trailing TP sweep results."""
    ranked = sorted(results, key=lambda r: r["mean_pnl"], reverse=True)

    print(f"\n{'='*120}")
    print(f"  V4 TRAILING TAKE-PROFIT RESULTS (${STARTING_CAPITAL:.0f} start, 20x leverage)")
    print(f"{'='*120}")
    print(f"  {'#':<3} {'Config':<42} {'PnL%':>9} {'End$':>8} {'Trades':>7} {'WR%':>5} "
          f"{'DD%':>6} {'Sharpe':>7} {'Trail#':>7} {'TrailWR':>8} {'AvgHW%':>7}")
    print(f"  {'-'*115}")

    for i, r in enumerate(ranked[:25]):
        trail_str = f"{r['trail_trades']:>5}" if r["trailing_enabled"] else "    -"
        trail_wr = f"{r['trail_wr']:>5.1f}%" if r["trailing_enabled"] and r["trail_trades"] > 0 else "      -"
        hw_str = f"{r['trail_avg_hw_pct']:>5.1f}%" if r["trailing_enabled"] and r["trail_trades"] > 0 else "      -"

        print(f"  {i+1:<3} {r['name']:<42} {r['mean_pnl']:>+8.1f}% ${r['avg_ending']:>7.0f} "
              f"{r['avg_trades']:>7.0f} {r['avg_wr']:>4.1f}% {r['avg_dd']:>5.1f}% "
              f"{r['avg_sharpe']:>6.3f} {trail_str} {trail_wr} {hw_str}")

    # V3 baseline comparison
    baselines = [r for r in ranked if not r["trailing_enabled"]]
    trailing = [r for r in ranked if r["trailing_enabled"]]
    best_trail = trailing[0] if trailing else None
    best_base = baselines[0] if baselines else None

    if best_trail and best_base:
        print(f"\n  {'='*80}")
        print(f"  V3 FIXED TP vs V4 TRAILING TP — BEST CONFIG COMPARISON")
        print(f"  {'='*80}")
        print(f"  {'Metric':<25} {'V3 Fixed':>15} {'V4 Trailing':>15} {'Delta':>12}")
        print(f"  {'-'*67}")
        for key, label in [("mean_pnl", "Total PnL %"), ("avg_ending", "Ending $"),
                           ("avg_trades", "Trades"), ("avg_wr", "Win Rate %"),
                           ("avg_dd", "Max Drawdown %"), ("avg_sharpe", "Sharpe"),
                           ("avg_win", "Avg Win $"), ("avg_loss", "Avg Loss $")]:
            v3_val = best_base[key]
            v4_val = best_trail[key]
            delta = v4_val - v3_val
            if key == "mean_pnl":
                print(f"  {label:<25} {v3_val:>+14.1f}% {v4_val:>+14.1f}% {delta:>+11.1f}%")
            elif key == "avg_ending":
                print(f"  {label:<25} ${v3_val:>13,.0f} ${v4_val:>13,.0f} ${delta:>+10,.0f}")
            elif key == "avg_trades":
                print(f"  {label:<25} {v3_val:>15.0f} {v4_val:>15.0f} {delta:>+12.0f}")
            elif key in ("avg_wr", "avg_dd"):
                print(f"  {label:<25} {v3_val:>14.1f}% {v4_val:>14.1f}% {delta:>+11.1f}%")
            elif key == "avg_sharpe":
                print(f"  {label:<25} {v3_val:>15.3f} {v4_val:>15.3f} {delta:>+12.3f}")
            else:
                print(f"  {label:<25} ${v3_val:>13.2f} ${v4_val:>13.2f} ${delta:>+10.2f}")

        if best_trail:
            print(f"\n  Best trailing config: {best_trail['name']}")
            print(f"  Trail activations: {best_trail['trail_trades']} trades")
            print(f"  Avg high-water before exit: {best_trail['trail_avg_hw_pct']:.2f}%")
            print(f"  Avg exit move: {best_trail['trail_avg_exit_pct']:.2f}%")
            print(f"  Trailing WR: {best_trail['trail_wr']:.1f}%")

    # Analysis by dimension
    if trailing:
        print(f"\n  {'='*80}")
        print(f"  TRAILING TP — ANALYSIS BY PARAMETER")
        print(f"  {'='*80}")

        for dim_name, dim_key in [("Trigger %", "trigger_pct"), ("Trail Distance %", "trail_dist_pct"),
                                   ("Timeout Mult", "timeout_mult")]:
            print(f"\n  By {dim_name}:")
            values = sorted(set(r[dim_key] for r in trailing))
            for val in values:
                subset = [r for r in trailing if r[dim_key] == val]
                avg_pnl = statistics.mean(r["mean_pnl"] for r in subset)
                avg_wr = statistics.mean(r["avg_wr"] for r in subset)
                avg_sharpe = statistics.mean(r["avg_sharpe"] for r in subset)
                print(f"    {val:<8}: PnL {avg_pnl:>+8.1f}%  WR {avg_wr:>5.1f}%  Sharpe {avg_sharpe:>6.3f}")


def print_staged_sl_results(results: list[dict]):
    """Print staged SL experiment results."""
    ranked = sorted(results, key=lambda r: r["mean_pnl"], reverse=True)

    print(f"\n{'='*100}")
    print(f"  V4 STAGED STOP-LOSS EXPERIMENT")
    print(f"{'='*100}")
    print(f"  {'#':<3} {'Config':<52} {'PnL%':>9} {'End$':>8} {'WR%':>5} "
          f"{'Sharpe':>7} {'AvgLoss':>8} {'StagedTr':>9}")
    print(f"  {'-'*95}")

    for i, r in enumerate(ranked):
        print(f"  {i+1:<3} {r['name']:<52} {r['mean_pnl']:>+8.1f}% ${r['avg_ending']:>7.0f} "
              f"{r['avg_wr']:>4.1f}% {r['avg_sharpe']:>6.3f} "
              f"${r['avg_loss']:>7.2f} {r['staged_sl_trades']:>9}")

    baselines = [r for r in ranked if not r["staged_sl_enabled"]]
    staged = [r for r in ranked if r["staged_sl_enabled"]]
    best_staged = staged[0] if staged else None
    best_base = baselines[0] if baselines else None

    if best_staged and best_base:
        print(f"\n  FIXED SL vs STAGED SL:")
        print(f"    Fixed SL avg loss per trade:  ${best_base['avg_loss']:.2f}")
        print(f"    Staged SL avg loss per trade: ${best_staged['avg_loss']:.2f}")
        print(f"    Fixed SL total PnL:  {best_base['mean_pnl']:+.1f}%")
        print(f"    Staged SL total PnL: {best_staged['mean_pnl']:+.1f}%")
        delta = best_staged["mean_pnl"] - best_base["mean_pnl"]
        verdict = "STAGED SL WINS" if delta > 0 else "FIXED SL WINS" if delta < 0 else "TIE"
        print(f"    Delta: {delta:+.1f}%  →  {verdict}")


def print_dual_bot_results(dual_results: list[dict]):
    """Print combined dual-bot simulation results."""
    print(f"\n{'='*100}")
    print(f"  V4 COMBINED DUAL-BOT SIMULATION")
    print(f"{'='*100}")

    for dr in dual_results:
        s = dr["scalper"]
        l = dr["longterm"]
        c = dr["combined"]
        print(f"\n  Cascade: {dr['cascade_pct']*100:.0f}% of scalper daily profit → longterm")
        print(f"  {'Bot':<12} {'Start$':>8} {'End$':>10} {'PnL%':>10} {'Trades':>7} {'WR%':>6} {'DD%':>6} {'Sharpe':>7}")
        print(f"  {'-'*70}")
        print(f"  {'Scalper':<12} ${s['starting_capital']:>7.0f} ${s['ending_capital']:>9.0f} "
              f"{s['pnl_pct']:>+9.1f}% {s['trades']:>7} {s['win_rate']:>5.1f}% "
              f"{s['max_drawdown']:>5.1f}% {s['sharpe']:>6.3f}")
        print(f"  {'Longterm':<12} ${l['starting_capital']:>7.0f} ${l['ending_capital']:>9.0f} "
              f"{l['pnl_pct']:>+9.1f}% {l['trades']:>7} {l['win_rate']:>5.1f}% "
              f"{l['max_drawdown']:>5.1f}% {l['sharpe']:>6.3f}")
        print(f"  {'Reserve':<12} ${0:>7.0f} ${dr['safe_reserve']:>9.0f}")
        print(f"  {'-'*70}")
        print(f"  {'COMBINED':<12} ${c['starting_capital']:>7.0f} ${c['ending_capital']:>9.0f} "
              f"{c['pnl_pct']:>+9.1f}%")

        if dr.get("equity_curve"):
            print(f"\n  Last {len(dr['equity_curve'])} days equity curve:")
            for ec in dr["equity_curve"]:
                print(f"    {ec['date']}: Scalper ${ec['scalper']:>8.0f}  Longterm ${ec['longterm']:>8.0f}  "
                      f"Reserve ${ec['reserve']:>8.0f}  Total ${ec['total']:>8.0f}")


# ── Main Entry Point ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="V4 Strategy Optimizer — Trailing TP + Staged SL + Dual Bot")
    parser.add_argument("--mode", type=str, default="trailing",
                        choices=["trailing", "staged_sl", "dual_bot", "full"],
                        help="What to test")
    parser.add_argument("--runs", type=int, default=3, help="Runs per config")
    parser.add_argument("--configs", type=int, default=0, help="Max configs (0 = all)")
    parser.add_argument("--sigma", type=float, default=0.02, help="Noise sigma")
    args = parser.parse_args()

    print(f"\n{'='*120}")
    print(f"  STRATEGY OPTIMIZER V4 — TRAILING TP | STAGED SL | DUAL-BOT SIMULATION")
    print(f"  V3 baseline: 20x, 3.0% TP / 2.1% SL, R7, BTC edge ON → +9580%")
    print(f"  ${STARTING_CAPITAL:.0f} start | Mode: {args.mode}")
    print(f"{'='*120}\n")

    # Load data
    print("  Loading daily indicator cache...")
    daily_cache = load_all()
    print(f"  Daily cache: SOL {len(daily_cache['sol'])} days, BTC {len(daily_cache['btc'])} days")

    print("  Loading 5m candles...")
    candles = load_5m("klines_5m_sol")
    print(f"  5m candles: {len(candles):,}")

    # Phase 1: Build daily signal table (reuse from V3)
    daily_table = build_daily_signal_table(daily_cache, candles)

    # Precompute candle data
    pre = precompute_candle_data(candles)

    all_results = {}
    t0 = time.time()

    # ── Trailing TP sweep ────────────────────────────────────────────────────
    if args.mode in ("trailing", "full"):
        print(f"\n  {'='*80}")
        print(f"  PHASE 2A: TRAILING TAKE-PROFIT SWEEP")
        print(f"  {'='*80}")

        trail_configs = generate_trailing_configs(max_configs=args.configs)
        print(f"  Generated {len(trail_configs)} trailing configs")

        trail_results = run_v4_sweep(candles, pre, daily_table, trail_configs,
                                      n_runs=args.runs, noise_sigma=args.sigma)
        print_trailing_results(trail_results)
        all_results["trailing"] = trail_results

    # ── Staged SL experiment ─────────────────────────────────────────────────
    if args.mode in ("staged_sl", "full"):
        print(f"\n  {'='*80}")
        print(f"  PHASE 2B: STAGED STOP-LOSS EXPERIMENT")
        print(f"  {'='*80}")

        staged_configs = generate_staged_sl_configs(max_configs=args.configs)
        print(f"  Generated {len(staged_configs)} staged SL configs")

        staged_results = run_v4_sweep(candles, pre, daily_table, staged_configs,
                                       n_runs=args.runs, noise_sigma=args.sigma)
        print_staged_sl_results(staged_results)
        all_results["staged_sl"] = staged_results

    # ── Combined dual-bot ────────────────────────────────────────────────────
    if args.mode in ("dual_bot", "full"):
        print(f"\n  {'='*80}")
        print(f"  PHASE 2C: COMBINED DUAL-BOT SIMULATION")
        print(f"  {'='*80}")

        # Determine best trailing config from results (or use fixed baseline)
        best_trailing = TrailingConfig(trailing_enabled=False)
        if "trailing" in all_results:
            trail_ranked = sorted(all_results["trailing"], key=lambda r: r["mean_pnl"], reverse=True)
            best_trail = next((r for r in trail_ranked if r["trailing_enabled"]), None)
            if best_trail and best_trail["mean_pnl"] > trail_ranked[0]["mean_pnl"] * 0.95:
                best_trailing = TrailingConfig(
                    trailing_enabled=True,
                    trigger_pct=best_trail["trigger_pct"],
                    trail_distance_pct=best_trail["trail_dist_pct"],
                    extended_timeout_mult=best_trail["timeout_mult"],
                )
                print(f"  Using best trailing config: trigger={best_trailing.trigger_pct}%, "
                      f"dist={best_trailing.trail_distance_pct}%, tmult={best_trailing.extended_timeout_mult}")
            else:
                print(f"  Using V3 fixed TP (trailing did not improve enough)")
        else:
            print(f"  Using V3 fixed TP (no trailing results available)")

        dual_results = []
        for cascade in [0.10, 0.20, 0.30]:
            print(f"\n  Running dual-bot with {cascade*100:.0f}% cascade...")
            dr = simulate_dual_bot(candles, pre, daily_table, best_trailing,
                                    cascade_pct=cascade, seed=42, noise_sigma=args.sigma)
            dual_results.append(dr)

        print_dual_bot_results(dual_results)
        all_results["dual_bot"] = dual_results

    elapsed = time.time() - t0
    print(f"\n  V4 completed in {elapsed:.1f}s")

    # Save JSON
    out_path = os.path.join(RESULTS_DIR, "strategy_optimizer_v4.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"  Results saved to {out_path}\n")


if __name__ == "__main__":
    main()
