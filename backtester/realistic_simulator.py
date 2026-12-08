"""
Realistic Simulator — Strategy Laboratory
==========================================
Replays real historical indicator composites through the actual signal
generation pipeline with realistic cost/margin modeling, gate system,
and advanced strategy features.

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -m backtester.realistic_simulator --mode strategies
  venv/bin/python -m backtester.realistic_simulator --mode compare
  venv/bin/python -m backtester.realistic_simulator --mode both --leverage 15
"""

import os
import sys
import json
import math
import argparse
import statistics
from dataclasses import dataclass, field, asdict
from datetime import date, timedelta, datetime, timezone
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtester.data_cache import load_all, build_close_map, build_high_map, build_low_map
from backtester.historical_indicators import compute_all_historical
from backtester.backtest_engine import compose_score
from backtester.regime_backtest import classify_regime_for_date
from backtester.intraday_cache import load_5m
from engine.weights import load_strategy

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Constants ────────────────────────────────────────────────────────────────

BACKTEST_START = date(2025, 1, 1)
BACKTEST_END = date(2026, 2, 12)

SCALPER_BASE_CAPITAL = 50.0
LONGTERM_BASE_CAPITAL = 50.0

FEE_RATE = 0.0005
BASE_SLIPPAGE_BPS = 2.0
SOL_DAILY_VOLUME = 3_000_000_000
MEV_TAX_BPS = 5.0
FUNDING_RATE_8H = 0.0001

MARGIN_MAINTENANCE_PCT = 0.025
LIQUIDATION_FEE_PCT = 0.005

MAX_LOSS_PER_TRADE_PCT = 0.30
PROFIT_RESET_TO_LENDING_PCT = 0.60

CANDLES_PER_DAY = 288
CANDLES_PER_8H = 96

PEAK_HOURS = set(range(13, 17))
LATE_US_HOURS = set(range(19, 21))
DEAD_ZONE_HOURS = set(range(2, 8))

STRONG_BUY = 0.64
BUY = 0.56
SELL = 0.44
STRONG_SELL = 0.36


# ── Strategy Config ──────────────────────────────────────────────────────────

@dataclass
class StrategyConfig:
    name: str
    description: str = ""
    # Per-fund leverage
    scalper_leverage: int = 15
    longterm_leverage: int = 10
    # Per-fund TP/SL
    scalper_tp_pct: float = 3.0
    scalper_sl_pct: float = 3.0
    longterm_tp_pct: float = 10.0
    longterm_sl_pct: float = 10.0
    # Trailing TP
    trailing_enabled: bool = False
    scalper_trail_trigger_pct: float = 2.75
    scalper_trail_distance_pct: float = 0.5
    longterm_trail_trigger_pct: float = 9.17
    longterm_trail_distance_pct: float = 1.67
    trail_timeout_mult: float = 3.0
    # Confidence-weighted leverage
    confidence_leverage: bool = False
    strong_leverage_mult: float = 1.0
    weak_leverage_mult: float = 1.0
    # Regime-adaptive leverage
    regime_leverage: bool = False
    trending_up_lev_mult: float = 1.0
    trending_down_lev_mult: float = 1.0
    choppy_lev_mult: float = 1.0
    # Session gating
    session_gating: bool = False
    skip_dead_zone: bool = False
    offpeak_size_mult: float = 1.0
    saturday_size_mult: float = 1.0
    # Volatility-scaled sizing
    vol_scaling: bool = False
    vol_lookback_candles: int = 288
    vol_target_pct: float = 0.02
    # Anti-fragile streak sizing
    anti_fragile: bool = False
    streak_threshold: int = 3
    win_boost_pct: float = 0.10
    loss_reduce_pct: float = 0.25
    # Signal-strength sizing
    strong_size_pct: float = 0.5
    weak_size_pct: float = 0.5
    # Gates
    use_gates: bool = True
    use_profit_reset: bool = False
    use_max_loss_cap: bool = True
    # Cost overrides
    slippage_mult: float = 1.0
    mev_bps_override: float = None
    # ── Round 2 features (Memory Cortex insights) ──
    # Maker fee simulation (Drift post-only: 0.02% vs taker 0.05%)
    fee_rate_override: float = None
    # Asymmetric beta: SOL downside beta 1.49x, upside 1.26x → short TP/SL wider
    asymmetric_beta: bool = False
    short_tp_sl_mult: float = 1.30  # multiply short leg TP/SL by this (1.49x downside beta)
    # Confidence floor: minimum confidence to take any trade
    confidence_floor: float = 0.0  # 0.0 = disabled
    # Geometric sizing: scale position size with account growth
    geometric_sizing: bool = False
    geometric_base_capital: float = 50.0  # reference capital for 1.0x sizing
    geometric_cap: float = 3.0  # max multiplier
    # Choppy regime: skip ALL trades (not just reduce leverage)
    choppy_skip: bool = False
    # Daily profit ratchet: after X% daily gain → STRONG-only mode
    profit_ratchet: bool = False
    profit_ratchet_pct: float = 0.15  # 15% daily gain triggers STRONG-only
    # Shorter timeout for scalper (expired trades are anti-pattern: avg -$26)
    scalper_timeout_candles: int = 144  # default 12h (288=24h)
    longterm_timeout_candles: int = 2016  # default 7d
    # ── Round 3 features (Structural Market Analysis) ──
    # Post-chop caution: SOL choppy→bear 100% (N=3, -15.5% avg 10d)
    post_chop_caution: bool = False
    post_chop_long_mult: float = 0.70
    post_chop_short_sl_mult: float = 1.15
    post_chop_candles: int = 576  # 48h in 5m candles
    # Halving cycle bias: weak directional nudge
    halving_cycle_bias: bool = False
    halving_bear_long_mult: float = 0.87
    halving_bull_short_mult: float = 0.87
    halving_date_str: str = "2024-04-20"
    # Vol regime TP/SL adjustment
    vol_regime_tpsl: bool = False
    vol_median_atr_pct: float = 0.35
    vol_max_widen: float = 1.30
    vol_max_tighten: float = 0.75
    # ── Round 4 features (Directional Regime + Fakeout Detection) ──
    # Allow with-trend shorts in downtrends (BEAR/STRONG_BEAR pass regime filter)
    regime_allow_trend_shorts: bool = False
    # Allow with-trend longs in uptrends (BULL/STRONG_BULL pass regime filter)
    regime_allow_trend_longs: bool = False
    # Fakeout detector: counter-trend reversals as scalping entries
    fakeout_detector: bool = False
    fakeout_lookback_candles: int = 36   # 3 hours of 5m candles
    fakeout_reversal_pct: float = 1.5    # min % counter-trend move to qualify as fakeout
    fakeout_confirmation_candles: int = 6  # 30 min of confirmation after reversal peak
    fakeout_confirmation_pct: float = 0.3  # must retrace this % of the fakeout move
    fakeout_size_mult: float = 1.25       # size boost for fakeout entries (high confidence)
    # Sniper mode: one high-conviction trade per day
    sniper_mode: bool = False
    sniper_min_confidence: float = 0.70   # minimum composite confidence
    sniper_min_signal: str = "STRONG"     # "STRONG" = STRONG_BULL/BEAR only, "ANY" = all non-neutral
    # Move-already-happened detection: skip if price already moved significantly in signal direction
    sniper_late_entry_pct: float = 2.0    # if price moved >X% in signal dir in last 12h → late entry
    sniper_late_action: str = "skip"      # "skip" = sit out, "fade" = counter-trade the move
    # ── Round 7 features (Streak-Aware Sizing + Timeout Experiments) ──
    # Streak-aware leverage: boost leverage during proven win streaks
    streak_leverage: bool = False
    streak_lev_threshold: int = 3        # min consecutive wins to trigger
    streak_lev_mult: float = 1.5         # leverage multiplier during streak (applied on top of base)
    streak_lev_cap: int = 30             # absolute max leverage during streak
    # Streak-aware sizing: scale position size during streaks
    streak_sizing: bool = False
    streak_size_threshold: int = 3       # min consecutive wins
    streak_size_mult: float = 1.25       # size multiplier during streak
    streak_size_cap: float = 1.0         # max size_pct after all multipliers
    # Loss streak caution: reduce size/leverage after consecutive losses
    loss_streak_caution: bool = False
    loss_streak_threshold: int = 2       # min consecutive losses
    loss_streak_size_mult: float = 0.50  # halve size after loss streak
    loss_streak_lev_mult: float = 0.75   # reduce leverage after loss streak
    # Timeout experiments
    scalper_timeout_override: int = 0    # 0 = use scalper_timeout_candles, else override
    longterm_timeout_override: int = 0   # 0 = use longterm_timeout_candles
    # ── Round 6 features (Capital Management + Profit-Taking) ──
    # Starting capital override (per fund)
    scalper_capital: float = 0.0          # 0 = use SCALPER_BASE_CAPITAL constant
    longterm_capital: float = 0.0         # 0 = use LONGTERM_BASE_CAPITAL constant
    # Profit-taking mode
    profit_take_mode: str = "none"        # "none", "full_reset", "skim", "threshold_skim", "ratchet"
    profit_skim_pct: float = 0.30         # skim mode: extract this % of each win's profit
    profit_threshold_mult: float = 1.5    # threshold_skim: only extract when capital > base * mult
    profit_threshold_skim_pct: float = 0.30  # threshold_skim: % to extract once threshold hit
    profit_ratchet_mult: float = 2.0      # ratchet: when capital reaches base*mult, lock in gains
    profit_ratchet_lock_pct: float = 0.50  # ratchet: % of gains above old base to lock as new floor
    profit_vault_pct: float = 0.60        # what % of extracted profit goes to lending vault (rest = cold storage)
    # ── Round 9/10 features (Per-Fund Gate Control + Untested Params) ──
    # Per-fund gate overrides (longterm may need different gate logic)
    longterm_skip_session_gating: bool = False   # if True, longterm ignores session/dead zone
    longterm_no_choppy_skip: bool = False         # if True, longterm can trade during choppy
    longterm_no_offpeak_reduce: bool = False      # if True, longterm doesn't reduce size off-peak
    longterm_exhaustion_12h_pct: float = 0.0      # 0 = use default 6.0%
    longterm_exhaustion_4h_pct: float = 0.0       # 0 = use default 4.0%
    longterm_cooldown_hours: int = 0              # 0 = use default 8h
    # ── Round 11 features (Signal Re-evaluation + Staged Entries) ──
    # Signal re-evaluation: check if trade thesis still valid while position open
    signal_reeval: bool = False              # enable signal re-evaluation for longterm
    signal_reeval_flip_close: bool = True    # close on full signal flip (BULL→BEAR or BEAR→BULL)
    signal_reeval_neutral_close: bool = False # also close if signal goes NEUTRAL
    signal_reeval_min_candles: int = 72      # minimum candles held before allowing re-eval exit (6h)
    signal_reeval_tighten_sl: bool = False   # instead of closing, tighten SL to breakeven on flip
    # Staged entry: enter with partial position, add rest after confirmation
    staged_entry: bool = False               # enable staged entries for longterm
    staged_initial_pct: float = 0.50         # initial entry size as % of full calculated size
    staged_confirm_candles: int = 144        # candles to wait before stage 2 decision (12h)
    staged_confirm_profitable: bool = True   # require position to be profitable at confirm time
    staged_confirm_signal: bool = True       # require signal to still agree with direction at confirm
    staged_reject_close: bool = True         # if confirmation fails: True=close, False=hold partial
    # ── Round 12 features (Setup Scanner + Volume Anomaly) ──
    # Setup scanner: detect market micro-structure patterns as entry gates
    setup_scanner: bool = False              # enable setup scanner pattern detection
    setup_size_reduction: bool = True        # apply position size multipliers from scanner
    setup_direction_block: bool = True       # block trade directions (e.g., long squeeze → no longs)
    setup_confidence_raise: bool = True      # raise confidence floor when dangerous patterns detected
    setup_funding_only: bool = False         # only use funding-rate based patterns (ignore OI/L-S)
    setup_btc_div_only: bool = False         # only use BTC divergence pattern
    # Combined account leverage cap (Musketeers recommendation)
    combined_leverage_cap: float = 0.0       # 0 = disabled; e.g. 7.5 = cap combined notional/equity
    combined_leverage_cap_mode: str = "reduce"  # "reduce" = shrink new entry; "block" = skip trade

    # Volume anomaly: detect abnormal volume as entry gate
    volume_anomaly_gate: bool = False        # enable volume anomaly entry gate
    volume_spike_threshold: float = 1.8      # 3d avg / 20d avg ratio → spike
    volume_low_liq_threshold: float = 0.5    # 3d avg / 20d avg ratio → low liquidity
    volume_spike_size_mult: float = 0.70     # reduce position size on volume spike
    volume_low_liq_size_mult: float = 0.50   # reduce position size on low liquidity
    volume_anomaly_conf_floor: float = 0.60  # raise confidence floor during anomaly
    # ── Range Mode (choppy market boundary trading) ──
    range_mode: bool = False                   # enable range-bound trading during choppy
    range_entry_zone: float = 0.20             # position < 0.20 = long, > 0.80 = short
    range_boundary_buffer_pct: float = 1.5     # SL placed this % past range boundary
    range_max_sl_pct: float = 3.0              # cap SL at this % from entry
    range_tp_target_pct: float = 0.30          # TP at 30% into range from boundary
    range_capital_mult: float = 0.50           # base capital multiplier for range trades
    range_proximity_boost_inner: float = 1.3   # size boost for pos < 0.10 or > 0.90
    range_proximity_boost_mid: float = 1.15    # size boost for pos < 0.15 or > 0.85
    range_inner_zone: float = 0.10             # threshold for inner proximity boost
    range_mid_zone: float = 0.15               # threshold for mid proximity boost
    range_timeout_candles: int = 144           # 12h in 5m candles
    # ── Longterm downtrend guard ──
    longterm_downtrend_threshold: float = 0.70 # raised STRONG threshold for downtrends
    longterm_min_agreeing: int = 2             # min indicators agreeing in downtrend


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class Position:
    fund: str
    direction: str
    entry_idx: int
    entry_price: float
    capital_deployed: float
    leverage: int
    tp_price: float
    sl_price: float
    liq_price: float
    timeout_idx: int
    fees: float = 0.0
    funding: float = 0.0
    slippage: float = 0.0
    slippage_bps: float = BASE_SLIPPAGE_BPS
    mev_bps: float = MEV_TAX_BPS
    fee_rate: float = FEE_RATE
    # Trailing TP
    trailing_active: bool = False
    trail_high_water: float = 0.0
    # R11: Staged entry tracking
    staged: bool = False                  # is this a staged (partial) position?
    staged_full_size: float = 0.0         # what the full position size would be
    staged_confirm_idx: int = 0           # candle index when stage 2 decision happens
    staged_confirmed: bool = False        # has stage 2 been added?


@dataclass
class BotState:
    name: str
    capital: float
    base_capital: float
    trades: int = 0
    wins: int = 0
    losses: int = 0
    liquidations: int = 0
    total_pnl: float = 0.0
    total_fees: float = 0.0
    total_funding: float = 0.0
    total_slippage: float = 0.0
    max_drawdown: float = 0.0
    peak_capital: float = 0.0
    daily_pnl: float = 0.0
    daily_loss_limit_hit: int = 0
    gate_blocks: dict = field(default_factory=lambda: {
        "regime_filter": 0, "cooldown": 0, "exhaustion": 0, "daily_risk": 0
    })
    regime_trades: dict = field(default_factory=lambda: {
        "trending_up": {"trades": 0, "wins": 0, "pnl": 0.0},
        "trending_down": {"trades": 0, "wins": 0, "pnl": 0.0},
        "choppy": {"trades": 0, "wins": 0, "pnl": 0.0},
    })
    monthly_pnl: dict = field(default_factory=dict)
    equity_curve: list = field(default_factory=list)
    last_loss_direction: str = ""
    last_loss_candle_idx: int = -99999
    position: Optional[Position] = None
    profit_extracted: float = 0.0
    lending_vault: float = 0.0
    # Streak tracking
    win_streak: int = 0
    loss_streak: int = 0
    # Round 3: post-chop state
    prev_regime: str = "unknown"
    post_chop_until_idx: int = -1  # candle index when caution expires
    # Profit ratchet tracking
    daily_profit_strong_only: bool = False
    # Trade log for post-hoc analysis
    trade_log: list = field(default_factory=list)
    # R11: signal re-evaluation tracking
    reeval_exits: int = 0                 # count of early exits due to signal flip
    staged_confirms: int = 0              # count of staged entries that confirmed
    staged_rejects: int = 0               # count of staged entries that were rejected
    # R12: setup scanner / volume anomaly tracking
    setup_blocks: int = 0
    vol_anomaly_adjustments: int = 0


@dataclass
class SimResult:
    mode: str
    strategy_name: str = ""
    scalper: dict = field(default_factory=dict)
    longterm: dict = field(default_factory=dict)
    combined_pnl: float = 0.0
    combined_dd: float = 0.0
    total_lending_vault: float = 0.0
    days_simulated: int = 0
    signals_generated: int = 0
    signals_blocked: int = 0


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


def classify_signal(score: float) -> str:
    if score >= STRONG_BUY:
        return "STRONG_BULL"
    elif score >= BUY:
        return "BULL"
    elif score <= STRONG_SELL:
        return "STRONG_BEAR"
    elif score <= SELL:
        return "BEAR"
    return "NEUTRAL"


def calc_slippage(notional: float, slippage_bps: float = None, mev_bps: float = None) -> float:
    base = (slippage_bps if slippage_bps is not None else BASE_SLIPPAGE_BPS) / 10000
    impact = math.sqrt(max(notional, 0) / SOL_DAILY_VOLUME)
    mev = (mev_bps if mev_bps is not None else MEV_TAX_BPS) / 10000
    return (base + impact + mev) * notional


def calc_fees(notional: float, fee_rate: float = None) -> float:
    return notional * (fee_rate if fee_rate is not None else FEE_RATE) * 2


def calc_funding(notional: float, candles_held: int) -> float:
    periods_8h = candles_held / CANDLES_PER_8H
    return notional * FUNDING_RATE_8H * periods_8h


def daily_loss_limit(capital: float) -> float:
    if capital < 500:
        return 0.20
    elif capital < 2000:
        return 0.12
    elif capital < 5000:
        return 0.08
    else:
        return 0.05


def compute_realized_vol(candles_5m: list, idx: int, lookback: int = 288) -> float:
    """Compute realized daily vol from 5-min returns."""
    if idx < lookback + 1:
        return 0.02
    returns = []
    for j in range(idx - lookback, idx):
        if candles_5m[j]["c"] > 0:
            ret = (candles_5m[j + 1]["c"] - candles_5m[j]["c"]) / candles_5m[j]["c"]
            returns.append(ret)
    if len(returns) < 10:
        return 0.02
    daily_vol = statistics.stdev(returns) * math.sqrt(288)
    return max(daily_vol, 0.005)


# ── R12: Setup Scanner + Volume Anomaly ─────────────────────────────────────

def _compute_setup_scanner(
    d: date,
    deriv_lookup: dict,
    candles_5m: list,
    candle_start: int,
    sol_closes: dict,
    btc_closes: dict,
    config: 'StrategyConfig',
) -> dict:
    """Simulate setup_scanner.py patterns using historical data.

    Returns dict with position_size_mult, confidence_threshold,
    blocked_directions, patterns_detected.
    """
    result = {
        'position_size_mult': 1.0,
        'confidence_threshold': 0.0,
        'blocked_directions': [],
        'patterns_detected': [],
    }

    d_str = d.isoformat()
    d_7ago_str = (d - timedelta(days=7)).isoformat()

    # Derivatives data for this date
    deriv = deriv_lookup.get(d_str, {})
    deriv_7d = deriv_lookup.get(d_7ago_str, {})
    funding_rate = deriv.get("funding_rate_8h_avg", 0)
    oi = deriv.get("oi")
    oi_7d = deriv_7d.get("oi")
    ls_ratio = deriv.get("ls_ratio")

    # Price changes
    sol_now = sol_closes.get(d_str)
    sol_7d = sol_closes.get(d_7ago_str)
    sol_7d_pct = ((sol_now - sol_7d) / sol_7d * 100) if (sol_now and sol_7d and sol_7d > 0) else 0

    btc_now = btc_closes.get(d_str)
    btc_7d = btc_closes.get(d_7ago_str)
    btc_7d_pct = ((btc_now - btc_7d) / btc_7d * 100) if (btc_now and btc_7d and btc_7d > 0) else 0

    # OI 7-day change
    oi_7d_change = ((oi - oi_7d) / oi_7d * 100) if (oi and oi_7d and oi_7d > 0) else None

    # Compressed volatility from 5m candles (avg daily range over 7d)
    compressed_vol = False
    if candle_start >= 288 * 7:
        daily_ranges = []
        for j in range(7):
            start = candle_start - (j + 1) * 288
            end = candle_start - j * 288
            if start >= 0 and end <= len(candles_5m):
                highs = [candles_5m[k]["h"] for k in range(start, min(end, len(candles_5m)))]
                lows = [candles_5m[k]["l"] for k in range(start, min(end, len(candles_5m)))]
                if highs and lows and min(lows) > 0:
                    daily_ranges.append((max(highs) - min(lows)) / min(lows) * 100)
        if daily_ranges:
            compressed_vol = (sum(daily_ranges) / len(daily_ranges)) < 2.5

    # ── BTC_DIVERGENCE (always available, independent of derivatives) ──
    if not config.setup_funding_only and btc_now and sol_now:
        if abs(sol_7d_pct - btc_7d_pct) > 7:
            result['patterns_detected'].append('BTC_DIVERGENCE')
            result['position_size_mult'] *= 0.70

    if config.setup_btc_div_only:
        return result

    # ── EXTREME_FUNDING (standalone, available for 600+ days) ──
    if abs(funding_rate) > 0.0005:  # 5 bps
        result['patterns_detected'].append('EXTREME_FUNDING')
        result['position_size_mult'] *= 0.50
        result['confidence_threshold'] = max(result['confidence_threshold'], 0.60)

    # ── LIQUIDATION_CASCADE (needs 3+ of 4 conditions) ──
    cascade_conditions = 0
    if oi_7d_change is not None and oi_7d_change > 8:
        cascade_conditions += 1
    if abs(funding_rate) > 0.0003:  # 3 bps
        cascade_conditions += 1
    if compressed_vol:
        cascade_conditions += 1
    if ls_ratio is not None and (ls_ratio > 2.0 or ls_ratio < 0.5):
        cascade_conditions += 1

    if cascade_conditions >= 3:
        result['patterns_detected'].append('LIQUIDATION_CASCADE')
        result['position_size_mult'] *= 0.25
        result['confidence_threshold'] = max(result['confidence_threshold'], 0.75)
    elif cascade_conditions >= 2:
        result['patterns_detected'].append('CASCADE_WARNING')
        result['position_size_mult'] *= 0.50
        result['confidence_threshold'] = max(result['confidence_threshold'], 0.65)

    # ── LONG_SQUEEZE: funding >3bps AND OI building AND price rising ──
    if (funding_rate > 0.0003
            and oi_7d_change is not None and oi_7d_change > 5
            and sol_7d_pct > 3):
        result['patterns_detected'].append('LONG_SQUEEZE')
        result['position_size_mult'] *= 0.50
        if 'long' not in result['blocked_directions']:
            result['blocked_directions'].append('long')

    # ── SHORT_SQUEEZE: negative funding AND lopsided L/S ──
    if funding_rate < -0.0001 and ls_ratio is not None and ls_ratio < 0.8:
        result['patterns_detected'].append('SHORT_SQUEEZE')
        # Shorts were right 69% of the time historically — block longs
        if 'long' not in result['blocked_directions']:
            result['blocked_directions'].append('long')
        result['confidence_threshold'] = max(result['confidence_threshold'], 0.65)

    return result


def _compute_volume_anomaly(
    candles_5m: list,
    candle_idx: int,
    spike_threshold: float = 1.8,
    low_liq_threshold: float = 0.5,
) -> dict:
    """Compute volume anomaly from 5m candle volume data.

    Compares 3-day average volume to 20-day average.
    Returns dict with signal ('SPIKE'|'LOW_LIQ'|'NORMAL') and ratio.
    """
    # Need 20 days of data (20 * 288 = 5760 candles)
    if candle_idx < 5760:
        return {'signal': 'NORMAL', 'ratio': 1.0}

    # Sum volumes for 3-day and 20-day windows
    vol_3d = sum(candles_5m[i]["v"] for i in range(candle_idx - 864, candle_idx))
    vol_20d = sum(candles_5m[i]["v"] for i in range(candle_idx - 5760, candle_idx))

    if vol_20d <= 0:
        return {'signal': 'NORMAL', 'ratio': 1.0}

    # Normalize to daily averages
    avg_3d = vol_3d / 3
    avg_20d = vol_20d / 20
    ratio = avg_3d / avg_20d if avg_20d > 0 else 1.0

    if ratio > spike_threshold:
        return {'signal': 'SPIKE', 'ratio': ratio}
    elif ratio < low_liq_threshold:
        return {'signal': 'LOW_LIQ', 'ratio': ratio}
    return {'signal': 'NORMAL', 'ratio': ratio}


# ── Core Simulation ──────────────────────────────────────────────────────────

def run_simulation(
    mode: str,
    cache: dict,
    candles_5m: list[dict],
    config: StrategyConfig = None,
    # Legacy params (used if config is None)
    use_gates: bool = True,
    use_profit_reset: bool = False,
    use_max_loss_cap: bool = True,
    slippage_mult: float = 1.0,
    mev_bps_override: float = None,
    leverage_override: int = None,
) -> SimResult:
    """Run a realistic simulation with real indicator composites."""

    # Build config from legacy params if not provided
    if config is None:
        config = StrategyConfig(
            name="legacy",
            scalper_leverage=leverage_override or 20,
            longterm_leverage=leverage_override or 20,
            use_gates=use_gates,
            use_profit_reset=use_profit_reset,
            use_max_loss_cap=use_max_loss_cap,
            slippage_mult=slippage_mult,
            mev_bps_override=mev_bps_override,
        )

    _slippage_bps = BASE_SLIPPAGE_BPS * config.slippage_mult
    _mev_bps = config.mev_bps_override if config.mev_bps_override is not None else MEV_TAX_BPS
    _fee_rate = config.fee_rate_override if config.fee_rate_override is not None else FEE_RATE

    scalper_strategy = load_strategy("scalper")
    longterm_strategy = load_strategy("longterm")

    sol_closes = build_close_map(cache["sol"])
    sol_highs = build_high_map(cache["sol"])
    sol_lows = build_low_map(cache["sol"])

    # R12: BTC closes and derivatives lookup for setup scanner
    btc_closes = build_close_map(cache["btc"]) if "btc" in cache else {}
    deriv_lookup = {}
    for rec in cache.get("deriv_sol", []):
        deriv_lookup[rec.get("date", "")] = rec

    date_candle_ranges = {}
    for i, c in enumerate(candles_5m):
        d = datetime.fromtimestamp(c["ts"] / 1000, tz=timezone.utc).date()
        if d not in date_candle_ranges:
            date_candle_ranges[d] = [i, i]
        date_candle_ranges[d][1] = i

    bots = {}
    scalper_cap = config.scalper_capital if config.scalper_capital > 0 else SCALPER_BASE_CAPITAL
    longterm_cap = config.longterm_capital if config.longterm_capital > 0 else LONGTERM_BASE_CAPITAL
    if mode in ("scalper", "both"):
        bot = BotState(
            name="scalper", capital=scalper_cap,
            base_capital=scalper_cap, peak_capital=scalper_cap,
        )
        bot._config = config
        bots["scalper"] = bot
    if mode in ("longterm", "both"):
        bot = BotState(
            name="longterm", capital=longterm_cap,
            base_capital=longterm_cap, peak_capital=longterm_cap,
        )
        bot._config = config
        bots["longterm"] = bot

    result = SimResult(mode=mode, strategy_name=config.name)
    total_signals = 0
    total_blocked = 0

    d = BACKTEST_START

    while d <= BACKTEST_END:
        d_str = d.isoformat()

        if d not in date_candle_ranges:
            d += timedelta(days=1)
            continue

        candle_start, candle_end = date_candle_ranges[d]

        regime_info = classify_regime_for_date(d, sol_closes, sol_highs, sol_lows)
        regime = regime_info.get("regime", "unknown")

        for bot in bots.values():
            bot.daily_pnl = 0.0
            bot.daily_profit_strong_only = False
            bot.traded_today = False  # Sniper mode: reset daily

        for fund_name, bot in bots.items():
            strategy = scalper_strategy if fund_name == "scalper" else longterm_strategy

            # Per-fund TP/SL from config
            if fund_name == "scalper":
                tp_pct = config.scalper_tp_pct
                sl_pct = config.scalper_sl_pct
                base_lev = config.scalper_leverage
            else:
                tp_pct = config.longterm_tp_pct
                sl_pct = config.longterm_sl_pct
                base_lev = config.longterm_leverage

            # Skip if position already open
            if bot.position:
                # R11: Signal re-evaluation for longterm fund
                if (config.signal_reeval and fund_name == "longterm"
                        and bot.position.entry_idx + config.signal_reeval_min_candles <= candle_start):
                    indicators = compute_all_historical(d, "SOL", cache)
                    comp_score, comp_conf, details = compose_score(indicators, strategy, fund_name)
                    reeval_signal = classify_signal(comp_score)
                    reeval_dir = "long" if comp_score >= 0.5 else "short"
                    pos = bot.position

                    signal_flipped = (
                        (pos.direction == "long" and reeval_dir == "short"
                         and reeval_signal in ("BEAR", "STRONG_BEAR"))
                        or (pos.direction == "short" and reeval_dir == "long"
                            and reeval_signal in ("BULL", "STRONG_BULL"))
                    )
                    signal_neutral = reeval_signal == "NEUTRAL"

                    should_exit = (
                        (config.signal_reeval_flip_close and signal_flipped)
                        or (config.signal_reeval_neutral_close and signal_neutral)
                    )

                    if should_exit and not config.signal_reeval_tighten_sl:
                        # Close at current market price (first candle of day)
                        exit_price = candles_5m[candle_start]["o"]
                        _close_position(bot, exit_price, candle_start,
                                       "reeval_flip", config.use_profit_reset)
                        bot.reeval_exits += 1
                        continue
                    elif should_exit and config.signal_reeval_tighten_sl:
                        # Tighten SL to breakeven instead of closing
                        if pos.direction == "long":
                            new_sl = pos.entry_price * 1.001  # tiny profit
                            pos.sl_price = max(pos.sl_price, new_sl)
                        else:
                            new_sl = pos.entry_price * 0.999
                            pos.sl_price = min(pos.sl_price, new_sl)

                _process_open_position(bot, candles_5m, candle_start, candle_end,
                                       config.use_profit_reset, config)
                continue

            # Compute real indicator composite
            indicators = compute_all_historical(d, "SOL", cache)
            comp_score, comp_conf, details = compose_score(indicators, strategy, fund_name)
            signal_label = classify_signal(comp_score)
            total_signals += 1

            if signal_label == "NEUTRAL":
                continue

            direction = "long" if comp_score >= 0.5 else "short"

            # ── Sniper mode (R4): one high-conviction trade per day ──
            if config.sniper_mode and fund_name == "scalper":
                # Already traded today? Done.
                if getattr(bot, 'traded_today', False):
                    continue

                # Confidence filter
                if comp_conf < config.sniper_min_confidence:
                    continue

                # Signal strength filter
                if config.sniper_min_signal == "STRONG":
                    if signal_label not in ("STRONG_BULL", "STRONG_BEAR"):
                        continue

                # Late entry detection: has the move already happened?
                if candle_start >= 144:
                    price_now = candles_5m[candle_start]["c"]
                    price_12h = candles_5m[candle_start - 144]["c"]
                    move_pct = (price_now - price_12h) / price_12h * 100 if price_12h else 0

                    if direction == "long" and move_pct > config.sniper_late_entry_pct:
                        # Price already pumped — we're late
                        if config.sniper_late_action == "skip":
                            continue
                        elif config.sniper_late_action == "fade":
                            direction = "short"  # Fade the move
                    elif direction == "short" and move_pct < -config.sniper_late_entry_pct:
                        # Price already dumped — we're late
                        if config.sniper_late_action == "skip":
                            continue
                        elif config.sniper_late_action == "fade":
                            direction = "long"  # Fade the move

            # ── Confidence floor (Memory Cortex: preventative block) ──
            if config.confidence_floor > 0 and comp_conf < config.confidence_floor:
                total_blocked += 1
                continue

            # ── R12: Setup scanner entry gates ──
            setup_result = None
            if config.setup_scanner:
                setup_result = _compute_setup_scanner(
                    d, deriv_lookup, candles_5m, candle_start,
                    sol_closes, btc_closes, config)
                # Direction block
                if config.setup_direction_block and direction in setup_result['blocked_directions']:
                    bot.setup_blocks += 1
                    total_blocked += 1
                    continue
                # Confidence threshold raise
                if (config.setup_confidence_raise
                        and setup_result['confidence_threshold'] > 0
                        and comp_conf < setup_result['confidence_threshold']):
                    bot.setup_blocks += 1
                    total_blocked += 1
                    continue

            # ── Choppy skip / Range mode ──
            is_range_trade = False
            range_direction = direction
            range_sl_override = 0.0
            range_tp_override = 0.0
            range_cap_mult = 1.0

            if config.choppy_skip and regime == "choppy":
                # R9: longterm can override choppy skip
                if fund_name == "longterm" and config.longterm_no_choppy_skip:
                    pass  # longterm overrides choppy skip
                elif config.range_mode and fund_name == "scalper":
                    # Range mode: trade at range extremes, skip mid-range
                    # Compute 14-day range from recent candles
                    lookback_14d = 14 * 288  # 14 days of 5m candles
                    range_start = max(0, candle_start - lookback_14d)
                    range_highs = [candles_5m[k]["h"] for k in range(range_start, candle_start)]
                    range_lows = [candles_5m[k]["l"] for k in range(range_start, candle_start)]
                    if range_highs and range_lows:
                        range_high_14d = max(range_highs)
                        range_low_14d = min(range_lows)
                        range_spread = range_high_14d - range_low_14d
                        current_close = candles_5m[candle_start]["c"]

                        if range_spread > 0:
                            range_pos = max(0.0, min(1.0,
                                (current_close - range_low_14d) / range_spread))
                            entry_zone = config.range_entry_zone

                            if range_pos < entry_zone:
                                # Near floor → LONG
                                is_range_trade = True
                                range_direction = "long"
                                buffer = config.range_boundary_buffer_pct / 100.0
                                sl_price = range_low_14d * (1.0 - buffer)
                                tp_price = range_low_14d + config.range_tp_target_pct * range_spread
                                sl_pct_from = (current_close - sl_price) / current_close * 100
                                tp_pct_from = (tp_price - current_close) / current_close * 100
                                range_sl_override = min(sl_pct_from, config.range_max_sl_pct)
                                range_tp_override = tp_pct_from
                                # Proximity boost
                                if range_pos < config.range_inner_zone:
                                    range_cap_mult = config.range_capital_mult * config.range_proximity_boost_inner
                                elif range_pos < config.range_mid_zone:
                                    range_cap_mult = config.range_capital_mult * config.range_proximity_boost_mid
                                else:
                                    range_cap_mult = config.range_capital_mult

                            elif range_pos > (1.0 - entry_zone):
                                # Near ceiling → SHORT
                                is_range_trade = True
                                range_direction = "short"
                                buffer = config.range_boundary_buffer_pct / 100.0
                                sl_price = range_high_14d * (1.0 + buffer)
                                tp_price = range_high_14d - config.range_tp_target_pct * range_spread
                                sl_pct_from = (sl_price - current_close) / current_close * 100
                                tp_pct_from = (current_close - tp_price) / current_close * 100
                                range_sl_override = min(sl_pct_from, config.range_max_sl_pct)
                                range_tp_override = tp_pct_from
                                if range_pos > (1.0 - config.range_inner_zone):
                                    range_cap_mult = config.range_capital_mult * config.range_proximity_boost_inner
                                elif range_pos > (1.0 - config.range_mid_zone):
                                    range_cap_mult = config.range_capital_mult * config.range_proximity_boost_mid
                                else:
                                    range_cap_mult = config.range_capital_mult
                            else:
                                # Mid-range: skip (equivalent to choppy_skip)
                                total_blocked += 1
                                continue
                    if not is_range_trade:
                        total_blocked += 1
                        continue
                else:
                    total_blocked += 1
                    continue

            # ── Profit ratchet (Memory Cortex: daily risk manager profit target) ──
            if config.profit_ratchet and bot.daily_profit_strong_only:
                if signal_label not in ("STRONG_BULL", "STRONG_BEAR"):
                    total_blocked += 1
                    continue

            # ── Gate system ──────────────────────────────────────
            if config.use_gates:
                if regime == "trending_down":
                    # R4: Allow with-trend shorts in downtrends
                    is_trend_short = direction == "short" and signal_label in ("BEAR", "STRONG_BEAR")
                    is_strong = signal_label in ("STRONG_BULL", "STRONG_BEAR")
                    if not is_strong and not (config.regime_allow_trend_shorts and is_trend_short):
                        bot.gate_blocks["regime_filter"] += 1
                        total_blocked += 1
                        continue
                    # Longterm downtrend guard: raised threshold + multi-indicator confirmation
                    if fund_name == "longterm" and is_strong:
                        # Guard A: Raised composite threshold in downtrends
                        if comp_score < config.longterm_downtrend_threshold and comp_score > (1.0 - config.longterm_downtrend_threshold):
                            # Score not extreme enough in either direction
                            bot.gate_blocks["regime_filter"] += 1
                            total_blocked += 1
                            continue
                        # Guard B: Require multi-indicator confirmation
                        agreeing = 0
                        for ind_name, ind_detail in details.items():
                            if ind_detail["eff_weight"] < 0.05:
                                continue
                            if direction == "long" and ind_detail["score"] > 0.60:
                                agreeing += 1
                            elif direction == "short" and ind_detail["score"] < 0.40:
                                agreeing += 1
                        if agreeing < config.longterm_min_agreeing:
                            bot.gate_blocks["regime_filter"] += 1
                            total_blocked += 1
                            continue
                elif regime == "trending_up":
                    # R4: Allow with-trend longs in uptrends
                    is_trend_long = direction == "long" and signal_label in ("BULL", "STRONG_BULL")
                    is_strong = signal_label in ("STRONG_BULL", "STRONG_BEAR")
                    if not is_strong and not (config.regime_allow_trend_longs and is_trend_long):
                        bot.gate_blocks["regime_filter"] += 1
                        total_blocked += 1
                        continue
                elif regime == "choppy":
                    min_conf = 0.65 if fund_name == "scalper" else 0.70
                    if comp_conf < min_conf:
                        bot.gate_blocks["regime_filter"] += 1
                        total_blocked += 1
                        continue

                # R9: per-fund cooldown hours
                if fund_name == "longterm" and config.longterm_cooldown_hours > 0:
                    cooldown_candles = config.longterm_cooldown_hours * 12
                else:
                    cooldown_candles = (4 if fund_name == "scalper" else 8) * 12
                if (bot.last_loss_direction == direction and
                        candle_start - bot.last_loss_candle_idx < cooldown_candles):
                    bot.gate_blocks["cooldown"] += 1
                    total_blocked += 1
                    continue

                if candle_start >= 144:
                    price_now = candles_5m[candle_start]["c"]
                    price_12h = candles_5m[candle_start - 144]["c"]
                    price_4h = candles_5m[candle_start - 48]["c"]
                    pct_12h = abs((price_now - price_12h) / price_12h * 100) if price_12h else 0
                    pct_4h = abs((price_now - price_4h) / price_4h * 100) if price_4h else 0
                    # R9: per-fund exhaustion thresholds
                    if fund_name == "longterm" and config.longterm_exhaustion_12h_pct > 0:
                        thresh_12h = config.longterm_exhaustion_12h_pct
                        thresh_4h = config.longterm_exhaustion_4h_pct or 4.0
                    else:
                        thresh_12h = 4.0 if fund_name == "scalper" else 6.0
                        thresh_4h = 2.5 if fund_name == "scalper" else 4.0
                    if pct_12h > thresh_12h or pct_4h > thresh_4h:
                        bot.gate_blocks["exhaustion"] += 1
                        total_blocked += 1
                        continue

                limit = daily_loss_limit(bot.capital)
                if bot.daily_pnl < -(bot.capital * limit):
                    bot.gate_blocks["daily_risk"] += 1
                    total_blocked += 1
                    continue

            # ── Fakeout detector (R4) ────────────────────────────
            is_fakeout = False
            if config.fakeout_detector and candle_start >= config.fakeout_lookback_candles:
                lb = config.fakeout_lookback_candles
                confirm = config.fakeout_confirmation_candles
                recent_closes = [candles_5m[candle_start - lb + j]["c"] for j in range(lb)]
                recent_highs = [candles_5m[candle_start - lb + j]["h"] for j in range(lb)]
                recent_lows = [candles_5m[candle_start - lb + j]["l"] for j in range(lb)]
                current_price = recent_closes[-1]

                if regime == "trending_down":
                    # Fakeout = brief pump in a downtrend → short entry
                    peak_price = max(recent_highs[-lb:])
                    peak_idx = recent_highs[-lb:].index(peak_price)
                    trough_before = min(recent_lows[:max(peak_idx, 1)])
                    pump_pct = ((peak_price - trough_before) / trough_before * 100) if trough_before > 0 else 0
                    # Check: pump was big enough AND price has started falling back
                    candles_since_peak = lb - 1 - peak_idx
                    retrace_pct = ((peak_price - current_price) / (peak_price - trough_before) * 100) if (peak_price - trough_before) > 0 else 0
                    if (pump_pct >= config.fakeout_reversal_pct
                            and candles_since_peak >= confirm
                            and retrace_pct >= config.fakeout_confirmation_pct * 100):
                        is_fakeout = True
                        direction = "short"  # Override: fakeout pump → short it

                elif regime == "trending_up":
                    # Fakeout = brief dump in an uptrend → long entry
                    trough_price = min(recent_lows[-lb:])
                    trough_idx = recent_lows[-lb:].index(trough_price)
                    peak_before = max(recent_highs[:max(trough_idx, 1)])
                    dump_pct = ((peak_before - trough_price) / peak_before * 100) if peak_before > 0 else 0
                    candles_since_trough = lb - 1 - trough_idx
                    retrace_pct = ((current_price - trough_price) / (peak_before - trough_price) * 100) if (peak_before - trough_price) > 0 else 0
                    if (dump_pct >= config.fakeout_reversal_pct
                            and candles_since_trough >= confirm
                            and retrace_pct >= config.fakeout_confirmation_pct * 100):
                        is_fakeout = True
                        direction = "long"  # Override: fakeout dump → buy it

            # ── Session gating ────────────────────────────────────
            if config.session_gating:
                # R9: longterm can skip session gating entirely
                if not (fund_name == "longterm" and config.longterm_skip_session_gating):
                    candle_dt = datetime.fromtimestamp(
                        candles_5m[candle_start]["ts"] / 1000, tz=timezone.utc)
                    session = get_session(candle_dt.hour, candle_dt.weekday())
                    if config.skip_dead_zone and session == "DEAD_ZONE":
                        continue

            # ── Dynamic leverage ──────────────────────────────────
            leverage = base_lev

            if config.confidence_leverage:
                if signal_label in ("STRONG_BULL", "STRONG_BEAR"):
                    leverage = int(leverage * config.strong_leverage_mult)
                else:
                    leverage = int(leverage * config.weak_leverage_mult)

            if config.regime_leverage:
                if regime == "trending_up":
                    leverage = int(leverage * config.trending_up_lev_mult)
                elif regime == "trending_down":
                    leverage = int(leverage * config.trending_down_lev_mult)
                elif regime == "choppy":
                    leverage = int(leverage * config.choppy_lev_mult)

            # R7: Streak-aware leverage — boost during proven win streaks
            if config.streak_leverage and bot.win_streak >= config.streak_lev_threshold:
                leverage = int(leverage * config.streak_lev_mult)
                leverage = min(leverage, config.streak_lev_cap)

            # R7: Loss streak caution — reduce leverage after consecutive losses
            if config.loss_streak_caution and bot.loss_streak >= config.loss_streak_threshold:
                leverage = int(leverage * config.loss_streak_lev_mult)

            leverage = max(1, min(leverage, 30))

            # ── Range mode overrides ──
            if is_range_trade:
                direction = range_direction
                sl_pct = range_sl_override if range_sl_override > 0 else sl_pct
                tp_pct = range_tp_override if range_tp_override > 0 else tp_pct

            # ── Position sizing ────────────────────────────────────
            entry_candle = candle_start + 1
            if entry_candle > candle_end:
                continue
            entry_price = candles_5m[entry_candle]["o"]

            # Signal-strength sizing
            if signal_label in ("STRONG_BULL", "STRONG_BEAR"):
                size_pct = config.strong_size_pct
            else:
                size_pct = config.weak_size_pct

            # Session-based size multiplier
            if config.session_gating:
                # R9: longterm can skip off-peak sizing reduction
                if not (fund_name == "longterm" and config.longterm_no_offpeak_reduce):
                    candle_dt = datetime.fromtimestamp(
                        candles_5m[entry_candle]["ts"] / 1000, tz=timezone.utc)
                    session = get_session(candle_dt.hour, candle_dt.weekday())
                    if session == "OFFPEAK":
                        size_pct *= config.offpeak_size_mult
                    elif session == "SATURDAY":
                        size_pct *= config.saturday_size_mult

            # Volatility-scaled sizing
            if config.vol_scaling:
                realized_vol = compute_realized_vol(candles_5m, entry_candle,
                                                     config.vol_lookback_candles)
                vol_mult = config.vol_target_pct / realized_vol if realized_vol > 0 else 1.0
                vol_mult = max(0.25, min(vol_mult, 2.0))
                size_pct *= vol_mult

            # Anti-fragile streak sizing
            if config.anti_fragile:
                if bot.win_streak >= config.streak_threshold:
                    size_pct *= (1 + config.win_boost_pct)
                elif bot.loss_streak >= config.streak_threshold:
                    size_pct *= (1 - config.loss_reduce_pct)

            # R7: Streak-aware sizing — lean in during proven win streaks
            if config.streak_sizing and bot.win_streak >= config.streak_size_threshold:
                size_pct *= config.streak_size_mult
                size_pct = min(size_pct, config.streak_size_cap)

            # R7: Loss streak caution — reduce size after consecutive losses
            if config.loss_streak_caution and bot.loss_streak >= config.loss_streak_threshold:
                size_pct *= config.loss_streak_size_mult

            # Fakeout size boost (R4): higher confidence on confirmed fakeouts
            if is_fakeout:
                size_pct *= config.fakeout_size_mult

            # R12: Setup scanner size reduction
            if setup_result and config.setup_size_reduction:
                size_pct *= setup_result['position_size_mult']

            # R12: Volume anomaly gate
            if config.volume_anomaly_gate:
                entry_candle_vol = candle_start + 1
                if entry_candle_vol <= candle_end:
                    vol_anom = _compute_volume_anomaly(
                        candles_5m, entry_candle_vol,
                        config.volume_spike_threshold,
                        config.volume_low_liq_threshold)
                    if vol_anom['signal'] == 'SPIKE':
                        size_pct *= config.volume_spike_size_mult
                        bot.vol_anomaly_adjustments += 1
                        if config.volume_anomaly_conf_floor > 0 and comp_conf < config.volume_anomaly_conf_floor:
                            total_blocked += 1
                            continue
                    elif vol_anom['signal'] == 'LOW_LIQ':
                        size_pct *= config.volume_low_liq_size_mult
                        bot.vol_anomaly_adjustments += 1
                        if config.volume_anomaly_conf_floor > 0 and comp_conf < config.volume_anomaly_conf_floor:
                            total_blocked += 1
                            continue

            capital_available = bot.capital * size_pct

            # Range mode capital multiplier
            if is_range_trade:
                capital_available *= range_cap_mult

            # Geometric sizing: scale with account growth (optimal compounding)
            if config.geometric_sizing and bot.capital > config.geometric_base_capital:
                geo_mult = bot.capital / config.geometric_base_capital
                geo_mult = min(geo_mult, config.geometric_cap)
                capital_available *= geo_mult

            # Max loss cap
            if config.use_max_loss_cap:
                max_loss_usd = bot.base_capital * MAX_LOSS_PER_TRADE_PCT
                max_size = max_loss_usd / (leverage * sl_pct / 100) if sl_pct > 0 else capital_available
                capital_available = min(capital_available, max_size)

            if capital_available < 2.0:
                continue

            notional = capital_available * leverage

            # ── Combined account leverage cap (Musketeers R13 test) ──
            if config.combined_leverage_cap > 0:
                # Check the OTHER fund's active position notional
                other_notional = 0.0
                for other_name, other_bot in bots.items():
                    if other_name != fund_name and other_bot.position is not None:
                        other_notional += other_bot.position.capital_deployed * other_bot.position.leverage
                total_equity = sum(b.capital for b in bots.values())
                if total_equity > 0:
                    existing_lev = other_notional / total_equity
                    remaining_lev = config.combined_leverage_cap - existing_lev
                    if remaining_lev <= 0:
                        if config.combined_leverage_cap_mode == "block":
                            total_blocked += 1
                            continue
                        else:
                            # reduce mode: skip (can't enter at all)
                            total_blocked += 1
                            continue
                    max_notional_allowed = remaining_lev * total_equity
                    if notional > max_notional_allowed:
                        if config.combined_leverage_cap_mode == "block":
                            total_blocked += 1
                            continue
                        else:
                            # reduce: shrink to fit
                            notional = max_notional_allowed
                            capital_available = notional / leverage if leverage > 0 else capital_available

            # ── Round 3 modifiers ──
            # Post-chop caution: SOL choppy→bear transition
            if config.post_chop_caution:
                if (bot.prev_regime == "choppy" and regime != "choppy"
                        and regime != "unknown"):
                    bot.post_chop_until_idx = entry_candle + config.post_chop_candles
                if regime != "unknown":
                    bot.prev_regime = regime
                if entry_candle < bot.post_chop_until_idx:
                    if direction == "long":
                        capital_available *= config.post_chop_long_mult
                    elif direction == "short":
                        sl_pct *= config.post_chop_short_sl_mult

            # Halving cycle bias: weak directional nudge from BTC 4-year cycle
            if config.halving_cycle_bias:
                from datetime import date as _date
                try:
                    halving = _date.fromisoformat(config.halving_date_str)
                    months_since = (d.year - halving.year) * 12 + (d.month - halving.month)
                    if 0 <= months_since <= 30:
                        if months_since <= 18 and direction == "short":
                            capital_available *= config.halving_bull_short_mult
                        elif months_since > 18 and direction == "long":
                            capital_available *= config.halving_bear_long_mult
                except Exception:
                    pass

            # Vol regime TP/SL: adjust by realized vol vs median
            if config.vol_regime_tpsl:
                atr_window = candles_5m[max(0, entry_candle - 288):entry_candle]
                if len(atr_window) >= 100:
                    trs = []
                    for _k in range(1, len(atr_window)):
                        _h = atr_window[_k]["h"]
                        _l = atr_window[_k]["l"]
                        _pc = atr_window[_k - 1]["c"]
                        tr = max(_h - _l, abs(_h - _pc), abs(_l - _pc))
                        trs.append(tr)
                    if trs:
                        atr = sum(trs[-14:]) / min(14, len(trs[-14:]))
                        mid_price = atr_window[-1]["c"]
                        if mid_price > 0:
                            atr_pct = (atr / mid_price) * 100
                            vol_ratio = atr_pct / config.vol_median_atr_pct
                            vol_adj = max(config.vol_max_tighten, min(vol_ratio, config.vol_max_widen))
                            if abs(vol_adj - 1.0) > 0.03:
                                tp_pct *= vol_adj
                                sl_pct *= vol_adj

            # TP/SL/liquidation prices
            # Asymmetric beta: SOL downside beta 1.49x → short leg gets wider TP/SL
            eff_tp_pct = tp_pct
            eff_sl_pct = sl_pct
            if config.asymmetric_beta and direction == "short":
                eff_tp_pct *= config.short_tp_sl_mult
                eff_sl_pct *= config.short_tp_sl_mult

            if direction == "long":
                tp_price = entry_price * (1 + eff_tp_pct / 100)
                sl_price = entry_price * (1 - eff_sl_pct / 100)
                liq_price = entry_price * (1 - 1 / leverage + MARGIN_MAINTENANCE_PCT)
            else:
                tp_price = entry_price * (1 - eff_tp_pct / 100)
                sl_price = entry_price * (1 + eff_sl_pct / 100)
                liq_price = entry_price * (1 + 1 / leverage - MARGIN_MAINTENANCE_PCT)

            # Timeout (configurable — expired trades are anti-pattern per Memory Cortex)
            if is_range_trade:
                timeout_candles = config.range_timeout_candles
            elif fund_name == "scalper":
                timeout_candles = config.scalper_timeout_override or config.scalper_timeout_candles
            else:
                timeout_candles = config.longterm_timeout_override or config.longterm_timeout_candles

            # Entry costs
            entry_fees = calc_fees(notional, _fee_rate) / 2
            entry_slip = calc_slippage(notional, _slippage_bps, _mev_bps) / 2

            # R11: Staged entry — enter with partial size for longterm
            is_staged = (config.staged_entry and fund_name == "longterm")
            staged_full = capital_available
            if is_staged:
                capital_available = capital_available * config.staged_initial_pct
                # Recalculate notional and entry costs for partial size
                notional = capital_available * leverage
                entry_fees = calc_fees(notional, _fee_rate) / 2
                entry_slip = calc_slippage(notional, _slippage_bps, _mev_bps) / 2

            bot.position = Position(
                fund=fund_name, direction=direction,
                entry_idx=entry_candle, entry_price=entry_price,
                capital_deployed=capital_available, leverage=leverage,
                tp_price=tp_price, sl_price=sl_price, liq_price=liq_price,
                timeout_idx=entry_candle + timeout_candles,
                fees=entry_fees, slippage=entry_slip,
                slippage_bps=_slippage_bps, mev_bps=_mev_bps,
                fee_rate=_fee_rate,
                staged=is_staged,
                staged_full_size=staged_full if is_staged else 0.0,
                staged_confirm_idx=entry_candle + config.staged_confirm_candles if is_staged else 0,
            )
            bot.traded_today = True  # Sniper mode: mark traded

        # Check positions opened this day on remaining candles
        for bot in bots.values():
            if bot.position and bot.position.entry_idx >= candle_start:
                _process_open_position(bot, candles_5m, bot.position.entry_idx + 1,
                                       candle_end, config.use_profit_reset, config)

        # Record equity
        month_key = d.strftime("%Y-%m")
        for bot in bots.values():
            bot.equity_curve.append({"date": d_str, "capital": round(bot.capital, 2)})
            if month_key not in bot.monthly_pnl:
                bot.monthly_pnl[month_key] = 0.0

        d += timedelta(days=1)

    # Close remaining positions
    if candles_5m:
        last_price = candles_5m[-1]["c"]
        for bot in bots.values():
            if bot.position:
                _close_position(bot, last_price, len(candles_5m) - 1, "timeout",
                                config.use_profit_reset)

    # Build result
    result.days_simulated = (BACKTEST_END - BACKTEST_START).days
    result.signals_generated = total_signals
    result.signals_blocked = total_blocked

    for fund_name, bot in bots.items():
        daily_returns = []
        if len(bot.equity_curve) > 1:
            for i in range(1, len(bot.equity_curve)):
                prev = bot.equity_curve[i - 1]["capital"]
                curr = bot.equity_curve[i]["capital"]
                if prev > 0:
                    daily_returns.append((curr - prev) / prev)

        sharpe = 0.0
        sortino = 0.0
        if daily_returns and len(daily_returns) > 5:
            mean_r = statistics.mean(daily_returns)
            std_r = statistics.stdev(daily_returns) if len(daily_returns) > 1 else 1
            if std_r > 0:
                sharpe = (mean_r / std_r) * math.sqrt(365)
            down_returns = [r for r in daily_returns if r < 0]
            if down_returns:
                down_std = statistics.stdev(down_returns) if len(down_returns) > 1 else 1
                if down_std > 0:
                    sortino = (mean_r / down_std) * math.sqrt(365)

        bot_result = {
            "starting_capital": bot.base_capital,
            "ending_capital": round(bot.capital, 2),
            "total_pnl_usd": round(bot.total_pnl, 2),
            "total_pnl_pct": round(bot.total_pnl / bot.base_capital * 100, 1),
            "trades": bot.trades,
            "wins": bot.wins,
            "losses": bot.losses,
            "win_rate": round(bot.wins / bot.trades * 100, 1) if bot.trades else 0,
            "liquidations": bot.liquidations,
            "max_drawdown_pct": round(bot.max_drawdown * 100, 1),
            "total_fees": round(bot.total_fees, 2),
            "total_funding": round(bot.total_funding, 2),
            "total_slippage": round(bot.total_slippage, 2),
            "sharpe": round(sharpe, 2),
            "sortino": round(sortino, 2),
            "gate_blocks": bot.gate_blocks,
            "regime_trades": bot.regime_trades,
            "profit_extracted": round(bot.profit_extracted, 2),
            "lending_vault": round(bot.lending_vault, 2),
            "monthly_pnl": {k: round(v, 2) for k, v in sorted(bot.monthly_pnl.items())},
            "trade_log": bot.trade_log,
            # R11 stats
            "reeval_exits": bot.reeval_exits,
            "staged_confirms": bot.staged_confirms,
            "staged_rejects": bot.staged_rejects,
            # R12 stats
            "setup_blocks": bot.setup_blocks,
            "vol_anomaly_adjustments": bot.vol_anomaly_adjustments,
        }
        if fund_name == "scalper":
            result.scalper = bot_result
        else:
            result.longterm = bot_result

    total_capital = sum(bot.capital for bot in bots.values())
    total_base = sum(bot.base_capital for bot in bots.values())
    result.combined_pnl = round(total_capital - total_base, 2)
    result.total_lending_vault = round(sum(bot.lending_vault for bot in bots.values()), 2)

    return result


# ── Position Processing ──────────────────────────────────────────────────────

def _process_open_position(bot: BotState, candles: list, start_idx: int, end_idx: int,
                           use_profit_reset: bool = False,
                           config: StrategyConfig = None):
    """Check TP/SL/liquidation/timeout/trailing on 5-min candles."""
    pos = bot.position
    if not pos:
        return

    for i in range(start_idx, min(end_idx + 1, len(candles))):
        c = candles[i]
        high = c["h"]
        low = c["l"]
        close = c["c"]

        # 1. Liquidation check
        if pos.direction == "long" and low <= pos.liq_price:
            _close_position(bot, pos.liq_price, i, "liquidation", use_profit_reset)
            return
        elif pos.direction == "short" and high >= pos.liq_price:
            _close_position(bot, pos.liq_price, i, "liquidation", use_profit_reset)
            return

        # 2. SL check (fires before TP — conservative)
        if pos.direction == "long" and low <= pos.sl_price:
            _close_position(bot, pos.sl_price, i, "sl", use_profit_reset)
            return
        elif pos.direction == "short" and high >= pos.sl_price:
            _close_position(bot, pos.sl_price, i, "sl", use_profit_reset)
            return

        # 2b. R11: Staged entry confirmation check
        if (pos.staged and not pos.staged_confirmed
                and i >= pos.staged_confirm_idx and config):
            # Time to decide: confirm (add rest) or reject (close partial)
            current_price = close
            is_profitable = (
                (pos.direction == "long" and current_price > pos.entry_price)
                or (pos.direction == "short" and current_price < pos.entry_price)
            )

            # Check confirmation conditions
            price_ok = (not config.staged_confirm_profitable) or is_profitable
            # Signal check happens in the daily loop (re-eval), so we just check price here
            # If signal_reeval already closed this, we won't get here

            if price_ok:
                # CONFIRM: add the remaining position size
                remaining = pos.staged_full_size - pos.capital_deployed
                if remaining > 0 and bot.capital >= remaining:
                    # Add to position (average in at current price)
                    old_notional = pos.capital_deployed * pos.leverage
                    add_notional = remaining * pos.leverage
                    # Weighted average entry price
                    new_entry = (
                        (pos.entry_price * old_notional + current_price * add_notional)
                        / (old_notional + add_notional)
                    )
                    pos.entry_price = new_entry
                    pos.capital_deployed += remaining
                    # Additional entry costs
                    pos.fees += calc_fees(add_notional, pos.fee_rate) / 2
                    pos.slippage += calc_slippage(add_notional, pos.slippage_bps, pos.mev_bps) / 2
                    # Recalculate TP/SL/liq from new entry
                    if fund_name := pos.fund:
                        sl_pct = config.longterm_sl_pct / 100
                        tp_pct = config.longterm_tp_pct / 100
                        if config.asymmetric_beta and pos.direction == "short":
                            sl_pct *= config.short_tp_sl_mult
                            tp_pct *= config.short_tp_sl_mult
                        if pos.direction == "long":
                            pos.tp_price = new_entry * (1 + tp_pct)
                            pos.sl_price = new_entry * (1 - sl_pct)
                            pos.liq_price = new_entry * (1 - 1 / pos.leverage + MARGIN_MAINTENANCE_PCT)
                        else:
                            pos.tp_price = new_entry * (1 - tp_pct)
                            pos.sl_price = new_entry * (1 + sl_pct)
                            pos.liq_price = new_entry * (1 + 1 / pos.leverage - MARGIN_MAINTENANCE_PCT)
                pos.staged_confirmed = True
                bot.staged_confirms += 1
            else:
                # REJECT: close the partial position
                if config.staged_reject_close:
                    _close_position(bot, current_price, i, "staged_reject", use_profit_reset)
                    bot.staged_rejects += 1
                    return
                else:
                    # Just mark as confirmed (hold partial without adding)
                    pos.staged_confirmed = True
                    bot.staged_rejects += 1

        # 3. Trailing TP (if enabled)
        if config and config.trailing_enabled:
            if pos.fund == "scalper":
                trail_trigger = config.scalper_trail_trigger_pct / 100
                trail_dist = config.scalper_trail_distance_pct / 100
            else:
                trail_trigger = config.longterm_trail_trigger_pct / 100
                trail_dist = config.longterm_trail_distance_pct / 100

            if pos.direction == "long":
                gain_pct = (high - pos.entry_price) / pos.entry_price
            else:
                gain_pct = (pos.entry_price - low) / pos.entry_price

            # Activate trailing when gain hits trigger
            if not pos.trailing_active and gain_pct >= trail_trigger:
                pos.trailing_active = True
                pos.trail_high_water = high if pos.direction == "long" else low

            if pos.trailing_active:
                # Update high-water mark
                if pos.direction == "long":
                    if high > pos.trail_high_water:
                        pos.trail_high_water = high
                    retrace = (pos.trail_high_water - low) / pos.trail_high_water
                else:
                    if low < pos.trail_high_water:
                        pos.trail_high_water = low
                    retrace = (high - pos.trail_high_water) / pos.trail_high_water

                # Exit on retrace from peak
                if retrace >= trail_dist:
                    if pos.direction == "long":
                        exit_p = pos.trail_high_water * (1 - trail_dist)
                    else:
                        exit_p = pos.trail_high_water * (1 + trail_dist)
                    _close_position(bot, exit_p, i, "tp", use_profit_reset)
                    return

            # If trailing is enabled, skip fixed TP — trailing handles it
            # (but still check timeout below)
        else:
            # 4. Fixed TP (when trailing disabled)
            if pos.direction == "long" and high >= pos.tp_price:
                _close_position(bot, pos.tp_price, i, "tp", use_profit_reset)
                return
            elif pos.direction == "short" and low <= pos.tp_price:
                _close_position(bot, pos.tp_price, i, "tp", use_profit_reset)
                return

        # 5. Timeout (extended while trailing active)
        effective_timeout = pos.timeout_idx
        if pos.trailing_active and config and config.trailing_enabled:
            extra = int((pos.timeout_idx - pos.entry_idx) * (config.trail_timeout_mult - 1))
            effective_timeout = pos.timeout_idx + extra

        if i >= effective_timeout:
            _close_position(bot, close, i, "timeout", use_profit_reset)
            return


def _close_position(bot: BotState, exit_price: float, exit_idx: int,
                    reason: str, use_profit_reset: bool):
    """Close position and update bot state."""
    pos = bot.position
    if not pos:
        return

    candles_held = exit_idx - pos.entry_idx
    notional = pos.capital_deployed * pos.leverage

    if pos.direction == "long":
        raw_pnl = (exit_price - pos.entry_price) / pos.entry_price * notional
    else:
        raw_pnl = (pos.entry_price - exit_price) / pos.entry_price * notional

    exit_fees = calc_fees(notional, pos.fee_rate) / 2
    exit_slip = calc_slippage(notional, pos.slippage_bps, pos.mev_bps) / 2
    funding = calc_funding(notional, candles_held)
    total_fees = pos.fees + exit_fees
    total_slip = pos.slippage + exit_slip

    if reason == "liquidation":
        net_pnl = -pos.capital_deployed - (notional * LIQUIDATION_FEE_PCT)
        bot.liquidations += 1
    else:
        net_pnl = raw_pnl - total_fees - total_slip - funding

    net_pnl = max(net_pnl, -pos.capital_deployed)

    bot.capital += net_pnl
    bot.capital = max(bot.capital, 0)
    bot.total_pnl += net_pnl
    bot.total_fees += total_fees
    bot.total_funding += funding
    bot.total_slippage += total_slip
    bot.trades += 1
    bot.daily_pnl += net_pnl

    if net_pnl > 0:
        bot.wins += 1
        bot.win_streak += 1
        bot.loss_streak = 0
    else:
        bot.losses += 1
        bot.loss_streak += 1
        bot.win_streak = 0
        bot.last_loss_direction = pos.direction
        bot.last_loss_candle_idx = exit_idx

    # Log trade for post-hoc analysis
    bot.trade_log.append({
        "trade_num": bot.trades,
        "direction": pos.direction,
        "leverage": pos.leverage,
        "capital_deployed": round(pos.capital_deployed, 2),
        "entry_price": round(pos.entry_price, 4),
        "exit_price": round(exit_price, 4),
        "net_pnl": round(net_pnl, 2),
        "pnl_pct": round(net_pnl / pos.capital_deployed * 100, 2) if pos.capital_deployed > 0 else 0,
        "reason": reason,
        "candles_held": candles_held,
        "capital_after": round(bot.capital, 2),
        "win_streak": bot.win_streak,
        "loss_streak": bot.loss_streak,
    })

    if bot.capital > bot.peak_capital:
        bot.peak_capital = bot.capital
    if bot.peak_capital > 0:
        dd = (bot.peak_capital - bot.capital) / bot.peak_capital
        bot.max_drawdown = max(bot.max_drawdown, dd)

    month_key = None
    if bot.equity_curve:
        last_date = bot.equity_curve[-1]["date"]
        month_key = last_date[:7]
    if month_key and month_key in bot.monthly_pnl:
        bot.monthly_pnl[month_key] += net_pnl

    # Profit ratchet: check if daily gain triggers STRONG-only mode
    if bot.capital > 0 and bot.daily_pnl > 0:
        daily_gain_pct = bot.daily_pnl / (bot.capital - bot.daily_pnl) if (bot.capital - bot.daily_pnl) > 0 else 0
        if daily_gain_pct >= 0.15:  # checked against config in gate logic
            bot.daily_profit_strong_only = True

    # ── Profit-taking logic ──
    if use_profit_reset and net_pnl > 0 and bot.capital > bot.base_capital:
        # Legacy full reset mode (backward compat)
        excess = bot.capital - bot.base_capital
        bot.lending_vault += excess * PROFIT_RESET_TO_LENDING_PCT
        bot.profit_extracted += excess
        bot.capital = bot.base_capital
    elif hasattr(bot, '_config') and bot._config and net_pnl > 0:
        cfg = bot._config
        mode = cfg.profit_take_mode
        if mode == "skim" and net_pnl > 0:
            # Extract a fixed % of each win's profit
            extract = net_pnl * cfg.profit_skim_pct
            bot.capital -= extract
            bot.lending_vault += extract * cfg.profit_vault_pct
            bot.profit_extracted += extract
        elif mode == "threshold_skim" and bot.capital > bot.base_capital * cfg.profit_threshold_mult:
            # Only extract when capital exceeds threshold, then skim a %
            excess = bot.capital - bot.base_capital
            extract = excess * cfg.profit_threshold_skim_pct
            bot.capital -= extract
            bot.lending_vault += extract * cfg.profit_vault_pct
            bot.profit_extracted += extract
        elif mode == "ratchet" and bot.capital >= bot.base_capital * cfg.profit_ratchet_mult:
            # Lock in gains: raise the floor, extract the rest
            gains_above_base = bot.capital - bot.base_capital
            lock_amount = gains_above_base * cfg.profit_ratchet_lock_pct
            new_base = bot.base_capital + lock_amount
            extract = bot.capital - new_base
            bot.capital = new_base
            bot.base_capital = new_base  # raise the floor
            bot.lending_vault += extract * cfg.profit_vault_pct
            bot.profit_extracted += extract
        elif mode == "full_reset" and bot.capital > bot.base_capital:
            # Same as legacy but via config
            excess = bot.capital - bot.base_capital
            bot.lending_vault += excess * cfg.profit_vault_pct
            bot.profit_extracted += excess
            bot.capital = bot.base_capital

    bot.position = None


# ── Printing ─────────────────────────────────────────────────────────────────

def print_result(result: SimResult, label: str = ""):
    print(f"\n{'=' * 70}")
    print(f"  {label or result.strategy_name or result.mode.upper()}")
    print(f"  {result.days_simulated} days | {result.signals_generated} signals | "
          f"{result.signals_blocked} blocked ({result.signals_blocked / max(result.signals_generated, 1) * 100:.0f}%)")
    print(f"{'=' * 70}")

    for name, data in [("SCALPER", result.scalper), ("LONGTERM", result.longterm)]:
        if not data:
            continue
        print(f"\n── {name} {'─' * (55 - len(name))}")
        print(f"  Capital:    ${data['starting_capital']:.0f} → ${data['ending_capital']:.2f} "
              f"({data['total_pnl_pct']:+.1f}%)")
        print(f"  Trades:     {data['trades']} ({data['wins']}W / {data['losses']}L) "
              f"Win rate: {data['win_rate']:.1f}%")
        print(f"  Liqs: {data['liquidations']}  |  Max DD: {data['max_drawdown_pct']:.1f}%")
        print(f"  Sharpe: {data['sharpe']:.2f}  |  Sortino: {data['sortino']:.2f}")
        cost_total = data['total_fees'] + data['total_funding'] + data['total_slippage']
        print(f"  Costs:      ${cost_total:.2f} (fees=${data['total_fees']:.2f} "
              f"fund=${data['total_funding']:.2f} slip=${data['total_slippage']:.2f})")
        if data.get('profit_extracted', 0) > 0:
            print(f"  Extracted:  ${data['profit_extracted']:.2f} → "
                  f"lending=${data['lending_vault']:.2f}")
        gates = data.get("gate_blocks", {})
        if any(gates.values()):
            gate_parts = [f"{g}={c}" for g, c in gates.items() if c > 0]
            print(f"  Gates:      {' '.join(gate_parts)}")
        # R11: show reeval/staged stats
        r11_parts = []
        if data.get("reeval_exits", 0):
            r11_parts.append(f"reeval_exits={data['reeval_exits']}")
        if data.get("staged_confirms", 0):
            r11_parts.append(f"staged_confirms={data['staged_confirms']}")
        if data.get("staged_rejects", 0):
            r11_parts.append(f"staged_rejects={data['staged_rejects']}")
        if r11_parts:
            print(f"  R11:        {' '.join(r11_parts)}")
        # R12 stats
        r12_parts = []
        if data.get("setup_blocks", 0):
            r12_parts.append(f"setup_blocks={data['setup_blocks']}")
        if data.get("vol_anomaly_adjustments", 0):
            r12_parts.append(f"vol_adj={data['vol_anomaly_adjustments']}")
        if r12_parts:
            print(f"  R12:        {' '.join(r12_parts)}")

    if result.scalper and result.longterm:
        print(f"\n── COMBINED {'─' * 47}")
        print(f"  Net P&L:    ${result.combined_pnl:+.2f}")


def print_strategy_comparison(results: list[SimResult]):
    """Print a compact comparison table for all strategies."""
    # Check if any strategy uses profit extraction
    has_extraction = any(
        (r.scalper or {}).get("profit_extracted", 0) > 0 or
        (r.longterm or {}).get("profit_extracted", 0) > 0
        for r in results
    )

    print(f"\n{'=' * 120}")
    print(f"  STRATEGY COMPARISON — {len(results)} strategies")
    print(f"{'=' * 120}")
    header = (f"  {'Strategy':<28} {'S PnL':>7} {'S WR':>5} {'S DD':>5} {'S Sh':>5} {'S Lq':>4}"
              f" {'L PnL':>7} {'L WR':>5} {'L DD':>5} {'L Sh':>5} {'L Lq':>4} {'Total':>8}")
    if has_extraction:
        header += f" {'Vault':>7} {'TotalVal':>8}"
    print(header)
    print(f"  {'-' * 115}")

    for r in results:
        s = r.scalper or {}
        l = r.longterm or {}
        s_pnl = s.get("total_pnl_usd", 0)
        s_wr = s.get("win_rate", 0)
        s_dd = s.get("max_drawdown_pct", 0)
        s_sh = s.get("sharpe", 0)
        s_lq = s.get("liquidations", 0)
        l_pnl = l.get("total_pnl_usd", 0)
        l_wr = l.get("win_rate", 0)
        l_dd = l.get("max_drawdown_pct", 0)
        l_sh = l.get("sharpe", 0)
        l_lq = l.get("liquidations", 0)
        total = s_pnl + l_pnl

        line = (f"  {r.strategy_name:<28}"
                f" ${s_pnl:>+5.0f} {s_wr:>4.0f}% {s_dd:>4.0f}% {s_sh:>5.2f} {s_lq:>3}"
                f"  ${l_pnl:>+5.0f} {l_wr:>4.0f}% {l_dd:>4.0f}% {l_sh:>5.2f} {l_lq:>3}"
                f"  ${total:>+7.0f}")
        if has_extraction:
            vault = s.get("lending_vault", 0) + l.get("lending_vault", 0)
            # Total value = ending capitals + vault
            s_end = s.get("ending_capital", 0)
            l_end = l.get("ending_capital", 0)
            total_value = s_end + l_end + vault
            line += f" ${vault:>6.0f} ${total_value:>7.0f}"
        print(line)

    legend = "  Legend: S=Scalper L=Longterm WR=WinRate DD=MaxDrawdown Sh=Sharpe Lq=Liquidations"
    if has_extraction:
        legend += " Vault=Extracted→Lending TotalVal=EndCap+Vault"
    print(f"\n{legend}")


# ── Strategy Definitions ─────────────────────────────────────────────────────

def get_all_strategies() -> list[StrategyConfig]:
    """Define all 10 test strategies + baseline."""
    return [
        # S0: Baseline (matches saved results)
        StrategyConfig(
            name="S0_BASELINE",
            description="5x leverage, gates, no trailing",
            scalper_leverage=5, longterm_leverage=5,
        ),

        # S1: Trailing TP
        StrategyConfig(
            name="S1_TRAILING_TP",
            description="15x/10x with trailing TP from live bot",
            scalper_leverage=15, longterm_leverage=10,
            trailing_enabled=True,
        ),

        # S2: Asymmetric R:R
        StrategyConfig(
            name="S2_ASYMMETRIC_RR",
            description="Wider TP, tighter SL — 2.5:1 reward/risk",
            scalper_leverage=15, longterm_leverage=10,
            scalper_tp_pct=5.0, scalper_sl_pct=2.0,
            longterm_tp_pct=15.0, longterm_sl_pct=6.0,
        ),

        # S3: Confidence-weighted leverage
        StrategyConfig(
            name="S3_CONFIDENCE_LEV",
            description="STRONG signals get more leverage",
            scalper_leverage=15, longterm_leverage=10,
            confidence_leverage=True,
            strong_leverage_mult=1.33,
            weak_leverage_mult=0.67,
        ),

        # S4: Regime-adaptive leverage
        StrategyConfig(
            name="S4_REGIME_ADAPTIVE",
            description="Higher leverage in trends, lower in chop",
            scalper_leverage=15, longterm_leverage=10,
            regime_leverage=True,
            trending_up_lev_mult=1.33,
            trending_down_lev_mult=1.0,
            choppy_lev_mult=0.50,
        ),

        # S5: Tight SL at 20x
        StrategyConfig(
            name="S5_TIGHT_SL_20X",
            description="20x leverage with SL below liquidation boundary",
            scalper_leverage=20, longterm_leverage=15,
            scalper_tp_pct=3.0, scalper_sl_pct=2.0,
            longterm_tp_pct=10.0, longterm_sl_pct=4.0,
        ),

        # S6: Session gating
        StrategyConfig(
            name="S6_SESSION_GATED",
            description="Skip dead zone, reduce off-peak sizing",
            scalper_leverage=15, longterm_leverage=10,
            session_gating=True, skip_dead_zone=True,
            offpeak_size_mult=0.60, saturday_size_mult=0.25,
        ),

        # S7: Vol-scaled momentum (creative combo)
        StrategyConfig(
            name="S7_VOL_MOMENTUM",
            description="Trailing + regime leverage + vol scaling",
            scalper_leverage=15, longterm_leverage=10,
            trailing_enabled=True,
            regime_leverage=True,
            trending_up_lev_mult=1.33, choppy_lev_mult=0.50,
            vol_scaling=True, vol_target_pct=0.02,
        ),

        # S8: Anti-fragile compounder (creative combo)
        StrategyConfig(
            name="S8_ANTI_FRAGILE",
            description="Streak sizing + confidence leverage + asymmetric R:R",
            scalper_leverage=15, longterm_leverage=10,
            scalper_tp_pct=4.0, scalper_sl_pct=2.5,
            longterm_tp_pct=12.0, longterm_sl_pct=8.0,
            confidence_leverage=True,
            strong_leverage_mult=1.2, weak_leverage_mult=0.8,
            anti_fragile=True,
            strong_size_pct=0.7, weak_size_pct=0.4,
        ),

        # S9: Maximum Sharpe
        StrategyConfig(
            name="S9_MAX_SHARPE",
            description="Conservative base, selective aggression",
            scalper_leverage=10, longterm_leverage=7,
            scalper_tp_pct=4.0, scalper_sl_pct=2.0,
            longterm_tp_pct=12.0, longterm_sl_pct=6.0,
            confidence_leverage=True,
            strong_leverage_mult=1.5, weak_leverage_mult=0.5,
            session_gating=True, skip_dead_zone=True,
            offpeak_size_mult=0.5,
            regime_leverage=True, choppy_lev_mult=0.5,
            vol_scaling=True, vol_target_pct=0.02,
        ),

        # S10: Full stack alpha
        StrategyConfig(
            name="S10_FULL_STACK",
            description="All features combined, moderate multipliers",
            scalper_leverage=15, longterm_leverage=10,
            trailing_enabled=True,
            confidence_leverage=True,
            strong_leverage_mult=1.2, weak_leverage_mult=0.8,
            regime_leverage=True,
            trending_up_lev_mult=1.2, choppy_lev_mult=0.6,
            session_gating=True, skip_dead_zone=True,
            offpeak_size_mult=0.6, saturday_size_mult=0.25,
            vol_scaling=True, vol_target_pct=0.02,
            anti_fragile=True,
            strong_size_pct=0.7, weak_size_pct=0.4,
        ),
    ]


def get_round2_strategies() -> list[StrategyConfig]:
    """Round 2: Memory Cortex-informed strategies. Beat S9_MAX_SHARPE (+$800)."""

    # S9 benchmark (for reference in combos)
    s9_base = dict(
        scalper_leverage=10, longterm_leverage=7,
        scalper_tp_pct=4.0, scalper_sl_pct=2.0,
        longterm_tp_pct=12.0, longterm_sl_pct=6.0,
        confidence_leverage=True,
        strong_leverage_mult=1.5, weak_leverage_mult=0.5,
        session_gating=True, skip_dead_zone=True,
        offpeak_size_mult=0.5,
        regime_leverage=True, choppy_lev_mult=0.5,
        vol_scaling=True, vol_target_pct=0.02,
    )

    return [
        # S9 benchmark (copy for comparison)
        StrategyConfig(name="S9_BENCHMARK", description="Round 1 winner for comparison", **s9_base),

        # S11: MAKER_FEES — Drift post-only orders = 0.02% fee (54.5% profitable vs 0.5% taker)
        StrategyConfig(
            name="S11_MAKER_FEES",
            description="S9 + maker fee rate (0.02% vs 0.05% taker). Drift post-only.",
            **{**s9_base, "fee_rate_override": 0.0002},
        ),

        # S12: ASYMMETRIC_BETA — SOL downside beta 1.49x, upside 1.26x
        # Short positions get 1.18x wider TP/SL (validated in live hedge executor)
        StrategyConfig(
            name="S12_ASYM_BETA",
            description="S9 + short positions get 1.18x wider TP/SL for SOL downside beta",
            **{**s9_base, "asymmetric_beta": True, "short_tp_sl_mult": 1.18},
        ),

        # S13: S9 + TRAILING TP — Round 1 showed trailing alone adds +$100-200
        StrategyConfig(
            name="S13_S9_TRAILING",
            description="S9 + trailing TP. Captures runners past fixed ceiling.",
            **{**s9_base,
               "trailing_enabled": True,
               "scalper_trail_trigger_pct": 3.5,   # trigger just below TP
               "scalper_trail_distance_pct": 0.75,
               "longterm_trail_trigger_pct": 10.0,
               "longterm_trail_distance_pct": 2.0,
               },
        ),

        # S14: CONFIDENCE_70 — Memory insight: preventative block > reactive timeout
        # Only take trades with ≥70% confidence. Quality over quantity.
        StrategyConfig(
            name="S14_CONF_70",
            description="S9 + 70% confidence floor. Fewer but higher-conviction trades.",
            **{**s9_base, "confidence_floor": 0.70},
        ),

        # S15: GEOMETRIC_GROWTH — Optimal compounding: scale size with account growth
        StrategyConfig(
            name="S15_GEO_GROWTH",
            description="S9 + geometric sizing (scale with account growth, cap 3x)",
            **{**s9_base, "geometric_sizing": True, "geometric_base_capital": 50.0, "geometric_cap": 3.0},
        ),

        # S16: CHOPPY_ZERO — Memory Cortex: regime-aware weights cut DD from 39.8% to 19.2%
        # Go extreme: skip ALL trades in choppy regime
        StrategyConfig(
            name="S16_CHOPPY_ZERO",
            description="S9 + completely skip choppy regimes. Trend-only trading.",
            **{**s9_base, "choppy_skip": True},
        ),

        # S17: PROFIT_RATCHET — Daily risk manager insight: protect gains
        # After 15% daily profit → STRONG-only mode for rest of day
        StrategyConfig(
            name="S17_PROFIT_RATCH",
            description="S9 + daily profit ratchet (15% gain → STRONG-only mode)",
            **{**s9_base, "profit_ratchet": True, "profit_ratchet_pct": 0.15},
        ),

        # S18: TREND_RIDER — Aggressive but smart: higher leverage + trailing + asymmetric beta
        # Memory: 15x + trailing was +$699 in Round 1. Add beta correction.
        StrategyConfig(
            name="S18_TREND_RIDER",
            description="15x/10x + trailing + asymmetric beta + confidence leverage",
            scalper_leverage=15, longterm_leverage=10,
            scalper_tp_pct=4.0, scalper_sl_pct=2.5,
            longterm_tp_pct=12.0, longterm_sl_pct=6.0,
            trailing_enabled=True,
            scalper_trail_trigger_pct=3.5, scalper_trail_distance_pct=0.75,
            longterm_trail_trigger_pct=10.0, longterm_trail_distance_pct=2.0,
            asymmetric_beta=True, short_tp_sl_mult=1.18,
            confidence_leverage=True,
            strong_leverage_mult=1.33, weak_leverage_mult=0.67,
            regime_leverage=True,
            trending_up_lev_mult=1.33, choppy_lev_mult=0.5,
        ),

        # S19: ULTRA_CONSERVATIVE — Lowest possible risk baseline
        # 7x/5x + every filter + confidence floor + choppy skip
        StrategyConfig(
            name="S19_ULTRA_CONSERV",
            description="Maximum safety: 7x/5x, every filter, 70% confidence floor",
            scalper_leverage=7, longterm_leverage=5,
            scalper_tp_pct=4.0, scalper_sl_pct=2.0,
            longterm_tp_pct=12.0, longterm_sl_pct=6.0,
            confidence_leverage=True,
            strong_leverage_mult=1.5, weak_leverage_mult=0.5,
            session_gating=True, skip_dead_zone=True,
            offpeak_size_mult=0.5,
            regime_leverage=True, choppy_lev_mult=0.5,
            vol_scaling=True, vol_target_pct=0.02,
            confidence_floor=0.70,
            choppy_skip=True,
        ),

        # S20: MEMORY_OPTIMAL — Best of all Memory Cortex insights combined
        # Maker fees + asymmetric beta + trailing + confidence 65% + profit ratchet + geometric
        StrategyConfig(
            name="S20_MEMORY_OPTIM",
            description="All Memory Cortex insights: maker+beta+trailing+conf+geo+ratchet",
            scalper_leverage=10, longterm_leverage=7,
            scalper_tp_pct=4.0, scalper_sl_pct=2.0,
            longterm_tp_pct=12.0, longterm_sl_pct=6.0,
            trailing_enabled=True,
            scalper_trail_trigger_pct=3.5, scalper_trail_distance_pct=0.75,
            longterm_trail_trigger_pct=10.0, longterm_trail_distance_pct=2.0,
            confidence_leverage=True,
            strong_leverage_mult=1.5, weak_leverage_mult=0.5,
            session_gating=True, skip_dead_zone=True,
            offpeak_size_mult=0.5,
            regime_leverage=True, choppy_lev_mult=0.5,
            vol_scaling=True, vol_target_pct=0.02,
            fee_rate_override=0.0002,
            asymmetric_beta=True, short_tp_sl_mult=1.18,
            confidence_floor=0.65,
            geometric_sizing=True, geometric_base_capital=50.0, geometric_cap=2.5,
            profit_ratchet=True, profit_ratchet_pct=0.15,
        ),
    ]


def get_round3_strategies() -> list[StrategyConfig]:
    """Round 3: Structural Market Analysis strategies."""
    # S21 baseline with beta updated to 1.30
    s21_base = dict(
        scalper_leverage=10, longterm_leverage=5,
        scalper_tp_pct=4.0, scalper_sl_pct=2.0,
        longterm_tp_pct=10.0, longterm_sl_pct=5.0,
        trailing_enabled=True,
        scalper_trail_trigger_pct=3.5, scalper_trail_distance_pct=0.5,
        longterm_trail_trigger_pct=10.0, longterm_trail_distance_pct=2.0,
        confidence_leverage=True,
        strong_leverage_mult=1.5, weak_leverage_mult=0.5,
        strong_size_pct=0.7, weak_size_pct=0.3,
        session_gating=True, skip_dead_zone=True, offpeak_size_mult=0.6,
        regime_leverage=True, choppy_lev_mult=0.5,
        vol_scaling=True, vol_target_pct=0.025,
        fee_rate_override=0.0002,
        asymmetric_beta=True, short_tp_sl_mult=1.30,
        geometric_sizing=True, geometric_base_capital=50.0, geometric_cap=2.5,
        choppy_skip=True,
        profit_ratchet=True, profit_ratchet_pct=0.15,
    )

    return [
        # S21 baseline with beta 1.30 (was 1.18)
        StrategyConfig(name="S21_BETA130", description="S21 with beta 1.30 (was 1.18)",
                       **s21_base),

        # Individual Round 3 features
        StrategyConfig(name="S22_POST_CHOP", description="S21 + post-chop caution",
                       **{**s21_base, "post_chop_caution": True}),

        StrategyConfig(name="S23_HALVING", description="S21 + halving cycle bias",
                       **{**s21_base, "halving_cycle_bias": True}),

        StrategyConfig(name="S24_VOL_TPSL", description="S21 + vol regime TP/SL",
                       **{**s21_base, "vol_regime_tpsl": True}),

        # Progressive stacking
        StrategyConfig(name="S25_CHOP_HALV", description="S21 + post-chop + halving",
                       **{**s21_base, "post_chop_caution": True, "halving_cycle_bias": True}),

        StrategyConfig(name="S26_ALL_R3", description="S21 + all Round 3 modifiers",
                       **{**s21_base,
                          "post_chop_caution": True,
                          "halving_cycle_bias": True,
                          "vol_regime_tpsl": True}),
    ]


def get_round7_strategies() -> list[StrategyConfig]:
    """Round 7: Streak-Aware Sizing + Leverage + Timeout Experiments.

    Key insight from trade analysis: after 3+ consecutive wins, WR jumps to 80.5%.
    After 2+ consecutive losses, bounce-back WR is 80%.
    Tests whether leaning in during streaks and adjusting timeouts improves returns.
    """
    # New baseline: S51 trend longs + 10% skim at $200 (R6 winner)
    baseline_200 = dict(
        scalper_capital=200.0, longterm_capital=200.0,
        scalper_leverage=10, longterm_leverage=5,
        scalper_tp_pct=4.0, scalper_sl_pct=2.0,
        longterm_tp_pct=10.0, longterm_sl_pct=5.0,
        trailing_enabled=True,
        scalper_trail_trigger_pct=3.5, scalper_trail_distance_pct=0.5,
        longterm_trail_trigger_pct=10.0, longterm_trail_distance_pct=2.0,
        confidence_leverage=True,
        strong_leverage_mult=1.5, weak_leverage_mult=0.5,
        strong_size_pct=0.7, weak_size_pct=0.3,
        session_gating=True, skip_dead_zone=True, offpeak_size_mult=0.6,
        regime_leverage=True, choppy_lev_mult=0.5,
        vol_scaling=True, vol_target_pct=0.025,
        fee_rate_override=0.0002,
        asymmetric_beta=True, short_tp_sl_mult=1.30,
        geometric_sizing=True, geometric_base_capital=200.0, geometric_cap=2.5,
        choppy_skip=True,
        profit_ratchet=True, profit_ratchet_pct=0.15,
        regime_allow_trend_longs=True,
        profit_take_mode="skim",
        profit_skim_pct=0.10,
        profit_vault_pct=0.60,
    )

    return [
        # ── BASELINES ──
        StrategyConfig(name="S70_BASELINE", description="S51+skim10% at $200 (R6 winner)",
                       **baseline_200),

        # No skim baseline for clean comparison
        StrategyConfig(name="S71_NO_SKIM", description="S51 pure compound at $200",
                       **{**baseline_200, "profit_take_mode": "none"}),

        # ── STREAK LEVERAGE: Boost leverage during 3+ win streaks ──
        # At 3+ wins, WR = 80.5%. Is THIS the moment to push leverage?
        # Base 10x * 1.5 (strong) * 1.3 (streak) = 19.5x effective → under the 20x death zone

        StrategyConfig(name="S72_STREAK_LEV_1_3x", description="Streak 3+: leverage x1.3 (19.5x max effective)",
                       **{**baseline_200,
                          "streak_leverage": True,
                          "streak_lev_threshold": 3,
                          "streak_lev_mult": 1.3,
                          "streak_lev_cap": 20}),

        StrategyConfig(name="S73_STREAK_LEV_1_5x", description="Streak 3+: leverage x1.5 (22.5x max effective)",
                       **{**baseline_200,
                          "streak_leverage": True,
                          "streak_lev_threshold": 3,
                          "streak_lev_mult": 1.5,
                          "streak_lev_cap": 25}),

        StrategyConfig(name="S74_STREAK_LEV_2x", description="Streak 3+: leverage x2.0 (30x max effective - danger)",
                       **{**baseline_200,
                          "streak_leverage": True,
                          "streak_lev_threshold": 3,
                          "streak_lev_mult": 2.0,
                          "streak_lev_cap": 30}),

        # Higher threshold: only boost after 5+ wins (WR = 83.3%)
        StrategyConfig(name="S75_STREAK5_LEV_1_5x", description="Streak 5+: leverage x1.5 (ultra-confident)",
                       **{**baseline_200,
                          "streak_leverage": True,
                          "streak_lev_threshold": 5,
                          "streak_lev_mult": 1.5,
                          "streak_lev_cap": 25}),

        # ── STREAK SIZING: Bigger positions during streaks ──
        StrategyConfig(name="S76_STREAK_SIZE", description="Streak 3+: size x1.25 (more capital per trade)",
                       **{**baseline_200,
                          "streak_sizing": True,
                          "streak_size_threshold": 3,
                          "streak_size_mult": 1.25,
                          "streak_size_cap": 1.0}),

        StrategyConfig(name="S77_STREAK_SIZE_1_5x", description="Streak 3+: size x1.5",
                       **{**baseline_200,
                          "streak_sizing": True,
                          "streak_size_threshold": 3,
                          "streak_size_mult": 1.5,
                          "streak_size_cap": 1.0}),

        # ── COMBO: STREAK LEV + STREAK SIZE ──
        StrategyConfig(name="S78_STREAK_COMBO", description="Streak 3+: lev x1.3 + size x1.25 (double lean-in)",
                       **{**baseline_200,
                          "streak_leverage": True,
                          "streak_lev_threshold": 3,
                          "streak_lev_mult": 1.3,
                          "streak_lev_cap": 20,
                          "streak_sizing": True,
                          "streak_size_threshold": 3,
                          "streak_size_mult": 1.25,
                          "streak_size_cap": 1.0}),

        # ── LOSS STREAK CAUTION ──
        # After 2 losses, WR bounces to 80% — but should we reduce risk during the streak?
        StrategyConfig(name="S79_LOSS_CAUTION", description="After 2L: size x0.5, lev x0.75",
                       **{**baseline_200,
                          "loss_streak_caution": True,
                          "loss_streak_threshold": 2,
                          "loss_streak_size_mult": 0.50,
                          "loss_streak_lev_mult": 0.75}),

        # Both: lean in on wins, pull back on losses
        StrategyConfig(name="S80_FULL_STREAK", description="Streak 3+: lean in | Loss 2+: pull back",
                       **{**baseline_200,
                          "streak_leverage": True,
                          "streak_lev_threshold": 3,
                          "streak_lev_mult": 1.3,
                          "streak_lev_cap": 20,
                          "streak_sizing": True,
                          "streak_size_threshold": 3,
                          "streak_size_mult": 1.25,
                          "streak_size_cap": 1.0,
                          "loss_streak_caution": True,
                          "loss_streak_threshold": 2,
                          "loss_streak_size_mult": 0.50,
                          "loss_streak_lev_mult": 0.75}),

        # ── TIMEOUT EXPERIMENTS ──
        # Current: 12h (144 candles). 67 of 111 trades exit by timeout at 73% WR, +6.1% avg.
        # Question: are we leaving gains on the table or limiting damage?

        # Longer timeout: 18h
        StrategyConfig(name="S81_TIMEOUT_18h", description="Scalper timeout 18h (216 candles)",
                       **{**baseline_200,
                          "scalper_timeout_override": 216}),

        # Longer timeout: 24h (full day)
        StrategyConfig(name="S82_TIMEOUT_24h", description="Scalper timeout 24h (288 candles)",
                       **{**baseline_200,
                          "scalper_timeout_override": 288}),

        # Shorter timeout: 8h
        StrategyConfig(name="S83_TIMEOUT_8h", description="Scalper timeout 8h (96 candles)",
                       **{**baseline_200,
                          "scalper_timeout_override": 96}),

        # Shorter timeout: 6h
        StrategyConfig(name="S84_TIMEOUT_6h", description="Scalper timeout 6h (72 candles)",
                       **{**baseline_200,
                          "scalper_timeout_override": 72}),

        # ── BEST COMBO: STREAK + OPTIMAL TIMEOUT ──
        # We'll see which timeout wins, but pre-test the streak combo with 18h
        StrategyConfig(name="S85_STREAK_18h", description="Full streak awareness + 18h timeout",
                       **{**baseline_200,
                          "streak_leverage": True,
                          "streak_lev_threshold": 3,
                          "streak_lev_mult": 1.3,
                          "streak_lev_cap": 20,
                          "streak_sizing": True,
                          "streak_size_threshold": 3,
                          "streak_size_mult": 1.25,
                          "streak_size_cap": 1.0,
                          "loss_streak_caution": True,
                          "loss_streak_threshold": 2,
                          "loss_streak_size_mult": 0.50,
                          "loss_streak_lev_mult": 0.75,
                          "scalper_timeout_override": 216}),

        # And with 24h
        StrategyConfig(name="S86_STREAK_24h", description="Full streak awareness + 24h timeout",
                       **{**baseline_200,
                          "streak_leverage": True,
                          "streak_lev_threshold": 3,
                          "streak_lev_mult": 1.3,
                          "streak_lev_cap": 20,
                          "streak_sizing": True,
                          "streak_size_threshold": 3,
                          "streak_size_mult": 1.25,
                          "streak_size_cap": 1.0,
                          "loss_streak_caution": True,
                          "loss_streak_threshold": 2,
                          "loss_streak_size_mult": 0.50,
                          "loss_streak_lev_mult": 0.75,
                          "scalper_timeout_override": 288}),
    ]


def get_round9_strategies() -> list[StrategyConfig]:
    """Round 9: Longterm Fund Independent Optimization.

    The longterm fund has been running with mostly untested defaults.
    The STRESS_lt_18h result (79% WR, 8% DD) showed that shortening its
    7-day timeout dramatically helps — but we need to find the RIGHT
    longterm parameters, not just apply scalper rules.

    Scalper stays LOCKED at compiled baseline. Only longterm varies.
    """
    # Compiled scalper baseline — locked for all tests
    base = dict(
        scalper_capital=200.0, longterm_capital=200.0,
        scalper_leverage=10, longterm_leverage=5,
        scalper_tp_pct=4.0, scalper_sl_pct=2.0,
        longterm_tp_pct=10.0, longterm_sl_pct=5.0,
        trailing_enabled=True,
        scalper_trail_trigger_pct=3.5, scalper_trail_distance_pct=0.5,
        longterm_trail_trigger_pct=10.0, longterm_trail_distance_pct=2.0,
        confidence_leverage=True,
        strong_leverage_mult=1.5, weak_leverage_mult=0.5,
        strong_size_pct=0.7, weak_size_pct=0.3,
        session_gating=True, skip_dead_zone=True, offpeak_size_mult=0.6,
        regime_leverage=True, choppy_lev_mult=0.5,
        vol_scaling=True, vol_target_pct=0.025,
        fee_rate_override=0.0002,
        asymmetric_beta=True, short_tp_sl_mult=1.30,
        geometric_sizing=True, geometric_base_capital=200.0, geometric_cap=2.5,
        choppy_skip=True,
        profit_ratchet=True, profit_ratchet_pct=0.15,
        regime_allow_trend_longs=True,
        profit_take_mode="skim",
        profit_skim_pct=0.10,
        profit_vault_pct=0.60,
        scalper_timeout_override=216,  # 18h scalper — locked
    )

    return [
        # ── Baseline (compiled, longterm at defaults: 7d timeout, 10% TP, 5% SL, 5x) ──
        StrategyConfig("LT_BASELINE", **base),

        # ═══════════════════════════════════════════════════════
        # TIMEOUT LADDER — find optimal hold duration
        # ═══════════════════════════════════════════════════════
        StrategyConfig("LT_T18H", **{**base,
                       "longterm_timeout_override": 216}),     # 18h
        StrategyConfig("LT_T24H", **{**base,
                       "longterm_timeout_override": 288}),     # 24h
        StrategyConfig("LT_T36H", **{**base,
                       "longterm_timeout_override": 432}),     # 36h
        StrategyConfig("LT_T48H", **{**base,
                       "longterm_timeout_override": 576}),     # 48h
        StrategyConfig("LT_T3D", **{**base,
                       "longterm_timeout_override": 864}),     # 3 days
        StrategyConfig("LT_T5D", **{**base,
                       "longterm_timeout_override": 1440}),    # 5 days

        # ═══════════════════════════════════════════════════════
        # TP/SL LADDER at 5x leverage — find sweet spot
        # ═══════════════════════════════════════════════════════
        StrategyConfig("LT_TP5_SL3", **{**base,
                       "longterm_tp_pct": 5.0, "longterm_sl_pct": 3.0}),
        StrategyConfig("LT_TP7_SL4", **{**base,
                       "longterm_tp_pct": 7.0, "longterm_sl_pct": 4.0}),
        # baseline is TP10/SL5
        StrategyConfig("LT_TP15_SL7", **{**base,
                       "longterm_tp_pct": 15.0, "longterm_sl_pct": 7.0}),
        StrategyConfig("LT_TP10_SL3", **{**base,
                       "longterm_tp_pct": 10.0, "longterm_sl_pct": 3.0}),

        # ═══════════════════════════════════════════════════════
        # LEVERAGE LADDER — 5x is default, test 3x and 7x
        # ═══════════════════════════════════════════════════════
        StrategyConfig("LT_LEV3", **{**base, "longterm_leverage": 3}),
        StrategyConfig("LT_LEV7", **{**base, "longterm_leverage": 7}),
        StrategyConfig("LT_LEV10", **{**base, "longterm_leverage": 10}),

        # ═══════════════════════════════════════════════════════
        # TRAILING STOP VARIANTS — current 10%/2% barely triggers
        # ═══════════════════════════════════════════════════════
        StrategyConfig("LT_TRAIL_5_1", **{**base,
                       "longterm_trail_trigger_pct": 5.0,
                       "longterm_trail_distance_pct": 1.0}),
        StrategyConfig("LT_TRAIL_7_1.5", **{**base,
                       "longterm_trail_trigger_pct": 7.0,
                       "longterm_trail_distance_pct": 1.5}),
        StrategyConfig("LT_TRAIL_OFF", **{**base,
                       "trailing_enabled": False}),

        # ═══════════════════════════════════════════════════════
        # COMBO: best timeout + best TP/SL (speculative combos)
        # ═══════════════════════════════════════════════════════
        StrategyConfig("LT_T48H_TP7_SL4", **{**base,
                       "longterm_timeout_override": 576,
                       "longterm_tp_pct": 7.0, "longterm_sl_pct": 4.0}),
        StrategyConfig("LT_T36H_TP7_SL4", **{**base,
                       "longterm_timeout_override": 432,
                       "longterm_tp_pct": 7.0, "longterm_sl_pct": 4.0}),
        StrategyConfig("LT_T48H_LEV7", **{**base,
                       "longterm_timeout_override": 576,
                       "longterm_leverage": 7}),
        StrategyConfig("LT_T48H_TRAIL5", **{**base,
                       "longterm_timeout_override": 576,
                       "longterm_trail_trigger_pct": 5.0,
                       "longterm_trail_distance_pct": 1.0}),
    ]


def get_round10_strategies() -> list[StrategyConfig]:
    """Round 10: Untested Parameter Exploration.

    Tests parameters that exist in StrategyConfig but have never been
    independently verified with the current compiled baseline. Also tests
    whether longterm-specific gate overrides improve performance.

    Uses compiled baseline + 18h scalper timeout as the reference point.
    """
    base = dict(
        scalper_capital=200.0, longterm_capital=200.0,
        scalper_leverage=10, longterm_leverage=5,
        scalper_tp_pct=4.0, scalper_sl_pct=2.0,
        longterm_tp_pct=10.0, longterm_sl_pct=5.0,
        trailing_enabled=True,
        scalper_trail_trigger_pct=3.5, scalper_trail_distance_pct=0.5,
        longterm_trail_trigger_pct=10.0, longterm_trail_distance_pct=2.0,
        confidence_leverage=True,
        strong_leverage_mult=1.5, weak_leverage_mult=0.5,
        strong_size_pct=0.7, weak_size_pct=0.3,
        session_gating=True, skip_dead_zone=True, offpeak_size_mult=0.6,
        regime_leverage=True, choppy_lev_mult=0.5,
        vol_scaling=True, vol_target_pct=0.025,
        fee_rate_override=0.0002,
        asymmetric_beta=True, short_tp_sl_mult=1.30,
        geometric_sizing=True, geometric_base_capital=200.0, geometric_cap=2.5,
        choppy_skip=True,
        profit_ratchet=True, profit_ratchet_pct=0.15,
        regime_allow_trend_longs=True,
        profit_take_mode="skim",
        profit_skim_pct=0.10,
        profit_vault_pct=0.60,
        scalper_timeout_override=216,  # 18h scalper — locked
    )

    return [
        # ── Reference baseline ──
        StrategyConfig("EXP_BASELINE", **base),

        # ═══════════════════════════════════════════════════════
        # LONGTERM GATE OVERRIDES — should longterm play by its own rules?
        # ═══════════════════════════════════════════════════════

        # Longterm ignores session timing (multi-day holds span all sessions)
        StrategyConfig("EXP_LT_NO_SESSION", **{**base,
                       "longterm_skip_session_gating": True}),

        # Longterm trades during choppy regime (enters for breakout potential)
        StrategyConfig("EXP_LT_ALLOW_CHOPPY", **{**base,
                       "longterm_no_choppy_skip": True}),

        # Longterm doesn't reduce size off-peak (entry timing irrelevant for days-long hold)
        StrategyConfig("EXP_LT_NO_OFFPEAK", **{**base,
                       "longterm_no_offpeak_reduce": True}),

        # Higher exhaustion thresholds — longterm EXPECTS big moves
        StrategyConfig("EXP_LT_EXHAUST_10_6", **{**base,
                       "longterm_exhaustion_12h_pct": 10.0,
                       "longterm_exhaustion_4h_pct": 6.0}),

        # No exhaustion gates for longterm (big moves are opportunities, not warnings)
        StrategyConfig("EXP_LT_EXHAUST_OFF", **{**base,
                       "longterm_exhaustion_12h_pct": 99.0,
                       "longterm_exhaustion_4h_pct": 99.0}),

        # Longer cooldown after loss (24h instead of 8h)
        StrategyConfig("EXP_LT_COOLDOWN_24H", **{**base,
                       "longterm_cooldown_hours": 24}),

        # No cooldown at all (bounce-back WR is 80%)
        StrategyConfig("EXP_LT_COOLDOWN_OFF", **{**base,
                       "longterm_cooldown_hours": 1}),  # 1h = effectively off

        # Combined: longterm with all gate overrides
        StrategyConfig("EXP_LT_ALL_GATES", **{**base,
                       "longterm_skip_session_gating": True,
                       "longterm_no_choppy_skip": True,
                       "longterm_no_offpeak_reduce": True,
                       "longterm_exhaustion_12h_pct": 10.0,
                       "longterm_exhaustion_4h_pct": 6.0}),

        # ═══════════════════════════════════════════════════════
        # UNTESTED R3 FEATURES — re-examine with current baseline
        # ═══════════════════════════════════════════════════════

        # Vol regime TP/SL: widen TP/SL in high vol, tighten in low vol
        StrategyConfig("EXP_VOL_TPSL", **{**base,
                       "vol_regime_tpsl": True,
                       "vol_median_atr_pct": 0.35,
                       "vol_max_widen": 1.30,
                       "vol_max_tighten": 0.75}),

        # Post-chop caution: reduce longs + widen short SL after choppy regime
        StrategyConfig("EXP_POST_CHOP", **{**base,
                       "post_chop_caution": True,
                       "post_chop_long_mult": 0.70,
                       "post_chop_short_sl_mult": 1.15}),

        # Confidence floor: minimum 60% confidence to take any trade
        StrategyConfig("EXP_CONF_FLOOR_60", **{**base,
                       "confidence_floor": 0.60}),

        # Confidence floor: minimum 65% confidence (aggressive filter)
        StrategyConfig("EXP_CONF_FLOOR_65", **{**base,
                       "confidence_floor": 0.65}),

        # ═══════════════════════════════════════════════════════
        # R4 FEATURES — re-examine with current baseline
        # ═══════════════════════════════════════════════════════

        # Trend shorts: allow counter-trend shorts in downtrends
        StrategyConfig("EXP_TREND_SHORTS", **{**base,
                       "regime_allow_trend_shorts": True}),

        # Trend BOTH: allow trend longs AND trend shorts
        StrategyConfig("EXP_TREND_BOTH", **{**base,
                       "regime_allow_trend_shorts": True,
                       "regime_allow_trend_longs": True}),

        # Fakeout detector: counter-trend reversal entries
        StrategyConfig("EXP_FAKEOUT", **{**base,
                       "fakeout_detector": True}),

        # Halving cycle bias: weak directional nudge from BTC 4-year cycle
        StrategyConfig("EXP_HALVING_BIAS", **{**base,
                       "halving_cycle_bias": True,
                       "halving_bear_long_mult": 0.87,
                       "halving_bull_short_mult": 0.87}),
    ]


def get_round11_strategies() -> list[StrategyConfig]:
    """Round 11: Signal Re-evaluation + Staged Entries for Longterm Fund.

    Two new capabilities for the longterm fund:
    1. Signal re-eval: re-check indicators daily while position open.
       If signal flips (BULL→BEAR), exit early instead of waiting for SL/timeout.
    2. Staged entry: enter with 50% size, confirm after 6-12h.
       If trend confirms → add rest. If not → close with small loss.

    Incorporates proven findings:
    - R10: confidence_floor=0.60 (universally beneficial, +$275)
    - R9: longterm timeout/TP/SL variations (tested alongside)

    Scalper stays at compiled baseline + confidence floor.
    """
    # Compiled baseline + confidence floor (R10 winner)
    base = dict(
        scalper_capital=200.0, longterm_capital=200.0,
        scalper_leverage=10, longterm_leverage=5,
        scalper_tp_pct=4.0, scalper_sl_pct=2.0,
        longterm_tp_pct=10.0, longterm_sl_pct=5.0,
        trailing_enabled=True,
        scalper_trail_trigger_pct=3.5, scalper_trail_distance_pct=0.5,
        longterm_trail_trigger_pct=10.0, longterm_trail_distance_pct=2.0,
        confidence_leverage=True,
        strong_leverage_mult=1.5, weak_leverage_mult=0.5,
        strong_size_pct=0.7, weak_size_pct=0.3,
        session_gating=True, skip_dead_zone=True, offpeak_size_mult=0.6,
        regime_leverage=True, choppy_lev_mult=0.5,
        vol_scaling=True, vol_target_pct=0.025,
        fee_rate_override=0.0002,
        asymmetric_beta=True, short_tp_sl_mult=1.30,
        geometric_sizing=True, geometric_base_capital=200.0, geometric_cap=2.5,
        choppy_skip=True,
        profit_ratchet=True, profit_ratchet_pct=0.15,
        regime_allow_trend_longs=True,
        profit_take_mode="skim",
        profit_skim_pct=0.10,
        profit_vault_pct=0.60,
        scalper_timeout_override=216,     # 18h scalper — locked
        confidence_floor=0.60,            # R10 winner — applied universally
    )

    return [
        # ── Baseline with confidence floor (R10 applied) ──
        StrategyConfig("R11_BASELINE", **base),

        # ═══════════════════════════════════════════════════════
        # SIGNAL RE-EVALUATION — close early when thesis invalidated
        # ═══════════════════════════════════════════════════════

        # Re-eval: close on full signal flip only (BULL→BEAR)
        StrategyConfig("R11_REEVAL_FLIP", **{**base,
                       "signal_reeval": True,
                       "signal_reeval_flip_close": True,
                       "signal_reeval_neutral_close": False,
                       "signal_reeval_min_candles": 72}),   # 6h minimum hold

        # Re-eval: close on flip OR neutral (more aggressive exit)
        StrategyConfig("R11_REEVAL_FLIP_NEUT", **{**base,
                       "signal_reeval": True,
                       "signal_reeval_flip_close": True,
                       "signal_reeval_neutral_close": True,
                       "signal_reeval_min_candles": 72}),

        # Re-eval: tighten SL to breakeven instead of closing
        StrategyConfig("R11_REEVAL_TIGHTEN", **{**base,
                       "signal_reeval": True,
                       "signal_reeval_flip_close": True,
                       "signal_reeval_tighten_sl": True,
                       "signal_reeval_min_candles": 72}),

        # Re-eval with longer minimum hold (24h before allowing exit)
        StrategyConfig("R11_REEVAL_24H_MIN", **{**base,
                       "signal_reeval": True,
                       "signal_reeval_flip_close": True,
                       "signal_reeval_min_candles": 288}),   # 24h minimum hold

        # ═══════════════════════════════════════════════════════
        # STAGED ENTRY — enter partial, confirm, then add
        # ═══════════════════════════════════════════════════════

        # Staged: 50% initial, confirm at 12h, close if not profitable
        StrategyConfig("R11_STAGED_12H", **{**base,
                       "staged_entry": True,
                       "staged_initial_pct": 0.50,
                       "staged_confirm_candles": 144,         # 12h
                       "staged_confirm_profitable": True,
                       "staged_reject_close": True}),

        # Staged: 50% initial, confirm at 6h (faster decision)
        StrategyConfig("R11_STAGED_6H", **{**base,
                       "staged_entry": True,
                       "staged_initial_pct": 0.50,
                       "staged_confirm_candles": 72,          # 6h
                       "staged_confirm_profitable": True,
                       "staged_reject_close": True}),

        # Staged: 33% initial (more conservative), confirm at 12h
        StrategyConfig("R11_STAGED_33PCT", **{**base,
                       "staged_entry": True,
                       "staged_initial_pct": 0.33,
                       "staged_confirm_candles": 144,
                       "staged_confirm_profitable": True,
                       "staged_reject_close": True}),

        # Staged: 50%, confirm at 24h (give more time)
        StrategyConfig("R11_STAGED_24H", **{**base,
                       "staged_entry": True,
                       "staged_initial_pct": 0.50,
                       "staged_confirm_candles": 288,         # 24h
                       "staged_confirm_profitable": True,
                       "staged_reject_close": True}),

        # Staged: hold partial on reject (don't close, just don't add)
        StrategyConfig("R11_STAGED_HOLD", **{**base,
                       "staged_entry": True,
                       "staged_initial_pct": 0.50,
                       "staged_confirm_candles": 144,
                       "staged_confirm_profitable": True,
                       "staged_reject_close": False}),

        # ═══════════════════════════════════════════════════════
        # COMBINED: Re-eval + Staged (the full system)
        # ═══════════════════════════════════════════════════════

        # Full system: staged entry + signal re-eval on flip
        StrategyConfig("R11_FULL_SYSTEM", **{**base,
                       "signal_reeval": True,
                       "signal_reeval_flip_close": True,
                       "signal_reeval_min_candles": 72,
                       "staged_entry": True,
                       "staged_initial_pct": 0.50,
                       "staged_confirm_candles": 144,
                       "staged_confirm_profitable": True,
                       "staged_reject_close": True}),

        # Full system + neutral exit
        StrategyConfig("R11_FULL_NEUTRAL", **{**base,
                       "signal_reeval": True,
                       "signal_reeval_flip_close": True,
                       "signal_reeval_neutral_close": True,
                       "signal_reeval_min_candles": 72,
                       "staged_entry": True,
                       "staged_initial_pct": 0.50,
                       "staged_confirm_candles": 144,
                       "staged_confirm_profitable": True,
                       "staged_reject_close": True}),

        # ═══════════════════════════════════════════════════════
        # COMBINED with R9 optimal longterm settings
        # ═══════════════════════════════════════════════════════

        # R9 winner (36h timeout + TP7/SL4) + re-eval
        StrategyConfig("R11_R9WIN_REEVAL", **{**base,
                       "longterm_timeout_override": 432,
                       "longterm_tp_pct": 7.0, "longterm_sl_pct": 4.0,
                       "signal_reeval": True,
                       "signal_reeval_flip_close": True,
                       "signal_reeval_min_candles": 72}),

        # R9 winner + staged entry
        StrategyConfig("R11_R9WIN_STAGED", **{**base,
                       "longterm_timeout_override": 432,
                       "longterm_tp_pct": 7.0, "longterm_sl_pct": 4.0,
                       "staged_entry": True,
                       "staged_initial_pct": 0.50,
                       "staged_confirm_candles": 144,
                       "staged_confirm_profitable": True,
                       "staged_reject_close": True}),

        # R9 winner + full system (re-eval + staged)
        StrategyConfig("R11_R9WIN_FULL", **{**base,
                       "longterm_timeout_override": 432,
                       "longterm_tp_pct": 7.0, "longterm_sl_pct": 4.0,
                       "signal_reeval": True,
                       "signal_reeval_flip_close": True,
                       "signal_reeval_min_candles": 72,
                       "staged_entry": True,
                       "staged_initial_pct": 0.50,
                       "staged_confirm_candles": 144,
                       "staged_confirm_profitable": True,
                       "staged_reject_close": True}),

        # R9 risk-adjusted winner (18h timeout) + full system
        StrategyConfig("R11_T18H_FULL", **{**base,
                       "longterm_timeout_override": 216,
                       "signal_reeval": True,
                       "signal_reeval_flip_close": True,
                       "signal_reeval_min_candles": 72,
                       "staged_entry": True,
                       "staged_initial_pct": 0.50,
                       "staged_confirm_candles": 72,          # 6h (shorter for 18h timeout)
                       "staged_confirm_profitable": True,
                       "staged_reject_close": True}),
    ]


def get_final_strategies() -> list[StrategyConfig]:
    """FINAL: Head-to-head comparison of current vs champion configs.

    Compares:
    1. CURRENT_LIVE — what the live/paper bot is actually running today
    2. UPGRADE_SCALPER_ONLY — just scalper upgrades (conf floor + 18h)
    3. UPGRADE_LONGTERM_ONLY — just longterm upgrades (conf floor + re-eval)
    4. CHAMPION — both funds fully upgraded
    5. CHAMPION_R9_LT — champion + R9 longterm TP/SL/timeout adjustments
    6. ULTRA_CHAMPION — champion + R9 LT + trailing OFF for longterm
    """
    # What the live bot is CURRENTLY running (pre-upgrade)
    current_live = dict(
        scalper_capital=200.0, longterm_capital=200.0,
        scalper_leverage=10, longterm_leverage=5,
        scalper_tp_pct=4.0, scalper_sl_pct=2.0,
        longterm_tp_pct=10.0, longterm_sl_pct=5.0,
        trailing_enabled=True,
        scalper_trail_trigger_pct=3.5, scalper_trail_distance_pct=0.5,
        longterm_trail_trigger_pct=10.0, longterm_trail_distance_pct=2.0,
        confidence_leverage=True,
        strong_leverage_mult=1.5, weak_leverage_mult=0.5,
        strong_size_pct=0.7, weak_size_pct=0.3,
        session_gating=True, skip_dead_zone=True, offpeak_size_mult=0.6,
        regime_leverage=True, choppy_lev_mult=0.5,
        vol_scaling=True, vol_target_pct=0.025,
        fee_rate_override=0.0002,
        asymmetric_beta=True, short_tp_sl_mult=1.30,
        geometric_sizing=True, geometric_base_capital=200.0, geometric_cap=2.5,
        choppy_skip=True,
        profit_ratchet=True, profit_ratchet_pct=0.15,
        regime_allow_trend_longs=True,
        profit_take_mode="skim",
        profit_skim_pct=0.10,
        profit_vault_pct=0.60,
        scalper_timeout_override=216,     # 18h scalper from R7
    )

    # Champion upgrade: confidence floor + signal re-eval
    champion_base = dict(
        **current_live,
        confidence_floor=0.60,            # R10 winner
        signal_reeval=True,               # R11 winner
        signal_reeval_flip_close=True,
        signal_reeval_neutral_close=True,
        signal_reeval_min_candles=72,     # 6h minimum hold
    )

    return [
        # ── What we have today ──
        StrategyConfig("CURRENT_LIVE", **current_live),

        # ── Scalper upgrade only (conf floor + timeout already at 18h) ──
        StrategyConfig("UPGRADE_SCALPER", **{**current_live,
                       "confidence_floor": 0.60}),

        # ── Longterm upgrade only (conf floor + re-eval) ──
        StrategyConfig("UPGRADE_LONGTERM", **{**current_live,
                       "confidence_floor": 0.60,
                       "signal_reeval": True,
                       "signal_reeval_flip_close": True,
                       "signal_reeval_neutral_close": True,
                       "signal_reeval_min_candles": 72}),

        # ── CHAMPION: both funds fully upgraded ──
        StrategyConfig("CHAMPION", **champion_base),

        # ── CHAMPION + R9 longterm adjustments (TP7/SL4, 36h timeout) ──
        StrategyConfig("CHAMPION_R9_LT", **{**champion_base,
                       "longterm_timeout_override": 432,
                       "longterm_tp_pct": 7.0,
                       "longterm_sl_pct": 4.0}),

        # ── ULTRA: champion + R9 LT + trailing OFF for longterm ──
        StrategyConfig("ULTRA_CHAMPION", **{**champion_base,
                       "longterm_timeout_override": 432,
                       "longterm_tp_pct": 7.0,
                       "longterm_sl_pct": 4.0,
                       "trailing_enabled": False}),

        # ── ULTRA with trailing ON for scalper only (manual hybrid) ──
        # Note: trailing_enabled is global; to test per-fund trailing we keep
        # it ON and note that longterm trail barely triggers anyway
        StrategyConfig("CHAMPION_NOTRAIL", **{**champion_base,
                       "trailing_enabled": False}),
    ]


def get_leverage_cap_strategies() -> list[StrategyConfig]:
    """R13: Test combined account leverage cap.

    Jonathan's hypothesis: each fund has independent capital, so capping
    combined leverage just nerfs both funds below their sweet spot.
    The Musketeers recommend 7.5x combined cap for correlated-ruin protection.

    Test: CHAMPION_NOTRAIL (winner) with various cap levels + modes.
    """
    # CHAMPION_NOTRAIL base (the current winner at $9,708)
    notrail_base = dict(
        scalper_capital=200.0, longterm_capital=200.0,
        scalper_leverage=10, longterm_leverage=5,
        scalper_tp_pct=4.0, scalper_sl_pct=2.0,
        longterm_tp_pct=10.0, longterm_sl_pct=5.0,
        trailing_enabled=False,
        scalper_trail_trigger_pct=3.5, scalper_trail_distance_pct=0.5,
        longterm_trail_trigger_pct=10.0, longterm_trail_distance_pct=2.0,
        confidence_leverage=True,
        strong_leverage_mult=1.5, weak_leverage_mult=0.5,
        strong_size_pct=0.7, weak_size_pct=0.3,
        session_gating=True, skip_dead_zone=True, offpeak_size_mult=0.6,
        regime_leverage=True, choppy_lev_mult=0.5,
        vol_scaling=True, vol_target_pct=0.025,
        fee_rate_override=0.0002,
        asymmetric_beta=True, short_tp_sl_mult=1.30,
        geometric_sizing=True, geometric_base_capital=200.0, geometric_cap=2.5,
        choppy_skip=True,
        profit_ratchet=True, profit_ratchet_pct=0.15,
        regime_allow_trend_longs=True,
        profit_take_mode="skim",
        profit_skim_pct=0.10,
        profit_vault_pct=0.60,
        scalper_timeout_override=216,
        confidence_floor=0.60,
        signal_reeval=True,
        signal_reeval_flip_close=True,
        signal_reeval_neutral_close=True,
        signal_reeval_min_candles=72,
    )

    return [
        # ── Reference: no cap (the winner) ──
        StrategyConfig("NOTRAIL_NOCAP", **notrail_base),

        # ── Musketeers recommendation: 7.5x combined, reduce mode ──
        StrategyConfig("CAP_7.5X_REDUCE", **{**notrail_base,
                       "combined_leverage_cap": 7.5,
                       "combined_leverage_cap_mode": "reduce"}),

        # ── 7.5x combined, block mode (skip trade entirely) ──
        StrategyConfig("CAP_7.5X_BLOCK", **{**notrail_base,
                       "combined_leverage_cap": 7.5,
                       "combined_leverage_cap_mode": "block"}),

        # ── Tighter: 5x combined ──
        StrategyConfig("CAP_5X_REDUCE", **{**notrail_base,
                       "combined_leverage_cap": 5.0,
                       "combined_leverage_cap_mode": "reduce"}),

        # ── Looser: 10x combined (matches scalper max) ──
        StrategyConfig("CAP_10X_REDUCE", **{**notrail_base,
                       "combined_leverage_cap": 10.0,
                       "combined_leverage_cap_mode": "reduce"}),

        # ── Very loose: 12.5x (barely constraining) ──
        StrategyConfig("CAP_12.5X_REDUCE", **{**notrail_base,
                       "combined_leverage_cap": 12.5,
                       "combined_leverage_cap_mode": "reduce"}),

        # ── Nuclear: 15x (should never trigger given 10x+5x max) ──
        StrategyConfig("CAP_15X_REDUCE", **{**notrail_base,
                       "combined_leverage_cap": 15.0,
                       "combined_leverage_cap_mode": "reduce"}),
    ]


def get_round12_strategies() -> list[StrategyConfig]:
    """Round 12: Setup Scanner Patterns + Volume Anomaly.

    Tests live bot features that were never backtested:
    1. Setup scanner patterns (LIQUIDATION_CASCADE, LONG_SQUEEZE, EXTREME_FUNDING,
       BTC_DIVERGENCE, etc.) as entry gates with position sizing/direction blocks.
    2. Volume anomaly (3d vs 20d volume ratio) as an additional entry gate.

    Uses R11 baseline (compiled + confidence_floor=0.60).
    Also tests combinations with R11 winner (signal re-eval flip+neutral).
    """
    # R11 baseline (compiled + confidence floor 0.60)
    base = dict(
        scalper_capital=200.0, longterm_capital=200.0,
        scalper_leverage=10, longterm_leverage=5,
        scalper_tp_pct=4.0, scalper_sl_pct=2.0,
        longterm_tp_pct=10.0, longterm_sl_pct=5.0,
        trailing_enabled=True,
        scalper_trail_trigger_pct=3.5, scalper_trail_distance_pct=0.5,
        longterm_trail_trigger_pct=10.0, longterm_trail_distance_pct=2.0,
        confidence_leverage=True,
        strong_leverage_mult=1.5, weak_leverage_mult=0.5,
        strong_size_pct=0.7, weak_size_pct=0.3,
        session_gating=True, skip_dead_zone=True, offpeak_size_mult=0.6,
        regime_leverage=True, choppy_lev_mult=0.5,
        vol_scaling=True, vol_target_pct=0.025,
        fee_rate_override=0.0002,
        asymmetric_beta=True, short_tp_sl_mult=1.30,
        geometric_sizing=True, geometric_base_capital=200.0, geometric_cap=2.5,
        choppy_skip=True,
        profit_ratchet=True, profit_ratchet_pct=0.15,
        regime_allow_trend_longs=True,
        profit_take_mode="skim",
        profit_skim_pct=0.10,
        profit_vault_pct=0.60,
        scalper_timeout_override=216,     # 18h scalper — locked
        confidence_floor=0.60,            # R10 winner
    )

    # R11 winner settings (re-eval flip + neutral for longterm)
    reeval_settings = dict(
        signal_reeval=True,
        signal_reeval_flip_close=True,
        signal_reeval_neutral_close=True,
        signal_reeval_min_candles=72,
    )

    return [
        # ── Reference baseline (same as R11_BASELINE) ──
        StrategyConfig("R12_BASELINE", **base),

        # ═══════════════════════════════════════════════════════
        # SETUP SCANNER PATTERNS
        # ═══════════════════════════════════════════════════════

        # Full setup scanner — all patterns, all actions
        StrategyConfig("R12_SETUP_FULL", **{**base,
                       "setup_scanner": True}),

        # Size reductions only (no direction blocks or confidence raises)
        StrategyConfig("R12_SETUP_SIZE_ONLY", **{**base,
                       "setup_scanner": True,
                       "setup_direction_block": False,
                       "setup_confidence_raise": False}),

        # Direction blocks only (no size reduction)
        StrategyConfig("R12_SETUP_BLOCK_ONLY", **{**base,
                       "setup_scanner": True,
                       "setup_size_reduction": False,
                       "setup_confidence_raise": False}),

        # Funding-based patterns only (available for full backtest period)
        StrategyConfig("R12_SETUP_FUNDING", **{**base,
                       "setup_scanner": True,
                       "setup_funding_only": True}),

        # BTC divergence only
        StrategyConfig("R12_SETUP_BTC_DIV", **{**base,
                       "setup_scanner": True,
                       "setup_btc_div_only": True}),

        # ═══════════════════════════════════════════════════════
        # VOLUME ANOMALY
        # ═══════════════════════════════════════════════════════

        # Volume anomaly gates (default thresholds)
        StrategyConfig("R12_VOL_ANOMALY", **{**base,
                       "volume_anomaly_gate": True}),

        # More aggressive spike detection (1.5x instead of 1.8x)
        StrategyConfig("R12_VOL_TIGHT", **{**base,
                       "volume_anomaly_gate": True,
                       "volume_spike_threshold": 1.5}),

        # Less aggressive (2.0x threshold)
        StrategyConfig("R12_VOL_LOOSE", **{**base,
                       "volume_anomaly_gate": True,
                       "volume_spike_threshold": 2.0}),

        # Volume anomaly: only reduce, no conf floor requirement
        StrategyConfig("R12_VOL_SIZE_ONLY", **{**base,
                       "volume_anomaly_gate": True,
                       "volume_anomaly_conf_floor": 0.0}),

        # ═══════════════════════════════════════════════════════
        # COMBINATIONS
        # ═══════════════════════════════════════════════════════

        # Setup scanner + volume anomaly together
        StrategyConfig("R12_SETUP_VOL", **{**base,
                       "setup_scanner": True,
                       "volume_anomaly_gate": True}),

        # Setup + vol + R11 winner (re-eval flip+neutral)
        StrategyConfig("R12_REEVAL_SETUP", **{**base,
                       **reeval_settings,
                       "setup_scanner": True}),

        # Setup + vol + re-eval = full R12 stack
        StrategyConfig("R12_FULL_STACK", **{**base,
                       **reeval_settings,
                       "setup_scanner": True,
                       "volume_anomaly_gate": True}),

        # Full stack + R9 longterm winner (36h + TP7/SL4)
        StrategyConfig("R12_CHAMPION", **{**base,
                       **reeval_settings,
                       "setup_scanner": True,
                       "volume_anomaly_gate": True,
                       "longterm_timeout_override": 432,
                       "longterm_tp_pct": 7.0, "longterm_sl_pct": 4.0}),

        # R11 winner for reference (re-eval flip+neutral, no scanner)
        StrategyConfig("R12_REF_REEVAL", **{**base,
                       **reeval_settings}),
    ]


def get_compiled_strategies() -> list[StrategyConfig]:
    """Round 8: Compiled Final Strategy.

    All proven features from R4-R7 combined into the definitive baseline:
    - R3: trailing, geometric sizing, asymmetric beta, session gating, vol scaling
    - R4: regime_allow_trend_longs (best directional filter)
    - R6: 10% skim profit-taking (optimal extraction)
    - R7: 18h scalper timeout (biggest single lever: +40% TotalVal)

    Also runs ablation tests to confirm each feature contributes.
    """
    compiled = dict(
        scalper_capital=200.0, longterm_capital=200.0,
        scalper_leverage=10, longterm_leverage=5,
        scalper_tp_pct=4.0, scalper_sl_pct=2.0,
        longterm_tp_pct=10.0, longterm_sl_pct=5.0,
        trailing_enabled=True,
        scalper_trail_trigger_pct=3.5, scalper_trail_distance_pct=0.5,
        longterm_trail_trigger_pct=10.0, longterm_trail_distance_pct=2.0,
        confidence_leverage=True,
        strong_leverage_mult=1.5, weak_leverage_mult=0.5,
        strong_size_pct=0.7, weak_size_pct=0.3,
        session_gating=True, skip_dead_zone=True, offpeak_size_mult=0.6,
        regime_leverage=True, choppy_lev_mult=0.5,
        vol_scaling=True, vol_target_pct=0.025,
        fee_rate_override=0.0002,
        asymmetric_beta=True, short_tp_sl_mult=1.30,
        geometric_sizing=True, geometric_base_capital=200.0, geometric_cap=2.5,
        choppy_skip=True,
        profit_ratchet=True, profit_ratchet_pct=0.15,
        # ── R4 winner ──
        regime_allow_trend_longs=True,
        # ── R6 winner ──
        profit_take_mode="skim",
        profit_skim_pct=0.10,
        profit_vault_pct=0.60,
        # ── R7 winner ──
        scalper_timeout_override=216,  # 18h
    )

    return [
        # ── The Compiled Strategy ──
        StrategyConfig("COMPILED_FINAL", **compiled),

        # ── Ablation: remove 18h timeout (back to default 12h) ──
        StrategyConfig("ABLATION_no_18h", **{**compiled, "scalper_timeout_override": 0}),

        # ── Ablation: remove skim (pure compounding) ──
        StrategyConfig("ABLATION_no_skim", **{**compiled, "profit_take_mode": "none"}),

        # ── Ablation: remove trend longs ──
        StrategyConfig("ABLATION_no_trend", **{**compiled, "regime_allow_trend_longs": False}),

        # ── Ablation: remove geometric sizing ──
        StrategyConfig("ABLATION_no_geo", **{**compiled, "geometric_sizing": False}),

        # ── Ablation: remove trailing stops ──
        StrategyConfig("ABLATION_no_trail", **{**compiled, "trailing_enabled": False}),

        # ── Stress test: higher skim (15%) with 18h ──
        StrategyConfig("STRESS_skim15", **{**compiled, "profit_skim_pct": 0.15}),

        # ── Stress test: 24h timeout (does more time help more?) ──
        StrategyConfig("STRESS_24h", **{**compiled, "scalper_timeout_override": 288}),

        # ── Stress test: longterm fund also gets 18h timeout ──
        StrategyConfig("STRESS_lt_18h", **{**compiled, "longterm_timeout_override": 216}),
    ]


def get_round6_strategies() -> list[StrategyConfig]:
    """Round 6: Capital Management + Profit-Taking Experiments.

    Tests: $200 starting capital, profit extraction modes, signal
    selectivity spectrum, optimal money-off-the-table percentages.
    """
    # S21 base with $200 capital
    base_200 = dict(
        scalper_capital=200.0, longterm_capital=200.0,
        scalper_leverage=10, longterm_leverage=5,
        scalper_tp_pct=4.0, scalper_sl_pct=2.0,
        longterm_tp_pct=10.0, longterm_sl_pct=5.0,
        trailing_enabled=True,
        scalper_trail_trigger_pct=3.5, scalper_trail_distance_pct=0.5,
        longterm_trail_trigger_pct=10.0, longterm_trail_distance_pct=2.0,
        confidence_leverage=True,
        strong_leverage_mult=1.5, weak_leverage_mult=0.5,
        strong_size_pct=0.7, weak_size_pct=0.3,
        session_gating=True, skip_dead_zone=True, offpeak_size_mult=0.6,
        regime_leverage=True, choppy_lev_mult=0.5,
        vol_scaling=True, vol_target_pct=0.025,
        fee_rate_override=0.0002,
        asymmetric_beta=True, short_tp_sl_mult=1.30,
        geometric_sizing=True, geometric_base_capital=200.0, geometric_cap=2.5,
        choppy_skip=True,
        profit_ratchet=True, profit_ratchet_pct=0.15,
    )

    # S28 trend longs base at $200
    trend_200 = {**base_200, "regime_allow_trend_longs": True}

    # Sniper base at $200
    sniper_200 = {**base_200,
        "sniper_mode": True,
        "sniper_min_confidence": 0.70,
        "sniper_min_signal": "STRONG",
        "sniper_late_entry_pct": 2.0,
        "sniper_late_action": "skip",
    }

    return [
        # ── BASELINES AT $200 ──
        StrategyConfig(name="S50_BASE_200", description="S21 at $200, pure compound",
                       **base_200),

        StrategyConfig(name="S51_TREND_200", description="S28 trend longs at $200, pure compound",
                       **trend_200),

        StrategyConfig(name="S52_SNIPER_200", description="S33 sniper at $200, pure compound",
                       **sniper_200),

        # ── PROFIT-TAKING: FULL RESET ──
        # The old 60/40: extract ALL excess after every win, 60% to vault
        StrategyConfig(name="S53_FULL_RESET", description="S28 $200 + full reset (extract all excess, 60% vault)",
                       **{**trend_200,
                          "profit_take_mode": "full_reset",
                          "profit_vault_pct": 0.60}),

        # ── PROFIT-TAKING: SKIM LADDER ──
        # After each win, extract X% of that win's profit
        StrategyConfig(name="S54_SKIM_10", description="S28 $200 + skim 10% of each win",
                       **{**trend_200,
                          "profit_take_mode": "skim",
                          "profit_skim_pct": 0.10,
                          "profit_vault_pct": 0.60}),

        StrategyConfig(name="S55_SKIM_20", description="S28 $200 + skim 20% of each win",
                       **{**trend_200,
                          "profit_take_mode": "skim",
                          "profit_skim_pct": 0.20,
                          "profit_vault_pct": 0.60}),

        StrategyConfig(name="S56_SKIM_30", description="S28 $200 + skim 30% of each win",
                       **{**trend_200,
                          "profit_take_mode": "skim",
                          "profit_skim_pct": 0.30,
                          "profit_vault_pct": 0.60}),

        StrategyConfig(name="S57_SKIM_50", description="S28 $200 + skim 50% of each win",
                       **{**trend_200,
                          "profit_take_mode": "skim",
                          "profit_skim_pct": 0.50,
                          "profit_vault_pct": 0.60}),

        # ── PROFIT-TAKING: THRESHOLD SKIM ──
        # Only extract when capital exceeds a multiple of base
        StrategyConfig(name="S58_THRESH_1_5x", description="S28 $200 + extract 30% when >1.5x base ($300)",
                       **{**trend_200,
                          "profit_take_mode": "threshold_skim",
                          "profit_threshold_mult": 1.5,
                          "profit_threshold_skim_pct": 0.30,
                          "profit_vault_pct": 0.60}),

        StrategyConfig(name="S59_THRESH_2x", description="S28 $200 + extract 30% when >2x base ($400)",
                       **{**trend_200,
                          "profit_take_mode": "threshold_skim",
                          "profit_threshold_mult": 2.0,
                          "profit_threshold_skim_pct": 0.30,
                          "profit_vault_pct": 0.60}),

        # ── PROFIT-TAKING: RATCHET ──
        # When capital doubles, lock in 50% of gains as new floor, extract rest
        StrategyConfig(name="S60_RATCHET_2x", description="S28 $200 + ratchet: double→lock 50%, extract rest",
                       **{**trend_200,
                          "profit_take_mode": "ratchet",
                          "profit_ratchet_mult": 2.0,
                          "profit_ratchet_lock_pct": 0.50,
                          "profit_vault_pct": 0.60}),

        StrategyConfig(name="S61_RATCHET_1_5x", description="S28 $200 + ratchet: 1.5x→lock 50%, extract rest",
                       **{**trend_200,
                          "profit_take_mode": "ratchet",
                          "profit_ratchet_mult": 1.5,
                          "profit_ratchet_lock_pct": 0.50,
                          "profit_vault_pct": 0.60}),

        # ── SIGNAL SELECTIVITY SPECTRUM ──
        # Question: is sniper (few high-quality) or volume (many okay trades) better at $200?

        # Volume approach: take ALL signals (lower conviction included), size by strength
        StrategyConfig(name="S62_VOLUME", description="S28 $200 + all signals, size by conviction (no sniper filter)",
                       **{**trend_200,
                          "strong_size_pct": 0.70,  # STRONG gets 70%
                          "weak_size_pct": 0.30}),  # weak gets 30% — this IS the baseline but making explicit

        # Conviction-heavy: take all signals but STRONG gets 2x leverage mult
        StrategyConfig(name="S63_CONV_HEAVY", description="S28 $200 + STRONG gets 2x leverage, weak gets 0.3x",
                       **{**trend_200,
                          "strong_leverage_mult": 2.0,
                          "weak_leverage_mult": 0.3}),

        # Sniper + best profit-taking (we'll see which wins)
        StrategyConfig(name="S64_SNIPER_SKIM_20", description="Sniper $200 + skim 20%",
                       **{**sniper_200,
                          "profit_take_mode": "skim",
                          "profit_skim_pct": 0.20,
                          "profit_vault_pct": 0.60}),

        # ── HYBRID: BEST OF R4 + BEST PROFIT-TAKING ──
        # Trend longs + sniper + skim (if both prove valuable)
        StrategyConfig(name="S65_TREND_SNIPER_SKIM", description="Sniper + trend longs $200 + skim 20%",
                       **{**sniper_200,
                          "regime_allow_trend_longs": True,
                          "profit_take_mode": "skim",
                          "profit_skim_pct": 0.20,
                          "profit_vault_pct": 0.60}),
    ]


def get_round5_strategies() -> list[StrategyConfig]:
    """Round 5: Leverage Experiments — Testing risk scaling on high-conviction trades.

    Base: S33 sniper (75% WR) and S28 trend longs (best combined PnL).
    Variable: leverage, TP/SL ratios, confidence-leverage multipliers.
    """
    # S21 base (proven R3 winner) — all R4 strategies build on this
    s21_base = dict(
        scalper_leverage=10, longterm_leverage=5,
        scalper_tp_pct=4.0, scalper_sl_pct=2.0,
        longterm_tp_pct=10.0, longterm_sl_pct=5.0,
        trailing_enabled=True,
        scalper_trail_trigger_pct=3.5, scalper_trail_distance_pct=0.5,
        longterm_trail_trigger_pct=10.0, longterm_trail_distance_pct=2.0,
        confidence_leverage=True,
        strong_leverage_mult=1.5, weak_leverage_mult=0.5,
        strong_size_pct=0.7, weak_size_pct=0.3,
        session_gating=True, skip_dead_zone=True, offpeak_size_mult=0.6,
        regime_leverage=True, choppy_lev_mult=0.5,
        vol_scaling=True, vol_target_pct=0.025,
        fee_rate_override=0.0002,
        asymmetric_beta=True, short_tp_sl_mult=1.30,
        geometric_sizing=True, geometric_base_capital=50.0, geometric_cap=2.5,
        choppy_skip=True,
        profit_ratchet=True, profit_ratchet_pct=0.15,
    )

    # Sniper base: S33 settings (STRONG only, skip late entries)
    sniper_base = {**s21_base,
        "sniper_mode": True,
        "sniper_min_confidence": 0.70,
        "sniper_min_signal": "STRONG",
        "sniper_late_entry_pct": 2.0,
        "sniper_late_action": "skip",
    }

    # Trend longs base: S28 settings (best combined PnL)
    trend_base = {**s21_base,
        "regime_allow_trend_longs": True,
    }

    return [
        # ── Baselines for comparison ──
        StrategyConfig(name="S21_BASELINE", description="R3 winner baseline (10x / 1.5x strong)",
                       **s21_base),

        StrategyConfig(name="S33_SNIPER_10x", description="Sniper STRONG @ 10x (R4 baseline)",
                       **sniper_base),

        StrategyConfig(name="S28_TREND_10x", description="Trend longs @ 10x (R4 baseline)",
                       **trend_base),

        # ── SNIPER LEVERAGE LADDER ──
        # At 75% WR, 4% TP / 2% SL: E[V] = 0.75*4% - 0.25*2% = 2.5% per trade * leverage
        # Liquidation floor: at Xx lev, liq at ~(1/X * 0.975). 2% SL should protect up to ~40x

        StrategyConfig(name="S37_SNIPER_15x", description="Sniper STRONG @ 15x base (22.5x effective)",
                       **{**sniper_base, "scalper_leverage": 15}),

        StrategyConfig(name="S38_SNIPER_20x", description="Sniper STRONG @ 20x base (30x effective)",
                       **{**sniper_base, "scalper_leverage": 20}),

        StrategyConfig(name="S39_SNIPER_25x", description="Sniper STRONG @ 25x base (37.5x effective)",
                       **{**sniper_base, "scalper_leverage": 25}),

        StrategyConfig(name="S40_SNIPER_30x", description="Sniper STRONG @ 30x base (45x effective - danger zone)",
                       **{**sniper_base, "scalper_leverage": 30}),

        # ── SNIPER LEVERAGE + TIGHTER SL ──
        # Higher leverage demands tighter risk control
        StrategyConfig(name="S41_SNIPER_20x_TIGHT", description="Sniper 20x + tight SL 1.5% (safer)",
                       **{**sniper_base, "scalper_leverage": 20,
                          "scalper_sl_pct": 1.5, "scalper_tp_pct": 4.0}),

        StrategyConfig(name="S42_SNIPER_25x_TIGHT", description="Sniper 25x + tight SL 1.2%",
                       **{**sniper_base, "scalper_leverage": 25,
                          "scalper_sl_pct": 1.2, "scalper_tp_pct": 3.5}),

        # ── SNIPER LEVERAGE + WIDER TP ──
        # With 75% WR, let winners run further
        StrategyConfig(name="S43_SNIPER_20x_WIDE", description="Sniper 20x + wide TP 6% / SL 2%",
                       **{**sniper_base, "scalper_leverage": 20,
                          "scalper_tp_pct": 6.0, "scalper_sl_pct": 2.0}),

        StrategyConfig(name="S44_SNIPER_20x_ASYM", description="Sniper 20x + asymmetric TP 5% / SL 1.5% (R:R 3.3:1)",
                       **{**sniper_base, "scalper_leverage": 20,
                          "scalper_tp_pct": 5.0, "scalper_sl_pct": 1.5}),

        # ── TREND LONGS LEVERAGE LADDER ──
        # S28 had best combined PnL at 10x. How does it scale?
        StrategyConfig(name="S45_TREND_15x", description="Trend longs @ 15x base",
                       **{**trend_base, "scalper_leverage": 15}),

        StrategyConfig(name="S46_TREND_20x", description="Trend longs @ 20x base",
                       **{**trend_base, "scalper_leverage": 20}),

        # ── HYBRID: SNIPER + TREND LONGS ──
        # Best of both: high conviction + directional unlocking
        StrategyConfig(name="S47_SNIPER_TREND_15x", description="Sniper + trend longs @ 15x",
                       **{**sniper_base, "regime_allow_trend_longs": True,
                          "scalper_leverage": 15}),

        StrategyConfig(name="S48_SNIPER_TREND_20x", description="Sniper + trend longs @ 20x",
                       **{**sniper_base, "regime_allow_trend_longs": True,
                          "scalper_leverage": 20}),
    ]


def get_round4_strategies() -> list[StrategyConfig]:
    """Round 4: Directional Regime + Fakeout Detection strategies."""
    # Start from S21 base (proven winner from R3)
    s21_base = dict(
        scalper_leverage=10, longterm_leverage=5,
        scalper_tp_pct=4.0, scalper_sl_pct=2.0,
        longterm_tp_pct=10.0, longterm_sl_pct=5.0,
        trailing_enabled=True,
        scalper_trail_trigger_pct=3.5, scalper_trail_distance_pct=0.5,
        longterm_trail_trigger_pct=10.0, longterm_trail_distance_pct=2.0,
        confidence_leverage=True,
        strong_leverage_mult=1.5, weak_leverage_mult=0.5,
        strong_size_pct=0.7, weak_size_pct=0.3,
        session_gating=True, skip_dead_zone=True, offpeak_size_mult=0.6,
        regime_leverage=True, choppy_lev_mult=0.5,
        vol_scaling=True, vol_target_pct=0.025,
        fee_rate_override=0.0002,
        asymmetric_beta=True, short_tp_sl_mult=1.30,
        geometric_sizing=True, geometric_base_capital=50.0, geometric_cap=2.5,
        choppy_skip=True,
        profit_ratchet=True, profit_ratchet_pct=0.15,
    )

    return [
        # S21 baseline for comparison
        StrategyConfig(name="S21_BASELINE", description="R3 winner (no R4 features)",
                       **s21_base),

        # R4-A: Allow with-trend shorts in downtrends only
        StrategyConfig(name="S27_TREND_SHORTS", description="S21 + allow BEAR shorts in downtrends",
                       **{**s21_base, "regime_allow_trend_shorts": True}),

        # R4-B: Allow with-trend longs in uptrends only
        StrategyConfig(name="S28_TREND_LONGS", description="S21 + allow BULL longs in uptrends",
                       **{**s21_base, "regime_allow_trend_longs": True}),

        # R4-C: Both directions unlocked (with trend only)
        StrategyConfig(name="S29_TREND_BOTH", description="S21 + both directional unlocks",
                       **{**s21_base,
                          "regime_allow_trend_shorts": True,
                          "regime_allow_trend_longs": True}),

        # R4-D: Fakeout detector alone
        StrategyConfig(name="S30_FAKEOUT", description="S21 + fakeout detection",
                       **{**s21_base, "fakeout_detector": True}),

        # R4-E: Trend shorts + fakeout (the full thesis)
        StrategyConfig(name="S31_TREND_FAKEOUT", description="S21 + trend shorts + fakeout",
                       **{**s21_base,
                          "regime_allow_trend_shorts": True,
                          "regime_allow_trend_longs": True,
                          "fakeout_detector": True}),

        # R4-F: Everything from R3 + R4
        StrategyConfig(name="S32_ALL_R4", description="S21 + all R3 + all R4",
                       **{**s21_base,
                          "post_chop_caution": True,
                          "halving_cycle_bias": True,
                          "vol_regime_tpsl": True,
                          "regime_allow_trend_shorts": True,
                          "regime_allow_trend_longs": True,
                          "fakeout_detector": True}),

        # ── Sniper Mode Variants ──

        # R4-G: Sniper STRONG only, skip late entries
        StrategyConfig(name="S33_SNIPER_STRONG", description="One STRONG trade/day, skip if move happened",
                       **{**s21_base,
                          "sniper_mode": True,
                          "sniper_min_confidence": 0.70,
                          "sniper_min_signal": "STRONG",
                          "sniper_late_entry_pct": 2.0,
                          "sniper_late_action": "skip"}),

        # R4-H: Sniper STRONG + fade late entries
        StrategyConfig(name="S34_SNIPER_FADE", description="One STRONG trade/day, fade if move happened",
                       **{**s21_base,
                          "sniper_mode": True,
                          "sniper_min_confidence": 0.70,
                          "sniper_min_signal": "STRONG",
                          "sniper_late_entry_pct": 2.0,
                          "sniper_late_action": "fade"}),

        # R4-I: Sniper ANY signal but high confidence, skip late
        StrategyConfig(name="S35_SNIPER_CONF", description="One high-conf trade/day (any signal), skip late",
                       **{**s21_base,
                          "sniper_mode": True,
                          "sniper_min_confidence": 0.75,
                          "sniper_min_signal": "ANY",
                          "sniper_late_entry_pct": 2.0,
                          "sniper_late_action": "skip"}),

        # R4-J: Sniper + trend longs + fakeout (the full thesis)
        StrategyConfig(name="S36_SNIPER_FULL", description="Sniper + trend longs + fakeout",
                       **{**s21_base,
                          "sniper_mode": True,
                          "sniper_min_confidence": 0.70,
                          "sniper_min_signal": "STRONG",
                          "sniper_late_entry_pct": 2.0,
                          "sniper_late_action": "fade",
                          "regime_allow_trend_longs": True,
                          "fakeout_detector": True}),
    ]


# ── R14: Capital Sweep — Fee Drag vs Starting Capital ─────────────────────────

def get_capital_sweep_strategies() -> list[StrategyConfig]:
    """R14: Capital Sweep — test CHAMPION_NOTRAIL at different starting capitals.

    All fees are proportional (no fixed minimums in the simulator), but geometric
    sizing, skim extraction thresholds, and compounding dynamics may create
    nonlinear effects at small capital levels. Also tests maker vs taker fee impact.

    Capital levels: $25, $50, $75, $100, $150, $200, $300, $500
    Each capital level also sets geometric_base_capital to match.

    Additionally tests taker-fee variants (0.05% vs 0.02% maker) at $50 and $200
    to quantify the fee advantage of post-only orders.
    """
    # CHAMPION_NOTRAIL base params (everything except capital)
    champion_params = dict(
        scalper_leverage=10, longterm_leverage=5,
        scalper_tp_pct=4.0, scalper_sl_pct=2.0,
        longterm_tp_pct=10.0, longterm_sl_pct=5.0,
        trailing_enabled=False,
        scalper_trail_trigger_pct=3.5, scalper_trail_distance_pct=0.5,
        longterm_trail_trigger_pct=10.0, longterm_trail_distance_pct=2.0,
        confidence_leverage=True,
        strong_leverage_mult=1.5, weak_leverage_mult=0.5,
        strong_size_pct=0.7, weak_size_pct=0.3,
        session_gating=True, skip_dead_zone=True, offpeak_size_mult=0.6,
        regime_leverage=True, choppy_lev_mult=0.5,
        vol_scaling=True, vol_target_pct=0.025,
        fee_rate_override=0.0002,  # Maker fee (Drift post-only)
        asymmetric_beta=True, short_tp_sl_mult=1.30,
        geometric_sizing=True, geometric_cap=2.5,
        choppy_skip=True,
        profit_ratchet=True, profit_ratchet_pct=0.15,
        regime_allow_trend_longs=True,
        profit_take_mode="skim",
        profit_skim_pct=0.10,
        profit_vault_pct=0.60,
        scalper_timeout_override=216,
        confidence_floor=0.60,
        signal_reeval=True,
        signal_reeval_flip_close=True,
        signal_reeval_neutral_close=True,
        signal_reeval_min_candles=72,
    )

    strategies = []

    # ── Capital ladder (maker fees, 0.02%) — full range including high caps ──
    for cap in [25, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000]:
        strategies.append(StrategyConfig(
            name=f"CAP_{cap}_MAKER",
            description=f"CHAMPION_NOTRAIL @ ${cap}/fund, maker fees (0.02%)",
            scalper_capital=float(cap), longterm_capital=float(cap),
            geometric_base_capital=float(cap),
            **champion_params,
        ))

    # ── Taker fee variants (0.05%) at key capital levels ──
    for cap in [50, 100, 200]:
        strategies.append(StrategyConfig(
            name=f"CAP_{cap}_TAKER",
            description=f"CHAMPION_NOTRAIL @ ${cap}/fund, taker fees (0.05%)",
            scalper_capital=float(cap), longterm_capital=float(cap),
            geometric_base_capital=float(cap),
            **{**champion_params, "fee_rate_override": 0.0005},
        ))

    # ── No-skim variants at $50 and $200 to isolate skim impact at small cap ──
    for cap in [50, 200]:
        strategies.append(StrategyConfig(
            name=f"CAP_{cap}_NOSKIM",
            description=f"CHAMPION_NOTRAIL @ ${cap}/fund, NO skim (pure compound)",
            scalper_capital=float(cap), longterm_capital=float(cap),
            geometric_base_capital=float(cap),
            **{**champion_params, "profit_take_mode": "none"},
        ))

    return strategies


def get_range_mode_strategies() -> list[StrategyConfig]:
    """R15: Range Mode + Longterm Downtrend Guard.

    Tests the new choppy-market range-bound trading strategy for the scalper
    and the strengthened downtrend filter for the longterm bot.

    Compares:
    1. S21_BASELINE — current live config (choppy_skip=True, no range mode)
    2. RANGE_MODE — choppy_skip + range mode boundary entries for scalper
    3. LT_DT_GUARD — S21 + longterm downtrend guard (threshold 0.70 + 2 indicators)
    4. RANGE_PLUS_GUARD — both range mode + longterm guard (full upgrade)
    5. RANGE_TIGHT — range mode with tighter entry zone (0.15 instead of 0.20)
    6. RANGE_WIDE_TP — range mode with 40% TP target (wider take-profit)
    """
    # S21 CHAMPION_NOTRAIL base at $50/fund (current live capital)
    s21_base = dict(
        scalper_capital=50.0, longterm_capital=50.0,
        scalper_leverage=10, longterm_leverage=5,
        scalper_tp_pct=4.0, scalper_sl_pct=2.0,
        longterm_tp_pct=10.0, longterm_sl_pct=5.0,
        trailing_enabled=False,
        scalper_trail_trigger_pct=3.5, scalper_trail_distance_pct=0.5,
        longterm_trail_trigger_pct=10.0, longterm_trail_distance_pct=2.0,
        confidence_leverage=True,
        strong_leverage_mult=1.5, weak_leverage_mult=0.5,
        strong_size_pct=0.7, weak_size_pct=0.3,
        session_gating=True, skip_dead_zone=True, offpeak_size_mult=0.6,
        regime_leverage=True, choppy_lev_mult=0.5,
        vol_scaling=True, vol_target_pct=0.025,
        fee_rate_override=0.0002,
        asymmetric_beta=True, short_tp_sl_mult=1.30,
        geometric_sizing=True, geometric_base_capital=50.0, geometric_cap=2.5,
        choppy_skip=True,
        profit_ratchet=True, profit_ratchet_pct=0.15,
        regime_allow_trend_longs=True,
        profit_take_mode="skim",
        profit_skim_pct=0.10,
        profit_vault_pct=0.60,
        scalper_timeout_override=216,
        confidence_floor=0.60,
        signal_reeval=True,
        signal_reeval_flip_close=True,
        signal_reeval_neutral_close=True,
        signal_reeval_min_candles=72,
    )

    # Range mode params
    range_params = dict(
        range_mode=True,
        range_entry_zone=0.20,
        range_boundary_buffer_pct=1.5,
        range_max_sl_pct=3.0,
        range_tp_target_pct=0.30,
        range_capital_mult=0.50,
        range_proximity_boost_inner=1.3,
        range_proximity_boost_mid=1.15,
        range_inner_zone=0.10,
        range_mid_zone=0.15,
        range_timeout_candles=144,  # 12h
    )

    # Longterm downtrend guard params
    lt_guard_params = dict(
        longterm_downtrend_threshold=0.70,
        longterm_min_agreeing=2,
    )

    return [
        # 1. Current live config — no range mode, no downtrend guard
        StrategyConfig("S21_BASELINE", description="S21 live config (choppy_skip only)",
                       **s21_base),

        # 2. Range mode ON for scalper
        StrategyConfig("RANGE_MODE", description="S21 + range mode boundary entries",
                       **{**s21_base, **range_params}),

        # 3. Longterm downtrend guard only
        StrategyConfig("LT_DT_GUARD", description="S21 + longterm downtrend guard (0.70 + 2 ind)",
                       **{**s21_base, **lt_guard_params}),

        # 4. Both range mode + longterm guard (full upgrade)
        StrategyConfig("RANGE_PLUS_GUARD", description="S21 + range mode + longterm guard",
                       **{**s21_base, **range_params, **lt_guard_params}),

        # 5. Range mode with tighter entry zone (0.15)
        StrategyConfig("RANGE_TIGHT", description="Range mode with 0.15 entry zone",
                       **{**s21_base, **range_params, "range_entry_zone": 0.15}),

        # 6. Range mode with wider TP (40% into range)
        StrategyConfig("RANGE_WIDE_TP", description="Range mode with 40% TP target",
                       **{**s21_base, **range_params, "range_tp_target_pct": 0.40}),
    ]


# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Realistic Simulator — Strategy Laboratory")
    parser.add_argument("--mode", choices=["scalper", "longterm", "both", "compare",
                                            "strategies", "strategies2", "strategies3",
                                            "strategies4", "strategies5", "strategies6",
                                            "strategies7", "compiled",
                                            "longterm9", "explore10", "reeval11",
                                            "scanner12", "final", "levcap13",
                                            "capsweep14", "range15"],
                        default="strategies3")
    parser.add_argument("--no-gates", action="store_true")
    parser.add_argument("--no-profit-reset", action="store_true")
    parser.add_argument("--no-max-loss-cap", action="store_true")
    parser.add_argument("--leverage", type=int, default=None)
    parser.add_argument("--slippage-mult", type=float, default=1.0)
    parser.add_argument("--mev-bps", type=float, default=None)
    args = parser.parse_args()

    print("Loading cached data...")
    cache = load_all()

    print("Loading 5-min candles...")
    try:
        candles_5m = load_5m("klines_5m_sol")
        print(f"  {len(candles_5m):,} SOL 5m candles loaded")
    except FileNotFoundError:
        print("ERROR: 5-min candle cache not found. Run:")
        print("  venv/bin/python -m backtester.intraday_cache")
        return

    if args.mode in ("strategies", "strategies2", "strategies3", "strategies4", "strategies5", "strategies6", "strategies7", "compiled", "longterm9", "explore10", "reeval11", "scanner12", "final", "levcap13", "capsweep14", "range15"):
        if args.mode == "range15":
            strategies = get_range_mode_strategies()
            matrix_file = "strategy_matrix_r15_range.json"
        elif args.mode == "capsweep14":
            strategies = get_capital_sweep_strategies()
            matrix_file = "strategy_matrix_r14_capsweep.json"
        elif args.mode == "levcap13":
            strategies = get_leverage_cap_strategies()
            matrix_file = "strategy_matrix_r13_levcap.json"
        elif args.mode == "final":
            strategies = get_final_strategies()
            matrix_file = "strategy_matrix_final.json"
        elif args.mode == "scanner12":
            strategies = get_round12_strategies()
            matrix_file = "strategy_matrix_r12_scanner.json"
        elif args.mode == "reeval11":
            strategies = get_round11_strategies()
            matrix_file = "strategy_matrix_r11_reeval.json"
        elif args.mode == "longterm9":
            strategies = get_round9_strategies()
            matrix_file = "strategy_matrix_r9_longterm.json"
        elif args.mode == "explore10":
            strategies = get_round10_strategies()
            matrix_file = "strategy_matrix_r10_explore.json"
        elif args.mode == "compiled":
            strategies = get_compiled_strategies()
            matrix_file = "strategy_matrix_compiled.json"
        elif args.mode == "strategies7":
            strategies = get_round7_strategies()
            matrix_file = "strategy_matrix_r7.json"
        elif args.mode == "strategies6":
            strategies = get_round6_strategies()
            matrix_file = "strategy_matrix_r6.json"
        elif args.mode == "strategies5":
            strategies = get_round5_strategies()
            matrix_file = "strategy_matrix_r5.json"
        elif args.mode == "strategies4":
            strategies = get_round4_strategies()
            matrix_file = "strategy_matrix_r4.json"
        elif args.mode == "strategies3":
            strategies = get_round3_strategies()
            matrix_file = "strategy_matrix_r3.json"
        elif args.mode == "strategies2":
            strategies = get_round2_strategies()
            matrix_file = "strategy_matrix_r2.json"
        else:
            strategies = get_all_strategies()
            matrix_file = "strategy_matrix.json"

        all_results = []

        for i, cfg in enumerate(strategies):
            print(f"\n[{i}/{len(strategies)}] Running {cfg.name}...")
            r = run_simulation("both", cache=cache, candles_5m=candles_5m, config=cfg)
            all_results.append(r)
            print_result(r, cfg.name)

        print_strategy_comparison(all_results)

        # Save all results
        out = {}
        for r in all_results:
            out[r.strategy_name] = asdict(r)
        output_path = os.path.join(RESULTS_DIR, matrix_file)
        with open(output_path, "w") as f:
            json.dump(out, f, indent=2, default=str)
        print(f"\nResults saved to {output_path}")

    elif args.mode == "compare":
        # Legacy compare mode
        kwargs = dict(
            cache=cache,
            candles_5m=candles_5m,
            use_gates=not args.no_gates,
            use_profit_reset=not args.no_profit_reset,
            use_max_loss_cap=not args.no_max_loss_cap,
            slippage_mult=args.slippage_mult,
            mev_bps_override=args.mev_bps,
            leverage_override=args.leverage,
        )
        results = {}

        print("\n[Phase A] Baseline — no gates, no profit reset...")
        r = run_simulation("both", use_gates=False, use_profit_reset=False, **{
            k: v for k, v in kwargs.items() if k not in ("use_gates", "use_profit_reset")
        })
        results["A_baseline"] = r
        print_result(r, "Phase A: BASELINE")

        print("\n[Phase B] With gates only...")
        r = run_simulation("both", use_gates=True, use_profit_reset=False, **{
            k: v for k, v in kwargs.items() if k not in ("use_gates", "use_profit_reset")
        })
        results["B_gates"] = r
        print_result(r, "Phase B: WITH GATES")

        print("\n[Phase C] Full new strategy...")
        r = run_simulation("both", **kwargs)
        results["C_full"] = r
        print_result(r, "Phase C: FULL STRATEGY")

        out = {k: asdict(v) for k, v in results.items()}
        output_path = os.path.join(RESULTS_DIR, "realistic_simulation.json")
        with open(output_path, "w") as f:
            json.dump(out, f, indent=2, default=str)
        print(f"\nResults saved to {output_path}")

    else:
        kwargs = dict(
            cache=cache,
            candles_5m=candles_5m,
            use_gates=not args.no_gates,
            use_profit_reset=not args.no_profit_reset,
            use_max_loss_cap=not args.no_max_loss_cap,
            slippage_mult=args.slippage_mult,
            mev_bps_override=args.mev_bps,
            leverage_override=args.leverage,
        )
        r = run_simulation(args.mode, **kwargs)
        print_result(r)

        output_path = os.path.join(RESULTS_DIR, "realistic_simulation.json")
        with open(output_path, "w") as f:
            json.dump(asdict(r), f, indent=2, default=str)
        print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
