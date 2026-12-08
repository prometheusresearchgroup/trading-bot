"""
Regime Ablation Test — Weight Sensitivity by Market Regime
==========================================================
Tests regime-specific weight adjustments for sentiment_grok and rangefinder
to resolve contradictions about their effectiveness across regimes.

Configurations tested:
  A) BASELINE:      Current weights (sentiment_grok=1.0x, rangefinder=1.0x everywhere)
  B) SUPPRESS_DOWN: sentiment_grok weight * 0.5 in trending_down regime
  C) BOOST_RANGE:   rangefinder weight * 1.4/1.2 = effective 1.167x in trending_up regime
  D) COMBINED:      Both B + C together

Method: Monkey-patches compose_score inside realistic_simulator to apply per-regime
weight multipliers before score computation. This avoids modifying the simulator code
while testing regime-specific weight sensitivity.

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -m backtester.regime_ablation
"""

import os
import sys
import json
import math
import copy
import statistics
import threading
from datetime import date, timedelta, datetime, timezone
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtester.data_cache import load_all, build_close_map, build_high_map, build_low_map
from backtester.historical_indicators import compute_all_historical
from backtester.backtest_engine import compose_score as original_compose_score
from backtester.regime_backtest import classify_regime_for_date
from backtester.intraday_cache import load_5m
from backtester.realistic_simulator import (
    StrategyConfig, BotState, Position, SimResult,
    BACKTEST_START, BACKTEST_END, SCALPER_BASE_CAPITAL, LONGTERM_BASE_CAPITAL,
    FEE_RATE, BASE_SLIPPAGE_BPS, MEV_TAX_BPS,
    STRONG_BUY, BUY, SELL, STRONG_SELL,
    classify_signal, get_session, daily_loss_limit,
    calc_fees, calc_slippage, calc_funding,
    _close_position, _process_open_position,
    print_result,
)
from engine.weights import load_strategy, normalize_weights, ALL_INDICATORS

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


# ── Regime-Aware Weight Adjustment ──────────────────────────────────────────

class RegimeWeightContext:
    """Thread-local-like context for tracking current regime during simulation."""
    def __init__(self):
        self.current_regime = "unknown"
        self.weight_multipliers = {}  # {regime: {indicator: multiplier}}

    def set_multipliers(self, multipliers: dict):
        """Set per-regime weight multipliers.
        Format: {"trending_down": {"sentiment_grok": 0.5}, "trending_up": {"rangefinder": 1.167}}
        """
        self.weight_multipliers = multipliers

    def get_adjusted_weights(self, original_weights: dict) -> dict:
        """Return weights adjusted by current regime multipliers."""
        regime = self.current_regime
        if regime not in self.weight_multipliers:
            return original_weights

        adjusted = dict(original_weights)
        for indicator, mult in self.weight_multipliers[regime].items():
            if indicator in adjusted:
                adjusted[indicator] = adjusted[indicator] * mult

        # Re-normalize so weights sum to 1.0
        total = sum(adjusted.values())
        if total > 0:
            adjusted = {k: v / total for k, v in adjusted.items()}

        return adjusted


# Global context instance
_ctx = RegimeWeightContext()


def regime_aware_compose_score(indicator_results, strategy, fund):
    """Wrapper around compose_score that applies regime-specific weight adjustments."""
    modified_strategy = copy.deepcopy(strategy)
    modified_strategy["weights"] = _ctx.get_adjusted_weights(strategy.get("weights", {}))
    return original_compose_score(indicator_results, modified_strategy, fund)


# ── Modified Simulation (regime-tracking + weight injection) ────────────────

def run_regime_ablation_sim(
    cache: dict,
    candles_5m: list[dict],
    config: StrategyConfig,
    regime_multipliers: dict = None,
) -> dict:
    """
    Run a simulation identical to realistic_simulator.run_simulation("both", ...)
    but with regime-tracking and per-regime weight adjustment injection.

    Returns a dict with:
      - standard SimResult data
      - regime_trades breakdown for each fund with per-regime P&L, wins, trades
    """
    global _ctx
    if regime_multipliers:
        _ctx.set_multipliers(regime_multipliers)
    else:
        _ctx.set_multipliers({})

    _slippage_bps = BASE_SLIPPAGE_BPS * config.slippage_mult
    _mev_bps = config.mev_bps_override if config.mev_bps_override is not None else MEV_TAX_BPS
    _fee_rate = config.fee_rate_override if config.fee_rate_override is not None else FEE_RATE

    scalper_strategy = load_strategy("scalper")
    longterm_strategy = load_strategy("longterm")

    sol_closes = build_close_map(cache["sol"])
    sol_highs = build_high_map(cache["sol"])
    sol_lows = build_low_map(cache["sol"])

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

    # Initialize bots
    scalper_cap = config.scalper_capital if config.scalper_capital > 0 else SCALPER_BASE_CAPITAL
    longterm_cap = config.longterm_capital if config.longterm_capital > 0 else LONGTERM_BASE_CAPITAL

    bots = {}
    for fund_name, cap in [("scalper", scalper_cap), ("longterm", longterm_cap)]:
        bot = BotState(
            name=fund_name, capital=cap,
            base_capital=cap, peak_capital=cap,
        )
        bot._config = config
        bots[fund_name] = bot

    # Extended tracking: per-regime stats per fund
    regime_stats = {}
    for fund_name in bots:
        regime_stats[fund_name] = {
            "trending_up":   {"trades": 0, "wins": 0, "losses": 0, "pnl": 0.0},
            "trending_down": {"trades": 0, "wins": 0, "losses": 0, "pnl": 0.0},
            "choppy":        {"trades": 0, "wins": 0, "losses": 0, "pnl": 0.0},
            "unknown":       {"trades": 0, "wins": 0, "losses": 0, "pnl": 0.0},
        }

    # Track entry regime for each bot's current position
    entry_regimes = {fn: "unknown" for fn in bots}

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
        _ctx.current_regime = regime  # Set regime for weight adjustment

        for bot in bots.values():
            bot.daily_pnl = 0.0
            bot.daily_profit_strong_only = False
            bot.traded_today = False

        for fund_name, bot in bots.items():
            strategy = scalper_strategy if fund_name == "scalper" else longterm_strategy

            if fund_name == "scalper":
                tp_pct = config.scalper_tp_pct
                sl_pct = config.scalper_sl_pct
                base_lev = config.scalper_leverage
            else:
                tp_pct = config.longterm_tp_pct
                sl_pct = config.longterm_sl_pct
                base_lev = config.longterm_leverage

            if bot.position:
                # Process open position — capture pnl before and after for regime attribution
                capital_before = bot.capital
                trades_before = bot.trades

                if (config.signal_reeval and fund_name == "longterm"
                        and bot.position.entry_idx + config.signal_reeval_min_candles <= candle_start):
                    indicators = compute_all_historical(d, "SOL", cache)
                    comp_score, comp_conf, details = regime_aware_compose_score(indicators, strategy, fund_name)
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
                        exit_price = candles_5m[candle_start]["o"]
                        _close_position(bot, exit_price, candle_start, "reeval_flip", config.use_profit_reset)
                        bot.reeval_exits += 1
                        # Attribute to entry regime
                        if bot.trades > trades_before:
                            pnl_delta = bot.capital - capital_before
                            r = entry_regimes[fund_name]
                            regime_stats[fund_name][r]["trades"] += 1
                            regime_stats[fund_name][r]["pnl"] += pnl_delta
                            if pnl_delta > 0:
                                regime_stats[fund_name][r]["wins"] += 1
                            else:
                                regime_stats[fund_name][r]["losses"] += 1
                        continue
                    elif should_exit and config.signal_reeval_tighten_sl:
                        if pos.direction == "long":
                            new_sl = pos.entry_price * 1.001
                            pos.sl_price = max(pos.sl_price, new_sl)
                        else:
                            new_sl = pos.entry_price * 0.999
                            pos.sl_price = min(pos.sl_price, new_sl)

                capital_before_proc = bot.capital
                trades_before_proc = bot.trades
                _process_open_position(bot, candles_5m, candle_start, candle_end,
                                       config.use_profit_reset, config)
                if bot.trades > trades_before_proc:
                    pnl_delta = bot.capital - capital_before_proc
                    r = entry_regimes[fund_name]
                    regime_stats[fund_name][r]["trades"] += 1
                    regime_stats[fund_name][r]["pnl"] += pnl_delta
                    if pnl_delta > 0:
                        regime_stats[fund_name][r]["wins"] += 1
                    else:
                        regime_stats[fund_name][r]["losses"] += 1
                continue

            # Compute indicator composite with regime-adjusted weights
            indicators = compute_all_historical(d, "SOL", cache)
            comp_score, comp_conf, details = regime_aware_compose_score(indicators, strategy, fund_name)
            signal_label = classify_signal(comp_score)
            total_signals += 1

            if signal_label == "NEUTRAL":
                continue

            direction = "long" if comp_score >= 0.5 else "short"

            # Confidence floor
            if config.confidence_floor > 0 and comp_conf < config.confidence_floor:
                total_blocked += 1
                continue

            # Choppy skip
            if config.choppy_skip and regime == "choppy":
                if not (fund_name == "longterm" and config.longterm_no_choppy_skip):
                    total_blocked += 1
                    continue

            # Profit ratchet
            if config.profit_ratchet and bot.daily_profit_strong_only:
                if signal_label not in ("STRONG_BULL", "STRONG_BEAR"):
                    total_blocked += 1
                    continue

            # Gate system
            if config.use_gates:
                if regime == "trending_down":
                    is_trend_short = direction == "short" and signal_label in ("BEAR", "STRONG_BEAR")
                    is_strong = signal_label in ("STRONG_BULL", "STRONG_BEAR")
                    if not is_strong and not (config.regime_allow_trend_shorts and is_trend_short):
                        bot.gate_blocks["regime_filter"] += 1
                        total_blocked += 1
                        continue
                elif regime == "trending_up":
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

                # Cooldown
                if fund_name == "longterm" and config.longterm_cooldown_hours > 0:
                    cooldown_candles = config.longterm_cooldown_hours * 12
                else:
                    cooldown_candles = (4 if fund_name == "scalper" else 8) * 12
                if (bot.last_loss_direction == direction and
                        candle_start - bot.last_loss_candle_idx < cooldown_candles):
                    bot.gate_blocks["cooldown"] += 1
                    total_blocked += 1
                    continue

                # Exhaustion gate
                if candle_start >= 144:
                    price_now = candles_5m[candle_start]["c"]
                    price_12h = candles_5m[candle_start - 144]["c"]
                    price_4h = candles_5m[candle_start - 48]["c"]
                    pct_12h = abs((price_now - price_12h) / price_12h * 100) if price_12h else 0
                    pct_4h = abs((price_now - price_4h) / price_4h * 100) if price_4h else 0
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

            # Dynamic leverage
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
            leverage = max(1, min(leverage, 30))

            # Position sizing
            entry_candle = candle_start + 1
            if entry_candle > candle_end:
                continue
            entry_price = candles_5m[entry_candle]["o"]

            if signal_label in ("STRONG_BULL", "STRONG_BEAR"):
                size_pct = config.strong_size_pct
            else:
                size_pct = config.weak_size_pct

            # Geometric sizing
            if config.geometric_sizing and bot.capital > config.geometric_base_capital:
                geo_mult = bot.capital / config.geometric_base_capital
                geo_mult = min(geo_mult, config.geometric_cap)
                size_pct *= geo_mult  # Apply as sizing multiplier, not capital_available

            capital_available = bot.capital * size_pct

            # Max loss cap
            if config.use_max_loss_cap:
                max_loss_usd = bot.base_capital * 0.30  # MAX_LOSS_PER_TRADE_PCT
                max_size = max_loss_usd / (leverage * sl_pct / 100) if sl_pct > 0 else capital_available
                capital_available = min(capital_available, max_size)

            if capital_available < 2.0:
                continue

            notional = capital_available * leverage

            # Post-chop caution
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

            # Halving cycle bias
            if config.halving_cycle_bias:
                try:
                    halving = date.fromisoformat(config.halving_date_str)
                    months_since = (d.year - halving.year) * 12 + (d.month - halving.month)
                    if 0 <= months_since <= 30:
                        if months_since <= 18 and direction == "short":
                            capital_available *= config.halving_bull_short_mult
                        elif months_since > 18 and direction == "long":
                            capital_available *= config.halving_bear_long_mult
                except Exception:
                    pass

            # Asymmetric beta
            eff_tp_pct = tp_pct
            eff_sl_pct = sl_pct
            if config.asymmetric_beta and direction == "short":
                eff_tp_pct *= config.short_tp_sl_mult
                eff_sl_pct *= config.short_tp_sl_mult

            if direction == "long":
                tp_price = entry_price * (1 + eff_tp_pct / 100)
                sl_price = entry_price * (1 - eff_sl_pct / 100)
                liq_price = entry_price * (1 - 1 / leverage + 0.025)
            else:
                tp_price = entry_price * (1 - eff_tp_pct / 100)
                sl_price = entry_price * (1 + eff_sl_pct / 100)
                liq_price = entry_price * (1 + 1 / leverage - 0.025)

            if fund_name == "scalper":
                timeout_candles = config.scalper_timeout_override or config.scalper_timeout_candles
            else:
                timeout_candles = config.longterm_timeout_override or config.longterm_timeout_candles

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
            )
            bot.traded_today = True
            entry_regimes[fund_name] = regime  # Track entry regime

        # Process new positions on remaining candles
        for fund_name, bot in bots.items():
            if bot.position and bot.position.entry_idx >= candle_start:
                capital_before = bot.capital
                trades_before = bot.trades
                _process_open_position(bot, candles_5m, bot.position.entry_idx + 1,
                                       candle_end, config.use_profit_reset, config)
                if bot.trades > trades_before:
                    pnl_delta = bot.capital - capital_before
                    r = entry_regimes[fund_name]
                    regime_stats[fund_name][r]["trades"] += 1
                    regime_stats[fund_name][r]["pnl"] += pnl_delta
                    if pnl_delta > 0:
                        regime_stats[fund_name][r]["wins"] += 1
                    else:
                        regime_stats[fund_name][r]["losses"] += 1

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
        for fund_name, bot in bots.items():
            if bot.position:
                capital_before = bot.capital
                trades_before = bot.trades
                _close_position(bot, last_price, len(candles_5m) - 1, "timeout",
                                config.use_profit_reset)
                if bot.trades > trades_before:
                    pnl_delta = bot.capital - capital_before
                    r = entry_regimes[fund_name]
                    regime_stats[fund_name][r]["trades"] += 1
                    regime_stats[fund_name][r]["pnl"] += pnl_delta
                    if pnl_delta > 0:
                        regime_stats[fund_name][r]["wins"] += 1
                    else:
                        regime_stats[fund_name][r]["losses"] += 1

    # Compute metrics for each fund
    results = {}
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

        results[fund_name] = {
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
            "regime_trades": regime_stats[fund_name],
            "monthly_pnl": {k: round(v, 2) for k, v in sorted(bot.monthly_pnl.items())},
        }

    combined_pnl = sum(bot.capital - bot.base_capital for bot in bots.values())

    return {
        "scalper": results.get("scalper", {}),
        "longterm": results.get("longterm", {}),
        "combined_pnl": round(combined_pnl, 2),
        "total_signals": total_signals,
        "total_blocked": total_blocked,
        "days_simulated": (BACKTEST_END - BACKTEST_START).days,
    }


# ── Configuration Definitions ──────────────────────────────────────────────

def get_s21_config() -> StrategyConfig:
    """Return the S21 Polished Gem configuration (current live config)."""
    return StrategyConfig(
        name="S21_BASELINE",
        description="Current S21 Polished Gem config — no regime weight changes",
        scalper_leverage=10,
        longterm_leverage=5,
        scalper_tp_pct=4.0,
        scalper_sl_pct=2.0,
        longterm_tp_pct=10.0,
        longterm_sl_pct=5.0,
        confidence_leverage=True,
        strong_leverage_mult=1.5,
        weak_leverage_mult=0.5,
        regime_leverage=True,
        trending_up_lev_mult=1.2,
        trending_down_lev_mult=1.0,
        choppy_lev_mult=0.5,
        choppy_skip=True,
        asymmetric_beta=True,
        short_tp_sl_mult=1.30,
        geometric_sizing=True,
        geometric_base_capital=50.0,
        geometric_cap=2.5,
        confidence_floor=0.60,
        use_gates=True,
        use_max_loss_cap=True,
        strong_size_pct=0.7,
        weak_size_pct=0.3,
        scalper_timeout_candles=216,  # 18h in 5m candles (1080min / 5)
        longterm_timeout_candles=2016,
        post_chop_caution=True,
        post_chop_long_mult=0.70,
        post_chop_short_sl_mult=1.15,
        post_chop_candles=576,
        halving_cycle_bias=True,
        halving_date_str="2024-04-20",
        halving_bear_long_mult=0.87,
        halving_bull_short_mult=0.87,
        # Longterm signal re-evaluation
        signal_reeval=True,
        signal_reeval_flip_close=True,
        signal_reeval_neutral_close=True,
        signal_reeval_min_candles=72,
    )


# ── Comparison Table ───────────────────────────────────────────────────────

def print_regime_breakdown(name: str, result: dict):
    """Print per-regime breakdown for a configuration."""
    print(f"\n  {name}")
    print(f"  {'─' * 78}")

    for fund_name in ["scalper", "longterm"]:
        fund = result.get(fund_name, {})
        if not fund:
            continue
        rt = fund.get("regime_trades", {})
        print(f"    {fund_name.upper()}: ${fund['total_pnl_usd']:+.2f} P&L | "
              f"{fund['trades']} trades | {fund['win_rate']:.1f}% WR | "
              f"{fund['max_drawdown_pct']:.1f}% DD | "
              f"Sharpe {fund['sharpe']:.2f}")

        for regime in ["trending_up", "trending_down", "choppy", "unknown"]:
            rs = rt.get(regime, {})
            trades = rs.get("trades", 0)
            wins = rs.get("wins", 0)
            losses = rs.get("losses", 0)
            pnl = rs.get("pnl", 0.0)
            wr = (wins / trades * 100) if trades > 0 else 0
            print(f"      {regime:<16} {trades:>3} trades  {wins:>3}W/{losses:>3}L  "
                  f"{wr:>5.1f}% WR  ${pnl:>+8.2f} P&L")


def print_comparison_table(configs: list[tuple[str, dict]]):
    """Print a compact comparison table across all configurations."""
    print(f"\n{'=' * 110}")
    print(f"  REGIME ABLATION COMPARISON — {len(configs)} configurations")
    print(f"{'=' * 110}")

    # Header
    print(f"  {'Config':<20} {'Fund':<8} {'P&L':>8} {'Trades':>6} {'WR':>6} "
          f"{'DD':>6} {'Sharpe':>7} {'Up P&L':>8} {'Down P&L':>9} {'Chop P&L':>9}")
    print(f"  {'─' * 105}")

    for name, result in configs:
        for fund_name in ["scalper", "longterm"]:
            fund = result.get(fund_name, {})
            if not fund:
                continue
            rt = fund.get("regime_trades", {})
            up_pnl = rt.get("trending_up", {}).get("pnl", 0)
            down_pnl = rt.get("trending_down", {}).get("pnl", 0)
            chop_pnl = rt.get("choppy", {}).get("pnl", 0)
            print(f"  {name:<20} {fund_name:<8} ${fund['total_pnl_usd']:>+6.0f} "
                  f"{fund['trades']:>6} {fund['win_rate']:>5.1f}% "
                  f"{fund['max_drawdown_pct']:>5.1f}% {fund['sharpe']:>6.2f} "
                  f"${up_pnl:>+7.0f} ${down_pnl:>+8.0f} ${chop_pnl:>+8.0f}")

    # Combined totals
    print(f"\n  {'Config':<20} {'Combined P&L':>12} {'Signals':>8} {'Blocked':>8}")
    print(f"  {'─' * 52}")
    for name, result in configs:
        print(f"  {name:<20} ${result['combined_pnl']:>+10.2f} "
              f"{result['total_signals']:>8} {result['total_blocked']:>8}")


def print_delta_analysis(baseline: dict, configs: list[tuple[str, dict]]):
    """Print difference vs baseline for each configuration."""
    print(f"\n{'=' * 90}")
    print(f"  DELTA vs BASELINE (change from current config)")
    print(f"{'=' * 90}")

    b_scalper = baseline.get("scalper", {})
    b_longterm = baseline.get("longterm", {})

    for name, result in configs:
        if name == "A_BASELINE":
            continue
        print(f"\n  {name}:")
        for fund_name, b_fund in [("scalper", b_scalper), ("longterm", b_longterm)]:
            r_fund = result.get(fund_name, {})
            if not r_fund or not b_fund:
                continue
            pnl_delta = r_fund["total_pnl_usd"] - b_fund["total_pnl_usd"]
            wr_delta = r_fund["win_rate"] - b_fund["win_rate"]
            dd_delta = r_fund["max_drawdown_pct"] - b_fund["max_drawdown_pct"]
            sh_delta = r_fund["sharpe"] - b_fund["sharpe"]

            # Per-regime deltas
            rt_base = b_fund.get("regime_trades", {})
            rt_test = r_fund.get("regime_trades", {})
            regime_deltas = {}
            for regime in ["trending_up", "trending_down", "choppy"]:
                base_pnl = rt_base.get(regime, {}).get("pnl", 0)
                test_pnl = rt_test.get(regime, {}).get("pnl", 0)
                regime_deltas[regime] = test_pnl - base_pnl

            print(f"    {fund_name.upper()}: P&L {pnl_delta:+.2f} | WR {wr_delta:+.1f}% | "
                  f"DD {dd_delta:+.1f}% | Sharpe {sh_delta:+.2f}")
            print(f"      Regime deltas: "
                  f"Up ${regime_deltas['trending_up']:+.2f} | "
                  f"Down ${regime_deltas['trending_down']:+.2f} | "
                  f"Choppy ${regime_deltas['choppy']:+.2f}")


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 80)
    print("  REGIME ABLATION TEST")
    print("  Testing regime-specific weight adjustments for sentiment_grok & rangefinder")
    print("=" * 80)

    print("\nLoading cached data...")
    cache = load_all()

    print("Loading 5-min candles...")
    try:
        candles_5m = load_5m("klines_5m_sol")
        print(f"  {len(candles_5m):,} SOL 5m candles loaded")
    except FileNotFoundError:
        print("ERROR: 5-min candle cache not found. Run:")
        print("  venv/bin/python -m backtester.intraday_cache")
        return

    config = get_s21_config()

    # Define the 4 test configurations
    tests = [
        (
            "A_BASELINE",
            "Current config — no regime weight changes",
            {},  # No weight multipliers
        ),
        (
            "B_SUPPRESS_DOWN",
            "sentiment_grok weight * 0.5 in trending_down",
            {
                "trending_down": {"sentiment_grok": 0.5},
            },
        ),
        (
            "C_BOOST_RANGE",
            "rangefinder weight * 1.4 in trending_up (from implicit 1.2 via lev)",
            {
                "trending_up": {"rangefinder": 1.4},
            },
        ),
        (
            "D_COMBINED",
            "Both B + C: suppress sentiment_grok in down, boost rangefinder in up",
            {
                "trending_down": {"sentiment_grok": 0.5},
                "trending_up": {"rangefinder": 1.4},
            },
        ),
    ]

    all_results = []

    for i, (name, desc, multipliers) in enumerate(tests):
        print(f"\n[{i+1}/{len(tests)}] Running {name}...")
        print(f"  {desc}")
        if multipliers:
            for regime, mods in multipliers.items():
                for ind, mult in mods.items():
                    print(f"    {regime}: {ind} weight * {mult}")

        result = run_regime_ablation_sim(
            cache=cache,
            candles_5m=candles_5m,
            config=config,
            regime_multipliers=multipliers,
        )
        all_results.append((name, result))
        print_regime_breakdown(name, result)

    # Summary tables
    print_comparison_table(all_results)
    print_delta_analysis(all_results[0][1], all_results)

    # Save results
    output = {}
    for name, result in all_results:
        # Remove monthly_pnl and trade_log for cleaner output
        clean = copy.deepcopy(result)
        for fund in ["scalper", "longterm"]:
            if fund in clean:
                clean[fund].pop("monthly_pnl", None)
        output[name] = clean

    output_path = os.path.join(RESULTS_DIR, "regime_ablation_results.json")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")

    # Final recommendation
    print(f"\n{'=' * 80}")
    print("  RECOMMENDATION")
    print(f"{'=' * 80}")

    baseline = all_results[0][1]
    best_name = "A_BASELINE"
    best_combined = baseline["combined_pnl"]

    for name, result in all_results[1:]:
        if result["combined_pnl"] > best_combined:
            best_combined = result["combined_pnl"]
            best_name = name

    if best_name == "A_BASELINE":
        print("  Current config is optimal. No regime weight changes recommended.")
    else:
        delta = best_combined - baseline["combined_pnl"]
        print(f"  WINNER: {best_name} (${delta:+.2f} vs baseline)")
        for name, desc, mults in tests:
            if name == best_name:
                print(f"  Config: {desc}")
                for regime, mods in mults.items():
                    for ind, mult in mods.items():
                        print(f"    {regime}: {ind} weight * {mult}")
    print()


if __name__ == "__main__":
    main()
