"""
Strategy Optimizer — Sweep hedge ratios, leverage, TP/SL, and fee tiers
========================================================================
Three Musketeers design: tests the full parameter space to find the optimal
configuration. Each combination is tested across 100 Monte Carlo runs.

Parameters swept:
  - Hedge ratio: 100/0 (directional), 80/20, 70/30, 60/40, 50/50 (current)
  - Leverage: 5x, 10x, 15x, 20x, 30x
  - TP%: 0.5, 0.7, 0.85, 1.0, 1.5
  - Fee tier: maker (0.02%), taker (0.05%)
  - Signal accuracy: 53.5% (baseline), 55%, 57%, 60% (gated)

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -u -m backtester.strategy_optimizer
"""

import os
import sys
import json
import math
import random
import statistics
from datetime import datetime, timezone
from dataclasses import dataclass
from collections import defaultdict

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Session definitions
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

FUNDING_RATE_8H = 0.0001  # 0.01% per 8h


@dataclass
class StrategyConfig:
    """One parameter combination to test."""
    name: str
    primary_ratio: float    # Fraction in predicted direction (0.5 = hedge, 1.0 = directional)
    hedge_ratio: float      # Fraction as hedge (1 - primary_ratio)
    leverage: int
    tp_pct: float
    sl_pct: float
    fee_rate: float         # Per-trade fee rate
    signal_accuracy: float  # Directional accuracy (0.535 = 53.5%)
    timeout_candles: int    # 5-min candles before timeout
    signal_interval: int    # Candles between signal checks
    position_size: float    # Fraction of capital per trade


def precompute_candle_data(candles: list[dict]) -> dict:
    """Pre-compute hour/weekday/session/vol_gate for all candles."""
    n = len(candles)
    hours = [0] * n
    weekdays = [0] * n
    sessions = [""] * n
    vol_blocked = [False] * n

    # Pre-compute sessions
    for i, c in enumerate(candles):
        dt = datetime.fromtimestamp(c["ts"] / 1000, tz=timezone.utc)
        hours[i] = dt.hour
        weekdays[i] = dt.weekday()
        sessions[i] = get_session(hours[i], weekdays[i])

    # Pre-compute volatility gate (ATR-based)
    # Too quiet (ATR < 0.15% of price) → block
    # Too volatile (1h ATR > 2.5× 24h ATR) → block
    for i in range(288, n):
        price = candles[i]["c"]
        if price <= 0:
            vol_blocked[i] = True
            continue

        # True ranges for last 288 candles
        trs = []
        for j in range(i - 288, i):
            h = candles[j + 1]["h"]
            l = candles[j + 1]["l"]
            pc = candles[j]["c"]
            tr = max(h - l, abs(h - pc), abs(l - pc))
            trs.append(tr)

        atr_short = sum(trs[-12:]) / 12   # 1h
        atr_long = sum(trs) / 288          # 24h
        atr_pct = atr_short / price * 100

        if atr_pct < 0.15 or (atr_short / atr_long if atr_long > 0 else 1) > 2.5:
            vol_blocked[i] = True

    blocked_pct = sum(vol_blocked) / n * 100
    print(f"  Vol gate pre-computed: {blocked_pct:.1f}% of candles blocked")

    return {"hours": hours, "weekdays": weekdays, "sessions": sessions,
            "vol_blocked": vol_blocked}


def simulate_run(candles: list[dict], pre: dict, config: StrategyConfig, seed: int) -> dict:
    """
    Simulate one run with the given strategy configuration.

    The key difference from the old hedge pair:
    - primary_ratio of capital goes in the PREDICTED direction
    - hedge_ratio goes opposite (as insurance)
    - Signal accuracy determines how often the prediction is correct

    When prediction is CORRECT:
      - Primary position wins → gains tp_pct * leverage * primary_ratio
      - Hedge position loses → loses sl_pct * leverage * hedge_ratio (if SL hit)

    When prediction is WRONG:
      - Primary position loses → loses sl_pct * leverage * primary_ratio
      - Hedge position wins → gains tp_pct * leverage * hedge_ratio (if TP hit)
    """
    rng = random.Random(seed)
    sessions = pre["sessions"]
    vol_blocked = pre["vol_blocked"]

    capital = 10000.0  # Standardized starting capital
    peak_capital = capital
    max_drawdown = 0.0
    trades = 0
    wins = 0
    losses = 0
    total_fees = 0.0
    total_funding = 0.0
    pnl_history = []

    last_signal_idx = -config.signal_interval
    in_trade = False
    trade_entry_idx = 0

    n = len(candles)

    for idx in range(288, n):
        candle = candles[idx]
        session = sessions[idx]
        kelly = KELLY_MULT.get(session, 0)

        # Check if current trade resolved
        if in_trade:
            elapsed = idx - trade_entry_idx
            entry_price = trade_entry_price
            high = candle["h"]
            low = candle["l"]
            close_price = candle["c"]

            # Check TP/SL for primary position
            if trade_direction == "long":
                up_move = (high - entry_price) / entry_price * 100
                down_move = (entry_price - low) / entry_price * 100
            else:
                up_move = (entry_price - low) / entry_price * 100
                down_move = (high - entry_price) / entry_price * 100

            tp_hit = up_move >= config.tp_pct
            sl_hit = down_move >= config.sl_pct
            timeout = elapsed >= config.timeout_candles

            if tp_hit or sl_hit or timeout:
                # Calculate PnL
                trade_capital = config.position_size * capital * kelly
                if trade_capital <= 0:
                    in_trade = False
                    continue

                # Fee: entry + exit for all positions
                total_notional = trade_capital * config.leverage
                fee = total_notional * config.fee_rate * 2  # Entry + exit

                # Funding cost
                funding_periods = elapsed / 96  # 8h in 5-min candles
                funding = total_notional * FUNDING_RATE_8H * funding_periods

                if tp_hit:
                    # Primary side wins TP
                    primary_pnl = config.tp_pct / 100 * config.leverage * config.primary_ratio
                    # Hedge side loses SL (or less if TP < SL threshold gap)
                    hedge_pnl = -config.sl_pct / 100 * config.leverage * config.hedge_ratio
                    raw_pnl = (primary_pnl + hedge_pnl) * trade_capital
                    wins += 1
                elif sl_hit:
                    # Primary side loses SL
                    primary_pnl = -config.sl_pct / 100 * config.leverage * config.primary_ratio
                    # Hedge side might gain (but usually not enough for TP)
                    # Conservatively: hedge gains SL amount (price moved SL% in hedge's favor)
                    hedge_pnl = config.sl_pct / 100 * config.leverage * config.hedge_ratio
                    raw_pnl = (primary_pnl + hedge_pnl) * trade_capital
                    losses += 1
                else:  # Timeout
                    # Close at market — small random outcome
                    if trade_direction == "long":
                        move = (close_price - entry_price) / entry_price
                    else:
                        move = (entry_price - close_price) / entry_price
                    primary_pnl = move * config.leverage * config.primary_ratio
                    hedge_pnl = -move * config.leverage * config.hedge_ratio
                    raw_pnl = (primary_pnl + hedge_pnl) * trade_capital
                    if raw_pnl > 0:
                        wins += 1
                    else:
                        losses += 1

                net_pnl = raw_pnl - fee - funding
                capital += net_pnl
                total_fees += fee
                total_funding += funding
                trades += 1
                pnl_history.append(net_pnl)

                in_trade = False

                # Drawdown tracking
                if capital > peak_capital:
                    peak_capital = capital
                dd = (peak_capital - capital) / peak_capital * 100 if peak_capital > 0 else 0
                max_drawdown = max(max_drawdown, dd)

                if capital <= 0:
                    capital = 0
                    break

        # Check for new entry
        # Dynamic signal interval: 3 candles (15 min) during PEAK/LATE_US, 6 (30 min) otherwise
        dynamic_interval = 3 if session in ("PEAK", "LATE_US") else 6
        if (not in_trade
                and kelly > 0
                and not vol_blocked[idx]
                and idx - last_signal_idx >= dynamic_interval):
            last_signal_idx = idx

            # Simulate signal: does the composite correctly predict direction?
            # Use the REAL price movement to determine actual direction,
            # then compare against simulated signal accuracy.
            actual_up = candles[min(idx + config.timeout_candles, n - 1)]["c"] > candle["o"]

            # Signal predicts correctly with probability = signal_accuracy
            signal_correct = rng.random() < config.signal_accuracy
            if signal_correct:
                trade_direction = "long" if actual_up else "short"
            else:
                trade_direction = "short" if actual_up else "long"

            trade_entry_price = candle["o"]
            trade_entry_idx = idx
            in_trade = True

    # Metrics
    total_pnl_pct = (capital - 10000) / 10000 * 100
    win_rate = wins / trades * 100 if trades > 0 else 0

    # Sharpe/Sortino from trade PnLs
    if len(pnl_history) > 1:
        avg_pnl = statistics.mean(pnl_history)
        std_pnl = statistics.stdev(pnl_history)
        sharpe = avg_pnl / std_pnl * math.sqrt(len(pnl_history)) if std_pnl > 0 else 0
        downside = [p for p in pnl_history if p < 0]
        ds_std = statistics.stdev(downside) if len(downside) > 1 else 0.001
        sortino = avg_pnl / ds_std * math.sqrt(len(pnl_history)) if ds_std > 0 else 0
    else:
        sharpe = sortino = 0

    return {
        "total_pnl_pct": round(total_pnl_pct, 2),
        "trades": trades,
        "win_rate": round(win_rate, 1),
        "max_drawdown": round(max_drawdown, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "total_fees": round(total_fees, 2),
        "total_funding": round(total_funding, 2),
        "ending_capital": round(capital, 2),
        "bankrupt": capital <= 0,
    }


def run_sweep(candles: list[dict], n_runs: int = 100) -> list[dict]:
    """Sweep across all parameter combinations."""
    pre = precompute_candle_data(candles)

    # Define parameter grid
    configs = []

    for ratio_name, primary, hedge in [
        ("100/0 directional", 1.0, 0.0),
        ("90/10", 0.9, 0.1),
        ("80/20", 0.8, 0.2),
        ("70/30", 0.7, 0.3),
        ("60/40", 0.6, 0.4),
        ("50/50 hedge", 0.5, 0.5),
    ]:
        for leverage in [5, 10, 15, 20]:
            for tp in [0.5, 0.7, 0.85, 1.0]:
                for fee_name, fee in [("maker_0.02", 0.0002), ("taker_0.05", 0.0005)]:
                    for acc_name, accuracy in [("53.5%", 0.535), ("55%", 0.55), ("57%", 0.57), ("60%", 0.60)]:
                        # SL = 0.7 * TP (maintain R:R > 1)
                        sl = round(tp * 0.7, 3)
                        # Timeout: scale with TP (larger TP needs more time)
                        timeout = int(12 * tp / 0.85)  # ~12 candles for 0.85% TP
                        # Position size: Kelly-inspired, scale with accuracy edge
                        edge = accuracy - 0.5
                        pos_size = min(0.15, max(0.03, edge * 2))

                        name = f"{ratio_name}|{leverage}x|TP{tp}|{fee_name}|acc{acc_name}"
                        configs.append(StrategyConfig(
                            name=name,
                            primary_ratio=primary,
                            hedge_ratio=hedge,
                            leverage=leverage,
                            tp_pct=tp,
                            sl_pct=sl,
                            fee_rate=fee,
                            signal_accuracy=accuracy,
                            timeout_candles=timeout,
                            signal_interval=15,  # 75 min between entries
                            position_size=pos_size,
                        ))

    print(f"  Testing {len(configs)} parameter combinations × {n_runs} runs each")
    print(f"  Total simulations: {len(configs) * n_runs:,}\n")

    results = []
    best_pnl = -999
    best_name = ""

    for i, config in enumerate(configs):
        run_pnls = []
        run_results = []
        for run in range(n_runs):
            r = simulate_run(candles, pre, config, seed=run * 10000 + i)
            run_pnls.append(r["total_pnl_pct"])
            run_results.append(r)

        mean_pnl = statistics.mean(run_pnls)
        median_pnl = statistics.median(run_pnls)
        profitable = sum(1 for p in run_pnls if p > 0) / n_runs * 100
        bankrupt = sum(1 for r in run_results if r["bankrupt"]) / n_runs * 100
        avg_dd = statistics.mean(r["max_drawdown"] for r in run_results)
        avg_trades = statistics.mean(r["trades"] for r in run_results)
        avg_wr = statistics.mean(r["win_rate"] for r in run_results)
        avg_sharpe = statistics.mean(r["sharpe"] for r in run_results)

        result = {
            "name": config.name,
            "ratio": f"{int(config.primary_ratio*100)}/{int(config.hedge_ratio*100)}",
            "leverage": config.leverage,
            "tp_pct": config.tp_pct,
            "sl_pct": config.sl_pct,
            "fee_rate": config.fee_rate,
            "accuracy": config.signal_accuracy,
            "mean_pnl": round(mean_pnl, 2),
            "median_pnl": round(median_pnl, 2),
            "profitable_pct": round(profitable, 1),
            "bankrupt_pct": round(bankrupt, 1),
            "avg_max_dd": round(avg_dd, 2),
            "avg_trades": round(avg_trades),
            "avg_win_rate": round(avg_wr, 1),
            "avg_sharpe": round(avg_sharpe, 3),
        }
        results.append(result)

        if mean_pnl > best_pnl:
            best_pnl = mean_pnl
            best_name = config.name

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(configs)} configs tested — best so far: {best_pnl:+.1f}% ({best_name})")

    return results


def print_results(results: list[dict]):
    """Print top configurations and analysis."""
    # Sort by mean PnL
    ranked = sorted(results, key=lambda r: r["mean_pnl"], reverse=True)

    print(f"\n{'='*90}")
    print(f"  STRATEGY OPTIMIZER RESULTS — TOP 20 CONFIGURATIONS")
    print(f"{'='*90}")
    print(f"  {'Rank':<5} {'Ratio':<8} {'Lev':>4} {'TP%':>5} {'Fee':>6} {'Acc':>6} "
          f"{'Mean PnL':>9} {'Profit%':>8} {'DD%':>6} {'WR%':>5} {'Sharpe':>7}")
    print(f"  {'-'*82}")

    for i, r in enumerate(ranked[:20]):
        fee_label = "maker" if r["fee_rate"] < 0.0003 else "taker"
        acc_label = f"{r['accuracy']*100:.1f}%"
        print(f"  {i+1:<5} {r['ratio']:<8} {r['leverage']:>3}x {r['tp_pct']:>4.1f}% "
              f"{fee_label:>6} {acc_label:>5} "
              f"{r['mean_pnl']:>+8.1f}% {r['profitable_pct']:>7.1f}% "
              f"{r['avg_max_dd']:>5.1f}% {r['avg_win_rate']:>4.1f}% {r['avg_sharpe']:>+6.3f}")

    # Analysis: best by category
    print(f"\n{'='*90}")
    print(f"  ANALYSIS BY DIMENSION")
    print(f"{'='*90}")

    # By ratio
    print(f"\n  By Hedge Ratio (averaging across other params):")
    ratios = sorted(set(r["ratio"] for r in results))
    for ratio in ratios:
        subset = [r for r in results if r["ratio"] == ratio]
        avg = statistics.mean(r["mean_pnl"] for r in subset)
        prof = statistics.mean(r["profitable_pct"] for r in subset)
        print(f"    {ratio:<12}: Mean PnL {avg:>+8.1f}%  |  Profitable: {prof:>5.1f}%")

    # By leverage
    print(f"\n  By Leverage:")
    for lev in sorted(set(r["leverage"] for r in results)):
        subset = [r for r in results if r["leverage"] == lev]
        avg = statistics.mean(r["mean_pnl"] for r in subset)
        prof = statistics.mean(r["profitable_pct"] for r in subset)
        print(f"    {lev:>2}x          : Mean PnL {avg:>+8.1f}%  |  Profitable: {prof:>5.1f}%")

    # By TP
    print(f"\n  By Take Profit:")
    for tp in sorted(set(r["tp_pct"] for r in results)):
        subset = [r for r in results if r["tp_pct"] == tp]
        avg = statistics.mean(r["mean_pnl"] for r in subset)
        prof = statistics.mean(r["profitable_pct"] for r in subset)
        print(f"    TP {tp:.1f}%      : Mean PnL {avg:>+8.1f}%  |  Profitable: {prof:>5.1f}%")

    # By fee tier
    print(f"\n  By Fee Tier:")
    for fee in sorted(set(r["fee_rate"] for r in results)):
        subset = [r for r in results if r["fee_rate"] == fee]
        avg = statistics.mean(r["mean_pnl"] for r in subset)
        prof = statistics.mean(r["profitable_pct"] for r in subset)
        label = "maker 0.02%" if fee < 0.0003 else "taker 0.05%"
        print(f"    {label:<14}: Mean PnL {avg:>+8.1f}%  |  Profitable: {prof:>5.1f}%")

    # By accuracy
    print(f"\n  By Signal Accuracy:")
    for acc in sorted(set(r["accuracy"] for r in results)):
        subset = [r for r in results if r["accuracy"] == acc]
        avg = statistics.mean(r["mean_pnl"] for r in subset)
        prof = statistics.mean(r["profitable_pct"] for r in subset)
        print(f"    {acc*100:.1f}%         : Mean PnL {avg:>+8.1f}%  |  Profitable: {prof:>5.1f}%")

    # Worst configs
    print(f"\n  Bottom 5 (worst):")
    for i, r in enumerate(ranked[-5:]):
        fee_label = "maker" if r["fee_rate"] < 0.0003 else "taker"
        print(f"    {r['ratio']:<8} {r['leverage']:>3}x TP{r['tp_pct']:.1f}% {fee_label} "
              f"acc{r['accuracy']*100:.1f}%: {r['mean_pnl']:+.1f}%")

    # Recommendation
    best = ranked[0]
    print(f"\n{'='*90}")
    print(f"  OPTIMAL CONFIGURATION")
    print(f"{'='*90}")
    print(f"  Ratio:    {best['ratio']} (primary/hedge)")
    print(f"  Leverage: {best['leverage']}x")
    print(f"  TP/SL:    {best['tp_pct']}% / {best['sl_pct']}%")
    print(f"  Fee tier: {'maker' if best['fee_rate'] < 0.0003 else 'taker'}")
    print(f"  Accuracy: {best['accuracy']*100:.1f}%")
    print(f"  Mean PnL: {best['mean_pnl']:+.2f}%")
    print(f"  Profitable: {best['profitable_pct']:.1f}% of runs")
    print(f"  Max DD:   {best['avg_max_dd']:.1f}%")
    print(f"  Sharpe:   {best['avg_sharpe']:.3f}")
    print()


def main():
    from backtester.intraday_cache import load_5m

    print(f"\n{'='*90}")
    print(f"  STRATEGY OPTIMIZER — THREE MUSKETEERS PARAMETER SWEEP")
    print(f"  Testing hedge ratios, leverage, TP/SL, fees, and signal accuracy")
    print(f"{'='*90}\n")

    try:
        candles = load_5m("klines_5m_sol")
    except FileNotFoundError:
        print("  ERROR: Run `python -m backtester.intraday_cache` first.")
        sys.exit(1)

    print(f"  Data: {len(candles):,} SOL 5m candles\n")

    results = run_sweep(candles, n_runs=50)
    print_results(results)

    out_path = os.path.join(RESULTS_DIR, "strategy_optimizer.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to {out_path}\n")


if __name__ == "__main__":
    main()
