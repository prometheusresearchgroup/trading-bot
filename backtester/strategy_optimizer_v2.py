"""
Strategy Optimizer V2 — Realistic Caps
=======================================
Same parameter sweep as V1 but with real-world constraints:
  - Max notional position: $500K (SOL perp market limit)
  - Slippage model: scales with position size vs daily volume
  - Daily risk manager: capital-scaled loss limits
  - Starting capital: $200 (matches real bot)
  - TP/SL priority: when both hit same candle, SL wins (conservative)

Still uses assumed accuracy (Monte Carlo). For real-indicator backtest,
see historical_replay.py.

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -u -m backtester.strategy_optimizer_v2
"""

import os
import sys
import json
import math
import random
import statistics
from datetime import datetime, timezone
from dataclasses import dataclass

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Realistic constraints ────────────────────────────────────────────────────

MAX_NOTIONAL_USD = 500_000       # Exchange position limit for SOL perps
STARTING_CAPITAL = 200.0         # Actual starting capital
SOL_DAILY_VOLUME = 3_000_000_000 # ~$3B daily SOL perp volume (Binance)
BASE_SLIPPAGE_BPS = 1.0          # 0.01% base slippage (maker limit orders)
SLIPPAGE_SCALE = 0.5             # slippage increases with sqrt(notional/daily_vol)
FUNDING_RATE_8H = 0.0001         # 0.01% per 8h

# Capital-scaled daily loss limits (matches daily_risk_manager.py)
LOSS_TIERS = [
    (500,   0.20),   # $0-500: 20% loss limit
    (2000,  0.12),   # $500-2000: 12%
    (5000,  0.08),   # $2000-5000: 8%
    (float("inf"), 0.05),  # $5000+: 5%
]
DAILY_PROFIT_TARGET_PCT = 0.15
MIN_CONFIDENCE_NORMAL = 0.55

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


def get_loss_limit(capital: float) -> float:
    for threshold, limit_pct in LOSS_TIERS:
        if capital < threshold:
            return limit_pct
    return LOSS_TIERS[-1][1]


def calc_slippage(notional: float) -> float:
    """Slippage in fraction (not percent). Scales with sqrt of market impact."""
    market_impact = notional / SOL_DAILY_VOLUME
    return BASE_SLIPPAGE_BPS / 10000 + SLIPPAGE_SCALE * math.sqrt(market_impact)


@dataclass
class StrategyConfig:
    name: str
    primary_ratio: float
    hedge_ratio: float
    leverage: int
    tp_pct: float
    sl_pct: float
    fee_rate: float
    signal_accuracy: float
    timeout_candles: int
    signal_interval: int
    position_size: float


def precompute_candle_data(candles: list[dict]) -> dict:
    """Pre-compute hour/weekday/session/vol_gate for all candles."""
    n = len(candles)
    hours = [0] * n
    weekdays = [0] * n
    sessions = [""] * n
    vol_blocked = [False] * n
    daily_volumes = [0.0] * n  # For slippage estimation

    for i, c in enumerate(candles):
        dt = datetime.fromtimestamp(c["ts"] / 1000, tz=timezone.utc)
        hours[i] = dt.hour
        weekdays[i] = dt.weekday()
        sessions[i] = get_session(hours[i], weekdays[i])

    # Vol gate + daily volume estimation
    for i in range(288, n):
        price = candles[i]["c"]
        if price <= 0:
            vol_blocked[i] = True
            continue

        trs = []
        vol_sum = 0.0
        for j in range(i - 288, i):
            h = candles[j + 1]["h"]
            l = candles[j + 1]["l"]
            pc = candles[j]["c"]
            tr = max(h - l, abs(h - pc), abs(l - pc))
            trs.append(tr)
            vol_sum += candles[j + 1]["v"] * candles[j + 1]["c"]  # USD volume

        atr_short = sum(trs[-12:]) / 12
        atr_long = sum(trs) / 288
        atr_pct = atr_short / price * 100
        daily_volumes[i] = vol_sum  # 24h USD volume from candles

        if atr_pct < 0.15 or (atr_short / atr_long if atr_long > 0 else 1) > 2.5:
            vol_blocked[i] = True

    blocked_pct = sum(vol_blocked) / n * 100
    print(f"  Vol gate pre-computed: {blocked_pct:.1f}% of candles blocked")

    return {"hours": hours, "weekdays": weekdays, "sessions": sessions,
            "vol_blocked": vol_blocked, "daily_volumes": daily_volumes}


def simulate_run(candles: list[dict], pre: dict, config: StrategyConfig, seed: int) -> dict:
    """
    Simulate one run with realistic constraints:
    - Max notional cap ($500K)
    - Slippage model
    - Daily risk manager (loss limit + profit target)
    - SL priority over TP on same candle
    """
    rng = random.Random(seed)
    sessions = pre["sessions"]
    vol_blocked = pre["vol_blocked"]

    capital = STARTING_CAPITAL
    peak_capital = capital
    max_drawdown = 0.0
    trades = 0
    wins = 0
    losses = 0
    total_fees = 0.0
    total_funding = 0.0
    total_slippage = 0.0
    pnl_history = []

    # Daily risk tracking
    current_day = ""
    daily_pnl = 0.0
    daily_circuit_breaker = False
    daily_target_hit = False

    last_signal_idx = -config.signal_interval
    in_trade = False
    trade_entry_idx = 0

    n = len(candles)

    for idx in range(288, n):
        candle = candles[idx]
        session = sessions[idx]
        kelly = KELLY_MULT.get(session, 0)

        # Daily reset
        dt = datetime.fromtimestamp(candle["ts"] / 1000, tz=timezone.utc)
        day_str = dt.strftime("%Y-%m-%d")
        if day_str != current_day:
            current_day = day_str
            daily_pnl = 0.0
            daily_circuit_breaker = False
            daily_target_hit = False

        # Check if current trade resolved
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
            timeout = elapsed >= config.timeout_candles

            # REALISTIC: if both TP and SL hit same candle, SL wins (conservative)
            if tp_hit and sl_hit:
                tp_hit = False

            if tp_hit or sl_hit or timeout:
                trade_capital = config.position_size * capital * kelly
                if trade_capital <= 0:
                    in_trade = False
                    continue

                # Cap notional at exchange limit
                raw_notional = trade_capital * config.leverage
                notional = min(raw_notional, MAX_NOTIONAL_USD)
                # If capped, effective capital is reduced
                if raw_notional > MAX_NOTIONAL_USD:
                    trade_capital = MAX_NOTIONAL_USD / config.leverage

                # Fees
                fee = notional * config.fee_rate * 2

                # Slippage (entry + exit)
                slip = calc_slippage(notional) * notional * 2
                total_slippage += slip

                # Funding cost
                funding_periods = elapsed / 96
                funding = notional * FUNDING_RATE_8H * funding_periods

                if tp_hit:
                    primary_pnl = config.tp_pct / 100 * config.leverage * config.primary_ratio
                    hedge_pnl = -config.sl_pct / 100 * config.leverage * config.hedge_ratio
                    raw_pnl = (primary_pnl + hedge_pnl) * trade_capital
                    wins += 1
                elif sl_hit:
                    primary_pnl = -config.sl_pct / 100 * config.leverage * config.primary_ratio
                    hedge_pnl = config.sl_pct / 100 * config.leverage * config.hedge_ratio
                    raw_pnl = (primary_pnl + hedge_pnl) * trade_capital
                    losses += 1
                else:  # Timeout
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

                net_pnl = raw_pnl - fee - funding - slip
                capital += net_pnl
                total_fees += fee
                total_funding += funding
                trades += 1
                pnl_history.append(net_pnl)
                daily_pnl += net_pnl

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

        # Check for new entry
        dynamic_interval = 3 if session in ("PEAK", "LATE_US") else 6
        if (not in_trade
                and kelly > 0
                and not vol_blocked[idx]
                and not daily_circuit_breaker
                and idx - last_signal_idx >= dynamic_interval):

            # After profit target: skip (simplified — in real bot, only STRONG signals)
            if daily_target_hit:
                # 25% chance of strong signal getting through
                if rng.random() > 0.25:
                    last_signal_idx = idx
                    continue

            last_signal_idx = idx

            actual_up = candles[min(idx + config.timeout_candles, n - 1)]["c"] > candle["o"]
            signal_correct = rng.random() < config.signal_accuracy
            if signal_correct:
                trade_direction = "long" if actual_up else "short"
            else:
                trade_direction = "short" if actual_up else "long"

            trade_entry_price = candle["o"]
            trade_entry_idx = idx
            in_trade = True

    total_pnl_pct = (capital - STARTING_CAPITAL) / STARTING_CAPITAL * 100
    win_rate = wins / trades * 100 if trades > 0 else 0

    if len(pnl_history) > 1:
        avg_pnl = statistics.mean(pnl_history)
        std_pnl = statistics.stdev(pnl_history)
        sharpe = avg_pnl / std_pnl * math.sqrt(len(pnl_history)) if std_pnl > 0 else 0
    else:
        sharpe = 0

    return {
        "total_pnl_pct": round(total_pnl_pct, 2),
        "ending_capital": round(capital, 2),
        "trades": trades,
        "win_rate": round(win_rate, 1),
        "max_drawdown": round(max_drawdown, 2),
        "sharpe": round(sharpe, 3),
        "total_fees": round(total_fees, 2),
        "total_funding": round(total_funding, 2),
        "total_slippage": round(total_slippage, 2),
        "bankrupt": capital <= 0,
    }


def run_sweep(candles: list[dict], n_runs: int = 50) -> list[dict]:
    """Sweep across parameter combinations with realistic constraints."""
    pre = precompute_candle_data(candles)

    configs = []
    for ratio_name, primary, hedge in [
        ("100/0", 1.0, 0.0),
        ("90/10", 0.9, 0.1),
        ("80/20", 0.8, 0.2),
        ("70/30", 0.7, 0.3),
        ("50/50", 0.5, 0.5),
    ]:
        for leverage in [5, 10, 15, 20]:
            for tp in [0.5, 0.7, 1.0]:
                for fee_name, fee in [("maker", 0.0002), ("taker", 0.0005)]:
                    for acc_name, accuracy in [("53.5%", 0.535), ("55%", 0.55), ("57%", 0.57), ("60%", 0.60)]:
                        sl = round(tp * 0.7, 3)
                        timeout = int(12 * tp / 0.85)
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
                            signal_interval=15,
                            position_size=pos_size,
                        ))

    print(f"  Testing {len(configs)} parameter combinations × {n_runs} runs each")
    print(f"  Total simulations: {len(configs) * n_runs:,}")
    print(f"  Starting capital: ${STARTING_CAPITAL:.0f}")
    print(f"  Max notional cap: ${MAX_NOTIONAL_USD:,.0f}")
    print(f"  Slippage model: {BASE_SLIPPAGE_BPS}bps base + sqrt(impact)\n")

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
        avg_ending = statistics.mean(r["ending_capital"] for r in run_results)
        avg_slip = statistics.mean(r["total_slippage"] for r in run_results)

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
            "avg_ending_capital": round(avg_ending, 2),
            "avg_slippage": round(avg_slip, 2),
        }
        results.append(result)

        if mean_pnl > best_pnl:
            best_pnl = mean_pnl
            best_name = config.name

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(configs)} configs — best: {best_pnl:+.1f}% ({best_name})")

    return results


def print_results(results: list[dict]):
    ranked = sorted(results, key=lambda r: r["mean_pnl"], reverse=True)

    print(f"\n{'='*100}")
    print(f"  STRATEGY OPTIMIZER V2 — REALISTIC CAPS (${STARTING_CAPITAL:.0f} start, ${MAX_NOTIONAL_USD/1000:.0f}K max)")
    print(f"{'='*100}")
    print(f"  {'Rank':<5} {'Ratio':<7} {'Lev':>4} {'TP%':>5} {'Fee':>6} {'Acc':>6} "
          f"{'Mean PnL':>10} {'Ending$':>10} {'Profit%':>8} {'DD%':>6} {'WR%':>5} {'Slip$':>7}")
    print(f"  {'-'*92}")

    for i, r in enumerate(ranked[:20]):
        fee_label = "maker" if r["fee_rate"] < 0.0003 else "taker"
        acc_label = f"{r['accuracy']*100:.1f}%"
        print(f"  {i+1:<5} {r['ratio']:<7} {r['leverage']:>3}x {r['tp_pct']:>4.1f}% "
              f"{fee_label:>6} {acc_label:>5} "
              f"{r['mean_pnl']:>+9.1f}% ${r['avg_ending_capital']:>8.0f} "
              f"{r['profitable_pct']:>7.1f}% "
              f"{r['avg_max_dd']:>5.1f}% {r['avg_win_rate']:>4.1f}% ${r['avg_slippage']:>6.1f}")

    # Analysis by dimension
    print(f"\n{'='*100}")
    print(f"  ANALYSIS BY DIMENSION")
    print(f"{'='*100}")

    for dim_name, dim_key in [("Hedge Ratio", "ratio"), ("Leverage", "leverage"),
                               ("Take Profit", "tp_pct"), ("Fee Tier", "fee_rate"),
                               ("Signal Accuracy", "accuracy")]:
        print(f"\n  By {dim_name}:")
        values = sorted(set(r[dim_key] for r in results))
        for val in values:
            subset = [r for r in results if r[dim_key] == val]
            avg = statistics.mean(r["mean_pnl"] for r in subset)
            med = statistics.median(r["median_pnl"] for r in subset)
            prof = statistics.mean(r["profitable_pct"] for r in subset)
            avg_end = statistics.mean(r["avg_ending_capital"] for r in subset)
            if dim_key == "fee_rate":
                label = "maker 0.02%" if val < 0.0003 else "taker 0.05%"
            elif dim_key == "accuracy":
                label = f"{val*100:.1f}%"
            elif dim_key == "leverage":
                label = f"{val}x"
            elif dim_key == "tp_pct":
                label = f"TP {val:.1f}%"
            else:
                label = str(val)
            print(f"    {label:<14}: Mean {avg:>+8.1f}%  Median {med:>+8.1f}%  "
                  f"Profitable {prof:>5.1f}%  Avg ending ${avg_end:>8.0f}")

    best = ranked[0]
    print(f"\n{'='*100}")
    print(f"  OPTIMAL (REALISTIC)")
    print(f"{'='*100}")
    print(f"  Ratio:    {best['ratio']}")
    print(f"  Leverage: {best['leverage']}x")
    print(f"  TP/SL:    {best['tp_pct']}% / {best['sl_pct']}%")
    print(f"  Fee tier: {'maker' if best['fee_rate'] < 0.0003 else 'taker'}")
    print(f"  Accuracy: {best['accuracy']*100:.1f}%")
    print(f"  Mean PnL: {best['mean_pnl']:+.1f}% (${STARTING_CAPITAL:.0f} → ${best['avg_ending_capital']:,.0f})")
    print(f"  Median:   {best['median_pnl']:+.1f}%")
    print(f"  Profitable: {best['profitable_pct']:.1f}% of runs")
    print(f"  Max DD:   {best['avg_max_dd']:.1f}%")
    print(f"  Sharpe:   {best['avg_sharpe']:.3f}")
    print(f"  Avg slip: ${best['avg_slippage']:.2f}")
    print()


def main():
    from backtester.intraday_cache import load_5m

    print(f"\n{'='*100}")
    print(f"  STRATEGY OPTIMIZER V2 — REALISTIC CONSTRAINTS")
    print(f"  ${STARTING_CAPITAL:.0f} starting capital, ${MAX_NOTIONAL_USD/1000:.0f}K max notional, slippage model")
    print(f"{'='*100}\n")

    try:
        candles = load_5m("klines_5m_sol")
    except FileNotFoundError:
        print("  ERROR: Run `python -m backtester.intraday_cache` first.")
        sys.exit(1)

    print(f"  Data: {len(candles):,} SOL 5m candles\n")

    results = run_sweep(candles, n_runs=50)
    print_results(results)

    out_path = os.path.join(RESULTS_DIR, "strategy_optimizer_v2.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to {out_path}\n")


if __name__ == "__main__":
    main()
