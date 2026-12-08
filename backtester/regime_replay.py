"""
Regime-Aware Historical Replay — Experiment Engine
====================================================
Compares multiple weight strategies against real historical data:
  1. R7 (current production weights)
  2. Best ablation pair (derivatives + stock_market — +48% PnL in walk-forward)
  3. Regime-aware (dynamic weights that shift based on detected market regime)
  4. Minimal derivatives-focused (derivatives 70%, stock_market 30%)

Regime detection uses Choppiness Index + SMA crossover from walk-forward learner.
Weight profiles for each regime come directly from walk-forward structural learnings:
  - trending_up:   upweight technical + rangefinder (7-8% better in this regime)
  - trending_down:  upweight stock_market (3% better), reduce rangefinder
  - choppy:         use only regime-independent indicators, raise confidence bar

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -u -m backtester.regime_replay
"""

import os
import sys
import json
import math
import statistics
from datetime import datetime, date, timezone, timedelta
from dataclasses import dataclass, field, asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indicators.base import IndicatorResult, neutral_result, clamp
from backtester.data_cache import load_all, get_closes_up_to
from backtester.historical_indicators import compute_all_historical
from backtester.walk_forward_learner import classify_regime

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Constants (match historical_replay.py) ──────────────────────────────────

STARTING_CAPITAL = 200.0
MAX_NOTIONAL_USD = 500_000
BASE_SLIPPAGE_BPS = 1.0
SOL_DAILY_VOLUME = 3_000_000_000
FUNDING_RATE_8H = 0.0001

KELLY_MULT = {
    "PEAK": 1.00, "LATE_US": 0.80, "OFFPEAK": 0.60,
    "SATURDAY": 0.25, "SUNDAY": 0.60, "DEAD_ZONE": 0.00,
}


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


def calc_slippage(notional: float) -> float:
    market_impact = notional / SOL_DAILY_VOLUME
    return BASE_SLIPPAGE_BPS / 10000 + 0.5 * math.sqrt(market_impact)


# ── Weight strategy profiles ────────────────────────────────────────────────

# Strategy 1: R7 production weights (baseline)
R7_WEIGHTS = {
    "technical": 0.0,
    "derivatives": 0.20,
    "rangefinder": 0.60,
    "sentiment_grok": 0.10,
    "stock_market": 0.0,
    "qqq": 0.0,
    "domestic_market": 0.10,
}

# Strategy 2: Best ablation pair from walk-forward
BEST_PAIR_WEIGHTS = {
    "technical": 0.0,
    "derivatives": 0.50,
    "rangefinder": 0.0,
    "sentiment_grok": 0.0,
    "stock_market": 0.50,
    "qqq": 0.0,
    "domestic_market": 0.0,
}

# Strategy 3: Regime-dependent weights (from walk-forward structural learnings)
REGIME_WEIGHTS = {
    "trending_up": {
        # technical +7.3%, rangefinder +7.8% better in uptrends
        "technical": 0.10,
        "derivatives": 0.25,
        "rangefinder": 0.40,
        "sentiment_grok": 0.10,
        "stock_market": 0.0,
        "qqq": 0.0,
        "domestic_market": 0.15,
    },
    "trending_down": {
        # stock_market +3% better in downtrends, rangefinder -7.8% worse
        "technical": 0.0,
        "derivatives": 0.30,
        "rangefinder": 0.10,
        "sentiment_grok": 0.10,
        "stock_market": 0.30,
        "qqq": 0.0,
        "domestic_market": 0.20,
    },
    "choppy": {
        # Only regime-independent indicators; raise confidence threshold
        "technical": 0.0,
        "derivatives": 0.40,
        "rangefinder": 0.0,
        "sentiment_grok": 0.30,
        "stock_market": 0.0,
        "qqq": 0.0,
        "domestic_market": 0.30,
    },
    "unknown": R7_WEIGHTS,  # fallback to R7
}

# Strategy 4: Minimal derivatives-focused
MINIMAL_DERIV_WEIGHTS = {
    "technical": 0.0,
    "derivatives": 0.70,
    "rangefinder": 0.0,
    "sentiment_grok": 0.0,
    "stock_market": 0.30,
    "qqq": 0.0,
    "domestic_market": 0.0,
}

STRATEGIES = {
    "R7_baseline": {"weights": R7_WEIGHTS, "regime_aware": False, "conf_threshold": 0.55},
    "best_pair_deriv_stock": {"weights": BEST_PAIR_WEIGHTS, "regime_aware": False, "conf_threshold": 0.55},
    "regime_aware": {"weights": REGIME_WEIGHTS, "regime_aware": True, "conf_threshold": 0.55,
                     "choppy_conf_threshold": 0.65},
    "minimal_deriv_focused": {"weights": MINIMAL_DERIV_WEIGHTS, "regime_aware": False, "conf_threshold": 0.55},
}


# ── Composite scoring ──────────────────────────────────────────────────────

def dampen_weight(raw_weight: float, confidence: float, min_confidence: float = 0.30) -> float:
    if confidence < min_confidence:
        return 0.0
    return raw_weight * confidence


def compute_composite_with_weights(indicator_results: dict, weights: dict,
                                    thresholds: dict) -> dict:
    """Compute composite score using specified weights."""
    weighted_sum = 0.0
    conf_sum = 0.0
    total_weight = 0.0
    contributions = []

    for name, result in indicator_results.items():
        raw_w = weights.get(name, 0.0)
        if raw_w <= 0:
            continue
        eff_w = dampen_weight(raw_w, result.confidence)
        contribution = result.score * eff_w
        weighted_sum += contribution
        conf_sum += result.confidence * eff_w
        total_weight += eff_w
        contributions.append({
            "name": name,
            "score": round(result.score, 4),
            "confidence": round(result.confidence, 4),
            "weight": raw_w,
            "effective_weight": round(eff_w, 4),
        })

    if total_weight < 0.01:
        return {"score": 0.5, "confidence": 0.0, "signal_label": "NEUTRAL",
                "contributions": contributions}

    composite = clamp(weighted_sum / total_weight)
    confidence = clamp(conf_sum / total_weight)

    if composite >= thresholds.get("strong_buy", 0.78):
        label = "STRONG_BULL"
    elif composite >= thresholds.get("buy", 0.62):
        label = "BULL"
    elif composite >= thresholds.get("neutral_low", 0.42):
        label = "NEUTRAL"
    elif composite >= thresholds.get("sell", 0.28):
        label = "BEAR"
    else:
        label = "STRONG_BEAR"

    return {
        "score": round(composite, 4),
        "confidence": round(confidence, 4),
        "signal_label": label,
        "contributions": contributions,
    }


def signal_direction(composite: dict) -> str:
    label = composite["signal_label"]
    if label in ("STRONG_BULL", "BULL"):
        return "long"
    elif label in ("STRONG_BEAR", "BEAR"):
        return "short"
    return "none"


# ── Trade dataclass ─────────────────────────────────────────────────────────

@dataclass
class Trade:
    trade_id: int
    entry_idx: int
    entry_price: float
    entry_date: str
    direction: str
    capital: float
    notional: float
    leverage: int
    tp_pct: float
    sl_pct: float
    signal_label: str
    composite_score: float
    confidence: float
    regime: str = ""
    exit_idx: int = 0
    exit_price: float = 0.0
    exit_date: str = ""
    exit_reason: str = ""
    pnl_usd: float = 0.0
    pnl_pct: float = 0.0
    fees: float = 0.0
    slippage: float = 0.0
    funding: float = 0.0


# ── Replay engine ────────────────────────────────────────────────────────────

def run_strategy_replay(candles: list[dict], daily_cache: dict,
                         strategy_name: str, strategy_config: dict,
                         leverage: int = 20, tp_pct: float = 1.0,
                         sl_pct: float = 0.7, fee_rate: float = 0.0002,
                         timeout_candles: int = 14,
                         position_size: float = 0.10) -> dict:
    """Run a full historical replay with a specified weight strategy."""

    # Load base strategy (for thresholds)
    strategy_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "config", "strategy_scalper.json"
    )
    with open(strategy_path) as f:
        base_strategy = json.load(f)
    thresholds = base_strategy.get("signal_thresholds", {})

    is_regime_aware = strategy_config.get("regime_aware", False)
    conf_threshold = strategy_config.get("conf_threshold", 0.55)
    choppy_conf = strategy_config.get("choppy_conf_threshold", 0.65)

    # SOL close map for regime classification
    ohlcv = daily_cache["sol"]
    sol_close_map = {r["date"]: r["close"] for r in ohlcv}

    n = len(candles)
    capital = STARTING_CAPITAL
    peak_capital = capital
    max_drawdown = 0.0
    trades: list[Trade] = []
    trade_id = 0
    equity_curve = []

    current_day = ""
    daily_pnl = 0.0
    daily_circuit_breaker = False
    correct_predictions = 0
    regime_counts = {"trending_up": 0, "trending_down": 0, "choppy": 0, "unknown": 0}
    regime_trades = {"trending_up": {"wins": 0, "total": 0, "pnl": 0.0},
                     "trending_down": {"wins": 0, "total": 0, "pnl": 0.0},
                     "choppy": {"wins": 0, "total": 0, "pnl": 0.0},
                     "unknown": {"wins": 0, "total": 0, "pnl": 0.0}}

    in_trade = False
    current_trade = None
    last_signal_idx = -6
    last_indicator_date = ""
    cached_composite = None
    current_regime = "unknown"

    # Precompute candle metadata
    candle_dates = []
    candle_sessions = []
    for c in candles:
        dt = datetime.fromtimestamp(c["ts"] / 1000, tz=timezone.utc)
        candle_dates.append(dt)
        candle_sessions.append(get_session(dt.hour, dt.weekday()))

    # Vol gate precompute
    vol_blocked = [False] * n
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

    print(f"  [{strategy_name}] Starting replay: {n:,} candles")

    for idx in range(288, n):
        candle = candles[idx]
        dt = candle_dates[idx]
        session = candle_sessions[idx]
        kelly = KELLY_MULT.get(session, 0)
        day_str = dt.strftime("%Y-%m-%d")

        if day_str != current_day:
            current_day = day_str
            daily_pnl = 0.0
            daily_circuit_breaker = False

        if idx % 12 == 0:
            equity_curve.append({"idx": idx, "capital": round(capital, 2),
                                 "date": dt.isoformat()})

        # Check active trade
        if in_trade and current_trade:
            elapsed = idx - current_trade.entry_idx
            entry_price = current_trade.entry_price
            high = candle["h"]
            low = candle["l"]
            close_price = candle["c"]

            if current_trade.direction == "long":
                up_move = (high - entry_price) / entry_price * 100
                down_move = (entry_price - low) / entry_price * 100
            else:
                up_move = (entry_price - low) / entry_price * 100
                down_move = (high - entry_price) / entry_price * 100

            tp_hit = up_move >= tp_pct
            sl_hit = down_move >= sl_pct
            timeout = elapsed >= timeout_candles

            if tp_hit and sl_hit:
                tp_hit = False  # SL wins on same candle

            if tp_hit or sl_hit or timeout:
                notional = current_trade.notional
                fee = notional * fee_rate * 2
                slip = calc_slippage(notional) * notional * 2
                funding_periods = elapsed / 96
                funding = notional * FUNDING_RATE_8H * funding_periods

                if tp_hit:
                    raw_pnl = tp_pct / 100 * leverage * current_trade.capital
                    reason = "TP"
                    exit_price = entry_price * (1 + tp_pct / 100) if current_trade.direction == "long" \
                        else entry_price * (1 - tp_pct / 100)
                elif sl_hit:
                    raw_pnl = -sl_pct / 100 * leverage * current_trade.capital
                    reason = "SL"
                    exit_price = entry_price * (1 - sl_pct / 100) if current_trade.direction == "long" \
                        else entry_price * (1 + sl_pct / 100)
                else:
                    if current_trade.direction == "long":
                        move = (close_price - entry_price) / entry_price
                    else:
                        move = (entry_price - close_price) / entry_price
                    raw_pnl = move * leverage * current_trade.capital
                    reason = "TIMEOUT"
                    exit_price = close_price

                net_pnl = raw_pnl - fee - funding - slip

                if current_trade.direction == "long":
                    actual_correct = close_price > entry_price
                else:
                    actual_correct = close_price < entry_price
                if actual_correct:
                    correct_predictions += 1

                current_trade.exit_idx = idx
                current_trade.exit_price = round(exit_price, 4)
                current_trade.exit_date = dt.isoformat()
                current_trade.exit_reason = reason
                current_trade.pnl_usd = round(net_pnl, 4)
                current_trade.pnl_pct = round(net_pnl / current_trade.capital * 100, 2) if current_trade.capital > 0 else 0
                current_trade.fees = round(fee, 4)
                current_trade.slippage = round(slip, 4)
                current_trade.funding = round(funding, 4)
                trades.append(current_trade)

                # Track regime performance
                r = current_trade.regime
                regime_trades[r]["total"] += 1
                regime_trades[r]["pnl"] += net_pnl
                if net_pnl > 0:
                    regime_trades[r]["wins"] += 1

                capital += net_pnl
                daily_pnl += net_pnl
                in_trade = False
                current_trade = None

                if capital > peak_capital:
                    peak_capital = capital
                dd = (peak_capital - capital) / peak_capital * 100 if peak_capital > 0 else 0
                max_drawdown = max(max_drawdown, dd)

                for threshold, limit in [(500, 0.20), (2000, 0.12), (5000, 0.08), (float("inf"), 0.05)]:
                    if capital < threshold:
                        if daily_pnl <= -(capital * limit):
                            daily_circuit_breaker = True
                        break

                if capital <= 0:
                    capital = 0
                    break

        # Check for new signal
        dynamic_interval = 3 if session in ("PEAK", "LATE_US") else 6
        if (not in_trade
                and kelly > 0
                and not vol_blocked[idx]
                and not daily_circuit_breaker
                and idx - last_signal_idx >= dynamic_interval
                and capital > 5.0):

            last_signal_idx = idx

            if day_str != last_indicator_date:
                target_date = dt.date()
                try:
                    indicator_results = compute_all_historical(target_date, "SOL", daily_cache)
                except Exception:
                    continue

                # Determine regime
                sol_closes = get_closes_up_to(sol_close_map, target_date, 60)
                current_regime = classify_regime(sol_closes)
                regime_counts[current_regime] += 1

                # Select weights based on strategy
                if is_regime_aware:
                    active_weights = strategy_config["weights"].get(
                        current_regime, R7_WEIGHTS)
                else:
                    active_weights = strategy_config["weights"]

                cached_composite = compute_composite_with_weights(
                    indicator_results, active_weights, thresholds)
                last_indicator_date = day_str

            if cached_composite is None:
                continue

            direction = signal_direction(cached_composite)
            if direction == "none":
                continue

            # Confidence gate (higher in choppy regime for regime-aware strategy)
            effective_conf_threshold = conf_threshold
            if is_regime_aware and current_regime == "choppy":
                effective_conf_threshold = choppy_conf

            if cached_composite["confidence"] < effective_conf_threshold:
                continue

            trade_capital = position_size * capital * kelly
            if trade_capital < 2.0:
                continue

            raw_notional = trade_capital * leverage
            notional = min(raw_notional, MAX_NOTIONAL_USD)
            if raw_notional > MAX_NOTIONAL_USD:
                trade_capital = MAX_NOTIONAL_USD / leverage

            trade_id += 1
            current_trade = Trade(
                trade_id=trade_id,
                entry_idx=idx,
                entry_price=candle["o"],
                entry_date=dt.isoformat(),
                direction=direction,
                capital=trade_capital,
                notional=notional,
                leverage=leverage,
                tp_pct=tp_pct,
                sl_pct=sl_pct,
                signal_label=cached_composite["signal_label"],
                composite_score=cached_composite["score"],
                confidence=cached_composite["confidence"],
                regime=current_regime,
            )
            in_trade = True

    # Results
    total_pnl_pct = (capital - STARTING_CAPITAL) / STARTING_CAPITAL * 100
    wins = [t for t in trades if t.pnl_usd > 0]
    losses_list = [t for t in trades if t.pnl_usd <= 0]
    tp_trades = [t for t in trades if t.exit_reason == "TP"]
    sl_trades = [t for t in trades if t.exit_reason == "SL"]
    to_trades = [t for t in trades if t.exit_reason == "TIMEOUT"]

    pnl_values = [t.pnl_usd for t in trades]
    if len(pnl_values) > 1:
        sharpe = statistics.mean(pnl_values) / statistics.stdev(pnl_values) * math.sqrt(len(pnl_values))
    else:
        sharpe = 0

    accuracy = correct_predictions / len(trades) * 100 if trades else 0

    # Per-regime breakdown
    regime_breakdown = {}
    for regime, data in regime_trades.items():
        if data["total"] > 0:
            regime_breakdown[regime] = {
                "trades": data["total"],
                "wins": data["wins"],
                "win_rate": round(data["wins"] / data["total"] * 100, 1),
                "pnl": round(data["pnl"], 2),
            }

    # Monthly breakdown
    months = {}
    for t in trades:
        month = t.entry_date[:7]
        if month not in months:
            months[month] = {"trades": 0, "wins": 0, "pnl_usd": 0.0}
        months[month]["trades"] += 1
        if t.pnl_usd > 0:
            months[month]["wins"] += 1
        months[month]["pnl_usd"] += t.pnl_usd
    for m in months:
        months[m]["pnl_usd"] = round(months[m]["pnl_usd"], 2)
        months[m]["win_rate"] = round(months[m]["wins"] / months[m]["trades"] * 100, 1)

    return {
        "strategy": strategy_name,
        "starting_capital": STARTING_CAPITAL,
        "ending_capital": round(capital, 2),
        "total_pnl_pct": round(total_pnl_pct, 2),
        "total_trades": len(trades),
        "wins": len(wins),
        "losses": len(losses_list),
        "win_rate": round(len(wins) / len(trades) * 100, 1) if trades else 0,
        "accuracy": round(accuracy, 1),
        "tp_count": len(tp_trades),
        "sl_count": len(sl_trades),
        "timeout_count": len(to_trades),
        "tp_rate": round(len(tp_trades) / len(trades) * 100, 1) if trades else 0,
        "avg_win_usd": round(statistics.mean(t.pnl_usd for t in wins), 2) if wins else 0,
        "avg_loss_usd": round(statistics.mean(t.pnl_usd for t in losses_list), 2) if losses_list else 0,
        "max_drawdown": round(max_drawdown, 2),
        "sharpe": round(sharpe, 3),
        "total_fees": round(sum(t.fees for t in trades), 2),
        "total_slippage": round(sum(t.slippage for t in trades), 2),
        "total_funding": round(sum(t.funding for t in trades), 2),
        "regime_distribution": regime_counts,
        "regime_performance": regime_breakdown,
        "trade_count_by_month": months,
    }


def main():
    print(f"\n{'='*90}")
    print(f"  REGIME-AWARE REPLAY EXPERIMENT")
    print(f"  Comparing 4 weight strategies against 1 year of real SOL data")
    print(f"{'='*90}\n")

    # Load data
    print("  Loading daily indicator cache...")
    daily_cache = load_all()
    print(f"  Daily cache loaded: SOL {len(daily_cache.get('sol', []))} days")

    from backtester.intraday_cache import load_5m
    try:
        candles = load_5m("klines_5m_sol")
    except FileNotFoundError:
        print("  ERROR: Run `python -m backtester.intraday_cache` first.")
        sys.exit(1)
    print(f"  5-min candles loaded: {len(candles):,}\n")

    # Run all strategies with same trade parameters
    all_results = []
    for name, config in STRATEGIES.items():
        print(f"\n  Running strategy: {name}")
        result = run_strategy_replay(
            candles, daily_cache,
            strategy_name=name,
            strategy_config=config,
            leverage=20,
            tp_pct=1.0,
            sl_pct=0.7,
            fee_rate=0.0002,
            timeout_candles=14,
            position_size=0.10,
        )
        all_results.append(result)

        # Print quick summary
        print(f"    ${result['starting_capital']:.0f} -> ${result['ending_capital']:,.2f} "
              f"({result['total_pnl_pct']:+.1f}%) | "
              f"{result['total_trades']} trades | "
              f"WR {result['win_rate']:.1f}% | "
              f"DD {result['max_drawdown']:.1f}% | "
              f"Sharpe {result['sharpe']:.3f}")

        # Regime breakdown
        if result["regime_performance"]:
            print(f"    Regime breakdown:")
            for regime, data in sorted(result["regime_performance"].items()):
                print(f"      {regime:<15} {data['trades']:>4} trades | "
                      f"WR {data['win_rate']:>5.1f}% | PnL ${data['pnl']:>+8.2f}")

    # Comparison table
    print(f"\n{'='*100}")
    print(f"  STRATEGY COMPARISON — SAME PARAMETERS (20x, 1% TP, 0.7% SL, maker)")
    print(f"{'='*100}")
    print(f"  {'Strategy':<26} {'PnL%':>8} {'End$':>10} {'Trades':>7} {'WR%':>6} "
          f"{'Acc%':>6} {'DD%':>6} {'Sharpe':>7}")
    print(f"  {'-'*80}")
    for r in sorted(all_results, key=lambda x: x["total_pnl_pct"], reverse=True):
        print(f"  {r['strategy']:<26} {r['total_pnl_pct']:>+7.1f}% "
              f"${r['ending_capital']:>9.2f} {r['total_trades']:>7} "
              f"{r['win_rate']:>5.1f}% {r['accuracy']:>5.1f}% "
              f"{r['max_drawdown']:>5.1f}% {r['sharpe']:>6.3f}")

    # Save
    out_path = os.path.join(RESULTS_DIR, "regime_replay.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Results saved to {out_path}\n")


if __name__ == "__main__":
    main()
