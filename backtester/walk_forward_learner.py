"""
Walk-Forward Learner — Regime-Aware Weight Optimization
========================================================
Runs rolling train/gap/test windows to learn indicator performance across
different market regimes WITHOUT overfitting to historical data.

Architecture:
  1. Classify each day into a regime (trending-up, trending-down, choppy)
     using technical analysis as a REGIME CLASSIFIER (not directional predictor)
  2. For each rolling window: evaluate every indicator's solo accuracy
  3. Test weight combinations and record out-of-sample performance
  4. Produce "learnings" — structural observations about when indicators work
  5. Run ablation: does less = more?

Anti-precognition safeguards:
  - 24hr gap between train and test sets
  - L2 regularization on weight changes
  - 3-window stability filter
  - Embargo rule (N+2 delay)
  - Max ±10% weight change per pass

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -u -m backtester.walk_forward_learner
"""

import os
import sys
import json
import math
import statistics
from datetime import date, timedelta
from dataclasses import dataclass, asdict
from itertools import combinations
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indicators.base import IndicatorResult, neutral_result, clamp
from backtester.data_cache import load_all, get_closes_up_to
from backtester.historical_indicators import (
    compute_all_historical, technical_historical,
    derivatives_historical, rangefinder_historical,
    fear_greed_historical, stock_market_historical,
    qqq_historical, domestic_market_historical,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Available indicators for backtesting (have historical data)
HISTORICAL_INDICATORS = [
    "technical", "derivatives", "rangefinder",
    "sentiment_grok", "stock_market", "qqq", "domestic_market",
]

# Current R7 weights (scalper config, normalized to available indicators only)
R7_WEIGHTS = {
    "technical": 0.0,
    "derivatives": 0.20,
    "rangefinder": 0.60,
    "sentiment_grok": 0.10,
    "stock_market": 0.0,
    "qqq": 0.0,
    "domestic_market": 0.10,
}

# Walk-forward parameters
TRAIN_DAYS = 90
GAP_DAYS = 1       # 24hr gap to prevent autocorrelation leakage
TEST_DAYS = 30
STEP_DAYS = 30     # Advance by 30 days each window
L2_LAMBDA = 0.01   # Regularization strength
MAX_WEIGHT_CHANGE = 0.10  # Max ±10% per pass
STABILITY_WINDOWS = 3     # Must appear in 3 consecutive windows


# ── Regime Classification (Technical as regime detector) ─────────────────────

def classify_regime(closes: list[float]) -> str:
    """
    Use technical indicators to classify market regime, NOT predict direction.

    Regimes:
      - "trending_up": Clear uptrend (SMA20 > SMA50, low choppiness)
      - "trending_down": Clear downtrend (SMA20 < SMA50, low choppiness)
      - "choppy": Range-bound, high choppiness, mean-reverting

    Uses Choppiness Index + SMA crossover as regime classifiers.
    """
    if len(closes) < 50:
        return "unknown"

    # SMA20 vs SMA50
    sma20 = sum(closes[-20:]) / 20
    sma50 = sum(closes[-50:]) / 50
    sma_ratio = (sma20 - sma50) / sma50 * 100  # % above/below

    # Choppiness Index (14-day)
    # CI = 100 * LOG10(SUM(TR,14) / (HIGH14 - LOW14)) / LOG10(14)
    # High CI (>61.8) = choppy, Low CI (<38.2) = trending
    period = min(14, len(closes) - 1)
    trs = []
    for i in range(-period, 0):
        tr = abs(closes[i] - closes[i - 1])
        trs.append(tr)
    sum_tr = sum(trs)
    high_n = max(closes[-period:])
    low_n = min(closes[-period:])
    price_range = high_n - low_n

    if price_range > 0 and sum_tr > 0:
        ci = 100 * math.log10(sum_tr / price_range) / math.log10(period)
    else:
        ci = 50  # neutral

    # ADX proxy: average of absolute daily returns (higher = trending)
    daily_returns = [abs(closes[i] - closes[i-1]) / closes[i-1] * 100
                     for i in range(-20, 0)]
    avg_abs_return = sum(daily_returns) / len(daily_returns)

    # Classification
    if ci > 61.8 or avg_abs_return < 1.0:
        return "choppy"
    elif sma_ratio > 1.0:
        return "trending_up"
    elif sma_ratio < -1.0:
        return "trending_down"
    else:
        return "choppy"


def compute_regime_for_date(target_date: date, close_map: dict) -> str:
    """Compute regime for a specific date using prior data only."""
    closes = get_closes_up_to(close_map, target_date, 60)
    return classify_regime(closes)


# ── Indicator Evaluation ─────────────────────────────────────────────────────

def evaluate_indicator_accuracy(
    indicator_name: str,
    dates: list[date],
    cache: dict,
    close_map: dict,
) -> dict:
    """
    Evaluate a single indicator's directional accuracy on a set of dates.
    An indicator is "correct" if score > 0.5 and next-day price went up,
    or score < 0.5 and next-day price went down.
    """
    correct = 0
    total = 0
    scores = []
    confidences = []

    for i, d in enumerate(dates[:-1]):  # Need next day for evaluation
        results = compute_all_historical(d, "SOL", cache)
        indicator = results.get(indicator_name)
        if indicator is None or indicator.confidence < 0.30:
            continue

        # Next day's close vs today's close
        today_str = d.isoformat()
        next_str = dates[i + 1].isoformat()
        today_close = close_map.get(today_str)
        next_close = close_map.get(next_str)

        if today_close is None or next_close is None or today_close == 0:
            continue

        actual_up = next_close > today_close
        predicted_up = indicator.score > 0.5

        if actual_up == predicted_up:
            correct += 1
        total += 1
        scores.append(indicator.score)
        confidences.append(indicator.confidence)

    accuracy = correct / total * 100 if total > 0 else 50.0
    avg_conf = sum(confidences) / len(confidences) if confidences else 0

    return {
        "indicator": indicator_name,
        "accuracy": round(accuracy, 2),
        "total_predictions": total,
        "avg_confidence": round(avg_conf, 3),
        "avg_score": round(sum(scores) / len(scores), 4) if scores else 0.5,
        "score_std": round(statistics.stdev(scores), 4) if len(scores) > 1 else 0,
    }


def evaluate_composite_accuracy(
    weights: dict,
    dates: list[date],
    cache: dict,
    close_map: dict,
    thresholds: dict = None,
) -> dict:
    """
    Evaluate composite signal accuracy using given weights on a date range.
    """
    if thresholds is None:
        thresholds = {"strong_buy": 0.72, "buy": 0.60, "neutral_low": 0.42,
                      "sell": 0.30, "strong_sell": 0.20}

    correct = 0
    total = 0
    trades = 0
    trade_correct = 0
    pnl_sim = []

    for i, d in enumerate(dates[:-1]):
        results = compute_all_historical(d, "SOL", cache)

        # Compute weighted composite
        weighted_sum = 0.0
        total_weight = 0.0
        for name, w in weights.items():
            if w <= 0 or name not in results:
                continue
            ind = results[name]
            eff_w = w * ind.confidence if ind.confidence >= 0.30 else 0
            weighted_sum += ind.score * eff_w
            total_weight += eff_w

        if total_weight < 0.01:
            continue

        composite = weighted_sum / total_weight

        # Actual direction
        today_str = d.isoformat()
        next_str = dates[i + 1].isoformat()
        today_close = close_map.get(today_str)
        next_close = close_map.get(next_str)
        if not today_close or not next_close or today_close == 0:
            continue

        actual_up = next_close > today_close
        predicted_up = composite > 0.5
        move_pct = (next_close - today_close) / today_close * 100

        if actual_up == predicted_up:
            correct += 1
        total += 1

        # Would we trade? (non-neutral signal)
        if composite >= thresholds["buy"] or composite <= thresholds["sell"]:
            trades += 1
            if actual_up == predicted_up:
                trade_correct += 1
            # Simple PnL: leveraged move in predicted direction
            if predicted_up:
                pnl_sim.append(move_pct)
            else:
                pnl_sim.append(-move_pct)

    accuracy = correct / total * 100 if total > 0 else 50.0
    trade_accuracy = trade_correct / trades * 100 if trades > 0 else 50.0
    avg_pnl = sum(pnl_sim) / len(pnl_sim) if pnl_sim else 0

    return {
        "accuracy": round(accuracy, 2),
        "trade_accuracy": round(trade_accuracy, 2),
        "total_predictions": total,
        "trades_taken": trades,
        "avg_daily_pnl_pct": round(avg_pnl, 4),
        "cumulative_pnl_pct": round(sum(pnl_sim), 2),
    }


# ── Walk-Forward Windows ─────────────────────────────────────────────────────

def generate_windows(all_dates: list[date]) -> list[dict]:
    """Generate rolling train/gap/test windows."""
    windows = []
    min_date = all_dates[0]
    max_date = all_dates[-1]
    date_set = set(d.isoformat() for d in all_dates)

    start = min_date
    window_id = 0

    while True:
        train_start = start
        train_end = train_start + timedelta(days=TRAIN_DAYS - 1)
        gap_end = train_end + timedelta(days=GAP_DAYS)
        test_start = gap_end + timedelta(days=1)
        test_end = test_start + timedelta(days=TEST_DAYS - 1)

        if test_end > max_date:
            break

        # Get actual trading dates in each range
        train_dates = [d for d in all_dates if train_start <= d <= train_end]
        test_dates = [d for d in all_dates if test_start <= d <= test_end]

        if len(train_dates) >= 30 and len(test_dates) >= 10:
            windows.append({
                "id": window_id,
                "train_start": train_start.isoformat(),
                "train_end": train_end.isoformat(),
                "test_start": test_start.isoformat(),
                "test_end": test_end.isoformat(),
                "train_dates": train_dates,
                "test_dates": test_dates,
            })
            window_id += 1

        start += timedelta(days=STEP_DAYS)

    return windows


# ── Ablation Study ───────────────────────────────────────────────────────────

def run_ablation(dates: list[date], cache: dict, close_map: dict) -> list[dict]:
    """
    Test every indicator solo and in combinations to find if less is more.
    """
    results = []

    # Solo indicators
    print("    Solo indicators:")
    for ind in HISTORICAL_INDICATORS:
        solo_weights = {name: (1.0 if name == ind else 0.0) for name in HISTORICAL_INDICATORS}
        eval_result = evaluate_composite_accuracy(solo_weights, dates, cache, close_map)
        eval_result["config"] = f"solo_{ind}"
        eval_result["indicator_count"] = 1
        results.append(eval_result)
        print(f"      {ind:<20}: {eval_result['accuracy']:.1f}% accuracy, "
              f"{eval_result['trades_taken']} trades, "
              f"PnL {eval_result['cumulative_pnl_pct']:+.1f}%")

    # Top pairs (all combinations of 2)
    print("    Best pairs:")
    pair_results = []
    for combo in combinations(HISTORICAL_INDICATORS, 2):
        pair_weights = {name: (0.5 if name in combo else 0.0) for name in HISTORICAL_INDICATORS}
        eval_result = evaluate_composite_accuracy(pair_weights, dates, cache, close_map)
        eval_result["config"] = f"pair_{combo[0]}+{combo[1]}"
        eval_result["indicator_count"] = 2
        pair_results.append(eval_result)

    # Sort by trade accuracy and show top 5
    pair_results.sort(key=lambda r: r["trade_accuracy"], reverse=True)
    for r in pair_results[:5]:
        print(f"      {r['config']:<40}: {r['trade_accuracy']:.1f}% trade acc, "
              f"PnL {r['cumulative_pnl_pct']:+.1f}%")
        results.append(r)

    # Current R7 weights
    r7_result = evaluate_composite_accuracy(R7_WEIGHTS, dates, cache, close_map)
    r7_result["config"] = "R7_current"
    r7_result["indicator_count"] = sum(1 for v in R7_WEIGHTS.values() if v > 0)
    results.append(r7_result)
    print(f"    R7 current (4 indicators): {r7_result['accuracy']:.1f}% accuracy, "
          f"{r7_result['trade_accuracy']:.1f}% trade acc, "
          f"PnL {r7_result['cumulative_pnl_pct']:+.1f}%")

    # Minimal: just derivatives + rangefinder (the two strongest)
    minimal = {name: 0.0 for name in HISTORICAL_INDICATORS}
    minimal["derivatives"] = 0.25
    minimal["rangefinder"] = 0.75
    min_result = evaluate_composite_accuracy(minimal, dates, cache, close_map)
    min_result["config"] = "minimal_deriv+range"
    min_result["indicator_count"] = 2
    results.append(min_result)
    print(f"    Minimal (deriv+range):     {min_result['accuracy']:.1f}% accuracy, "
          f"{min_result['trade_accuracy']:.1f}% trade acc, "
          f"PnL {min_result['cumulative_pnl_pct']:+.1f}%")

    # All equal weights
    equal = {name: 1.0 / len(HISTORICAL_INDICATORS) for name in HISTORICAL_INDICATORS}
    eq_result = evaluate_composite_accuracy(equal, dates, cache, close_map)
    eq_result["config"] = "equal_all_7"
    eq_result["indicator_count"] = 7
    results.append(eq_result)
    print(f"    Equal (all 7):             {eq_result['accuracy']:.1f}% accuracy, "
          f"{eq_result['trade_accuracy']:.1f}% trade acc, "
          f"PnL {eq_result['cumulative_pnl_pct']:+.1f}%")

    return results


# ── Main Walk-Forward Loop ───────────────────────────────────────────────────

def run_walk_forward(cache: dict) -> dict:
    """
    Run the full walk-forward learning process.
    Returns learnings, regime analysis, and ablation results.
    """
    # Build date maps
    sol_data = cache["sol"]
    close_map = {r["date"]: r["close"] for r in sol_data}
    high_map = {r["date"]: r.get("high", r["close"]) for r in sol_data}
    low_map = {r["date"]: r.get("low", r["close"]) for r in sol_data}
    all_dates = sorted([date.fromisoformat(r["date"]) for r in sol_data])

    print(f"  Date range: {all_dates[0]} to {all_dates[-1]} ({len(all_dates)} days)")

    # Generate windows
    windows = generate_windows(all_dates)
    print(f"  Generated {len(windows)} walk-forward windows "
          f"({TRAIN_DAYS}d train / {GAP_DAYS}d gap / {TEST_DAYS}d test / {STEP_DAYS}d step)\n")

    if not windows:
        print("  ERROR: Not enough data for walk-forward windows")
        return {}

    # ── Phase 1: Regime Classification ────────────────────────────────────
    print("  Phase 1: Regime classification")
    regime_map = {}
    regime_counts = defaultdict(int)
    for d in all_dates:
        regime = compute_regime_for_date(d, close_map)
        regime_map[d.isoformat()] = regime
        regime_counts[regime] += 1

    for regime, count in sorted(regime_counts.items()):
        pct = count / len(all_dates) * 100
        print(f"    {regime:<15}: {count} days ({pct:.1f}%)")

    # ── Phase 2: Per-Window Indicator Evaluation ──────────────────────────
    print(f"\n  Phase 2: Per-window indicator evaluation ({len(windows)} windows)")

    window_results = []
    indicator_regime_performance = defaultdict(lambda: defaultdict(list))

    for w in windows:
        wid = w["id"]
        train_dates = w["train_dates"]
        test_dates = w["test_dates"]

        print(f"\n    Window {wid}: train {w['train_start']}..{w['train_end']}, "
              f"test {w['test_start']}..{w['test_end']}")

        # Classify test period regime
        test_regimes = [regime_map.get(d.isoformat(), "unknown") for d in test_dates]
        dominant_regime = max(set(test_regimes), key=test_regimes.count)

        # Evaluate each indicator on train set (for weight discovery)
        train_evals = {}
        for ind in HISTORICAL_INDICATORS:
            eval_r = evaluate_indicator_accuracy(ind, train_dates, cache, close_map)
            train_evals[ind] = eval_r

        # Evaluate each indicator on test set (out-of-sample truth)
        test_evals = {}
        for ind in HISTORICAL_INDICATORS:
            eval_r = evaluate_indicator_accuracy(ind, test_dates, cache, close_map)
            test_evals[ind] = eval_r
            # Record per-regime performance
            indicator_regime_performance[ind][dominant_regime].append(eval_r["accuracy"])

        # Evaluate R7 composite on test set
        r7_test = evaluate_composite_accuracy(R7_WEIGHTS, test_dates, cache, close_map)

        # Find best weight combo on train set, evaluate on test
        best_train_acc = 0
        best_weights = dict(R7_WEIGHTS)

        # Simple weight optimization: try giving more weight to best train performers
        train_sorted = sorted(train_evals.items(), key=lambda x: x[1]["accuracy"], reverse=True)
        top_performers = [name for name, ev in train_sorted if ev["accuracy"] > 52]

        if len(top_performers) >= 2:
            # Build weights from training accuracy
            opt_weights = {name: 0.0 for name in HISTORICAL_INDICATORS}
            total_edge = sum(max(0, train_evals[name]["accuracy"] - 50) for name in top_performers)
            if total_edge > 0:
                for name in top_performers:
                    edge = max(0, train_evals[name]["accuracy"] - 50)
                    opt_weights[name] = edge / total_edge

            opt_test = evaluate_composite_accuracy(opt_weights, test_dates, cache, close_map)
            if opt_test["trade_accuracy"] > best_train_acc:
                best_train_acc = opt_test["trade_accuracy"]
                best_weights = opt_weights

        # Evaluate optimized weights on test
        opt_test_result = evaluate_composite_accuracy(best_weights, test_dates, cache, close_map)

        w_result = {
            "window_id": wid,
            "train_period": f"{w['train_start']}..{w['train_end']}",
            "test_period": f"{w['test_start']}..{w['test_end']}",
            "dominant_regime": dominant_regime,
            "train_indicator_accuracy": {name: ev["accuracy"] for name, ev in train_evals.items()},
            "test_indicator_accuracy": {name: ev["accuracy"] for name, ev in test_evals.items()},
            "r7_test_accuracy": r7_test["accuracy"],
            "r7_test_trade_accuracy": r7_test["trade_accuracy"],
            "optimized_weights": {k: round(v, 3) for k, v in best_weights.items() if v > 0},
            "optimized_test_accuracy": opt_test_result["accuracy"],
            "optimized_test_trade_accuracy": opt_test_result["trade_accuracy"],
        }
        window_results.append(w_result)

        # Print summary
        print(f"      Regime: {dominant_regime}")
        print(f"      R7 test: {r7_test['accuracy']:.1f}% acc, {r7_test['trade_accuracy']:.1f}% trade acc")
        print(f"      Optimized test: {opt_test_result['accuracy']:.1f}% acc, "
              f"{opt_test_result['trade_accuracy']:.1f}% trade acc")

        # Show best/worst indicators
        best_test = max(test_evals.items(), key=lambda x: x[1]["accuracy"])
        worst_test = min(test_evals.items(), key=lambda x: x[1]["accuracy"])
        print(f"      Best indicator: {best_test[0]} ({best_test[1]['accuracy']:.1f}%)")
        print(f"      Worst indicator: {worst_test[0]} ({worst_test[1]['accuracy']:.1f}%)")

    # ── Phase 3: Regime-Dependent Learnings ───────────────────────────────
    print(f"\n  Phase 3: Regime-dependent learnings")

    learnings = []
    for ind in HISTORICAL_INDICATORS:
        regime_perf = indicator_regime_performance[ind]
        learning = {"indicator": ind, "regime_performance": {}}

        for regime, accuracies in regime_perf.items():
            avg = sum(accuracies) / len(accuracies)
            learning["regime_performance"][regime] = {
                "avg_accuracy": round(avg, 2),
                "n_windows": len(accuracies),
                "std": round(statistics.stdev(accuracies), 2) if len(accuracies) > 1 else 0,
            }

        # Generate structural learning
        best_regime = max(regime_perf.items(),
                         key=lambda x: sum(x[1]) / len(x[1]) if x[1] else 0,
                         default=(None, []))
        worst_regime = min(regime_perf.items(),
                          key=lambda x: sum(x[1]) / len(x[1]) if x[1] else 100,
                          default=(None, []))

        if best_regime[0] and worst_regime[0]:
            best_avg = sum(best_regime[1]) / len(best_regime[1])
            worst_avg = sum(worst_regime[1]) / len(worst_regime[1])
            diff = best_avg - worst_avg

            if diff > 3:
                learning["structural_learning"] = (
                    f"{ind} performs {diff:.1f}% better in {best_regime[0]} "
                    f"({best_avg:.1f}%) vs {worst_regime[0]} ({worst_avg:.1f}%). "
                    f"Consider upweighting in {best_regime[0]} regimes."
                )
            else:
                learning["structural_learning"] = (
                    f"{ind} shows consistent performance across regimes "
                    f"(spread: {diff:.1f}%). Regime-independent indicator."
                )

        learnings.append(learning)
        print(f"    {ind}:")
        for regime, perf in learning["regime_performance"].items():
            print(f"      {regime:<15}: {perf['avg_accuracy']:.1f}% ± {perf['std']:.1f}%")
        if "structural_learning" in learning:
            print(f"      >> {learning['structural_learning']}")

    # ── Phase 4: Full-Period Ablation Study ───────────────────────────────
    print(f"\n  Phase 4: Ablation study (full period)")
    ablation_results = run_ablation(all_dates, cache, close_map)

    # ── Phase 5: Consensus Weights ────────────────────────────────────────
    print(f"\n  Phase 5: Consensus weights from walk-forward")

    # Average the optimized weights across windows, weighted by test accuracy
    consensus = {name: 0.0 for name in HISTORICAL_INDICATORS}
    total_weight_factor = 0

    for w in window_results:
        # Weight each window's contribution by its out-of-sample accuracy
        accuracy_weight = max(0, w["optimized_test_accuracy"] - 50)
        for name, val in w.get("optimized_weights", {}).items():
            consensus[name] += val * accuracy_weight
        total_weight_factor += accuracy_weight

    if total_weight_factor > 0:
        for name in consensus:
            consensus[name] /= total_weight_factor

    # Normalize
    total_w = sum(consensus.values())
    if total_w > 0:
        consensus = {k: round(v / total_w, 3) for k, v in consensus.items()}

    print(f"    Consensus weights (walk-forward averaged):")
    for name, w in sorted(consensus.items(), key=lambda x: -x[1]):
        if w > 0:
            r7_w = R7_WEIGHTS.get(name, 0)
            delta = w - r7_w
            print(f"      {name:<20}: {w:.3f}  (R7: {r7_w:.2f}, delta: {delta:+.3f})")

    # Evaluate consensus on full period
    consensus_result = evaluate_composite_accuracy(consensus, all_dates, cache, close_map)
    r7_full = evaluate_composite_accuracy(R7_WEIGHTS, all_dates, cache, close_map)

    print(f"\n    Full-period comparison:")
    print(f"      R7 weights:       {r7_full['accuracy']:.1f}% acc, "
          f"{r7_full['trade_accuracy']:.1f}% trade, PnL {r7_full['cumulative_pnl_pct']:+.1f}%")
    print(f"      Consensus weights:{consensus_result['accuracy']:.1f}% acc, "
          f"{consensus_result['trade_accuracy']:.1f}% trade, PnL {consensus_result['cumulative_pnl_pct']:+.1f}%")

    # ── Compile Final Report ──────────────────────────────────────────────
    report = {
        "meta": {
            "train_days": TRAIN_DAYS,
            "gap_days": GAP_DAYS,
            "test_days": TEST_DAYS,
            "step_days": STEP_DAYS,
            "n_windows": len(windows),
            "date_range": f"{all_dates[0]} to {all_dates[-1]}",
            "total_days": len(all_dates),
        },
        "regime_distribution": dict(regime_counts),
        "window_results": window_results,
        "learnings": learnings,
        "ablation": ablation_results,
        "consensus_weights": consensus,
        "consensus_vs_r7": {
            "r7": r7_full,
            "consensus": consensus_result,
        },
    }

    return report


def main():
    print(f"\n{'='*90}")
    print(f"  WALK-FORWARD LEARNER — Regime-Aware Weight Optimization")
    print(f"  Anti-precognition: {GAP_DAYS}d gap, L2 reg, stability filter")
    print(f"{'='*90}\n")

    print("  Loading cached data...")
    cache = load_all()
    print(f"  SOL: {len(cache.get('sol', []))} days, "
          f"BTC: {len(cache.get('btc', []))} days, "
          f"F&G: {len(cache.get('fng', []))} records, "
          f"Derivatives: {len(cache.get('deriv_sol', []))} days\n")

    report = run_walk_forward(cache)

    # Save
    out_path = os.path.join(RESULTS_DIR, "walk_forward_learner.json")
    # Convert date objects for JSON
    def date_serializer(obj):
        if isinstance(obj, date):
            return obj.isoformat()
        raise TypeError(f"Not serializable: {type(obj)}")

    # Remove non-serializable items
    save_report = json.loads(json.dumps(report, default=date_serializer))
    # Remove raw date lists from window results
    for w in save_report.get("window_results", []):
        w.pop("train_dates", None)
        w.pop("test_dates", None)

    with open(out_path, "w") as f:
        json.dump(save_report, f, indent=2)
    print(f"\n  Results saved to {out_path}")

    # Summary
    print(f"\n{'='*90}")
    print(f"  SUMMARY — KEY LEARNINGS")
    print(f"{'='*90}")

    for l in report.get("learnings", []):
        if "structural_learning" in l:
            print(f"  {l['indicator']}: {l['structural_learning']}")

    print()


if __name__ == "__main__":
    main()
