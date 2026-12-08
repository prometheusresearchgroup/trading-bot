"""
Regime-Stratified Backtesting — Accuracy breakdowns by market regime.

Tags each backtest day with its market regime (trending_up, trending_down, choppy)
and produces per-regime accuracy reports for each indicator and fund.

Shows WHERE the bot excels vs struggles by market condition.

Usage:
  cd /root/rhetroiluso/Market_App/trading_bot
  venv/bin/python -m backtester.regime_backtest
  venv/bin/python -m backtester.regime_backtest --load   # Skip replay, just re-analyze
"""

import os
import sys
import json
import math
import argparse
from datetime import date, timedelta
from collections import defaultdict
from dataclasses import dataclass, field, asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtester.data_cache import load_all, build_close_map, build_high_map, build_low_map
from backtester.backtest_engine import PredictionRecord, load_predictions
from backtester.results_analyzer import (
    attach_outcomes, classify_outcome, accuracy, pct_change
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
PREDICTIONS_PATH = os.path.join(RESULTS_DIR, "predictions.json")


# ── Historical regime classification ──────────────────────────────────────────

def classify_regime_for_date(target_date: date, sol_closes: dict,
                             sol_highs: dict, sol_lows: dict) -> dict:
    """
    Classify market regime for a given date using the same logic as
    engine/regime_detector.py but from cached historical data.

    Returns: {regime, confidence, sma_ratio, choppiness_index, adx_proxy}
    """
    # Need 50+ days of prior data
    dates_needed = 55
    d = target_date
    closes = []
    highs = []
    lows = []

    for offset in range(dates_needed):
        check_date = d - timedelta(days=offset)
        d_str = check_date.isoformat()
        # Look for the date or up to 3 days back (weekends)
        found = False
        for adj in range(4):
            adj_str = (check_date - timedelta(days=adj)).isoformat()
            if adj_str in sol_closes:
                closes.append(sol_closes[adj_str])
                highs.append(sol_highs.get(adj_str, sol_closes[adj_str]))
                lows.append(sol_lows.get(adj_str, sol_closes[adj_str]))
                found = True
                break
        if not found:
            break

    # Reverse to chronological order
    closes = list(reversed(closes))
    highs = list(reversed(highs))
    lows = list(reversed(lows))

    if len(closes) < 50:
        return {"regime": "unknown", "confidence": 0.0, "sma_ratio": 0.0,
                "choppiness_index": 50.0, "adx_proxy": 0.0}

    # SMA20 vs SMA50
    sma20 = sum(closes[-20:]) / 20
    sma50 = sum(closes[-50:]) / 50
    sma_ratio = (sma20 - sma50) / sma50 * 100

    # Choppiness Index (14-period)
    period = 14
    trs = []
    for i in range(-period, 0):
        tr = max(
            highs[len(highs) + i] - lows[len(lows) + i],
            abs(highs[len(highs) + i] - closes[len(closes) + i - 1]),
            abs(lows[len(lows) + i] - closes[len(closes) + i - 1]),
        )
        trs.append(tr)
    sum_tr = sum(trs)
    high_n = max(highs[-period:])
    low_n = min(lows[-period:])
    price_range = high_n - low_n

    if price_range > 0 and sum_tr > 0:
        ci = 100 * math.log10(sum_tr / price_range) / math.log10(period)
    else:
        ci = 50.0

    # ADX proxy: average absolute daily returns (20-day)
    daily_returns = [abs(closes[i] - closes[i-1]) / closes[i-1] * 100
                     for i in range(-20, 0)]
    avg_abs_return = sum(daily_returns) / len(daily_returns)

    # 3-bar hysteresis
    recent_regimes = []
    for offset in range(3):
        idx = -(offset + 1)
        r_closes = closes[:len(closes) + idx + 1]
        if len(r_closes) >= 50:
            r_sma20 = sum(r_closes[-20:]) / 20
            r_sma50 = sum(r_closes[-50:]) / 50
            r_ratio = (r_sma20 - r_sma50) / r_sma50 * 100
            if r_ratio > 1.0:
                recent_regimes.append("trending_up")
            elif r_ratio < -1.0:
                recent_regimes.append("trending_down")
            else:
                recent_regimes.append("choppy")

    # Classification
    if ci > 61.8 or avg_abs_return < 1.0:
        raw_regime = "choppy"
    elif sma_ratio > 1.0:
        raw_regime = "trending_up"
    elif sma_ratio < -1.0:
        raw_regime = "trending_down"
    else:
        raw_regime = "choppy"

    # Hysteresis
    if recent_regimes:
        from collections import Counter
        regime_counts = Counter(recent_regimes)
        most_common = regime_counts.most_common(1)[0]
        if most_common[1] >= 2:
            regime = most_common[0]
            confidence = most_common[1] / 3
        else:
            regime = raw_regime
            confidence = 0.5
    else:
        regime = raw_regime
        confidence = 0.6

    return {
        "regime": regime,
        "confidence": round(confidence, 2),
        "sma_ratio": round(sma_ratio, 2),
        "choppiness_index": round(ci, 2),
        "adx_proxy": round(avg_abs_return, 2),
    }


# ── Regime-stratified analysis ────────────────────────────────────────────────

@dataclass
class RegimeReport:
    """Complete regime-stratified analysis."""
    regime_distribution: dict = field(default_factory=dict)
    accuracy_by_regime: dict = field(default_factory=dict)
    indicator_credit_by_regime: dict = field(default_factory=dict)
    regime_transitions: list = field(default_factory=list)
    best_indicators_per_regime: dict = field(default_factory=dict)
    date_range: str = ""
    total_days: int = 0


def analyze_by_regime(records: list[PredictionRecord], cache: dict) -> RegimeReport:
    """
    Tag each prediction with its regime and produce per-regime accuracy breakdowns.
    """
    report = RegimeReport()

    sol_closes = build_close_map(cache["sol"])
    sol_highs = build_high_map(cache["sol"])
    sol_lows = build_low_map(cache["sol"])

    # Tag each record with regime
    date_regimes = {}
    for rec in records:
        d = rec.date
        if d not in date_regimes:
            target = date.fromisoformat(d)
            date_regimes[d] = classify_regime_for_date(target, sol_closes, sol_highs, sol_lows)

    dates = sorted(set(r.date for r in records))
    report.date_range = f"{dates[0]} → {dates[-1]}" if dates else ""
    report.total_days = len(dates)

    # ── 1. Regime distribution ───────────────────────────────────────────────
    regime_counts = defaultdict(int)
    for d in dates:
        regime = date_regimes.get(d, {}).get("regime", "unknown")
        regime_counts[regime] += 1
    total = len(dates)
    report.regime_distribution = {
        regime: {"days": count, "pct": round(count / total * 100, 1)}
        for regime, count in sorted(regime_counts.items(), key=lambda x: -x[1])
    }

    # ── 2. Accuracy by regime ────────────────────────────────────────────────
    for regime_name in ["trending_up", "trending_down", "choppy", "unknown"]:
        regime_dates = {d for d, r in date_regimes.items() if r.get("regime") == regime_name}
        subset = [r for r in records if r.date in regime_dates]

        if not subset:
            continue

        regime_block = {}
        for asset in ("SOL", "BTC"):
            for fund in ("short", "long"):
                key = f"{asset}/{fund}"
                fund_subset = [r for r in subset if r.asset == asset and r.fund == fund]
                if fund_subset:
                    regime_block[key] = {
                        "n": len(fund_subset),
                        "1d": accuracy([r.correct_1d for r in fund_subset if r.correct_1d]),
                        "3d": accuracy([r.correct_3d for r in fund_subset if r.correct_3d]),
                        "7d": accuracy([r.correct_7d for r in fund_subset if r.correct_7d]),
                    }

        report.accuracy_by_regime[regime_name] = regime_block

    # ── 3. Per-indicator credit by regime ────────────────────────────────────
    for regime_name in ["trending_up", "trending_down", "choppy"]:
        regime_dates = {d for d, r in date_regimes.items() if r.get("regime") == regime_name}
        subset = [r for r in records if r.date in regime_dates]

        credit = defaultdict(float)
        appearances = defaultdict(int)

        for r in subset:
            outcome = r.correct_1d
            if outcome == "inconclusive" or outcome is None:
                continue
            sign = 1.0 if outcome == "correct" else -1.0
            for ind_name, details in r.indicator_scores.items():
                eff_w = details.get("eff_weight", 0.0)
                if eff_w > 0:
                    credit[ind_name] += sign * eff_w
                    appearances[ind_name] += 1

        report.indicator_credit_by_regime[regime_name] = {
            name: {
                "net_credit": round(credit[name], 3),
                "appearances": appearances[name],
                "avg_credit": round(credit[name] / appearances[name], 4)
                              if appearances[name] else 0.0,
            }
            for name in sorted(credit, key=lambda n: credit[n], reverse=True)
        }

    # ── 4. Best indicators per regime ────────────────────────────────────────
    for regime_name, credits in report.indicator_credit_by_regime.items():
        sorted_inds = sorted(credits.items(), key=lambda x: x[1]["avg_credit"], reverse=True)
        report.best_indicators_per_regime[regime_name] = [
            {"indicator": name, "avg_credit": data["avg_credit"], "n": data["appearances"]}
            for name, data in sorted_inds[:5]
        ]

    # ── 5. Regime transitions ────────────────────────────────────────────────
    prev_regime = None
    for d in dates:
        regime = date_regimes.get(d, {}).get("regime", "unknown")
        if prev_regime and regime != prev_regime:
            report.regime_transitions.append({
                "date": d,
                "from": prev_regime,
                "to": regime,
            })
        prev_regime = regime

    return report


def print_regime_report(report: RegimeReport):
    """Pretty-print regime analysis results."""
    print("\n" + "=" * 70)
    print("  REGIME-STRATIFIED BACKTEST ANALYSIS")
    print(f"  {report.date_range}  ({report.total_days} trading days)")
    print("=" * 70)

    # Distribution
    print("\n── Regime Distribution ─────────────────────────────────────────")
    for regime, data in report.regime_distribution.items():
        bar = "█" * int(data["pct"] / 2)
        print(f"  {regime:16s}  {data['days']:3d} days  ({data['pct']:5.1f}%)  {bar}")

    # Accuracy by regime
    print("\n── Accuracy by Regime (1d, decisive outcomes) ──────────────────")
    for regime, asset_funds in report.accuracy_by_regime.items():
        print(f"\n  {regime.upper()}")
        for key, data in asset_funds.items():
            acc_1d = data.get("1d", {}).get("accuracy_pct", "N/A")
            dec_1d = data.get("1d", {}).get("decisive", 0)
            acc_7d = data.get("7d", {}).get("accuracy_pct", "N/A")
            dec_7d = data.get("7d", {}).get("decisive", 0)
            print(f"    {key:12s}  1d: {acc_1d:>5}% ({dec_1d} decisive)  "
                  f"7d: {acc_7d:>5}% ({dec_7d} decisive)")

    # Best indicators per regime
    print("\n── Best Indicators by Regime (avg credit) ─────────────────────")
    for regime, indicators in report.best_indicators_per_regime.items():
        print(f"\n  {regime.upper()}")
        for item in indicators:
            credit_str = f"{item['avg_credit']:+.4f}"
            indicator = item["indicator"]
            n = item["n"]
            marker = "✓" if item["avg_credit"] > 0 else "✗"
            print(f"    {marker} {indicator:20s}  {credit_str}  (n={n})")

    # Transitions
    if report.regime_transitions:
        print(f"\n── Regime Transitions ({len(report.regime_transitions)} total) "
              f"────────────────────")
        for t in report.regime_transitions[-10:]:
            print(f"    {t['date']}:  {t['from']} → {t['to']}")
        if len(report.regime_transitions) > 10:
            print(f"    ... ({len(report.regime_transitions) - 10} more)")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Regime-stratified backtesting")
    parser.add_argument("--load", action="store_true",
                        help="Load existing predictions (skip replay)")
    args = parser.parse_args()

    print("Loading cached data...")
    cache = load_all()

    if args.load or os.path.exists(PREDICTIONS_PATH):
        print(f"Loading predictions from {PREDICTIONS_PATH}...")
        records = load_predictions(PREDICTIONS_PATH)
    else:
        print("No predictions found. Run the backtest first:")
        print("  venv/bin/python -m backtester.run_backtest")
        return

    print(f"Loaded {len(records)} predictions")

    # Attach outcomes if not already done
    if records and records[0].correct_1d is None:
        print("Attaching price outcomes...")
        records = attach_outcomes(records, cache)

    # Run regime analysis
    print("Running regime-stratified analysis...")
    report = analyze_by_regime(records, cache)

    # Print results
    print_regime_report(report)

    # Save report
    output_path = os.path.join(RESULTS_DIR, "regime_analysis.json")
    with open(output_path, "w") as f:
        json.dump(asdict(report), f, indent=2)
    print(f"\nReport saved to {output_path}")


if __name__ == "__main__":
    main()
