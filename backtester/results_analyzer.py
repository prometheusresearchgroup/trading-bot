"""
Results Analyzer
Attaches actual price outcomes to prediction records, then computes:
  - Directional accuracy (1d, 3d, 7d) split by confident calls vs guesses
  - Confidence calibration (are high-confidence calls more accurate?)
  - Per-indicator credit score (which indicators contributed to correct calls?)
  - BTC→SOL lead-lag correlation
  - Worst prediction periods

Primary "correct" metric: price moved in predicted direction AND magnitude > 1%.
Raw percentage changes are stored for any-threshold re-analysis.
"""

import sys
import os
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Optional
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtester.backtest_engine import PredictionRecord
from backtester.data_cache import load_all, build_close_map

CORRECT_THRESHOLD_PCT = 1.0   # Moves < 1% in either direction = "inconclusive"


# ── Outcome classification ─────────────────────────────────────────────────────

def classify_outcome(prediction: str, pct_change: float,
                     threshold: float = CORRECT_THRESHOLD_PCT) -> str:
    """
    "correct"      — moved in predicted direction by >= threshold%
    "wrong"        — moved in OPPOSITE direction by >= threshold%
    "inconclusive" — moved < threshold% in either direction (noise)
    """
    magnitude = abs(pct_change)
    if magnitude < threshold:
        return "inconclusive"
    moved_up = pct_change > 0
    if (prediction == "UP" and moved_up) or (prediction == "DOWN" and not moved_up):
        return "correct"
    return "wrong"


def pct_change(price_a: float, price_b: float) -> float:
    """% change from a to b."""
    if price_a == 0:
        return 0.0
    return (price_b - price_a) / price_a * 100


# ── Attach outcomes ────────────────────────────────────────────────────────────

def attach_outcomes(
    records: list[PredictionRecord],
    cache: dict = None,
) -> list[PredictionRecord]:
    """
    Fill in actual price data and outcome classifications for each prediction.
    Requires 7 extra days of price data beyond the last prediction date.
    """
    if cache is None:
        cache = load_all()

    sol_map = build_close_map(cache["sol"])
    btc_map = build_close_map(cache["btc"])

    def get_price(asset: str, d: date) -> Optional[float]:
        price_map = sol_map if asset == "SOL" else btc_map
        d_str = d.isoformat()
        # If exact date missing (weekend/holiday), look up to 3 days forward
        for offset in range(4):
            key = (d + timedelta(days=offset)).isoformat()
            if key in price_map:
                return price_map[key]
        return None

    enriched = []
    skipped  = 0

    for rec in records:
        target = date.fromisoformat(rec.date)

        p0  = get_price(rec.asset, target)
        p1d = get_price(rec.asset, target + timedelta(days=1))
        p3d = get_price(rec.asset, target + timedelta(days=3))
        p7d = get_price(rec.asset, target + timedelta(days=7))

        if p0 is None:
            skipped += 1
            continue

        rec.actual_price = round(p0, 4)

        if p1d:
            rec.pct_change_1d = round(pct_change(p0, p1d), 4)
            rec.correct_1d    = classify_outcome(rec.prediction, rec.pct_change_1d)
        if p3d:
            rec.pct_change_3d = round(pct_change(p0, p3d), 4)
            rec.correct_3d    = classify_outcome(rec.prediction, rec.pct_change_3d)
        if p7d:
            rec.pct_change_7d = round(pct_change(p0, p7d), 4)
            rec.correct_7d    = classify_outcome(rec.prediction, rec.pct_change_7d)

        enriched.append(rec)

    if skipped:
        print(f"  [warn] Skipped {skipped} records with no price data")

    return enriched


# ── Accuracy calculation helpers ───────────────────────────────────────────────

def accuracy(outcomes: list[str]) -> dict:
    """
    Given a list of "correct"/"wrong"/"inconclusive", compute:
      - accuracy among decisive outcomes (excludes inconclusive)
      - total counts
    """
    c  = outcomes.count("correct")
    w  = outcomes.count("wrong")
    i  = outcomes.count("inconclusive")
    decisive = c + w
    return {
        "correct":       c,
        "wrong":         w,
        "inconclusive":  i,
        "total":         len(outcomes),
        "decisive":      decisive,
        "accuracy_pct":  round(c / decisive * 100, 1) if decisive else None,
        "inconclusive_pct": round(i / len(outcomes) * 100, 1) if outcomes else None,
    }


# ── Main analysis ──────────────────────────────────────────────────────────────

@dataclass
class AnalysisReport:
    # Overall accuracy
    accuracy_by_asset_fund:   dict = field(default_factory=dict)
    # Confident vs guess split
    confident_vs_guess:       dict = field(default_factory=dict)
    # Calibration: accuracy by confidence quintile
    calibration:              dict = field(default_factory=dict)
    # Per-indicator credit scores
    indicator_credit:         dict = field(default_factory=dict)
    # BTC→SOL lead-lag
    btc_sol_lead_lag:         dict = field(default_factory=dict)
    # Worst periods
    worst_periods:            list = field(default_factory=list)
    # Raw counts
    total_predictions:        int = 0
    date_range:               str = ""


def analyze(records: list[PredictionRecord]) -> AnalysisReport:
    report = AnalysisReport()
    report.total_predictions = len(records)

    if not records:
        return report

    dates = sorted(set(r.date for r in records))
    report.date_range = f"{dates[0]} → {dates[-1]}"

    # ── 1. Accuracy by asset and fund ─────────────────────────────────────────
    for asset in ("SOL", "BTC"):
        for fund in ("short", "long"):
            subset = [r for r in records if r.asset == asset and r.fund == fund]
            key = f"{asset}/{fund}"
            report.accuracy_by_asset_fund[key] = {
                "1d": accuracy([r.correct_1d for r in subset if r.correct_1d]),
                "3d": accuracy([r.correct_3d for r in subset if r.correct_3d]),
                "7d": accuracy([r.correct_7d for r in subset if r.correct_7d]),
                "n":  len(subset),
            }

    # ── 2. Confident vs guess split ────────────────────────────────────────────
    for asset in ("SOL", "BTC"):
        for fund in ("short", "long"):
            subset = [r for r in records if r.asset == asset and r.fund == fund]
            confident = [r for r in subset if not r.is_guess]
            guesses   = [r for r in subset if r.is_guess]
            key = f"{asset}/{fund}"
            report.confident_vs_guess[key] = {
                "confident": {
                    "n":  len(confident),
                    "1d": accuracy([r.correct_1d for r in confident if r.correct_1d]),
                    "3d": accuracy([r.correct_3d for r in confident if r.correct_3d]),
                    "7d": accuracy([r.correct_7d for r in confident if r.correct_7d]),
                },
                "guess": {
                    "n":  len(guesses),
                    "1d": accuracy([r.correct_1d for r in guesses if r.correct_1d]),
                    "3d": accuracy([r.correct_3d for r in guesses if r.correct_3d]),
                    "7d": accuracy([r.correct_7d for r in guesses if r.correct_7d]),
                },
            }

    # ── 3. Confidence calibration ──────────────────────────────────────────────
    # Bucket into quintiles by composite_confidence
    buckets = [
        ("< 0.30",   lambda r: r.composite_confidence < 0.30),
        ("0.30-0.50", lambda r: 0.30 <= r.composite_confidence < 0.50),
        ("0.50-0.65", lambda r: 0.50 <= r.composite_confidence < 0.65),
        ("0.65-0.80", lambda r: 0.65 <= r.composite_confidence < 0.80),
        ("> 0.80",   lambda r: r.composite_confidence >= 0.80),
    ]
    for label, predicate in buckets:
        subset = [r for r in records if predicate(r)]
        report.calibration[label] = {
            "n":  len(subset),
            "1d": accuracy([r.correct_1d for r in subset if r.correct_1d]),
        }

    # ── 4. Per-indicator credit ────────────────────────────────────────────────
    # Credit: for each prediction, each indicator's contribution to the composite.
    # If prediction was correct → positive credit; if wrong → negative credit.
    # Inconclusive = 0 credit (neutral, don't penalize).
    credit: dict[str, float] = defaultdict(float)
    appearances: dict[str, int] = defaultdict(int)

    for r in records:
        outcome = r.correct_1d  # Use 1-day primary metric
        if outcome == "inconclusive" or outcome is None:
            continue

        sign = 1.0 if outcome == "correct" else -1.0

        for ind_name, details in r.indicator_scores.items():
            eff_w = details.get("eff_weight", 0.0)
            if eff_w > 0:
                credit[ind_name]      += sign * eff_w
                appearances[ind_name] += 1

    report.indicator_credit = {
        name: {
            "net_credit":   round(credit[name], 3),
            "appearances":  appearances[name],
            "avg_credit":   round(credit[name] / appearances[name], 4)
                            if appearances[name] else 0.0,
        }
        for name in sorted(credit, key=lambda n: credit[n], reverse=True)
    }

    # ── 5. BTC → SOL lead-lag ─────────────────────────────────────────────────
    # Check if BTC prediction on day D correlates with SOL actual on day D+1
    btc_by_date = {
        (r.date, r.fund): r
        for r in records if r.asset == "BTC"
    }
    sol_by_date = {
        (r.date, r.fund): r
        for r in records if r.asset == "SOL"
    }

    lead_matches_1d = {"correct": 0, "wrong": 0}
    for (d_str, fund), btc_rec in btc_by_date.items():
        d = date.fromisoformat(d_str)
        next_d = (d + timedelta(days=1)).isoformat()
        sol_next = sol_by_date.get((next_d, fund))
        if sol_next and sol_next.correct_1d in ("correct", "wrong"):
            # BTC prediction vs SOL outcome (1d shifted)
            btc_pred   = btc_rec.prediction
            sol_actual = "UP" if sol_next.pct_change_1d > 0 else "DOWN"
            if abs(sol_next.pct_change_1d) >= CORRECT_THRESHOLD_PCT:
                if btc_pred == sol_actual:
                    lead_matches_1d["correct"] += 1
                else:
                    lead_matches_1d["wrong"] += 1

    total_lead = sum(lead_matches_1d.values())
    report.btc_sol_lead_lag = {
        "btc_predicts_sol_next_day_accuracy_pct":
            round(lead_matches_1d["correct"] / total_lead * 100, 1) if total_lead else None,
        "n": total_lead,
        "interpretation": (
            "BTC is a useful leading indicator for SOL"
            if (total_lead and lead_matches_1d["correct"] / total_lead > 0.55)
            else "BTC does not reliably lead SOL in this period"
        ),
    }

    # ── 6. Worst periods ───────────────────────────────────────────────────────
    # Find the 5 calendar weeks with worst SOL/short accuracy
    weekly: dict[str, list] = defaultdict(list)
    for r in records:
        if r.asset == "SOL" and r.fund == "short" and r.correct_1d in ("correct", "wrong"):
            week = date.fromisoformat(r.date).isocalendar()
            week_key = f"{week[0]}-W{week[1]:02d}"
            weekly[week_key].append(r.correct_1d)

    week_accuracy = {}
    for week, outcomes in weekly.items():
        c = outcomes.count("correct")
        w = outcomes.count("wrong")
        if c + w >= 3:  # Need at least 3 decisive outcomes
            week_accuracy[week] = round(c / (c + w) * 100, 1)

    worst = sorted(week_accuracy.items(), key=lambda x: x[1])[:5]
    report.worst_periods = [{"week": w, "accuracy_pct": a} for w, a in worst]

    return report


# ── Formatting ─────────────────────────────────────────────────────────────────

def print_report(report: AnalysisReport, fund: str = "short") -> None:
    """Print a human-readable analysis report."""
    W = 60

    def bar(pct, width=20):
        if pct is None:
            return "N/A"
        filled = round(pct / 100 * width)
        return "█" * filled + "░" * (width - filled) + f" {pct:.1f}%"

    print("\n" + "═" * W)
    print(f"  BACKTEST ANALYSIS REPORT")
    print(f"  Period: {report.date_range}")
    print(f"  Total predictions: {report.total_predictions}")
    print(f"  Correct threshold: >{CORRECT_THRESHOLD_PCT}% price move")
    print("═" * W)

    # Accuracy table
    print(f"\n  DIRECTIONAL ACCURACY  (fund: {fund})")
    print("  " + "─" * (W - 2))
    print(f"  {'':8s}  {'1-day':^22s}  {'3-day':^22s}  {'7-day':^8s}")
    for asset in ("SOL", "BTC"):
        key  = f"{asset}/{fund}"
        data = report.accuracy_by_asset_fund.get(key, {})
        a1   = data.get("1d", {}).get("accuracy_pct")
        a3   = data.get("3d", {}).get("accuracy_pct")
        a7   = data.get("7d", {}).get("accuracy_pct")
        n    = data.get("n", 0)
        print(f"  {asset:4s} (n={n:3d})  {bar(a1)}  {bar(a3, 10)}  {a7 or 'N/A':>5}")

    # Confident vs guess
    print(f"\n  CONFIDENT vs GUESS CALLS  (1-day, {fund} fund)")
    print("  " + "─" * (W - 2))
    for asset in ("SOL", "BTC"):
        key  = f"{asset}/{fund}"
        cvg  = report.confident_vs_guess.get(key, {})
        conf = cvg.get("confident", {})
        gues = cvg.get("guess", {})
        ca   = conf.get("1d", {}).get("accuracy_pct")
        ga   = gues.get("1d", {}).get("accuracy_pct")
        cn   = conf.get("n", 0)
        gn   = gues.get("n", 0)
        print(f"  {asset} Confident (n={cn:3d}): {bar(ca, 14)}")
        print(f"  {asset} Guesses   (n={gn:3d}): {bar(ga, 14)}")

    # Confidence calibration
    print(f"\n  CONFIDENCE CALIBRATION  (1-day accuracy, all assets/{fund})")
    print("  " + "─" * (W - 2))
    for bucket, data in report.calibration.items():
        n   = data.get("n", 0)
        pct = data.get("1d", {}).get("accuracy_pct")
        print(f"  conf {bucket:10s} (n={n:4d}): {bar(pct, 15)}")

    # Per-indicator credit
    print(f"\n  PER-INDICATOR CREDIT  (SOL, 1-day, net contribution)")
    print("  " + "─" * (W - 2))
    for name, data in report.indicator_credit.items():
        net  = data["net_credit"]
        apps = data["appearances"]
        sign = "+" if net >= 0 else ""
        print(f"  {name:20s}: {sign}{net:+7.3f}  (n={apps:4d} decisive days)")

    # BTC lead-lag
    print(f"\n  BTC → SOL LEAD-LAG")
    print("  " + "─" * (W - 2))
    lag = report.btc_sol_lead_lag
    print(f"  BTC prediction → SOL next-day accuracy: "
          f"{lag.get('btc_predicts_sol_next_day_accuracy_pct') or 'N/A'}%"
          f"  (n={lag.get('n', 0)})")
    print(f"  {lag.get('interpretation', '')}")

    # Worst periods
    if report.worst_periods:
        print(f"\n  WORST PREDICTION WEEKS  (SOL/{fund}/1-day)")
        print("  " + "─" * (W - 2))
        for wp in report.worst_periods:
            print(f"  {wp['week']:10s}: {wp['accuracy_pct']:.1f}% accuracy")

    print("\n" + "═" * W)
