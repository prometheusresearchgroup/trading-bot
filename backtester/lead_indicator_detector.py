"""
Lead Indicator Detector — Early Warning System for Regime Shifts
=================================================================
Markets don't shift "out of the blue." Before every major move, there are
precursor signals — early warning signs that precede the shift. This module
analyzes historical data to identify and quantify these lead indicators.

Studies:
  1. Regime transitions: when did the market shift from one state to another?
  2. Pre-transition indicators: what were funding rates, OI, F&G, volume
     doing N days BEFORE each transition?
  3. Cross-asset leads: does BTC/SPY move before SOL?
  4. Divergence detection: when indicators disagree with price, what follows?
  5. Composite lead score: can we build an early warning signal?

The goal is NOT directional prediction — it's regime TRANSITION prediction.
Knowing a shift is coming (even without knowing direction) allows the bot to:
  - Reduce position size before transitions
  - Widen stop losses ahead of volatile shifts
  - Shift weight profiles preemptively

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -u -m backtester.lead_indicator_detector
"""

import os
import sys
import json
import math
import statistics
from datetime import date, timedelta
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indicators.base import clamp
from backtester.data_cache import load_all, get_closes_up_to, get_volumes_up_to
from backtester.walk_forward_learner import classify_regime

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── Regime Transition Detection ─────────────────────────────────────────────

def detect_regime_transitions(sol_close_map: dict, date_range: list[date]) -> list[dict]:
    """
    Scan all dates and identify points where the market regime changes.
    Returns a list of transition events.
    """
    transitions = []
    prev_regime = None

    for d in date_range:
        closes = get_closes_up_to(sol_close_map, d, 60)
        if len(closes) < 50:
            continue

        regime = classify_regime(closes)

        if prev_regime is not None and regime != prev_regime and regime != "unknown" and prev_regime != "unknown":
            transitions.append({
                "date": d.isoformat(),
                "from_regime": prev_regime,
                "to_regime": regime,
                "price": closes[-1],
            })

        if regime != "unknown":
            prev_regime = regime

    return transitions


# ── Pre-Transition Indicator Analysis ────────────────────────────────────────

def analyze_pre_transition_indicators(
    transitions: list[dict],
    sol_close_map: dict,
    sol_vol_map: dict,
    btc_close_map: dict,
    spy_close_map: dict,
    deriv_map: dict,
    fng_records: list[dict],
    lookback_days: list[int] = [1, 3, 5, 7, 14],
) -> dict:
    """
    For each transition, analyze what indicators were doing N days before.
    Returns aggregated statistics per transition type.
    """
    fng_by_date = {r["date"]: r["value"] for r in fng_records}
    transition_types = defaultdict(list)

    for t in transitions:
        t_date = date.fromisoformat(t["date"])
        transition_type = f"{t['from_regime']}_to_{t['to_regime']}"
        signals = {"transition_date": t["date"], "price_at_transition": t["price"]}

        for lb in lookback_days:
            pre_date = t_date - timedelta(days=lb)
            prefix = f"pre_{lb}d"

            # SOL price change leading into transition
            sol_closes = get_closes_up_to(sol_close_map, t_date, lb + 5)
            pre_closes = get_closes_up_to(sol_close_map, pre_date, 5)
            if sol_closes and pre_closes:
                price_change = (sol_closes[-1] - pre_closes[-1]) / pre_closes[-1] * 100
                signals[f"{prefix}_sol_change_pct"] = round(price_change, 3)

            # SOL volume anomaly (vs 20-day average)
            sol_vols = get_volumes_up_to(sol_vol_map, pre_date, 20)
            recent_vol = get_volumes_up_to(sol_vol_map, pre_date, lb)
            if sol_vols and recent_vol and len(sol_vols) >= 10:
                avg_vol = sum(sol_vols) / len(sol_vols)
                recent_avg = sum(recent_vol) / len(recent_vol) if recent_vol else avg_vol
                vol_ratio = recent_avg / avg_vol if avg_vol > 0 else 1.0
                signals[f"{prefix}_vol_anomaly"] = round(vol_ratio, 3)

            # BTC lead signal (BTC change vs SOL change)
            btc_closes = get_closes_up_to(btc_close_map, t_date, lb + 5)
            btc_pre = get_closes_up_to(btc_close_map, pre_date, 5)
            if btc_closes and btc_pre and sol_closes and pre_closes:
                btc_change = (btc_closes[-1] - btc_pre[-1]) / btc_pre[-1] * 100
                sol_change = (sol_closes[-1] - pre_closes[-1]) / pre_closes[-1] * 100
                btc_lead = btc_change - sol_change  # positive = BTC led the move
                signals[f"{prefix}_btc_lead_pct"] = round(btc_lead, 3)

            # SPY lead signal
            spy_closes = get_closes_up_to(spy_close_map, t_date, lb + 5)
            spy_pre = get_closes_up_to(spy_close_map, pre_date, 5)
            if spy_closes and spy_pre:
                spy_change = (spy_closes[-1] - spy_pre[-1]) / spy_pre[-1] * 100
                signals[f"{prefix}_spy_change_pct"] = round(spy_change, 3)

            # Funding rate (derivatives)
            pre_date_str = pre_date.isoformat()
            if pre_date_str in deriv_map and "funding_rate_8h_avg" in deriv_map[pre_date_str]:
                fr = deriv_map[pre_date_str]["funding_rate_8h_avg"]
                signals[f"{prefix}_funding_rate"] = round(fr * 10000, 3)  # in bps

            # OI change
            if pre_date_str in deriv_map and "oi" in deriv_map[pre_date_str]:
                # Find OI lb days before pre_date
                earlier_date = (pre_date - timedelta(days=lb)).isoformat()
                if earlier_date in deriv_map and "oi" in deriv_map[earlier_date]:
                    oi_now = deriv_map[pre_date_str]["oi"]
                    oi_before = deriv_map[earlier_date]["oi"]
                    if oi_before > 0:
                        oi_change = (oi_now - oi_before) / oi_before * 100
                        signals[f"{prefix}_oi_change_pct"] = round(oi_change, 3)

            # Fear & Greed
            pre_fng = fng_by_date.get(pre_date.isoformat())
            curr_fng = fng_by_date.get(t_date.isoformat())
            if pre_fng is not None:
                signals[f"{prefix}_fng_value"] = pre_fng
            if pre_fng is not None and curr_fng is not None:
                signals[f"{prefix}_fng_change"] = curr_fng - pre_fng

        transition_types[transition_type].append(signals)

    return dict(transition_types)


# ── Cross-Asset Lead Analysis ────────────────────────────────────────────────

def analyze_cross_asset_leads(
    sol_close_map: dict,
    btc_close_map: dict,
    spy_close_map: dict,
    date_range: list[date],
) -> dict:
    """
    Measure how often BTC and SPY moves LEAD SOL moves.
    For each date: check if BTC/SPY moved significantly yesterday while SOL was flat,
    then SOL moved today.
    """
    btc_leads = {"total_days": 0, "btc_led_up": 0, "btc_led_down": 0,
                  "spy_led_up": 0, "spy_led_down": 0}
    sol_followed_btc = 0
    sol_followed_spy = 0
    total_valid = 0

    for i in range(2, len(date_range)):
        d = date_range[i]
        d_prev = date_range[i - 1]
        d_prev2 = date_range[i - 2]

        d_str = d.isoformat()
        prev_str = d_prev.isoformat()
        prev2_str = d_prev2.isoformat()

        sol_today = sol_close_map.get(d_str)
        sol_yesterday = sol_close_map.get(prev_str)
        sol_2d_ago = sol_close_map.get(prev2_str)

        btc_today = btc_close_map.get(d_str)
        btc_yesterday = btc_close_map.get(prev_str)
        btc_2d_ago = btc_close_map.get(prev2_str)

        spy_yesterday = spy_close_map.get(prev_str)
        spy_2d_ago = spy_close_map.get(prev2_str)

        if not all([sol_today, sol_yesterday, sol_2d_ago, btc_yesterday, btc_2d_ago]):
            continue

        total_valid += 1
        sol_change_today = (sol_today - sol_yesterday) / sol_yesterday * 100
        sol_change_yesterday = (sol_yesterday - sol_2d_ago) / sol_2d_ago * 100
        btc_change_yesterday = (btc_yesterday - btc_2d_ago) / btc_2d_ago * 100

        # BTC lead: BTC moved >2% yesterday while SOL moved <1%, then SOL moved today
        btc_moved = abs(btc_change_yesterday) > 2.0
        sol_flat_yesterday = abs(sol_change_yesterday) < 1.0
        sol_moved_today = abs(sol_change_today) > 1.5

        if btc_moved and sol_flat_yesterday and sol_moved_today:
            btc_leads["total_days"] += 1
            same_direction = (btc_change_yesterday > 0) == (sol_change_today > 0)
            if same_direction:
                sol_followed_btc += 1
            if btc_change_yesterday > 0:
                btc_leads["btc_led_up"] += 1
            else:
                btc_leads["btc_led_down"] += 1

        # SPY lead (similar logic)
        if spy_yesterday and spy_2d_ago:
            spy_change_yesterday = (spy_yesterday - spy_2d_ago) / spy_2d_ago * 100
            spy_moved = abs(spy_change_yesterday) > 1.5
            if spy_moved and sol_flat_yesterday and sol_moved_today:
                same_dir = (spy_change_yesterday > 0) == (sol_change_today > 0)
                if same_dir:
                    sol_followed_spy += 1
                if spy_change_yesterday > 0:
                    btc_leads["spy_led_up"] += 1
                else:
                    btc_leads["spy_led_down"] += 1

    btc_leads["total_valid_days"] = total_valid
    btc_leads["btc_follow_rate"] = round(
        sol_followed_btc / btc_leads["total_days"] * 100, 1
    ) if btc_leads["total_days"] > 0 else 0
    btc_leads["spy_follow_count"] = sol_followed_spy

    return btc_leads


# ── Divergence Detection ────────────────────────────────────────────────────

def detect_divergences(
    sol_close_map: dict,
    deriv_map: dict,
    fng_records: list[dict],
    date_range: list[date],
) -> list[dict]:
    """
    Detect divergences between price action and indicators.
    A divergence = indicator and price disagree (one rising, other falling).
    Study what happens in the 5 days after each divergence.
    """
    fng_by_date = {r["date"]: r["value"] for r in fng_records}
    divergences = []

    for i in range(7, len(date_range) - 5):
        d = date_range[i]
        d_str = d.isoformat()
        prev_7d = date_range[i - 7].isoformat()

        sol_now = sol_close_map.get(d_str)
        sol_7d_ago = sol_close_map.get(prev_7d)
        if not sol_now or not sol_7d_ago:
            continue

        sol_7d_change = (sol_now - sol_7d_ago) / sol_7d_ago * 100

        # Future outcome (5 days ahead)
        future_date = date_range[i + 5] if i + 5 < len(date_range) else date_range[-1]
        sol_future = sol_close_map.get(future_date.isoformat())
        if not sol_future:
            continue
        future_change = (sol_future - sol_now) / sol_now * 100

        # F&G divergence: F&G rising while price falling (or vice versa)
        fng_now = fng_by_date.get(d_str)
        fng_7d_ago = fng_by_date.get(prev_7d)
        if fng_now is not None and fng_7d_ago is not None:
            fng_change = fng_now - fng_7d_ago
            # Divergence: price down >3% but F&G up >5 (bullish divergence)
            if sol_7d_change < -3 and fng_change > 5:
                divergences.append({
                    "date": d_str,
                    "type": "bullish_fng_divergence",
                    "description": f"Price down {sol_7d_change:.1f}% but F&G up {fng_change:.0f}",
                    "sol_7d_change": round(sol_7d_change, 2),
                    "indicator_change": round(fng_change, 2),
                    "future_5d_change": round(future_change, 2),
                    "prediction_correct": future_change > 0,
                })
            # Price up >3% but F&G down >5 (bearish divergence)
            elif sol_7d_change > 3 and fng_change < -5:
                divergences.append({
                    "date": d_str,
                    "type": "bearish_fng_divergence",
                    "description": f"Price up {sol_7d_change:.1f}% but F&G down {fng_change:.0f}",
                    "sol_7d_change": round(sol_7d_change, 2),
                    "indicator_change": round(fng_change, 2),
                    "future_5d_change": round(future_change, 2),
                    "prediction_correct": future_change < 0,
                })

        # Funding rate divergence: deep negative funding while price stable/rising
        if d_str in deriv_map and "funding_rate_8h_avg" in deriv_map[d_str]:
            fr = deriv_map[d_str]["funding_rate_8h_avg"]
            fr_bps = fr * 10000
            # Negative funding + price up = shorts paying, could squeeze higher
            if fr_bps < -2 and sol_7d_change > 1:
                divergences.append({
                    "date": d_str,
                    "type": "negative_funding_price_up",
                    "description": f"Funding {fr_bps:.1f}bps while price up {sol_7d_change:.1f}%",
                    "sol_7d_change": round(sol_7d_change, 2),
                    "indicator_change": round(fr_bps, 2),
                    "future_5d_change": round(future_change, 2),
                    "prediction_correct": future_change > 0,  # short squeeze continuation
                })
            # Extreme positive funding + price up = over-leveraged longs
            elif fr_bps > 5 and sol_7d_change > 3:
                divergences.append({
                    "date": d_str,
                    "type": "extreme_positive_funding_top",
                    "description": f"Funding {fr_bps:.1f}bps while price up {sol_7d_change:.1f}%",
                    "sol_7d_change": round(sol_7d_change, 2),
                    "indicator_change": round(fr_bps, 2),
                    "future_5d_change": round(future_change, 2),
                    "prediction_correct": future_change < 0,  # expecting pullback
                })

        # OI spike without price movement (pressure building)
        if d_str in deriv_map and "oi" in deriv_map[d_str]:
            prev_7d_oi_date = prev_7d
            if prev_7d_oi_date in deriv_map and "oi" in deriv_map[prev_7d_oi_date]:
                oi_now = deriv_map[d_str]["oi"]
                oi_7d_ago = deriv_map[prev_7d_oi_date]["oi"]
                if oi_7d_ago > 0:
                    oi_change = (oi_now - oi_7d_ago) / oi_7d_ago * 100
                    # OI up >10% while price flat (<2%) = coiled spring
                    if oi_change > 10 and abs(sol_7d_change) < 2:
                        divergences.append({
                            "date": d_str,
                            "type": "oi_spike_price_flat",
                            "description": f"OI up {oi_change:.1f}% but price flat ({sol_7d_change:+.1f}%)",
                            "sol_7d_change": round(sol_7d_change, 2),
                            "indicator_change": round(oi_change, 2),
                            "future_5d_change": round(future_change, 2),
                            "future_5d_abs_move": round(abs(future_change), 2),
                            "prediction_correct": abs(future_change) > 3,  # big move either direction
                        })

    return divergences


# ── Statistical Summary ─────────────────────────────────────────────────────

def summarize_transitions(transition_data: dict) -> dict:
    """Compute aggregate stats for each pre-transition metric."""
    summaries = {}

    for transition_type, events in transition_data.items():
        if len(events) < 3:
            continue

        summary = {
            "count": len(events),
            "metrics": {},
        }

        # Collect all metric keys
        all_keys = set()
        for e in events:
            all_keys.update(k for k in e.keys() if k.startswith("pre_"))

        for key in sorted(all_keys):
            values = [e[key] for e in events if key in e]
            if len(values) >= 3:
                summary["metrics"][key] = {
                    "mean": round(statistics.mean(values), 3),
                    "median": round(statistics.median(values), 3),
                    "std": round(statistics.stdev(values), 3) if len(values) > 1 else 0,
                    "n": len(values),
                }

        summaries[transition_type] = summary

    return summaries


def summarize_divergences(divergences: list[dict]) -> dict:
    """Aggregate divergence detection results by type."""
    by_type = defaultdict(list)
    for d in divergences:
        by_type[d["type"]].append(d)

    summary = {}
    for div_type, events in by_type.items():
        correct = sum(1 for e in events if e.get("prediction_correct", False))
        future_changes = [e["future_5d_change"] for e in events]

        summary[div_type] = {
            "count": len(events),
            "prediction_accuracy": round(correct / len(events) * 100, 1) if events else 0,
            "avg_future_5d_change": round(statistics.mean(future_changes), 2) if future_changes else 0,
            "median_future_5d_change": round(statistics.median(future_changes), 2) if future_changes else 0,
            "std_future_5d_change": round(statistics.stdev(future_changes), 2) if len(future_changes) > 1 else 0,
            "sample_events": [{"date": e["date"], "description": e["description"],
                               "future_5d": e["future_5d_change"]}
                              for e in events[:5]],
        }

    return summary


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f"\n{'='*90}")
    print(f"  LEAD INDICATOR DETECTOR — EARLY WARNING SYSTEM")
    print(f"  Analyzing precursor patterns before market regime shifts")
    print(f"{'='*90}\n")

    # Load data
    print("  Loading daily data cache...")
    cache = load_all()

    sol_ohlcv = cache["sol"]
    sol_close_map = {r["date"]: r["close"] for r in sol_ohlcv}
    sol_vol_map = {r["date"]: r.get("volume", 0) for r in sol_ohlcv}

    btc_ohlcv = cache["btc"]
    btc_close_map = {r["date"]: r["close"] for r in btc_ohlcv}

    spy_close_map = {r["date"]: r["close"] for r in cache["spy"]}

    deriv_key = "deriv_sol"
    deriv_map = {r["date"]: r for r in cache.get(deriv_key, [])}

    fng = cache["fng"]

    # Build date range
    all_dates_str = sorted(sol_close_map.keys())
    date_range = [date.fromisoformat(d) for d in all_dates_str]
    print(f"  Date range: {date_range[0]} to {date_range[-1]} ({len(date_range)} days)")

    # ── Step 1: Detect regime transitions ──────────────────────────────────
    print(f"\n  Step 1: Detecting regime transitions...")
    transitions = detect_regime_transitions(sol_close_map, date_range)
    print(f"  Found {len(transitions)} regime transitions")

    # Count transition types
    from collections import Counter
    transition_counts = Counter(f"{t['from_regime']} -> {t['to_regime']}" for t in transitions)
    for tt, count in transition_counts.most_common():
        print(f"    {tt}: {count}")

    # ── Step 2: Pre-transition indicator analysis ──────────────────────────
    print(f"\n  Step 2: Analyzing pre-transition indicators...")
    transition_data = analyze_pre_transition_indicators(
        transitions, sol_close_map, sol_vol_map, btc_close_map,
        spy_close_map, deriv_map, fng,
    )
    transition_summary = summarize_transitions(transition_data)

    for transition_type, summary in transition_summary.items():
        print(f"\n  {transition_type} ({summary['count']} events):")
        for key, stats in list(summary["metrics"].items())[:8]:
            print(f"    {key:<35} mean={stats['mean']:>8.3f}  "
                  f"std={stats['std']:>7.3f}  n={stats['n']}")

    # ── Step 3: Cross-asset lead analysis ──────────────────────────────────
    print(f"\n  Step 3: Analyzing cross-asset leads...")
    lead_results = analyze_cross_asset_leads(
        sol_close_map, btc_close_map, spy_close_map, date_range,
    )
    print(f"  BTC-led days: {lead_results['total_days']} "
          f"(of {lead_results['total_valid_days']} valid days)")
    print(f"  SOL followed BTC direction: {lead_results['btc_follow_rate']}%")
    print(f"  BTC led up: {lead_results['btc_led_up']}  |  BTC led down: {lead_results['btc_led_down']}")
    print(f"  SPY led up: {lead_results['spy_led_up']}  |  SPY led down: {lead_results['spy_led_down']}")

    # ── Step 4: Divergence detection ───────────────────────────────────────
    print(f"\n  Step 4: Detecting indicator/price divergences...")
    divergences = detect_divergences(
        sol_close_map, deriv_map, fng, date_range,
    )
    div_summary = summarize_divergences(divergences)

    for div_type, summary in div_summary.items():
        print(f"\n  {div_type}:")
        print(f"    Count: {summary['count']}  |  "
              f"Prediction accuracy: {summary['prediction_accuracy']:.1f}%")
        print(f"    Avg future 5d change: {summary['avg_future_5d_change']:+.2f}%  |  "
              f"Std: {summary['std_future_5d_change']:.2f}%")
        for s in summary["sample_events"][:3]:
            print(f"    - {s['date']}: {s['description']} -> {s['future_5d']:+.1f}%")

    # ── Step 5: Build composite early warning signals ──────────────────────
    print(f"\n  Step 5: Identifying strongest lead indicators...")

    # Find which pre-transition metrics have strongest signal-to-noise
    snr_rankings = []
    for transition_type, summary in transition_summary.items():
        for key, stats in summary["metrics"].items():
            if stats["std"] > 0 and stats["n"] >= 5:
                snr = abs(stats["mean"]) / stats["std"]
                snr_rankings.append({
                    "transition": transition_type,
                    "metric": key,
                    "snr": round(snr, 3),
                    "mean": stats["mean"],
                    "n": stats["n"],
                })

    snr_rankings.sort(key=lambda x: x["snr"], reverse=True)

    print(f"\n  Top lead indicators by signal-to-noise ratio:")
    print(f"  {'Transition':<30} {'Metric':<35} {'SNR':>6} {'Mean':>8} {'N':>4}")
    print(f"  {'-'*85}")
    for r in snr_rankings[:20]:
        print(f"  {r['transition']:<30} {r['metric']:<35} "
              f"{r['snr']:>5.3f} {r['mean']:>+7.3f} {r['n']:>4}")

    # ── Save all results ─────────────────────────────────────────────────
    results = {
        "meta": {
            "date_range": f"{date_range[0]} to {date_range[-1]}",
            "total_days": len(date_range),
            "total_transitions": len(transitions),
        },
        "transition_counts": dict(transition_counts),
        "transitions": transitions[:50],  # sample
        "transition_summary": transition_summary,
        "cross_asset_leads": lead_results,
        "divergence_summary": div_summary,
        "divergence_events": divergences[:100],  # sample
        "lead_indicator_rankings": snr_rankings[:30],
    }

    out_path = os.path.join(RESULTS_DIR, "lead_indicators.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved to {out_path}\n")


if __name__ == "__main__":
    main()
