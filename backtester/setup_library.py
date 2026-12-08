"""
Setup Library — 3D Chess Pattern Recognition
===============================================
Identifies pre-move "setup" patterns in historical data. Markets don't shift
randomly — there are detectable structural setups before major moves, analogous
to positioning in chess before the tactical strike.

The library classifies each day into active setups based on derivatives data,
price action, and cross-asset signals. It then measures what happened in the
following 1-14 days to validate whether each setup type has predictive value.

Setup Types (derived from market microstructure research):
  1. LIQUIDATION_CASCADE_SETUP: High OI + extreme funding + compressed price
     → precedes forced liquidation cascades
  2. SHORT_SQUEEZE_SETUP: Negative funding + rising OI + price compression
     → shorts paying to maintain positions, coiled spring
  3. LONG_SQUEEZE_SETUP: Extreme positive funding + OI spike + price near high
     → over-leveraged longs, vulnerable to pullback
  4. ACCUMULATION: Volume anomaly (elevated) + price flat + OI declining
     → smart money positioning while retail exits
  5. DISTRIBUTION: Volume anomaly + price at high + declining OI
     → smart money exiting while price holds
  6. BTC_DIVERGENCE: BTC and SOL decoupling from normal correlation
     → SOL tends to re-couple within days

Regulatory note: These patterns are structural market mechanics, not
necessarily evidence of manipulation. The goal is defensive — recognizing
when conditions are dangerous for leveraged positions.

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -u -m backtester.setup_library
"""

import os
import sys
import json
import math
import statistics
from datetime import date, timedelta
from collections import defaultdict
from dataclasses import dataclass, asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtester.data_cache import load_all, get_closes_up_to, get_volumes_up_to

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


@dataclass
class Setup:
    """A detected pre-move setup pattern."""
    date: str
    setup_type: str
    strength: float          # 0.0-1.0, how many conditions are met
    description: str
    metrics: dict
    # Filled after the fact (for validation only):
    outcome_1d: float = 0.0  # price change 1 day later
    outcome_3d: float = 0.0
    outcome_5d: float = 0.0
    outcome_7d: float = 0.0
    outcome_14d: float = 0.0
    outcome_abs_5d: float = 0.0  # absolute move (for volatility prediction)


# ── Setup Detectors ──────────────────────────────────────────────────────────

def detect_liquidation_cascade_setup(
    d: date, sol_close_map: dict, deriv_map: dict, lookback: int = 7
) -> Setup | None:
    """
    High OI + extreme funding + low volatility = coiled spring for cascade.
    The setup: positions are building (OI up) but price isn't moving (vol compressed).
    When it breaks, cascading liquidations amplify the move.
    """
    d_str = d.isoformat()
    if d_str not in deriv_map:
        return None

    rec = deriv_map[d_str]
    conditions_met = 0
    total_conditions = 4
    metrics = {}

    # 1. OI increased significantly over lookback
    prev_date = (d - timedelta(days=lookback)).isoformat()
    if "oi" in rec and prev_date in deriv_map and "oi" in deriv_map[prev_date]:
        oi_change = (rec["oi"] - deriv_map[prev_date]["oi"]) / deriv_map[prev_date]["oi"] * 100
        metrics["oi_change_7d_pct"] = round(oi_change, 2)
        if oi_change > 8:  # OI up >8% in 7 days
            conditions_met += 1

    # 2. Funding rate is extreme (either direction)
    if "funding_rate_8h_avg" in rec:
        fr_bps = rec["funding_rate_8h_avg"] * 10000
        metrics["funding_rate_bps"] = round(fr_bps, 2)
        if abs(fr_bps) > 3:  # >3bps = extreme
            conditions_met += 1

    # 3. Price is compressed (low volatility over lookback)
    closes = get_closes_up_to(sol_close_map, d, lookback + 1)
    if len(closes) >= lookback:
        daily_changes = [abs(closes[i] - closes[i-1]) / closes[i-1] * 100
                        for i in range(1, len(closes))]
        avg_vol = sum(daily_changes) / len(daily_changes) if daily_changes else 999
        metrics["avg_daily_vol_pct"] = round(avg_vol, 3)
        if avg_vol < 2.5:  # compressed volatility
            conditions_met += 1

    # 4. L/S ratio is skewed (crowding on one side)
    if "ls_ratio" in rec:
        ls = rec["ls_ratio"]
        metrics["ls_ratio"] = round(ls, 3)
        if ls > 2.0 or ls < 0.5:  # heavily skewed
            conditions_met += 1

    if conditions_met < 2:
        return None

    strength = conditions_met / total_conditions
    fr_dir = "positive" if metrics.get("funding_rate_bps", 0) > 0 else "negative"
    return Setup(
        date=d_str,
        setup_type="LIQUIDATION_CASCADE_SETUP",
        strength=strength,
        description=f"OI building + {fr_dir} funding extreme + vol compressed",
        metrics=metrics,
    )


def detect_short_squeeze_setup(
    d: date, sol_close_map: dict, deriv_map: dict
) -> Setup | None:
    """
    Negative funding + rising OI + price flat/rising = shorts paying to hold.
    If price pushes up, shorts must cover → squeeze.
    """
    d_str = d.isoformat()
    if d_str not in deriv_map:
        return None

    rec = deriv_map[d_str]
    conditions_met = 0
    total_conditions = 4
    metrics = {}

    # 1. Negative funding rate (shorts are paying)
    if "funding_rate_8h_avg" in rec:
        fr_bps = rec["funding_rate_8h_avg"] * 10000
        metrics["funding_rate_bps"] = round(fr_bps, 2)
        if fr_bps < -1:
            conditions_met += 1

    # 2. Rising OI (positions building)
    prev_date = (d - timedelta(days=3)).isoformat()
    if "oi" in rec and prev_date in deriv_map and "oi" in deriv_map[prev_date]:
        oi_change = (rec["oi"] - deriv_map[prev_date]["oi"]) / deriv_map[prev_date]["oi"] * 100
        metrics["oi_change_3d_pct"] = round(oi_change, 2)
        if oi_change > 3:
            conditions_met += 1

    # 3. Price stable or rising (shorts under pressure)
    closes = get_closes_up_to(sol_close_map, d, 5)
    if len(closes) >= 4:
        price_change = (closes[-1] - closes[-4]) / closes[-4] * 100
        metrics["price_change_3d_pct"] = round(price_change, 2)
        if price_change > -1:  # not declining significantly
            conditions_met += 1

    # 4. L/S ratio tilted short (more shorts than longs)
    if "ls_ratio" in rec:
        ls = rec["ls_ratio"]
        metrics["ls_ratio"] = round(ls, 3)
        if ls < 0.8:  # more shorts than longs
            conditions_met += 1

    if conditions_met < 2:
        return None

    return Setup(
        date=d_str,
        setup_type="SHORT_SQUEEZE_SETUP",
        strength=conditions_met / total_conditions,
        description=f"Negative funding ({metrics.get('funding_rate_bps', 0):.1f}bps) + OI building + shorts crowded",
        metrics=metrics,
    )


def detect_long_squeeze_setup(
    d: date, sol_close_map: dict, deriv_map: dict
) -> Setup | None:
    """
    Extreme positive funding + high OI + price near recent high = over-leveraged longs.
    Vulnerable to pullback that triggers cascade.
    """
    d_str = d.isoformat()
    if d_str not in deriv_map:
        return None

    rec = deriv_map[d_str]
    conditions_met = 0
    total_conditions = 4
    metrics = {}

    # 1. Extreme positive funding (longs paying heavily)
    if "funding_rate_8h_avg" in rec:
        fr_bps = rec["funding_rate_8h_avg"] * 10000
        metrics["funding_rate_bps"] = round(fr_bps, 2)
        if fr_bps > 3:
            conditions_met += 1

    # 2. High OI
    prev_date = (d - timedelta(days=7)).isoformat()
    if "oi" in rec and prev_date in deriv_map and "oi" in deriv_map[prev_date]:
        oi_change = (rec["oi"] - deriv_map[prev_date]["oi"]) / deriv_map[prev_date]["oi"] * 100
        metrics["oi_change_7d_pct"] = round(oi_change, 2)
        if oi_change > 5:
            conditions_met += 1

    # 3. Price near 14-day high
    closes = get_closes_up_to(sol_close_map, d, 15)
    if len(closes) >= 14:
        current = closes[-1]
        high_14d = max(closes[-14:])
        low_14d = min(closes[-14:])
        rng = high_14d - low_14d
        if rng > 0:
            position = (current - low_14d) / rng
            metrics["range_position_14d"] = round(position, 3)
            if position > 0.75:  # near the top
                conditions_met += 1

    # 4. L/S ratio tilted long
    if "ls_ratio" in rec:
        ls = rec["ls_ratio"]
        metrics["ls_ratio"] = round(ls, 3)
        if ls > 1.3:
            conditions_met += 1

    if conditions_met < 2:
        return None

    return Setup(
        date=d_str,
        setup_type="LONG_SQUEEZE_SETUP",
        strength=conditions_met / total_conditions,
        description=f"Positive funding ({metrics.get('funding_rate_bps', 0):.1f}bps) + longs crowded near highs",
        metrics=metrics,
    )


def detect_accumulation(
    d: date, sol_close_map: dict, sol_vol_map: dict, deriv_map: dict
) -> Setup | None:
    """
    Volume elevated but price flat + OI declining = smart money buying while retail exits.
    """
    d_str = d.isoformat()
    conditions_met = 0
    total_conditions = 3
    metrics = {}

    # 1. Volume anomaly (elevated vs 20d average)
    volumes_20d = get_volumes_up_to(sol_vol_map, d, 20)
    volumes_3d = get_volumes_up_to(sol_vol_map, d, 3)
    if volumes_20d and volumes_3d and len(volumes_20d) >= 10:
        avg_20d = sum(volumes_20d) / len(volumes_20d)
        avg_3d = sum(volumes_3d) / len(volumes_3d)
        if avg_20d > 0:
            vol_ratio = avg_3d / avg_20d
            metrics["vol_ratio_3d_vs_20d"] = round(vol_ratio, 3)
            if vol_ratio > 1.3:  # 30%+ above average
                conditions_met += 1

    # 2. Price flat
    closes = get_closes_up_to(sol_close_map, d, 8)
    if len(closes) >= 7:
        price_change = (closes[-1] - closes[-7]) / closes[-7] * 100
        metrics["price_change_7d_pct"] = round(price_change, 2)
        if abs(price_change) < 3:  # price not moving much
            conditions_met += 1

    # 3. OI declining (retail exiting)
    if d_str in deriv_map and "oi" in deriv_map[d_str]:
        prev_date = (d - timedelta(days=7)).isoformat()
        if prev_date in deriv_map and "oi" in deriv_map[prev_date]:
            oi_change = (deriv_map[d_str]["oi"] - deriv_map[prev_date]["oi"]) / deriv_map[prev_date]["oi"] * 100
            metrics["oi_change_7d_pct"] = round(oi_change, 2)
            if oi_change < -3:  # OI declining
                conditions_met += 1

    if conditions_met < 2:
        return None

    return Setup(
        date=d_str,
        setup_type="ACCUMULATION",
        strength=conditions_met / total_conditions,
        description=f"Volume elevated + price flat + OI declining (smart money positioning)",
        metrics=metrics,
    )


def detect_distribution(
    d: date, sol_close_map: dict, sol_vol_map: dict, deriv_map: dict
) -> Setup | None:
    """
    Volume elevated + price near highs + OI declining = distribution phase.
    Smart money selling into strength while price holds.
    """
    d_str = d.isoformat()
    conditions_met = 0
    total_conditions = 3
    metrics = {}

    # 1. Volume elevated
    volumes_20d = get_volumes_up_to(sol_vol_map, d, 20)
    volumes_3d = get_volumes_up_to(sol_vol_map, d, 3)
    if volumes_20d and volumes_3d and len(volumes_20d) >= 10:
        avg_20d = sum(volumes_20d) / len(volumes_20d)
        avg_3d = sum(volumes_3d) / len(volumes_3d)
        if avg_20d > 0:
            vol_ratio = avg_3d / avg_20d
            metrics["vol_ratio_3d_vs_20d"] = round(vol_ratio, 3)
            if vol_ratio > 1.3:
                conditions_met += 1

    # 2. Price near 14-day high (still holding up)
    closes = get_closes_up_to(sol_close_map, d, 15)
    if len(closes) >= 14:
        current = closes[-1]
        high_14d = max(closes[-14:])
        low_14d = min(closes[-14:])
        rng = high_14d - low_14d
        if rng > 0:
            position = (current - low_14d) / rng
            metrics["range_position_14d"] = round(position, 3)
            if position > 0.65:
                conditions_met += 1

    # 3. OI declining despite price holding
    if d_str in deriv_map and "oi" in deriv_map[d_str]:
        prev_date = (d - timedelta(days=7)).isoformat()
        if prev_date in deriv_map and "oi" in deriv_map[prev_date]:
            oi_change = (deriv_map[d_str]["oi"] - deriv_map[prev_date]["oi"]) / deriv_map[prev_date]["oi"] * 100
            metrics["oi_change_7d_pct"] = round(oi_change, 2)
            if oi_change < -3:
                conditions_met += 1

    if conditions_met < 2:
        return None

    return Setup(
        date=d_str,
        setup_type="DISTRIBUTION",
        strength=conditions_met / total_conditions,
        description=f"Volume elevated + price near highs + OI declining (smart money exiting)",
        metrics=metrics,
    )


def detect_btc_divergence(
    d: date, sol_close_map: dict, btc_close_map: dict
) -> Setup | None:
    """
    BTC and SOL decoupled from normal correlation.
    SOL tends to re-couple within days.
    """
    d_str = d.isoformat()
    metrics = {}

    sol_closes = get_closes_up_to(sol_close_map, d, 8)
    btc_closes = get_closes_up_to(btc_close_map, d, 8)

    if len(sol_closes) < 7 or len(btc_closes) < 7:
        return None

    sol_change = (sol_closes[-1] - sol_closes[-7]) / sol_closes[-7] * 100
    btc_change = (btc_closes[-1] - btc_closes[-7]) / btc_closes[-7] * 100
    divergence = sol_change - btc_change

    metrics["sol_7d_change_pct"] = round(sol_change, 2)
    metrics["btc_7d_change_pct"] = round(btc_change, 2)
    metrics["divergence_pct"] = round(divergence, 2)

    # Need significant divergence (>5%)
    if abs(divergence) < 5:
        return None

    if divergence > 0:
        desc = f"SOL outperforming BTC by {divergence:.1f}% over 7d (may revert)"
        setup_type = "BTC_DIVERGENCE_SOL_STRONG"
    else:
        desc = f"SOL underperforming BTC by {abs(divergence):.1f}% over 7d (may catch up)"
        setup_type = "BTC_DIVERGENCE_SOL_WEAK"

    strength = min(1.0, abs(divergence) / 15)  # 15%+ divergence = max strength

    return Setup(
        date=d_str,
        setup_type=setup_type,
        strength=round(strength, 3),
        description=desc,
        metrics=metrics,
    )


# ── Main scanner ─────────────────────────────────────────────────────────────

def scan_all_setups(
    sol_close_map: dict, sol_vol_map: dict, btc_close_map: dict,
    deriv_map: dict, date_range: list[date],
) -> list[Setup]:
    """Scan all dates for all setup types."""
    all_setups = []

    for d in date_range:
        detectors = [
            lambda: detect_liquidation_cascade_setup(d, sol_close_map, deriv_map),
            lambda: detect_short_squeeze_setup(d, sol_close_map, deriv_map),
            lambda: detect_long_squeeze_setup(d, sol_close_map, deriv_map),
            lambda: detect_accumulation(d, sol_close_map, sol_vol_map, deriv_map),
            lambda: detect_distribution(d, sol_close_map, sol_vol_map, deriv_map),
            lambda: detect_btc_divergence(d, sol_close_map, btc_close_map),
        ]

        for detect in detectors:
            try:
                setup = detect()
                if setup:
                    all_setups.append(setup)
            except Exception:
                pass

    return all_setups


def fill_outcomes(setups: list[Setup], sol_close_map: dict):
    """Fill in what actually happened after each setup was detected."""
    for setup in setups:
        d = date.fromisoformat(setup.date)
        current_price_list = get_closes_up_to(sol_close_map, d, 1)
        if not current_price_list:
            continue
        current_price = current_price_list[-1]

        for days, attr in [(1, "outcome_1d"), (3, "outcome_3d"),
                           (5, "outcome_5d"), (7, "outcome_7d"),
                           (14, "outcome_14d")]:
            future_date = d + timedelta(days=days)
            future_list = get_closes_up_to(sol_close_map, future_date, 1)
            if future_list:
                change = (future_list[-1] - current_price) / current_price * 100
                setattr(setup, attr, round(change, 2))

        setup.outcome_abs_5d = round(abs(setup.outcome_5d), 2)


def analyze_setup_type(setups: list[Setup], setup_type: str) -> dict:
    """Compute statistics for a specific setup type."""
    filtered = [s for s in setups if s.setup_type == setup_type]
    if not filtered:
        return {"count": 0}

    outcomes_5d = [s.outcome_5d for s in filtered]
    outcomes_abs_5d = [s.outcome_abs_5d for s in filtered]
    strengths = [s.strength for s in filtered]

    # Directional bias
    positive_5d = sum(1 for o in outcomes_5d if o > 0)
    negative_5d = sum(1 for o in outcomes_5d if o < 0)

    # Strong setups (strength > 0.5) vs weak
    strong = [s for s in filtered if s.strength > 0.5]
    strong_outcomes = [s.outcome_5d for s in strong]

    result = {
        "count": len(filtered),
        "avg_strength": round(statistics.mean(strengths), 3),
        "outcome_5d": {
            "mean": round(statistics.mean(outcomes_5d), 2),
            "median": round(statistics.median(outcomes_5d), 2),
            "std": round(statistics.stdev(outcomes_5d), 2) if len(outcomes_5d) > 1 else 0,
            "positive_pct": round(positive_5d / len(outcomes_5d) * 100, 1),
            "negative_pct": round(negative_5d / len(outcomes_5d) * 100, 1),
        },
        "avg_abs_move_5d": round(statistics.mean(outcomes_abs_5d), 2),
        "outcome_1d_mean": round(statistics.mean(s.outcome_1d for s in filtered), 2),
        "outcome_7d_mean": round(statistics.mean(s.outcome_7d for s in filtered), 2),
        "outcome_14d_mean": round(statistics.mean(s.outcome_14d for s in filtered), 2),
    }

    if strong:
        result["strong_setups"] = {
            "count": len(strong),
            "outcome_5d_mean": round(statistics.mean(strong_outcomes), 2),
        }

    # Sample events
    result["sample_events"] = [
        {"date": s.date, "strength": s.strength, "desc": s.description,
         "5d": s.outcome_5d, "14d": s.outcome_14d}
        for s in sorted(filtered, key=lambda x: x.strength, reverse=True)[:5]
    ]

    return result


def main():
    print(f"\n{'='*90}")
    print(f"  SETUP LIBRARY — 3D CHESS PATTERN RECOGNITION")
    print(f"  Identifying pre-move setup patterns in historical data")
    print(f"{'='*90}\n")

    # Load data
    print("  Loading data...")
    cache = load_all()

    sol_ohlcv = cache["sol"]
    sol_close_map = {r["date"]: r["close"] for r in sol_ohlcv}
    sol_vol_map = {r["date"]: r.get("volume", 0) for r in sol_ohlcv}
    btc_close_map = {r["date"]: r["close"] for r in cache["btc"]}
    deriv_map = {r["date"]: r for r in cache.get("deriv_sol", [])}

    all_dates_str = sorted(sol_close_map.keys())
    date_range = [date.fromisoformat(d) for d in all_dates_str]
    # Start from day 30 to have enough lookback
    date_range = date_range[30:]

    print(f"  Scanning {len(date_range)} days for setup patterns...")

    # Scan
    setups = scan_all_setups(sol_close_map, sol_vol_map, btc_close_map,
                             deriv_map, date_range)
    print(f"  Found {len(setups)} setup instances")

    # Fill outcomes
    print("  Filling outcomes (what happened after each setup)...")
    fill_outcomes(setups, sol_close_map)

    # Count by type
    from collections import Counter
    type_counts = Counter(s.setup_type for s in setups)
    for st, count in type_counts.most_common():
        print(f"    {st:<30} {count:>4}")

    # Analyze each type
    print(f"\n{'='*90}")
    print(f"  SETUP TYPE ANALYSIS — What happens after each setup?")
    print(f"{'='*90}")

    all_analyses = {}
    setup_types = list(type_counts.keys())

    for st in setup_types:
        analysis = analyze_setup_type(setups, st)
        all_analyses[st] = analysis

        if analysis["count"] < 3:
            continue

        o = analysis["outcome_5d"]
        print(f"\n  {st} ({analysis['count']} occurrences, avg strength {analysis['avg_strength']:.2f}):")
        print(f"    5-day outcome: mean {o['mean']:+.2f}%, median {o['median']:+.2f}%, "
              f"std {o['std']:.2f}%")
        print(f"    Direction:     {o['positive_pct']:.0f}% positive / {o['negative_pct']:.0f}% negative")
        print(f"    Avg absolute move 5d: {analysis['avg_abs_move_5d']:.2f}% "
              f"(volatility predictor)")
        print(f"    Timeframe:     1d {analysis['outcome_1d_mean']:+.2f}% | "
              f"7d {analysis['outcome_7d_mean']:+.2f}% | "
              f"14d {analysis['outcome_14d_mean']:+.2f}%")

        if "strong_setups" in analysis:
            ss = analysis["strong_setups"]
            print(f"    Strong setups: {ss['count']} instances, "
                  f"5d mean {ss['outcome_5d_mean']:+.2f}%")

        print(f"    Top events:")
        for e in analysis["sample_events"][:3]:
            print(f"      {e['date']} (str={e['strength']:.2f}): "
                  f"{e['desc'][:60]} -> 5d {e['5d']:+.1f}%, 14d {e['14d']:+.1f}%")

    # ── Predictive value assessment ──────────────────────────────────────────
    print(f"\n{'='*90}")
    print(f"  PREDICTIVE VALUE RANKING")
    print(f"{'='*90}")

    rankings = []
    for st, analysis in all_analyses.items():
        if analysis["count"] < 5:
            continue
        o = analysis["outcome_5d"]
        # Signal-to-noise ratio for directional prediction
        if o["std"] > 0:
            dir_snr = abs(o["mean"]) / o["std"]
        else:
            dir_snr = 0
        # Volatility prediction value (do setups predict bigger moves?)
        vol_value = analysis["avg_abs_move_5d"]
        # Directional skew (how one-sided are outcomes?)
        skew = abs(o["positive_pct"] - 50)

        rankings.append({
            "setup_type": st,
            "count": analysis["count"],
            "directional_snr": round(dir_snr, 3),
            "volatility_value": round(vol_value, 2),
            "directional_skew": round(skew, 1),
            "mean_5d": o["mean"],
            "use_case": "direction" if dir_snr > 0.3 else "volatility" if vol_value > 5 else "weak",
        })

    rankings.sort(key=lambda r: max(r["directional_snr"], r["volatility_value"] / 10), reverse=True)

    print(f"  {'Setup Type':<30} {'N':>4} {'Dir SNR':>8} {'Vol Value':>10} "
          f"{'Skew':>6} {'Mean 5d':>8} {'Use Case':>12}")
    print(f"  {'-'*85}")
    for r in rankings:
        print(f"  {r['setup_type']:<30} {r['count']:>4} {r['directional_snr']:>7.3f} "
              f"{r['volatility_value']:>9.2f}% {r['directional_skew']:>5.1f}% "
              f"{r['mean_5d']:>+7.2f}% {r['use_case']:>12}")

    # Save
    results = {
        "meta": {
            "date_range": f"{date_range[0]} to {date_range[-1]}",
            "total_setups": len(setups),
            "setup_types_found": len(type_counts),
        },
        "setup_counts": dict(type_counts),
        "analyses": all_analyses,
        "rankings": rankings,
        "all_setups": [asdict(s) for s in setups],
    }

    out_path = os.path.join(RESULTS_DIR, "setup_library.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved to {out_path}\n")


if __name__ == "__main__":
    main()
