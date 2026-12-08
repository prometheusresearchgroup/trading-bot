#!/usr/bin/env python3
"""
manipulation_cycle_v3.py — Backtest with REAL scraped exchange balance data

Uses independently scraped exchange balance data from X (165 data points,
Nov 2024 → Mar 2026) correlated against Fear & Greed index and BTC price.

The exchange balance data is INDEPENDENT of F&G — it comes from on-chain
analysts (Glassnode, CryptoQuant, etc.) posting actual exchange reserve numbers.

THESIS TEST:
  When F&G is LOW (retail fear) AND exchange supply is DECLINING (whale accumulation),
  does price subsequently RISE?

  When F&G is HIGH (retail greed) AND exchange supply is INCREASING (whale distribution),
  does price subsequently FALL?
"""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("manipulation_v3")

CACHE_DIR = Path(__file__).parent / "cache"
RESULTS_DIR = Path(__file__).parent / "results"


def load_all():
    """Load and align all data sources."""
    # BTC OHLCV
    with open(CACHE_DIR / "ohlcv_bitcoin.json") as f:
        prices = {r["date"][:10]: r for r in json.load(f) if r.get("date")}

    # Fear & Greed
    with open(CACHE_DIR / "fear_greed.json") as f:
        raw = json.load(f)
        entries = raw if isinstance(raw, list) else raw.get("data", [])
        fg = {e["date"][:10]: int(e["value"]) for e in entries if e.get("date")}

    # Scraped exchange balance (sparse — need to interpolate trend)
    with open(CACHE_DIR / "btc_exchange_balance_historical.json") as f:
        raw_balance = json.load(f)

    # Build daily exchange supply trend from sparse data
    # For each day, find the nearest data points and determine if supply
    # was trending up or down in that period
    exchange_trend = _build_daily_trend(raw_balance)

    # Find overlapping dates
    all_dates = sorted(set(prices.keys()) & set(fg.keys()) & set(exchange_trend.keys()))
    logger.info("Overlapping dates: %d (%s to %s)", len(all_dates),
                all_dates[0] if all_dates else "?", all_dates[-1] if all_dates else "?")

    return prices, fg, exchange_trend, all_dates


def _build_daily_trend(raw_data: list) -> dict:
    """Build a daily trend signal from sparse exchange balance data.

    For each data point, we record its trend label (declining/increasing/stable).
    Between data points, we carry forward the most recent trend.
    Also compute the trend from the actual BTC values where available.

    Returns {date: {"trend": str, "btc": float or None, "confidence": float}}
    """
    # Sort by date
    points = sorted(raw_data, key=lambda x: x.get("date", ""))

    # Remove invalid entries
    valid = []
    for p in points:
        date = p.get("date", "")[:10]
        if not date or len(date) != 10:
            continue
        btc = p.get("btc_on_exchanges")
        trend = p.get("trend", "stable")
        if isinstance(btc, (int, float)) and btc > 0:
            valid.append({"date": date, "btc": btc, "trend": trend})
        elif trend in ("declining", "increasing", "stable"):
            valid.append({"date": date, "btc": None, "trend": trend})

    if not valid:
        return {}

    # Build daily timeline by carrying forward
    daily = {}
    start = datetime.strptime(valid[0]["date"], "%Y-%m-%d")
    end = datetime.strptime(valid[-1]["date"], "%Y-%m-%d")

    # Index valid points by date
    point_map = {}
    for v in valid:
        d = v["date"]
        if d not in point_map:
            point_map[d] = v
        else:
            # If multiple points on same date, prefer one with BTC value
            if v["btc"] and not point_map[d]["btc"]:
                point_map[d] = v

    # Fill daily: use nearest point's trend, with confidence decaying over distance
    current = start
    last_known_trend = "stable"
    last_known_btc = None
    days_since_data = 0

    while current <= end:
        date_str = current.strftime("%Y-%m-%d")

        if date_str in point_map:
            p = point_map[date_str]
            last_known_trend = p["trend"]
            last_known_btc = p["btc"]
            days_since_data = 0
            confidence = 1.0
        else:
            days_since_data += 1
            # Confidence decays: 1.0 at data point, 0.5 at 14 days, ~0 at 30+
            confidence = max(0.1, 1.0 - days_since_data / 30.0)

        daily[date_str] = {
            "trend": last_known_trend,
            "btc": last_known_btc,
            "confidence": round(confidence, 2),
            "days_since_data": days_since_data,
        }

        current += timedelta(days=1)

    logger.info("Built daily trend: %d days, %d with real data points",
                len(daily), sum(1 for d in daily.values() if d["days_since_data"] == 0))

    return daily


def forward_return(prices, date, days):
    target = datetime.strptime(date, "%Y-%m-%d")
    future = (target + timedelta(days=days)).strftime("%Y-%m-%d")
    entry = prices.get(date, {}).get("close")
    exit_ = prices.get(future, {}).get("close")
    if not entry or not exit_:
        return None
    return (exit_ - entry) / entry * 100


def run_backtest():
    prices, fg, exchange_trend, all_dates = load_all()

    # Only use dates with reasonably fresh exchange data (within 14 days)
    fresh_dates = [d for d in all_dates if exchange_trend[d]["days_since_data"] <= 14]
    logger.info("Dates with fresh exchange data (≤14 days old): %d of %d",
                len(fresh_dates), len(all_dates))

    phases = {
        "accumulation": [],   # F&G < 35 AND exchange declining
        "distribution": [],   # F&G > 65 AND exchange increasing
        "fear_no_accum": [],  # F&G < 35 AND exchange NOT declining (fear without whale buying)
        "greed_no_dist": [],  # F&G > 65 AND exchange NOT increasing (greed without whale selling)
        "neutral": [],
    }

    for date in fresh_dates:
        fg_val = fg[date]
        trend = exchange_trend[date]["trend"]
        conf = exchange_trend[date]["confidence"]

        ret_7d = forward_return(prices, date, 7)
        ret_14d = forward_return(prices, date, 14)
        ret_30d = forward_return(prices, date, 30)

        if ret_7d is None:
            continue

        record = {
            "date": date,
            "fg": fg_val,
            "exchange_trend": trend,
            "trend_confidence": conf,
            "price": prices[date]["close"],
            "ret_7d": round(ret_7d, 2),
            "ret_14d": round(ret_14d, 2) if ret_14d else None,
            "ret_30d": round(ret_30d, 2) if ret_30d else None,
        }

        # ACCUMULATION: Retail is scared AND whales are buying (supply declining)
        if fg_val < 35 and trend == "declining":
            phases["accumulation"].append(record)
        # DISTRIBUTION: Retail is greedy AND whales are selling (supply increasing)
        elif fg_val > 65 and trend == "increasing":
            phases["distribution"].append(record)
        # FEAR without accumulation — fear is real, not manipulation
        elif fg_val < 35 and trend != "declining":
            phases["fear_no_accum"].append(record)
        # GREED without distribution — greed is real, momentum continues
        elif fg_val > 65 and trend != "increasing":
            phases["greed_no_dist"].append(record)
        else:
            phases["neutral"].append(record)

    # Results
    print("\n" + "=" * 70)
    print("MANIPULATION CYCLE v3 — REAL EXCHANGE BALANCE DATA")
    print("=" * 70)
    print(f"Data: {fresh_dates[0]} to {fresh_dates[-1]} ({len(fresh_dates)} days with fresh data)")
    print(f"Exchange balance: REAL (scraped from X, 165 data points interpolated)")
    print(f"Independent signals: Fear&Greed (retail/news) × Exchange Supply (on-chain/whale)")
    print()

    summary = {}
    for phase, records in phases.items():
        if not records:
            print(f"\n{phase.upper()}: No occurrences")
            summary[phase] = {"count": 0}
            continue

        r7 = [r["ret_7d"] for r in records]
        r14 = [r["ret_14d"] for r in records if r["ret_14d"] is not None]
        r30 = [r["ret_30d"] for r in records if r["ret_30d"] is not None]

        avg_fg = sum(r["fg"] for r in records) / len(records)

        print(f"\n{phase.upper()} ({len(records)} days, avg F&G={avg_fg:.0f})")
        for label, vals in [("7d", r7), ("14d", r14), ("30d", r30)]:
            if vals:
                avg = sum(vals) / len(vals)
                win = sum(1 for v in vals if v > 0) / len(vals) * 100
                median = sorted(vals)[len(vals) // 2]
                print(f"  {label}: avg={avg:+.2f}%  median={median:+.2f}%  win={win:.1f}%  n={len(vals)}")

        summary[phase] = {
            "count": len(records),
            "avg_fg": round(avg_fg, 1),
            "ret_7d": {"avg": round(sum(r7)/len(r7), 2), "win": round(sum(1 for v in r7 if v > 0)/len(r7)*100, 1), "n": len(r7)} if r7 else {},
            "ret_14d": {"avg": round(sum(r14)/len(r14), 2), "win": round(sum(1 for v in r14 if v > 0)/len(r14)*100, 1), "n": len(r14)} if r14 else {},
            "ret_30d": {"avg": round(sum(r30)/len(r30), 2), "win": round(sum(1 for v in r30 if v > 0)/len(r30)*100, 1), "n": len(r30)} if r30 else {},
        }

    # THESIS TESTS
    print("\n" + "=" * 70)
    print("THESIS TEST 1: Accumulation vs Distribution")
    print("  Does buying during fear+whale_buying outperform buying during greed+whale_selling?")
    print("=" * 70)

    acc = summary.get("accumulation", {})
    dist = summary.get("distribution", {})

    for horizon in ["ret_7d", "ret_14d", "ret_30d"]:
        acc_avg = acc.get(horizon, {}).get("avg", 0)
        dist_avg = dist.get(horizon, {}).get("avg", 0)
        spread = acc_avg - dist_avg
        print(f"  {horizon}: accumulation={acc_avg:+.2f}% vs distribution={dist_avg:+.2f}% → spread={spread:+.2f}%", end="")
        if spread > 3:
            print(" ★ STRONG")
        elif spread > 0:
            print(" ~ weak")
        else:
            print(" ✗ not supported")

    print("\n" + "=" * 70)
    print("THESIS TEST 2: Divergence Value")
    print("  Does fear+whale_buying outperform fear WITHOUT whale_buying?")
    print("  This isolates the manipulation signal from simple contrarian buying.")
    print("=" * 70)

    fear_no = summary.get("fear_no_accum", {})
    for horizon in ["ret_7d", "ret_14d", "ret_30d"]:
        acc_avg = acc.get(horizon, {}).get("avg", 0)
        fear_avg = fear_no.get(horizon, {}).get("avg", 0)
        edge = acc_avg - fear_avg
        print(f"  {horizon}: accum={acc_avg:+.2f}% vs fear_no_accum={fear_avg:+.2f}% → divergence_edge={edge:+.2f}%", end="")
        if edge > 2:
            print(" ★ DIVERGENCE MATTERS")
        elif edge > 0:
            print(" ~ slight edge")
        else:
            print(" ✗ no edge from divergence")

    print("\n" + "=" * 70)
    print("THESIS TEST 3: Greed Divergence")
    print("  Does greed WITHOUT whale_selling outperform greed WITH whale_selling?")
    print("  If yes, the whale exit signal has predictive power.")
    print("=" * 70)

    greed_no = summary.get("greed_no_dist", {})
    for horizon in ["ret_7d", "ret_14d", "ret_30d"]:
        greed_avg = greed_no.get(horizon, {}).get("avg", 0)
        dist_avg = dist.get(horizon, {}).get("avg", 0)
        edge = greed_avg - dist_avg
        print(f"  {horizon}: greed_no_dist={greed_avg:+.2f}% vs distribution={dist_avg:+.2f}% → exit_signal_edge={edge:+.2f}%", end="")
        if edge > 2:
            print(" ★ EXIT SIGNAL WORKS")
        elif edge > 0:
            print(" ~ slight edge")
        else:
            print(" ✗ no exit edge")

    # Save
    RESULTS_DIR.mkdir(exist_ok=True)
    output = {
        "test": "manipulation_cycle_v3_real_data",
        "date_range": f"{fresh_dates[0]} to {fresh_dates[-1]}",
        "total_days": len(fresh_dates),
        "exchange_balance_type": "real_scraped_from_x",
        "exchange_data_points": 165,
        "summary": summary,
    }
    with open(RESULTS_DIR / "manipulation_cycle_v3.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to: {RESULTS_DIR / 'manipulation_cycle_v3.json'}")


if __name__ == "__main__":
    run_backtest()
