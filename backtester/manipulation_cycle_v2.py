#!/usr/bin/env python3
"""
manipulation_cycle_v2.py — Backtest with INDEPENDENT data streams

Instead of synthetic exchange balance, uses:
  - Fear & Greed Index (retail sentiment / news impact)
  - Funding Rate (independent: who is paying whom in derivatives)
  - Open Interest (independent: are positions growing or shrinking)
  - Price (BTC daily OHLCV)

THESIS TEST (v2):
  ACCUMULATION = F&G < 35 (retail fear, negative news) AND funding negative
                 (retail is short) AND OI rising (new positions = institutional entry)
  DISTRIBUTION = F&G > 65 (retail greed, positive news) AND funding very positive
                 (retail paying to stay long) AND OI declining (positions closing)

Key: F&G and funding rate are INDEPENDENT signals. F&G reflects news/sentiment.
     Funding reflects actual money positioning. Their DIVERGENCE is the signal.
"""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("manipulation_v2")

CACHE_DIR = Path(__file__).parent / "cache"
RESULTS_DIR = Path(__file__).parent / "results"


def load_data():
    """Load all data sources and align by date."""
    # BTC OHLCV
    with open(CACHE_DIR / "ohlcv_bitcoin.json") as f:
        ohlcv = {r["date"][:10]: r for r in json.load(f) if r.get("date")}

    # Fear & Greed
    with open(CACHE_DIR / "fear_greed.json") as f:
        raw = json.load(f)
        entries = raw if isinstance(raw, list) else raw.get("data", [])
        fg = {e["date"][:10]: int(e["value"]) for e in entries if e.get("date")}

    # Derivatives (funding rate, OI, L/S ratio)
    with open(CACHE_DIR / "deriv_btc.json") as f:
        deriv_raw = json.load(f)
        deriv = {}
        for r in deriv_raw:
            date = r.get("date", "")[:10]
            if date:
                deriv[date] = {
                    "funding": r.get("funding_rate_8h_avg", 0),
                    "oi": r.get("oi"),
                    "ls_ratio": r.get("ls_ratio"),
                }

    # Find overlapping dates with all three sources
    all_dates = sorted(set(ohlcv.keys()) & set(fg.keys()) & set(deriv.keys()))
    logger.info("Overlapping dates: %d (%s to %s)", len(all_dates),
                all_dates[0] if all_dates else "?", all_dates[-1] if all_dates else "?")

    return ohlcv, fg, deriv, all_dates


def compute_oi_trend(deriv: dict, date: str, all_dates: list, lookback: int = 7) -> float:
    """Compute OI percent change over lookback days. Returns None if OI not available."""
    idx = all_dates.index(date) if date in all_dates else -1
    if idx < lookback:
        return None

    start_date = all_dates[idx - lookback]
    start_oi = deriv.get(start_date, {}).get("oi")
    end_oi = deriv.get(date, {}).get("oi")

    if not start_oi or not end_oi or start_oi == 0:
        return None

    return (end_oi - start_oi) / start_oi * 100


def forward_return(ohlcv: dict, date: str, days: int) -> float:
    """Forward return from date."""
    target = datetime.strptime(date, "%Y-%m-%d")
    future = (target + timedelta(days=days)).strftime("%Y-%m-%d")
    entry = ohlcv.get(date, {}).get("close")
    exit_ = ohlcv.get(future, {}).get("close")
    if not entry or not exit_:
        return None
    return (exit_ - entry) / entry * 100


def run_backtest():
    """Run the divergence-based manipulation cycle test."""
    ohlcv, fg, deriv, all_dates = load_data()

    # Classification buckets
    phases = {
        "accumulation": [],     # Fear + negative funding (divergence: retail scared, smart $ entering)
        "distribution": [],     # Greed + very positive funding (convergence: retail paying to stay long)
        "fear_aligned": [],     # Fear + positive funding (no divergence: everyone agrees bearish)
        "greed_aligned": [],    # Greed + negative funding (no divergence: rare)
        "neutral": [],          # F&G 35-65
    }

    for date in all_dates:
        fg_val = fg[date]
        funding = deriv[date].get("funding", 0)
        oi_trend = compute_oi_trend(deriv, date, all_dates, lookback=7)
        ls_ratio = deriv[date].get("ls_ratio")

        ret_7d = forward_return(ohlcv, date, 7)
        ret_14d = forward_return(ohlcv, date, 14)
        ret_30d = forward_return(ohlcv, date, 30)

        if ret_7d is None:
            continue

        record = {
            "date": date,
            "fg": fg_val,
            "funding": round(funding * 100, 4),  # as percentage
            "oi_trend_7d": round(oi_trend, 2) if oi_trend is not None else None,
            "ls_ratio": round(ls_ratio, 3) if ls_ratio else None,
            "price": ohlcv[date]["close"],
            "ret_7d": round(ret_7d, 2),
            "ret_14d": round(ret_14d, 2) if ret_14d else None,
            "ret_30d": round(ret_30d, 2) if ret_30d else None,
        }

        # ACCUMULATION: Retail is scared (F&G < 35) AND funding is negative or near-zero
        # (shorts dominating = retail is bearish) — this is the divergence signal
        # Smart money is quietly buying while retail panics
        if fg_val < 35 and funding < 0.0001:
            phases["accumulation"].append(record)
        # DISTRIBUTION: Retail is greedy (F&G > 65) AND funding is high positive
        # (longs paying premium = retail is euphoric) — smart money exits into retail buying
        elif fg_val > 65 and funding > 0.0002:
            phases["distribution"].append(record)
        # FEAR ALIGNED: Everyone agrees bearish (F&G low, funding also positive = longs paying)
        elif fg_val < 35 and funding >= 0.0001:
            phases["fear_aligned"].append(record)
        # GREED ALIGNED: Rare — greed but shorts dominating
        elif fg_val > 65 and funding <= 0.0002:
            phases["greed_aligned"].append(record)
        else:
            phases["neutral"].append(record)

    # Compute stats
    print("\n" + "=" * 70)
    print("MANIPULATION CYCLE v2 — INDEPENDENT SIGNAL DIVERGENCE TEST")
    print("=" * 70)
    print(f"Data: {all_dates[0]} to {all_dates[-1]} ({len(all_dates)} days)")
    print(f"Signals: Fear&Greed (retail/news) × Funding Rate (derivatives/money)")
    print(f"These are INDEPENDENT data streams — divergence = manipulation signal")
    print()

    summary = {}
    for phase, records in phases.items():
        if not records:
            print(f"\n{phase.upper()}: No occurrences")
            summary[phase] = {"count": 0}
            continue

        r7 = [r["ret_7d"] for r in records if r["ret_7d"] is not None]
        r14 = [r["ret_14d"] for r in records if r["ret_14d"] is not None]
        r30 = [r["ret_30d"] for r in records if r["ret_30d"] is not None]

        avg_fg = sum(r["fg"] for r in records) / len(records)
        avg_funding = sum(r["funding"] for r in records) / len(records)

        print(f"\n{phase.upper()} ({len(records)} days, avg F&G={avg_fg:.0f}, avg funding={avg_funding:+.4f}%)")

        for label, vals in [("7d", r7), ("14d", r14), ("30d", r30)]:
            if vals:
                avg = sum(vals) / len(vals)
                win = sum(1 for v in vals if v > 0) / len(vals) * 100
                median = sorted(vals)[len(vals) // 2]
                print(f"  {label} forward:  avg={avg:+.2f}%  median={median:+.2f}%  win={win:.1f}%  n={len(vals)}")

        summary[phase] = {
            "count": len(records),
            "avg_fg": round(avg_fg, 1),
            "avg_funding_pct": round(avg_funding, 4),
            "ret_7d": {"avg": round(sum(r7)/len(r7), 2) if r7 else 0, "win": round(sum(1 for v in r7 if v > 0)/len(r7)*100, 1) if r7 else 0, "n": len(r7)},
            "ret_14d": {"avg": round(sum(r14)/len(r14), 2) if r14 else 0, "win": round(sum(1 for v in r14 if v > 0)/len(r14)*100, 1) if r14 else 0, "n": len(r14)},
            "ret_30d": {"avg": round(sum(r30)/len(r30), 2) if r30 else 0, "win": round(sum(1 for v in r30 if v > 0)/len(r30)*100, 1) if r30 else 0, "n": len(r30)},
        }

    # THESIS TEST
    print("\n" + "=" * 70)
    print("THESIS: Accumulation (fear + negative funding) → price rises")
    print("        Distribution (greed + positive funding) → price falls")
    print("=" * 70)

    acc = summary.get("accumulation", {})
    dist = summary.get("distribution", {})
    fear_a = summary.get("fear_aligned", {})

    for horizon in ["ret_7d", "ret_14d", "ret_30d"]:
        acc_avg = acc.get(horizon, {}).get("avg", 0)
        dist_avg = dist.get(horizon, {}).get("avg", 0)
        fear_a_avg = fear_a.get(horizon, {}).get("avg", 0)
        spread = acc_avg - dist_avg

        print(f"\n  {horizon}:")
        print(f"    Accumulation (divergence):  {acc_avg:+.2f}% (n={acc.get(horizon,{}).get('n',0)})")
        print(f"    Distribution (convergence): {dist_avg:+.2f}% (n={dist.get(horizon,{}).get('n',0)})")
        print(f"    Fear Aligned (no diverge):  {fear_a_avg:+.2f}% (n={fear_a.get(horizon,{}).get('n',0)})")
        print(f"    SPREAD (acc - dist):         {spread:+.2f}%")

        if spread > 3.0:
            print(f"    → STRONG SUPPORT")
        elif spread > 0:
            print(f"    → WEAK SUPPORT")
        else:
            print(f"    → NOT SUPPORTED at this horizon")

    # Critical comparison: accumulation vs fear_aligned
    # This tests whether the DIVERGENCE matters, not just the fear
    print("\n" + "-" * 70)
    print("DIVERGENCE VALUE TEST:")
    print("Does the divergence (fear + negative funding) outperform")
    print("aligned fear (fear + positive funding)?")
    print("-" * 70)

    for horizon in ["ret_7d", "ret_14d", "ret_30d"]:
        acc_avg = acc.get(horizon, {}).get("avg", 0)
        fear_a_avg = fear_a.get(horizon, {}).get("avg", 0)
        div_edge = acc_avg - fear_a_avg
        print(f"  {horizon}: accumulation={acc_avg:+.2f}% vs fear_aligned={fear_a_avg:+.2f}% → edge={div_edge:+.2f}%")

    # Save
    RESULTS_DIR.mkdir(exist_ok=True)
    output = {
        "test": "manipulation_cycle_v2",
        "date_range": f"{all_dates[0]} to {all_dates[-1]}",
        "total_days": len(all_dates),
        "data_sources": ["fear_greed (retail/news)", "funding_rate (derivatives/money)", "BTC OHLCV"],
        "summary": summary,
    }
    with open(RESULTS_DIR / "manipulation_cycle_v2.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to: {RESULTS_DIR / 'manipulation_cycle_v2.json'}")


if __name__ == "__main__":
    run_backtest()
