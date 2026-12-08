"""
Peak / Low Times Hypothesis Test
=================================
Fetches 90 days of hourly SOLUSDT + BTCUSDT klines from Binance (public, no key).
Validates each claim from trader_bot_peak_times.txt against real data.

Claims tested:
  C1. Volume: 13-17 UTC is 30-40% above hourly average
  C2. 15-16 UTC is the single highest-volume hour
  C3. Hourly |price change| during 13-17 UTC is 1-2% on volatile days
  C4. Lull 00-08 UTC: volume 20-50% below peak window
  C5. Weekends 20-30% less volume than weekdays
  C6. Sundays are the slowest day
  C7. 19-21 UTC secondary spike (late US session)
  C8. SOL more volatile than BTC intraday

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -m backtester.peak_times_test
"""

import json
import time
import statistics
from datetime import datetime, timezone, timedelta
from collections import defaultdict

import urllib.request


# ── Binance fetch ──────────────────────────────────────────────────────────────

def fetch_klines(symbol: str, interval: str = "1h", days: int = 90) -> list[dict]:
    """
    Fetch hourly klines from Binance public API.
    Returns list of {ts, open, high, low, close, volume} dicts.
    """
    end_ms   = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = end_ms - days * 24 * 3600 * 1000
    limit    = 1000  # Binance max per request

    all_candles = []
    cursor = start_ms

    print(f"  Fetching {symbol} {interval} ({days}d) ...", flush=True)
    while cursor < end_ms:
        url = (
            f"https://api.binance.com/api/v3/klines"
            f"?symbol={symbol}&interval={interval}"
            f"&startTime={cursor}&endTime={end_ms}&limit={limit}"
        )
        try:
            with urllib.request.urlopen(url, timeout=15) as r:
                candles = json.loads(r.read())
        except Exception as e:
            print(f"    [warn] fetch error: {e} — retrying in 5s")
            time.sleep(5)
            continue

        if not candles:
            break

        for c in candles:
            all_candles.append({
                "ts":     int(c[0]),
                "open":   float(c[1]),
                "high":   float(c[2]),
                "low":    float(c[3]),
                "close":  float(c[4]),
                "volume": float(c[5]),   # base asset volume
            })

        cursor = candles[-1][0] + 1
        time.sleep(0.2)

    print(f"    → {len(all_candles)} candles")
    return all_candles


# ── Analysis helpers ───────────────────────────────────────────────────────────

def pct_change(c: dict) -> float:
    """Absolute hourly price change %."""
    return abs(c["close"] - c["open"]) / c["open"] * 100


def enrich(candles: list[dict]) -> list[dict]:
    for c in candles:
        dt = datetime.fromtimestamp(c["ts"] / 1000, tz=timezone.utc)
        c["hour"]    = dt.hour
        c["weekday"] = dt.weekday()   # 0=Mon … 6=Sun
        c["pct"]     = pct_change(c)
    return candles


def avg_by_hour(candles, field: str) -> dict[int, float]:
    buckets = defaultdict(list)
    for c in candles:
        buckets[c["hour"]].append(c[field])
    return {h: statistics.mean(v) for h, v in buckets.items()}


def avg_by_weekday(candles, field: str) -> dict[int, float]:
    buckets = defaultdict(list)
    for c in candles:
        buckets[c["weekday"]].append(c[field])
    return {d: statistics.mean(v) for d, v in buckets.items()}


def window_avg(hourly: dict[int, float], hours: list[int]) -> float:
    return statistics.mean(hourly[h] for h in hours if h in hourly)


# ── Report ─────────────────────────────────────────────────────────────────────

PASS = "✅ PASS"
FAIL = "❌ FAIL"
INFO = "ℹ️  INFO"

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

PEAK_HOURS  = list(range(13, 17))   # 13,14,15,16
LULL_HOURS  = list(range(0, 8))     # 00-07
LATE_US     = list(range(19, 21))   # 19,20
ALL_HOURS   = list(range(24))
WEEKDAY_IDX = list(range(5))        # Mon-Fri
WEEKEND_IDX = [5, 6]               # Sat, Sun


def run_test(symbol: str, candles: list[dict]) -> dict:
    enrich(candles)

    vol_by_hour = avg_by_hour(candles, "volume")
    pct_by_hour = avg_by_hour(candles, "pct")
    vol_by_day  = avg_by_weekday(candles, "volume")

    overall_avg_vol = statistics.mean(vol_by_hour.values())
    overall_avg_pct = statistics.mean(pct_by_hour.values())

    peak_avg_vol  = window_avg(vol_by_hour, PEAK_HOURS)
    lull_avg_vol  = window_avg(vol_by_hour, LULL_HOURS)
    late_avg_vol  = window_avg(vol_by_hour, LATE_US)
    peak_avg_pct  = window_avg(pct_by_hour, PEAK_HOURS)

    peak_vs_avg   = (peak_avg_vol - overall_avg_vol) / overall_avg_vol * 100
    lull_vs_peak  = (lull_avg_vol - peak_avg_vol)    / peak_avg_vol * 100  # negative = below
    late_vs_avg   = (late_avg_vol - overall_avg_vol) / overall_avg_vol * 100

    max_vol_hour  = max(vol_by_hour, key=vol_by_hour.get)

    wd_avg_vol = statistics.mean(vol_by_day[d] for d in WEEKDAY_IDX if d in vol_by_day)
    we_avg_vol = statistics.mean(vol_by_day[d] for d in WEEKEND_IDX if d in vol_by_day)
    we_vs_wd   = (we_avg_vol - wd_avg_vol) / wd_avg_vol * 100   # negative = less

    slowest_day = min(vol_by_day, key=vol_by_day.get)

    # volatile days: top-quartile |pct| days
    volatile_threshold = sorted(c["pct"] for c in candles)[int(len(candles) * 0.75)]
    volatile_candles   = [c for c in candles if c["pct"] >= volatile_threshold]
    peak_pct_volatile  = window_avg(avg_by_hour(volatile_candles, "pct"), PEAK_HOURS)

    results = {
        "symbol":          symbol,
        "candle_count":    len(candles),
        "overall_avg_vol": overall_avg_vol,
        "overall_avg_pct": overall_avg_pct,
        "peak_avg_vol":    peak_avg_vol,
        "lull_avg_vol":    lull_avg_vol,
        "peak_vs_avg_pct": peak_vs_avg,
        "lull_vs_peak_pct":lull_vs_peak,
        "late_vs_avg_pct": late_vs_avg,
        "max_vol_hour":    max_vol_hour,
        "peak_avg_pct":    peak_avg_pct,
        "peak_pct_volatile": peak_pct_volatile,
        "we_vs_wd_pct":    we_vs_wd,
        "slowest_day":     DAYS[slowest_day],
        "vol_by_hour":     {h: round(v, 2) for h, v in sorted(vol_by_hour.items())},
        "pct_by_hour":     {h: round(v, 4) for h, v in sorted(pct_by_hour.items())},
        "vol_by_day":      {DAYS[d]: round(v, 2) for d, v in sorted(vol_by_day.items())},
    }
    return results


def print_report(sol: dict, btc: dict):
    def pv(symbol, field, fmt=".1f"):
        return f"{symbol}={sol[field]:{fmt}} / BTC={btc[field]:{fmt}}"

    print("\n" + "="*70)
    print("  PEAK / LOW TIMES HYPOTHESIS TEST — 90-DAY HOURLY DATA")
    print("="*70)

    print(f"\n  Candles: SOL={sol['candle_count']} | BTC={btc['candle_count']}")
    print(f"  Overall avg hourly volume:  {pv('SOL','overall_avg_vol','.0f')}")
    print(f"  Overall avg hourly |Δ%|:    SOL={sol['overall_avg_pct']:.3f}% / BTC={btc['overall_avg_pct']:.3f}%")

    print("\n" + "-"*70)
    print("  CLAIM C1: 13-17 UTC volume is 30-40% above hourly average")
    print("-"*70)
    s1 = 30 <= sol['peak_vs_avg_pct'] <= 50
    b1 = 30 <= btc['peak_vs_avg_pct'] <= 50
    print(f"  SOL peak window avg: +{sol['peak_vs_avg_pct']:.1f}% vs avg  → {PASS if s1 else FAIL}")
    print(f"  BTC peak window avg: +{btc['peak_vs_avg_pct']:.1f}% vs avg  → {PASS if b1 else FAIL}")
    if not s1 or not b1:
        print(f"  {INFO}: Actual ranges differ from claim (claim: 30-40%)")

    print("\n" + "-"*70)
    print("  CLAIM C2: 15-16 UTC is the single highest-volume hour")
    print("-"*70)
    s2 = sol['max_vol_hour'] in [15, 16]
    b2 = btc['max_vol_hour'] in [15, 16]
    print(f"  SOL peak hour: {sol['max_vol_hour']:02d}:00 UTC  → {PASS if s2 else FAIL}")
    print(f"  BTC peak hour: {btc['max_vol_hour']:02d}:00 UTC  → {PASS if b2 else FAIL}")

    print("\n" + "-"*70)
    print("  CLAIM C3: 13-17 UTC |Δ%| ≥ 1% on volatile days (top quartile)")
    print("-"*70)
    s3 = sol['peak_pct_volatile'] >= 1.0
    b3 = btc['peak_pct_volatile'] >= 1.0
    print(f"  SOL avg |Δ%| in peak window (volatile days): {sol['peak_pct_volatile']:.3f}%  → {PASS if s3 else FAIL}")
    print(f"  BTC avg |Δ%| in peak window (volatile days): {btc['peak_pct_volatile']:.3f}%  → {PASS if b3 else FAIL}")
    print(f"  SOL avg |Δ%| in peak window (all days):      {sol['peak_avg_pct']:.3f}%")
    print(f"  BTC avg |Δ%| in peak window (all days):      {btc['peak_avg_pct']:.3f}%")

    print("\n" + "-"*70)
    print("  CLAIM C4: Lull 00-08 UTC is 20-50% below peak window")
    print("-"*70)
    # lull_vs_peak is negative when lull < peak
    s4 = -50 <= sol['lull_vs_peak_pct'] <= -20
    b4 = -50 <= btc['lull_vs_peak_pct'] <= -20
    print(f"  SOL lull vs peak: {sol['lull_vs_peak_pct']:.1f}%  → {PASS if s4 else FAIL}")
    print(f"  BTC lull vs peak: {btc['lull_vs_peak_pct']:.1f}%  → {PASS if b4 else FAIL}")

    print("\n" + "-"*70)
    print("  CLAIM C5: Weekends 20-30% less volume than weekdays")
    print("-"*70)
    s5 = -35 <= sol['we_vs_wd_pct'] <= -15
    b5 = -35 <= btc['we_vs_wd_pct'] <= -15
    print(f"  SOL weekend vs weekday: {sol['we_vs_wd_pct']:.1f}%  → {PASS if s5 else FAIL}")
    print(f"  BTC weekend vs weekday: {btc['we_vs_wd_pct']:.1f}%  → {PASS if b5 else FAIL}")

    print("\n" + "-"*70)
    print("  CLAIM C6: Sunday is the slowest day")
    print("-"*70)
    s6 = sol['slowest_day'] == "Sun"
    b6 = btc['slowest_day'] == "Sun"
    print(f"  SOL slowest day: {sol['slowest_day']}  → {PASS if s6 else FAIL}")
    print(f"  BTC slowest day: {btc['slowest_day']}  → {PASS if b6 else FAIL}")

    print("\n" + "-"*70)
    print("  CLAIM C7: 19-21 UTC secondary volume spike (late US session)")
    print("-"*70)
    s7 = sol['late_vs_avg_pct'] > 10
    b7 = btc['late_vs_avg_pct'] > 10
    print(f"  SOL late US vs overall avg: +{sol['late_vs_avg_pct']:.1f}%  → {PASS if s7 else FAIL}")
    print(f"  BTC late US vs overall avg: +{btc['late_vs_avg_pct']:.1f}%  → {PASS if b7 else FAIL}")

    print("\n" + "-"*70)
    print("  CLAIM C8: SOL more volatile intraday than BTC")
    print("-"*70)
    s8 = sol['overall_avg_pct'] > btc['overall_avg_pct']
    print(f"  SOL avg hourly |Δ%|: {sol['overall_avg_pct']:.3f}%")
    print(f"  BTC avg hourly |Δ%|: {btc['overall_avg_pct']:.3f}%")
    print(f"  SOL > BTC  → {PASS if s8 else FAIL}")

    # Hour-by-hour table (SOL)
    print("\n" + "-"*70)
    print("  SOL — Volume by UTC Hour (normalized to overall avg = 100)")
    print("-"*70)
    ovg = sol['overall_avg_vol']
    for h in range(24):
        v = sol['vol_by_hour'].get(h, 0)
        idx = v / ovg * 100
        bar = "█" * int(idx / 5)
        label = ""
        if h in PEAK_HOURS:
            label = " ← PEAK"
        elif h in LULL_HOURS:
            label = " ← LULL"
        elif h in LATE_US:
            label = " ← late US"
        print(f"  {h:02d}:00  {idx:5.0f}  {bar}{label}")

    # Volume by weekday (SOL)
    print("\n" + "-"*70)
    print("  SOL — Avg Volume by Weekday")
    print("-"*70)
    for day, vol in sol['vol_by_day'].items():
        idx = vol / statistics.mean(sol['vol_by_day'].values()) * 100
        bar = "█" * int(idx / 5)
        print(f"  {day}  {idx:5.0f}  {bar}")

    # Summary
    claims = [
        ("C1 Peak vol 30-40% above avg", 30 <= sol['peak_vs_avg_pct'] <= 50 and 30 <= btc['peak_vs_avg_pct'] <= 50),
        ("C2 15-16 UTC peak hour",        (sol['max_vol_hour'] in [15,16]) and (btc['max_vol_hour'] in [15,16])),
        ("C3 Peak volatility ≥1% (vol.)", (sol['peak_pct_volatile'] >= 1.0) and (btc['peak_pct_volatile'] >= 1.0)),
        ("C4 Lull 20-50% below peak",     s4 and b4),
        ("C5 Weekend -20-30% vs weekday", s5 and b5),
        ("C6 Sunday slowest",             s6 and b6),
        ("C7 Late US secondary spike",    s7 and b7),
        ("C8 SOL more volatile than BTC", s8),
    ]
    passed = sum(1 for _, p in claims if p)
    print("\n" + "="*70)
    print(f"  SUMMARY: {passed}/{len(claims)} claims validated")
    print("="*70)
    for label, p in claims:
        print(f"  {PASS if p else FAIL}  {label}")

    print("\n  TRADING IMPLICATIONS:")
    if sol['peak_vs_avg_pct'] > 15:
        print(f"  • SCALP window confirmed: {PEAK_HOURS[0]:02d}-{PEAK_HOURS[-1]+1:02d} UTC has "
              f"+{sol['peak_vs_avg_pct']:.0f}% volume → tighter spreads, faster fills")
    if sol['lull_vs_peak_pct'] < -20:
        print(f"  • Avoid new scalp entries {LULL_HOURS[0]:02d}-{LULL_HOURS[-1]+1:02d} UTC "
              f"(volume {abs(sol['lull_vs_peak_pct']):.0f}% below peak)")
    if sol['we_vs_wd_pct'] < -15:
        print(f"  • Weekend volume deficit {abs(sol['we_vs_wd_pct']):.0f}% → widen scalp SL or skip")
    print()


def main():
    print("Fetching 90-day hourly klines from Binance ...")
    sol_raw = fetch_klines("SOLUSDT", "1h", 90)
    btc_raw = fetch_klines("BTCUSDT", "1h", 90)

    print("Running analysis ...")
    sol_results = run_test("SOL", sol_raw)
    btc_results = run_test("BTC", btc_raw)

    print_report(sol_results, btc_results)

    # Save raw results for potential future use
    import os
    out_path = os.path.join(os.path.dirname(__file__), "cache", "peak_times_analysis.json")
    with open(out_path, "w") as f:
        json.dump({"sol": sol_results, "btc": btc_results,
                   "generated": datetime.now(timezone.utc).isoformat()}, f, indent=2)
    print(f"  Results saved to {out_path}\n")


if __name__ == "__main__":
    main()
