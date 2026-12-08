#!/usr/bin/env python3
"""
SOL/USDC & BTC/USDC Range Analysis
Fetches Binance kline data and identifies choppy range patterns,
rejection points, volume spikes, and current positioning.
"""

import requests
import numpy as np
from datetime import datetime, timedelta, timezone
import json
import time

# ─── Configuration ───────────────────────────────────────────────────────────

BINANCE_BASE = "https://api.binance.com/api/v3/klines"

def fetch_klines(symbol, interval, days_back, limit=1000):
    """Fetch klines from Binance. Returns list of candle dicts."""
    end_ms = int(time.time() * 1000)
    start_ms = int((time.time() - days_back * 86400) * 1000)

    all_candles = []
    current_start = start_ms

    while current_start < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": current_start,
            "endTime": end_ms,
            "limit": limit
        }
        resp = requests.get(BINANCE_BASE, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        if not data:
            break

        for k in data:
            candle = {
                "open_time": datetime.fromtimestamp(k[0] / 1000, tz=timezone.utc),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
                "close_time": datetime.fromtimestamp(k[6] / 1000, tz=timezone.utc),
                "quote_volume": float(k[7]),
                "trades": int(k[8]),
            }
            all_candles.append(candle)

        # Move start past last candle
        current_start = int(data[-1][6]) + 1

        if len(data) < limit:
            break
        time.sleep(0.1)  # rate limit courtesy

    return all_candles


def find_local_extrema(candles, window=5):
    """Find local highs and lows using a rolling window approach."""
    highs_data = []
    lows_data = []

    for i in range(window, len(candles) - window):
        # Check if this candle's high is the max in the window
        local_highs = [c["high"] for c in candles[i - window:i + window + 1]]
        if candles[i]["high"] == max(local_highs):
            highs_data.append({
                "time": candles[i]["open_time"],
                "price": candles[i]["high"],
                "volume": candles[i]["volume"],
                "index": i,
            })

        # Check if this candle's low is the min in the window
        local_lows = [c["low"] for c in candles[i - window:i + window + 1]]
        if candles[i]["low"] == min(local_lows):
            lows_data.append({
                "time": candles[i]["open_time"],
                "price": candles[i]["low"],
                "volume": candles[i]["volume"],
                "index": i,
            })

    return highs_data, lows_data


def find_volume_spikes(candles, threshold_multiplier=2.0):
    """Find candles where volume exceeds threshold_multiplier * rolling average."""
    if len(candles) < 20:
        return []

    volumes = [c["volume"] for c in candles]
    spikes = []

    for i in range(20, len(candles)):
        window_avg = np.mean(volumes[i-20:i])
        if volumes[i] > threshold_multiplier * window_avg and window_avg > 0:
            spikes.append({
                "time": candles[i]["open_time"],
                "volume": candles[i]["volume"],
                "avg_volume": window_avg,
                "ratio": volumes[i] / window_avg,
                "close": candles[i]["close"],
                "high": candles[i]["high"],
                "low": candles[i]["low"],
                "direction": "UP" if candles[i]["close"] > candles[i]["open"] else "DOWN",
            })

    return spikes


def compute_range_stats(candles):
    """Compute range statistics."""
    highs = [c["high"] for c in candles]
    lows = [c["low"] for c in candles]
    closes = [c["close"] for c in candles]
    volumes = [c["volume"] for c in candles]

    absolute_high = max(highs)
    absolute_low = min(lows)
    current_price = closes[-1]

    # Percentile-based range (exclude wicks: 5th and 95th percentile)
    p5_low = np.percentile(lows, 5)
    p95_high = np.percentile(highs, 95)
    p25 = np.percentile(closes, 25)
    p50 = np.percentile(closes, 50)
    p75 = np.percentile(closes, 75)

    range_size = absolute_high - absolute_low
    pct_range = (range_size / absolute_low) * 100 if absolute_low > 0 else 0

    # Where current price sits in range (0% = bottom, 100% = top)
    if range_size > 0:
        position_pct = ((current_price - absolute_low) / range_size) * 100
    else:
        position_pct = 50.0

    return {
        "absolute_high": absolute_high,
        "absolute_low": absolute_low,
        "p5_low": p5_low,
        "p95_high": p95_high,
        "p25": p25,
        "median": p50,
        "p75": p75,
        "current_price": current_price,
        "range_size": range_size,
        "range_pct": pct_range,
        "position_in_range_pct": position_pct,
        "avg_volume": np.mean(volumes),
        "total_candles": len(candles),
        "start_time": candles[0]["open_time"],
        "end_time": candles[-1]["open_time"],
    }


def cluster_levels(points, price_key="price", tolerance_pct=1.0):
    """Cluster nearby price levels together to find key zones."""
    if not points:
        return []

    sorted_pts = sorted(points, key=lambda x: x[price_key])
    clusters = []
    current_cluster = [sorted_pts[0]]

    for pt in sorted_pts[1:]:
        # If this point is within tolerance% of the cluster center, add it
        cluster_avg = np.mean([p[price_key] for p in current_cluster])
        if abs(pt[price_key] - cluster_avg) / cluster_avg * 100 < tolerance_pct:
            current_cluster.append(pt)
        else:
            clusters.append(current_cluster)
            current_cluster = [pt]
    clusters.append(current_cluster)

    # Summarize clusters
    results = []
    for cluster in clusters:
        prices = [p[price_key] for p in cluster]
        volumes = [p["volume"] for p in cluster]
        results.append({
            "level": np.mean(prices),
            "touches": len(cluster),
            "avg_volume": np.mean(volumes),
            "times": [p["time"] for p in cluster],
            "min_price": min(prices),
            "max_price": max(prices),
        })

    return sorted(results, key=lambda x: x["touches"], reverse=True)


def analyze_bounce_pattern(candles, highs, lows):
    """Analyze the pattern of bounces within the range."""
    # Build a sequence of swing points ordered by time
    events = []
    for h in highs:
        events.append({"type": "HIGH", "time": h["time"], "price": h["price"]})
    for l in lows:
        events.append({"type": "LOW", "time": l["time"], "price": l["price"]})
    events.sort(key=lambda x: x["time"])

    if len(events) < 2:
        return []

    # Identify swing sequences
    bounces = []
    for i in range(1, len(events)):
        prev = events[i-1]
        curr = events[i]
        if prev["type"] == "LOW" and curr["type"] == "HIGH":
            move = curr["price"] - prev["price"]
            pct = (move / prev["price"]) * 100
            bounces.append({
                "from": prev["price"],
                "to": curr["price"],
                "from_time": prev["time"],
                "to_time": curr["time"],
                "move_pct": pct,
                "direction": "BOUNCE_UP",
            })
        elif prev["type"] == "HIGH" and curr["type"] == "LOW":
            move = prev["price"] - curr["price"]
            pct = (move / prev["price"]) * 100
            bounces.append({
                "from": prev["price"],
                "to": curr["price"],
                "from_time": prev["time"],
                "to_time": curr["time"],
                "move_pct": pct,
                "direction": "REJECTION_DOWN",
            })

    return bounces


def daily_range_summary(candles_1h):
    """Group 1h candles into daily summaries."""
    days = {}
    for c in candles_1h:
        day_key = c["open_time"].strftime("%Y-%m-%d")
        if day_key not in days:
            days[day_key] = {"highs": [], "lows": [], "closes": [], "volumes": []}
        days[day_key]["highs"].append(c["high"])
        days[day_key]["lows"].append(c["low"])
        days[day_key]["closes"].append(c["close"])
        days[day_key]["volumes"].append(c["volume"])

    results = []
    for day, data in sorted(days.items()):
        results.append({
            "date": day,
            "high": max(data["highs"]),
            "low": min(data["lows"]),
            "close": data["closes"][-1],
            "range_pct": ((max(data["highs"]) - min(data["lows"])) / min(data["lows"])) * 100,
            "total_volume": sum(data["volumes"]),
        })
    return results


def print_separator(char="─", width=80):
    print(char * width)


def print_header(title):
    print()
    print_separator("═")
    print(f"  {title}")
    print_separator("═")


def format_price(p, decimals=2):
    return f"${p:,.{decimals}f}"


def format_time(t):
    return t.strftime("%Y-%m-%d %H:%M UTC")


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    now = datetime.now(timezone.utc)
    print(f"\n  SOL/USDC & BTC/USDC Range Analysis")
    print(f"  Generated: {now.strftime('%Y-%m-%d %H:%M UTC')}")

    # ── Fetch Data ────────────────────────────────────────────────────────────

    print("\n  Fetching data from Binance...")

    sol_1h = fetch_klines("SOLUSDC", "1h", 14)
    print(f"    SOL 1h: {len(sol_1h)} candles ({14} days)")

    sol_4h = fetch_klines("SOLUSDC", "4h", 30)
    print(f"    SOL 4h: {len(sol_4h)} candles ({30} days)")

    btc_1h = fetch_klines("BTCUSDC", "1h", 14)
    print(f"    BTC 1h: {len(btc_1h)} candles ({14} days)")

    btc_4h = fetch_klines("BTCUSDC", "4h", 30)
    print(f"    BTC 4h: {len(btc_4h)} candles ({30} days)")

    if not sol_1h or not sol_4h:
        print("\n  ERROR: Failed to fetch SOL data. Exiting.")
        return

    # ══════════════════════════════════════════════════════════════════════════
    #  SECTION 1: SOL/USDC ANALYSIS
    # ══════════════════════════════════════════════════════════════════════════

    print_header("SECTION 1: SOL/USDC — 14-DAY RANGE (1h candles)")

    sol_1h_stats = compute_range_stats(sol_1h)

    print(f"""
  RANGE OVERVIEW
  {print_separator.__name__ and ''}
  Absolute High:     {format_price(sol_1h_stats['absolute_high'])}
  Absolute Low:      {format_price(sol_1h_stats['absolute_low'])}
  Range Size:        {format_price(sol_1h_stats['range_size'])} ({sol_1h_stats['range_pct']:.1f}%)

  Core Range (P5-P95):
    Ceiling:         {format_price(sol_1h_stats['p95_high'])}
    Floor:           {format_price(sol_1h_stats['p5_low'])}

  Quartiles:
    P75:             {format_price(sol_1h_stats['p75'])}
    Median:          {format_price(sol_1h_stats['median'])}
    P25:             {format_price(sol_1h_stats['p25'])}

  CURRENT PRICE:     {format_price(sol_1h_stats['current_price'])}
  Position in Range: {sol_1h_stats['position_in_range_pct']:.1f}% (0%=bottom, 100%=top)
  Avg Hourly Volume: {sol_1h_stats['avg_volume']:,.0f} SOL
""")

    # ── Rejection Points (Local Highs) ────────────────────────────────────────

    sol_highs_1h, sol_lows_1h = find_local_extrema(sol_1h, window=6)

    print_separator()
    print("  KEY REJECTION POINTS (Local Highs — pushed back down)")
    print_separator()

    high_clusters = cluster_levels(sol_highs_1h, tolerance_pct=1.2)
    for i, cluster in enumerate(high_clusters[:8]):
        touch_times = ", ".join([t.strftime("%m/%d %H:%M") for t in cluster["times"][-3:]])
        suffix = f"  (+{len(cluster['times'])-3} more)" if len(cluster["times"]) > 3 else ""
        print(f"  [{i+1}] {format_price(cluster['level'])} — {cluster['touches']} touches, "
              f"avg vol {cluster['avg_volume']:,.0f}")
        print(f"      Range: {format_price(cluster['min_price'])} - {format_price(cluster['max_price'])}")
        print(f"      Recent: {touch_times}{suffix}")

    # ── Support Bounces (Local Lows) ──────────────────────────────────────────

    print()
    print_separator()
    print("  KEY SUPPORT LEVELS (Local Lows — bounced)")
    print_separator()

    low_clusters = cluster_levels(sol_lows_1h, tolerance_pct=1.2)
    for i, cluster in enumerate(low_clusters[:8]):
        touch_times = ", ".join([t.strftime("%m/%d %H:%M") for t in cluster["times"][-3:]])
        suffix = f"  (+{len(cluster['times'])-3} more)" if len(cluster["times"]) > 3 else ""
        print(f"  [{i+1}] {format_price(cluster['level'])} — {cluster['touches']} touches, "
              f"avg vol {cluster['avg_volume']:,.0f}")
        print(f"      Range: {format_price(cluster['min_price'])} - {format_price(cluster['max_price'])}")
        print(f"      Recent: {touch_times}{suffix}")

    # ── Volume Spikes ─────────────────────────────────────────────────────────

    vol_spikes = find_volume_spikes(sol_1h, threshold_multiplier=2.0)

    print()
    print_separator()
    print("  VOLUME SPIKES (>2x 20-period average)")
    print_separator()

    if vol_spikes:
        # Show top spikes by ratio
        top_spikes = sorted(vol_spikes, key=lambda x: x["ratio"], reverse=True)[:12]
        for sp in top_spikes:
            print(f"  {format_time(sp['time'])}  {sp['direction']:4s}  "
                  f"Vol: {sp['volume']:>12,.0f}  ({sp['ratio']:.1f}x avg)  "
                  f"H: {format_price(sp['high'])}  L: {format_price(sp['low'])}")
    else:
        print("  No volume spikes detected above 2x threshold.")

    # ── Bounce Pattern ────────────────────────────────────────────────────────

    bounces = analyze_bounce_pattern(sol_1h, sol_highs_1h, sol_lows_1h)

    print()
    print_separator()
    print("  SWING PATTERN (Bounce/Rejection sequence)")
    print_separator()

    if bounces:
        bounce_ups = [b for b in bounces if b["direction"] == "BOUNCE_UP"]
        rejections = [b for b in bounces if b["direction"] == "REJECTION_DOWN"]

        print(f"  Total Swings:     {len(bounces)}")
        print(f"  Bounces Up:       {len(bounce_ups)}")
        print(f"  Rejections Down:  {len(rejections)}")

        if bounce_ups:
            avg_bounce = np.mean([b["move_pct"] for b in bounce_ups])
            max_bounce = max(b["move_pct"] for b in bounce_ups)
            print(f"  Avg Bounce Size:  {avg_bounce:.1f}%  (max: {max_bounce:.1f}%)")

        if rejections:
            avg_rej = np.mean([b["move_pct"] for b in rejections])
            max_rej = max(b["move_pct"] for b in rejections)
            print(f"  Avg Rejection:    {avg_rej:.1f}%  (max: {max_rej:.1f}%)")

        print()
        print("  Recent Swings (last 10):")
        for b in bounces[-10:]:
            arrow = "^" if b["direction"] == "BOUNCE_UP" else "v"
            label = "BOUNCE" if b["direction"] == "BOUNCE_UP" else "REJECT"
            print(f"    {arrow} {label:6s} {b['from_time'].strftime('%m/%d %H:%M')} -> "
                  f"{b['to_time'].strftime('%m/%d %H:%M')}  "
                  f"{format_price(b['from'])} -> {format_price(b['to'])}  ({b['move_pct']:.1f}%)")

    # ── Daily Range Summary ───────────────────────────────────────────────────

    daily = daily_range_summary(sol_1h)

    print()
    print_separator()
    print("  DAILY RANGE SUMMARY (SOL)")
    print_separator()
    print(f"  {'Date':<12} {'High':>10} {'Low':>10} {'Close':>10} {'Range%':>8} {'Volume':>14}")
    print_separator()

    for d in daily:
        print(f"  {d['date']:<12} {format_price(d['high']):>10} {format_price(d['low']):>10} "
              f"{format_price(d['close']):>10} {d['range_pct']:>7.1f}% {d['total_volume']:>14,.0f}")

    avg_daily_range = np.mean([d["range_pct"] for d in daily])
    print_separator()
    print(f"  Average Daily Range: {avg_daily_range:.1f}%")

    # ══════════════════════════════════════════════════════════════════════════
    #  SECTION 2: SOL 4h (30-day) — Broader Context
    # ══════════════════════════════════════════════════════════════════════════

    print_header("SECTION 2: SOL/USDC — 30-DAY RANGE (4h candles)")

    sol_4h_stats = compute_range_stats(sol_4h)

    print(f"""
  30-DAY RANGE OVERVIEW
  Absolute High:     {format_price(sol_4h_stats['absolute_high'])}
  Absolute Low:      {format_price(sol_4h_stats['absolute_low'])}
  Range Size:        {format_price(sol_4h_stats['range_size'])} ({sol_4h_stats['range_pct']:.1f}%)

  Core Range (P5-P95):
    Ceiling:         {format_price(sol_4h_stats['p95_high'])}
    Floor:           {format_price(sol_4h_stats['p5_low'])}

  Current Price:     {format_price(sol_4h_stats['current_price'])}
  Position in Range: {sol_4h_stats['position_in_range_pct']:.1f}%
""")

    # 4h swing analysis
    sol_highs_4h, sol_lows_4h = find_local_extrema(sol_4h, window=4)

    print("  KEY 4h RESISTANCE CLUSTERS (30 days):")
    high_clusters_4h = cluster_levels(sol_highs_4h, tolerance_pct=1.5)
    for i, cluster in enumerate(high_clusters_4h[:6]):
        print(f"  [{i+1}] {format_price(cluster['level'])} — {cluster['touches']} touches")

    print()
    print("  KEY 4h SUPPORT CLUSTERS (30 days):")
    low_clusters_4h = cluster_levels(sol_lows_4h, tolerance_pct=1.5)
    for i, cluster in enumerate(low_clusters_4h[:6]):
        print(f"  [{i+1}] {format_price(cluster['level'])} — {cluster['touches']} touches")

    # ══════════════════════════════════════════════════════════════════════════
    #  SECTION 3: BTC/USDC COMPARISON
    # ══════════════════════════════════════════════════════════════════════════

    print_header("SECTION 3: BTC/USDC COMPARISON")

    if btc_1h and btc_4h:
        btc_1h_stats = compute_range_stats(btc_1h)
        btc_4h_stats = compute_range_stats(btc_4h)

        print(f"""
  BTC 14-DAY RANGE (1h)
  Absolute High:     {format_price(btc_1h_stats['absolute_high'], 0)}
  Absolute Low:      {format_price(btc_1h_stats['absolute_low'], 0)}
  Range Size:        {format_price(btc_1h_stats['range_size'], 0)} ({btc_1h_stats['range_pct']:.1f}%)
  Current Price:     {format_price(btc_1h_stats['current_price'], 0)}
  Position in Range: {btc_1h_stats['position_in_range_pct']:.1f}%

  BTC 30-DAY RANGE (4h)
  Absolute High:     {format_price(btc_4h_stats['absolute_high'], 0)}
  Absolute Low:      {format_price(btc_4h_stats['absolute_low'], 0)}
  Range Size:        {format_price(btc_4h_stats['range_size'], 0)} ({btc_4h_stats['range_pct']:.1f}%)
  Position in Range: {btc_4h_stats['position_in_range_pct']:.1f}%
""")

        # BTC rejection/support
        btc_highs_1h, btc_lows_1h = find_local_extrema(btc_1h, window=6)

        btc_high_clusters = cluster_levels(btc_highs_1h, tolerance_pct=1.0)
        btc_low_clusters = cluster_levels(btc_lows_1h, tolerance_pct=1.0)

        print("  BTC KEY RESISTANCE (14d, 1h):")
        for i, c in enumerate(btc_high_clusters[:5]):
            print(f"    [{i+1}] {format_price(c['level'], 0)} — {c['touches']} touches")

        print()
        print("  BTC KEY SUPPORT (14d, 1h):")
        for i, c in enumerate(btc_low_clusters[:5]):
            print(f"    [{i+1}] {format_price(c['level'], 0)} — {c['touches']} touches")

        # ── Correlation / Divergence ──────────────────────────────────────────

        print()
        print_separator()
        print("  SOL vs BTC CORRELATION CHECK")
        print_separator()

        # Align the two series by close timestamp (use the shorter one)
        min_len = min(len(sol_1h), len(btc_1h))
        sol_closes = [c["close"] for c in sol_1h[-min_len:]]
        btc_closes = [c["close"] for c in btc_1h[-min_len:]]

        # Compute returns
        sol_returns = [(sol_closes[i] - sol_closes[i-1]) / sol_closes[i-1]
                       for i in range(1, len(sol_closes))]
        btc_returns = [(btc_closes[i] - btc_closes[i-1]) / btc_closes[i-1]
                       for i in range(1, len(btc_closes))]

        correlation = np.corrcoef(sol_returns, btc_returns)[0, 1]

        # SOL beta to BTC
        btc_var = np.var(btc_returns)
        if btc_var > 0:
            beta = np.cov(sol_returns, btc_returns)[0, 1] / btc_var
        else:
            beta = 0

        # Compare range characteristics
        sol_14d_range_pct = sol_1h_stats["range_pct"]
        btc_14d_range_pct = btc_1h_stats["range_pct"]

        print(f"""
  Hourly Return Correlation: {correlation:.3f}
  SOL Beta to BTC:           {beta:.2f}

  Range Comparison (14d):
    SOL Range: {sol_14d_range_pct:.1f}%   BTC Range: {btc_14d_range_pct:.1f}%
    SOL/BTC Range Ratio: {sol_14d_range_pct/btc_14d_range_pct:.2f}x

  Position Comparison:
    SOL in its range: {sol_1h_stats['position_in_range_pct']:.1f}%
    BTC in its range: {btc_1h_stats['position_in_range_pct']:.1f}%
    Divergence:       {abs(sol_1h_stats['position_in_range_pct'] - btc_1h_stats['position_in_range_pct']):.1f} percentage points
""")

        # Determine divergence narrative
        sol_pos = sol_1h_stats["position_in_range_pct"]
        btc_pos = btc_1h_stats["position_in_range_pct"]

        if abs(sol_pos - btc_pos) < 15:
            print("  Verdict: SOL and BTC are moving in SYNC within their respective ranges.")
        elif sol_pos > btc_pos + 15:
            print("  Verdict: SOL is OUTPERFORMING BTC (higher in its range).")
            print("           SOL showing relative strength vs BTC.")
        else:
            print("  Verdict: SOL is UNDERPERFORMING BTC (lower in its range).")
            print("           SOL showing relative weakness vs BTC.")
    else:
        print("  ERROR: Could not fetch BTC data.")

    # ══════════════════════════════════════════════════════════════════════════
    #  SECTION 4: TRADING IMPLICATIONS
    # ══════════════════════════════════════════════════════════════════════════

    print_header("SECTION 4: RANGE TRADING IMPLICATIONS")

    current = sol_1h_stats["current_price"]
    range_floor = sol_1h_stats["p5_low"]
    range_ceiling = sol_1h_stats["p95_high"]
    mid = (range_floor + range_ceiling) / 2

    # Identify the strongest support and resistance
    strongest_resistance = high_clusters[0]["level"] if high_clusters else range_ceiling
    strongest_support = low_clusters[0]["level"] if low_clusters else range_floor

    print(f"""
  RANGE MAP

  Ceiling (P95):      {format_price(range_ceiling)}
  Strongest Resist:   {format_price(strongest_resistance)}  ({high_clusters[0]['touches'] if high_clusters else 0} touches)
  Range Midpoint:     {format_price(mid)}
  >>> CURRENT:        {format_price(current)}  <<<
  Strongest Support:  {format_price(strongest_support)}  ({low_clusters[0]['touches'] if low_clusters else 0} touches)
  Floor (P5):         {format_price(range_floor)}

  Distance to Resistance: {format_price(strongest_resistance - current)} ({((strongest_resistance - current)/current)*100:.1f}%)
  Distance to Support:    {format_price(current - strongest_support)} ({((current - strongest_support)/current)*100:.1f}%)
""")

    # Risk/reward assessment
    r_to_resistance = strongest_resistance - current
    r_to_support = current - strongest_support

    if r_to_support > 0:
        rr_long = r_to_resistance / r_to_support
    else:
        rr_long = float('inf')

    if r_to_resistance > 0:
        rr_short = r_to_support / r_to_resistance
    else:
        rr_short = float('inf')

    print(f"  Risk/Reward (Long to Resistance / Stop at Support):  {rr_long:.2f}:1")
    print(f"  Risk/Reward (Short to Support / Stop at Resistance): {rr_short:.2f}:1")

    print()
    if sol_1h_stats["position_in_range_pct"] > 75:
        print("  BIAS: Price near top of range. Historically, this zone has seen rejections.")
        print("  Watch for: Rejection candles, volume spikes on selloffs, failure to break above ceiling.")
    elif sol_1h_stats["position_in_range_pct"] < 25:
        print("  BIAS: Price near bottom of range. Historically, this zone has seen bounces.")
        print("  Watch for: Bounce candles, volume spikes on buys, failure to break below floor.")
    else:
        print("  BIAS: Price in mid-range. No strong directional edge from range positioning alone.")
        print("  Watch for: Direction of next move to resistance or support for a cleaner entry.")

    # ── Choppiness Assessment ─────────────────────────────────────────────────

    print()
    print_separator()
    print("  CHOPPINESS ASSESSMENT")
    print_separator()

    if bounces:
        # Count direction changes
        direction_changes = sum(1 for i in range(1, len(bounces))
                               if bounces[i]["direction"] != bounces[i-1]["direction"])
        avg_swing_pct = np.mean([b["move_pct"] for b in bounces])
        max_swing_pct = max(b["move_pct"] for b in bounces)

        # Choppiness score: more direction changes + smaller swings = choppier
        swings_per_day = len(bounces) / 14  # over 14 days

        print(f"  Total Swings:          {len(bounces)}")
        print(f"  Direction Changes:     {direction_changes}")
        print(f"  Swings per Day:        {swings_per_day:.1f}")
        print(f"  Avg Swing Size:        {avg_swing_pct:.1f}%")
        print(f"  Max Swing Size:        {max_swing_pct:.1f}%")
        print()

        if avg_swing_pct < 3 and swings_per_day > 1.5:
            print("  VERDICT: HIGH CHOPPINESS. Small swings, frequent reversals.")
            print("  This is a mean-reversion (range-bound) environment.")
        elif avg_swing_pct > 5 and swings_per_day < 1:
            print("  VERDICT: TRENDING. Large swings with follow-through.")
        else:
            print("  VERDICT: MODERATE CHOPPINESS. Mixed signals.")
            print(f"  Range trading viable but watch for breakout attempts at")
            print(f"  {format_price(range_ceiling)} (up) or {format_price(range_floor)} (down).")

    print()
    print_separator("═")
    print("  END OF ANALYSIS")
    print_separator("═")
    print()


if __name__ == "__main__":
    main()
