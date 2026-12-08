"""
Intraday Backtest — 5-Minute Price Movement Analysis
=====================================================
Validates the scalper hedge-pair strategy using real 5-minute data.

Key questions answered:
  1. What % of 60-min windows see ≥1.0% price movement (scalper TP)?
  2. Does this vary significantly by UTC hour / session?
  3. What's the TP hit rate vs SL hit rate by session?
  4. Is the DEAD_ZONE (02-07 UTC) actually dead?
  5. Are off-peak hours still profitable?

Simulates the hedge-pair mechanic:
  - LONG entry at candle open
  - SHORT entry at candle open (simultaneous)
  - TP hit: price moves ≥1.0% from entry → one side wins +30% (leveraged)
  - SL hit: price moves ≥0.73% against → one side loses -21.9% (leveraged)
  - Timeout: if neither TP nor SL hit within 60min (12 candles), close at market

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -m backtester.intraday_backtest
"""

import os
import sys
import json
import statistics
from datetime import datetime, timezone
from collections import defaultdict
from dataclasses import dataclass, asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Scalper parameters
TP_PCT = 1.0       # Take profit: 1.0% price move
SL_PCT = 0.73      # Stop loss: 0.73% price move
LEVERAGE = 30
TIMEOUT_CANDLES = 12  # 60 minutes / 5-minute candles
FUNDING_RATE_PER_8H = 0.01  # 0.01% typical — applied to both sides

# Session definitions (must match session_filter.py)
PEAK_HOURS = list(range(13, 17))        # 13-16 UTC
LATE_US_HOURS = list(range(19, 21))     # 19-20 UTC
DEAD_ZONE_HOURS = list(range(2, 8))     # 02-07 UTC
WEEKDAY_IDX = list(range(5))            # Mon-Fri
WEEKEND_SAT = 5
WEEKEND_SUN = 6


def get_session(hour: int, weekday: int) -> str:
    """Mirror session_filter.py logic."""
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


KELLY_MULT = {
    "PEAK": 1.00,
    "LATE_US": 0.80,
    "OFFPEAK": 0.60,
    "SATURDAY": 0.50,
    "SUNDAY": 0.60,
    "DEAD_ZONE": 0.00,
}


@dataclass
class HedgePairResult:
    entry_ts: int
    entry_price: float
    hour: int
    weekday: int
    session: str
    # Outcome
    outcome: str         # "TP_LONG", "TP_SHORT", "SL_LONG", "SL_SHORT", "TIMEOUT"
    exit_price: float
    exit_candle_idx: int  # How many 5m candles until resolution
    pnl_pct: float       # Net P&L of the hedge pair as % of total capital deployed
    max_up_pct: float     # Max upward move within window
    max_down_pct: float   # Max downward move (as positive number)


def simulate_hedge_pair(candles: list[dict], start_idx: int) -> HedgePairResult | None:
    """
    Simulate a hedge pair starting at candles[start_idx].

    The hedge pair has:
    - LONG position: profits when price goes UP
    - SHORT position: profits when price goes DOWN

    For each 5-min candle in the 60-min window:
    - Check if high/low breaches TP or SL for either side
    - First breach wins

    Returns HedgePairResult or None if not enough candles.
    """
    if start_idx + TIMEOUT_CANDLES >= len(candles):
        return None

    entry = candles[start_idx]
    entry_price = entry["o"]  # Open of entry candle
    if entry_price <= 0:
        return None

    dt = datetime.fromtimestamp(entry["ts"] / 1000, tz=timezone.utc)
    hour = dt.hour
    weekday = dt.weekday()
    session = get_session(hour, weekday)

    tp_price_up = entry_price * (1 + TP_PCT / 100)
    tp_price_down = entry_price * (1 - TP_PCT / 100)
    sl_price_up = entry_price * (1 + SL_PCT / 100)    # SL for SHORT
    sl_price_down = entry_price * (1 - SL_PCT / 100)   # SL for LONG

    max_up = 0.0
    max_down = 0.0

    for i in range(TIMEOUT_CANDLES):
        c = candles[start_idx + i]
        high = c["h"]
        low = c["l"]

        up_from_entry = (high - entry_price) / entry_price * 100
        down_from_entry = (entry_price - low) / entry_price * 100
        max_up = max(max_up, up_from_entry)
        max_down = max(max_down, down_from_entry)

        # Check TP/SL breaches
        # TP for LONG: price goes UP ≥ TP_PCT
        tp_long_hit = high >= tp_price_up
        # TP for SHORT: price goes DOWN ≥ TP_PCT
        tp_short_hit = low <= tp_price_down
        # SL for LONG: price goes DOWN ≥ SL_PCT
        sl_long_hit = low <= sl_price_down
        # SL for SHORT: price goes UP ≥ SL_PCT
        sl_short_hit = high >= sl_price_up

        # In a hedge pair, BOTH sides are open simultaneously.
        # If price moves UP ≥ TP_PCT:
        #   - LONG hits TP (+30% leveraged)
        #   - SHORT may hit SL if TP > SL threshold (1% > 0.73% → yes, SHORT SL also hit)
        # Net: LONG wins TP, SHORT loses SL
        # P&L = +TP*leverage - SL*leverage = +(1.0*30 - 0.73*30)% = +8.1% of one-side capital
        # Since we deploy capital for both sides: +8.1% / 2 = +4.05% net

        if tp_long_hit:
            # Price went up enough — LONG wins TP, SHORT loses SL
            long_pnl = TP_PCT * LEVERAGE / 100
            short_pnl = -SL_PCT * LEVERAGE / 100
            net_pnl = (long_pnl + short_pnl) / 2 * 100  # as % of total capital
            return HedgePairResult(
                entry_ts=entry["ts"], entry_price=entry_price,
                hour=hour, weekday=weekday, session=session,
                outcome="TP_LONG", exit_price=tp_price_up,
                exit_candle_idx=i, pnl_pct=net_pnl,
                max_up_pct=max_up, max_down_pct=max_down,
            )

        if tp_short_hit:
            # Price went down enough — SHORT wins TP, LONG loses SL
            short_pnl = TP_PCT * LEVERAGE / 100
            long_pnl = -SL_PCT * LEVERAGE / 100
            net_pnl = (long_pnl + short_pnl) / 2 * 100
            return HedgePairResult(
                entry_ts=entry["ts"], entry_price=entry_price,
                hour=hour, weekday=weekday, session=session,
                outcome="TP_SHORT", exit_price=tp_price_down,
                exit_candle_idx=i, pnl_pct=net_pnl,
                max_up_pct=max_up, max_down_pct=max_down,
            )

        # Edge case: SL hit on one side without TP on other (within same candle)
        # This happens if candle range is between SL and TP — only one side stopped out
        # For the hedge pair, if only SL triggers:
        # e.g., price dips 0.73% (LONG SL) but bounces back before hitting SHORT TP (1%)
        # We keep the pair open — the remaining side may still TP in later candles.
        # However, in practice with 30x leverage, 0.73% SL = margin call on that side.
        # Simplification: if SL hit without TP, we lose the SL side and the other side
        # gains the SL amount (0.73%). Net ≈ 0 minus fees. Model as small loss.

        if sl_long_hit and not tp_short_hit:
            # Long side stopped out, short didn't reach TP
            # Short gained ~0.73%, Long lost 0.73% → net ≈ 0 minus funding
            net_pnl = -0.5  # Small loss from fees/funding
            return HedgePairResult(
                entry_ts=entry["ts"], entry_price=entry_price,
                hour=hour, weekday=weekday, session=session,
                outcome="SL_LONG", exit_price=sl_price_down,
                exit_candle_idx=i, pnl_pct=net_pnl,
                max_up_pct=max_up, max_down_pct=max_down,
            )

        if sl_short_hit and not tp_long_hit:
            net_pnl = -0.5
            return HedgePairResult(
                entry_ts=entry["ts"], entry_price=entry_price,
                hour=hour, weekday=weekday, session=session,
                outcome="SL_SHORT", exit_price=sl_price_up,
                exit_candle_idx=i, pnl_pct=net_pnl,
                max_up_pct=max_up, max_down_pct=max_down,
            )

    # Timeout — close both sides at market
    last_close = candles[start_idx + TIMEOUT_CANDLES - 1]["c"]
    move_pct = (last_close - entry_price) / entry_price * 100
    # LONG gained move_pct, SHORT lost move_pct → net ≈ 0 minus funding
    # Funding cost for 60 min: (0.01% / 8h) * (1h / 8h) * 2 sides = ~0.00025%
    net_pnl = -0.3  # Funding + spread cost
    return HedgePairResult(
        entry_ts=entry["ts"], entry_price=entry_price,
        hour=hour, weekday=weekday, session=session,
        outcome="TIMEOUT", exit_price=last_close,
        exit_candle_idx=TIMEOUT_CANDLES,
        pnl_pct=net_pnl,
        max_up_pct=max_up, max_down_pct=max_down,
    )


def run_intraday_backtest(candles: list[dict], symbol: str, sample_every: int = 12) -> dict:
    """
    Run the hedge pair simulation across all 5m candles.

    sample_every=12 means we simulate a new hedge pair every 60 minutes (non-overlapping).
    This gives independent observations.

    Returns analysis dict.
    """
    print(f"\n  Simulating hedge pairs for {symbol} ({len(candles):,} candles)...")

    results: list[HedgePairResult] = []
    idx = 0
    while idx < len(candles) - TIMEOUT_CANDLES:
        r = simulate_hedge_pair(candles, idx)
        if r:
            results.append(r)
        idx += sample_every

    print(f"  → {len(results):,} hedge pair simulations")

    # ── Aggregate by session ──────────────────────────────────────────────
    by_session = defaultdict(list)
    by_hour = defaultdict(list)
    by_outcome = defaultdict(int)

    for r in results:
        by_session[r.session].append(r)
        by_hour[r.hour].append(r)
        by_outcome[r.outcome] += 1

    session_stats = {}
    for session in ["PEAK", "LATE_US", "OFFPEAK", "SATURDAY", "SUNDAY", "DEAD_ZONE"]:
        pairs = by_session.get(session, [])
        if not pairs:
            session_stats[session] = {"count": 0}
            continue

        tp_wins = [r for r in pairs if r.outcome in ("TP_LONG", "TP_SHORT")]
        sl_only = [r for r in pairs if r.outcome in ("SL_LONG", "SL_SHORT")]
        timeouts = [r for r in pairs if r.outcome == "TIMEOUT"]

        tp_rate = len(tp_wins) / len(pairs) * 100
        avg_pnl = statistics.mean(r.pnl_pct for r in pairs)
        avg_max_move = statistics.mean(max(r.max_up_pct, r.max_down_pct) for r in pairs)
        pct_1pct_move = sum(1 for r in pairs if max(r.max_up_pct, r.max_down_pct) >= TP_PCT) / len(pairs) * 100
        median_exit = statistics.median(r.exit_candle_idx for r in pairs)

        session_stats[session] = {
            "count": len(pairs),
            "tp_wins": len(tp_wins),
            "sl_only": len(sl_only),
            "timeouts": len(timeouts),
            "tp_rate_pct": round(tp_rate, 1),
            "avg_pnl_pct": round(avg_pnl, 3),
            "total_pnl_pct": round(sum(r.pnl_pct for r in pairs), 1),
            "avg_max_move_pct": round(avg_max_move, 3),
            "pct_reaching_1pct": round(pct_1pct_move, 1),
            "median_exit_candles": round(median_exit, 1),
            "kelly_mult": KELLY_MULT.get(session, 0),
        }

    # ── Hour-by-hour stats ────────────────────────────────────────────────
    hour_stats = {}
    for h in range(24):
        pairs = by_hour.get(h, [])
        if not pairs:
            hour_stats[h] = {"count": 0}
            continue

        tp_wins = [r for r in pairs if r.outcome in ("TP_LONG", "TP_SHORT")]
        tp_rate = len(tp_wins) / len(pairs) * 100
        avg_pnl = statistics.mean(r.pnl_pct for r in pairs)
        avg_max = statistics.mean(max(r.max_up_pct, r.max_down_pct) for r in pairs)
        pct_1pct = sum(1 for r in pairs if max(r.max_up_pct, r.max_down_pct) >= TP_PCT) / len(pairs) * 100

        hour_stats[h] = {
            "count": len(pairs),
            "tp_rate_pct": round(tp_rate, 1),
            "avg_pnl_pct": round(avg_pnl, 3),
            "avg_max_move_pct": round(avg_max, 3),
            "pct_reaching_1pct": round(pct_1pct, 1),
            "session": get_session(h, 2),  # Wednesday as generic weekday
        }

    # ── Weekday vs Weekend ────────────────────────────────────────────────
    weekday_pairs = [r for r in results if r.weekday < 5]
    weekend_pairs = [r for r in results if r.weekday >= 5]

    def _summary(pairs):
        if not pairs:
            return {}
        tp = [r for r in pairs if r.outcome in ("TP_LONG", "TP_SHORT")]
        return {
            "count": len(pairs),
            "tp_rate": round(len(tp) / len(pairs) * 100, 1),
            "avg_pnl": round(statistics.mean(r.pnl_pct for r in pairs), 3),
            "total_pnl": round(sum(r.pnl_pct for r in pairs), 1),
        }

    # ── Movement distribution (all hours) ─────────────────────────────────
    all_max_moves = [max(r.max_up_pct, r.max_down_pct) for r in results]
    move_distribution = {
        "p25": round(sorted(all_max_moves)[len(all_max_moves) // 4], 3),
        "p50": round(statistics.median(all_max_moves), 3),
        "p75": round(sorted(all_max_moves)[3 * len(all_max_moves) // 4], 3),
        "p90": round(sorted(all_max_moves)[9 * len(all_max_moves) // 10], 3),
        "mean": round(statistics.mean(all_max_moves), 3),
        "pct_over_073": round(sum(1 for m in all_max_moves if m >= SL_PCT) / len(all_max_moves) * 100, 1),
        "pct_over_1": round(sum(1 for m in all_max_moves if m >= TP_PCT) / len(all_max_moves) * 100, 1),
    }

    return {
        "symbol": symbol,
        "total_pairs": len(results),
        "outcomes": dict(by_outcome),
        "session_stats": session_stats,
        "hour_stats": hour_stats,
        "weekday_summary": _summary(weekday_pairs),
        "weekend_summary": _summary(weekend_pairs),
        "move_distribution_60min": move_distribution,
    }


def print_report(sol: dict, btc: dict | None = None):
    """Print human-readable analysis report."""
    for data in [sol] + ([btc] if btc else []):
        sym = data["symbol"]
        print(f"\n{'='*72}")
        print(f"  {sym} HEDGE PAIR BACKTEST — 5-MINUTE RESOLUTION")
        print(f"{'='*72}")
        print(f"  Total simulations: {data['total_pairs']:,}")
        print(f"  Parameters: TP={TP_PCT}% / SL={SL_PCT}% / {LEVERAGE}x leverage / 60min timeout")

        # Outcomes
        oc = data["outcomes"]
        total = data["total_pairs"]
        print(f"\n  Outcomes:")
        for k in ["TP_LONG", "TP_SHORT", "SL_LONG", "SL_SHORT", "TIMEOUT"]:
            n = oc.get(k, 0)
            print(f"    {k:12s}: {n:5d} ({n/total*100:5.1f}%)")

        tp_total = oc.get("TP_LONG", 0) + oc.get("TP_SHORT", 0)
        print(f"    {'TP TOTAL':12s}: {tp_total:5d} ({tp_total/total*100:5.1f}%)")

        # Movement distribution
        md = data["move_distribution_60min"]
        print(f"\n  60-Min Max Price Movement Distribution:")
        print(f"    P25={md['p25']:.3f}%  P50={md['p50']:.3f}%  P75={md['p75']:.3f}%  P90={md['p90']:.3f}%  Mean={md['mean']:.3f}%")
        print(f"    % of windows with ≥{SL_PCT}% move: {md['pct_over_073']}%")
        print(f"    % of windows with ≥{TP_PCT}% move: {md['pct_over_1']}%")

        # Session stats table
        print(f"\n  {'Session':<12} {'Count':>6} {'TP%':>6} {'Avg PnL':>8} {'Tot PnL':>8} {'≥1% Move':>9} {'Avg Max':>8} {'Kelly':>6}")
        print(f"  {'-'*68}")
        for session in ["PEAK", "LATE_US", "OFFPEAK", "SATURDAY", "SUNDAY", "DEAD_ZONE"]:
            s = data["session_stats"].get(session, {})
            if s.get("count", 0) == 0:
                print(f"  {session:<12} {'0':>6}")
                continue
            print(f"  {session:<12} {s['count']:>6} {s['tp_rate_pct']:>5.1f}% {s['avg_pnl_pct']:>7.3f}% "
                  f"{s['total_pnl_pct']:>7.1f}% {s['pct_reaching_1pct']:>8.1f}% {s['avg_max_move_pct']:>7.3f}% "
                  f"{s['kelly_mult']:>5.2f}")

        # Weekday vs Weekend
        wd = data.get("weekday_summary", {})
        we = data.get("weekend_summary", {})
        if wd and we:
            print(f"\n  Weekday vs Weekend:")
            print(f"    Weekday: {wd['count']} pairs, TP={wd['tp_rate']:.1f}%, Avg PnL={wd['avg_pnl']:.3f}%, Total PnL={wd['total_pnl']:.1f}%")
            print(f"    Weekend: {we['count']} pairs, TP={we['tp_rate']:.1f}%, Avg PnL={we['avg_pnl']:.3f}%, Total PnL={we['total_pnl']:.1f}%")

        # Hour-by-hour chart
        print(f"\n  {sym} — TP Rate by UTC Hour")
        print(f"  {'Hour':<6} {'Count':>6} {'TP%':>6} {'≥1%':>6} {'Avg PnL':>8} {'Session':<10}")
        print(f"  {'-'*52}")
        for h in range(24):
            hs = data["hour_stats"].get(h, {})
            if hs.get("count", 0) == 0:
                continue
            tp_bar = "█" * int(hs["tp_rate_pct"] / 3)
            print(f"  {h:02d}:00 {hs['count']:>6} {hs['tp_rate_pct']:>5.1f}% {hs['pct_reaching_1pct']:>5.1f}% "
                  f"{hs['avg_pnl_pct']:>7.3f}% {hs['session']:<10} {tp_bar}")

    # Recommendation
    if sol:
        print(f"\n{'='*72}")
        print(f"  RECOMMENDATIONS")
        print(f"{'='*72}")

        sol_ss = sol["session_stats"]
        peak = sol_ss.get("PEAK", {})
        offpeak = sol_ss.get("OFFPEAK", {})
        dead = sol_ss.get("DEAD_ZONE", {})
        late = sol_ss.get("LATE_US", {})

        if peak.get("count"):
            print(f"\n  PEAK (13-17 UTC):")
            print(f"    TP rate: {peak['tp_rate_pct']:.1f}% | ≥1% move: {peak['pct_reaching_1pct']:.1f}%")
            if peak['tp_rate_pct'] > 50:
                print(f"    → CONFIRMED profitable. Kelly 1.0 is correct.")
            else:
                print(f"    → TP rate below 50% — reconsider parameters.")

        if offpeak.get("count"):
            print(f"\n  OFFPEAK:")
            print(f"    TP rate: {offpeak['tp_rate_pct']:.1f}% | ≥1% move: {offpeak['pct_reaching_1pct']:.1f}%")
            if offpeak['tp_rate_pct'] > 40:
                print(f"    → Off-peak STILL PROFITABLE. 1% move is achievable.")
                if offpeak['tp_rate_pct'] > peak.get('tp_rate_pct', 0) * 0.85:
                    print(f"    → Kelly 0.60 may be too conservative. Consider 0.70-0.80.")
            else:
                print(f"    → Off-peak marginal. Kelly 0.60 is appropriate or may need reduction.")

        if dead.get("count"):
            print(f"\n  DEAD_ZONE (02-07 UTC):")
            print(f"    TP rate: {dead['tp_rate_pct']:.1f}% | ≥1% move: {dead['pct_reaching_1pct']:.1f}%")
            if dead['tp_rate_pct'] < 30:
                print(f"    → CONFIRMED dead zone. Kelly 0.00 (block) is correct.")
            elif dead['tp_rate_pct'] > 40:
                print(f"    → Not as dead as expected! Consider Kelly 0.30-0.40 instead of blocking.")

        if late.get("count"):
            print(f"\n  LATE_US (19-21 UTC):")
            print(f"    TP rate: {late['tp_rate_pct']:.1f}% | ≥1% move: {late['pct_reaching_1pct']:.1f}%")

        # Overall assessment
        all_tp = sum(s.get("tp_wins", 0) for s in sol_ss.values())
        all_count = sum(s.get("count", 0) for s in sol_ss.values())
        if all_count:
            overall_tp = all_tp / all_count * 100
            print(f"\n  OVERALL TP RATE: {overall_tp:.1f}% ({all_tp}/{all_count})")
            if overall_tp > 50:
                print(f"  → The hedge pair strategy is PROFITABLE with real data.")
            elif overall_tp > 40:
                print(f"  → Strategy is MARGINAL. Rely on signal quality to filter entries.")
            else:
                print(f"  → Strategy may need parameter adjustment (tighter SL or wider TP).")

    print()


def main():
    from backtester.intraday_cache import load_5m

    print("\n=== INTRADAY BACKTEST: 5-MINUTE HEDGE PAIR SIMULATION ===\n")

    try:
        sol_candles = load_5m("klines_5m_sol")
    except FileNotFoundError:
        print("  ERROR: Run `python -m backtester.intraday_cache` first to fetch data.")
        sys.exit(1)

    try:
        btc_candles = load_5m("klines_5m_btc")
    except FileNotFoundError:
        btc_candles = None

    sol_results = run_intraday_backtest(sol_candles, "SOL")
    btc_results = run_intraday_backtest(btc_candles, "BTC") if btc_candles else None

    print_report(sol_results, btc_results)

    # Save results
    out = {"sol": sol_results}
    if btc_results:
        out["btc"] = btc_results
    out["params"] = {
        "tp_pct": TP_PCT, "sl_pct": SL_PCT, "leverage": LEVERAGE,
        "timeout_min": TIMEOUT_CANDLES * 5,
        "generated": datetime.now(timezone.utc).isoformat(),
    }

    out_path = os.path.join(RESULTS_DIR, "intraday_backtest.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Results saved to {out_path}\n")


if __name__ == "__main__":
    main()
