"""
Trade Sequence Analysis — Win/Loss Streak Patterns
===================================================
Analyzes trade-by-trade logs from the realistic simulator to find:
1. Post-big-win behavior (what happens after large wins?)
2. Post-big-loss behavior (what happens after large losses?)
3. Streak patterns (does winning breed winning?)
4. Optimal skim timing (is skimming after big wins better than every win?)

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -m backtester.trade_analysis
"""

import json
import os
import statistics
from collections import defaultdict

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def load_trade_logs(matrix_file: str) -> dict:
    """Load trade logs from a strategy matrix JSON."""
    path = os.path.join(RESULTS_DIR, matrix_file)
    with open(path) as f:
        data = json.load(f)

    result = {}
    for strategy_name, sdata in data.items():
        result[strategy_name] = {}
        for fund in ("scalper", "longterm"):
            if fund in sdata and "trade_log" in sdata[fund]:
                result[strategy_name][fund] = sdata[fund]["trade_log"]
    return result


def classify_trade_size(pnl_pct: float, all_pnls: list) -> str:
    """Classify a trade as big win, small win, small loss, big loss."""
    if not all_pnls:
        return "unknown"

    wins = [p for p in all_pnls if p > 0]
    losses = [p for p in all_pnls if p < 0]

    win_median = statistics.median(wins) if wins else 0
    loss_median = statistics.median(losses) if losses else 0

    if pnl_pct > 0:
        return "BIG_WIN" if pnl_pct >= win_median * 1.5 else "SMALL_WIN"
    else:
        return "BIG_LOSS" if pnl_pct <= loss_median * 1.5 else "SMALL_LOSS"


def analyze_post_event_behavior(trades: list, label: str):
    """Analyze what happens in the N trades following big wins and big losses."""
    if not trades or len(trades) < 5:
        print(f"  [{label}] Not enough trades for analysis ({len(trades)})")
        return

    all_pnls = [t["pnl_pct"] for t in trades]

    # Classify each trade
    for t in trades:
        t["_size_class"] = classify_trade_size(t["pnl_pct"], all_pnls)

    # Find big wins and big losses
    big_wins_idx = [i for i, t in enumerate(trades) if t["_size_class"] == "BIG_WIN"]
    big_losses_idx = [i for i, t in enumerate(trades) if t["_size_class"] == "BIG_LOSS"]

    print(f"\n  [{label}] {len(trades)} trades total")
    print(f"  Distribution: {sum(1 for t in trades if t['pnl_pct'] > 0)} wins / "
          f"{sum(1 for t in trades if t['pnl_pct'] <= 0)} losses")

    wins = [t["pnl_pct"] for t in trades if t["pnl_pct"] > 0]
    losses = [t["pnl_pct"] for t in trades if t["pnl_pct"] < 0]
    print(f"  Win sizes: median={statistics.median(wins):.1f}%, "
          f"mean={statistics.mean(wins):.1f}%, max={max(wins):.1f}%")
    print(f"  Loss sizes: median={statistics.median(losses):.1f}%, "
          f"mean={statistics.mean(losses):.1f}%, min={min(losses):.1f}%")

    # ── Post-Big-Win Analysis ──
    print(f"\n  POST-BIG-WIN ({len(big_wins_idx)} big wins found):")
    for window in (1, 2, 3, 5):
        following = []
        for idx in big_wins_idx:
            for offset in range(1, window + 1):
                if idx + offset < len(trades):
                    following.append(trades[idx + offset])

        if following:
            win_rate = sum(1 for t in following if t["pnl_pct"] > 0) / len(following) * 100
            avg_pnl = statistics.mean([t["pnl_pct"] for t in following])
            print(f"    Next {window} trades: {win_rate:.1f}% WR, avg PnL {avg_pnl:+.2f}% "
                  f"(n={len(following)})")

    # ── Post-Big-Loss Analysis ──
    print(f"\n  POST-BIG-LOSS ({len(big_losses_idx)} big losses found):")
    for window in (1, 2, 3, 5):
        following = []
        for idx in big_losses_idx:
            for offset in range(1, window + 1):
                if idx + offset < len(trades):
                    following.append(trades[idx + offset])

        if following:
            win_rate = sum(1 for t in following if t["pnl_pct"] > 0) / len(following) * 100
            avg_pnl = statistics.mean([t["pnl_pct"] for t in following])
            print(f"    Next {window} trades: {win_rate:.1f}% WR, avg PnL {avg_pnl:+.2f}% "
                  f"(n={len(following)})")

    # ── Streak Analysis ──
    print(f"\n  STREAK ANALYSIS:")

    # Build streaks
    streaks = []
    current_streak = 0
    current_type = None
    for t in trades:
        is_win = t["pnl_pct"] > 0
        if current_type is None:
            current_type = is_win
            current_streak = 1
        elif is_win == current_type:
            current_streak += 1
        else:
            streaks.append(("W" if current_type else "L", current_streak))
            current_type = is_win
            current_streak = 1
    streaks.append(("W" if current_type else "L", current_streak))

    win_streaks = [s[1] for s in streaks if s[0] == "W"]
    loss_streaks = [s[1] for s in streaks if s[0] == "L"]

    print(f"    Win streaks:  max={max(win_streaks)}, "
          f"avg={statistics.mean(win_streaks):.1f}, "
          f"median={statistics.median(win_streaks):.0f}")
    print(f"    Loss streaks: max={max(loss_streaks)}, "
          f"avg={statistics.mean(loss_streaks):.1f}, "
          f"median={statistics.median(loss_streaks):.0f}")

    # Win rate after N consecutive wins
    print(f"\n    Conditional win rates (what's the WR after N consecutive wins/losses?):")
    for streak_len in (1, 2, 3, 4, 5):
        # After N wins in a row
        after_win_streak = []
        for i in range(streak_len, len(trades)):
            if all(trades[i - j - 1]["pnl_pct"] > 0 for j in range(streak_len)):
                after_win_streak.append(trades[i]["pnl_pct"] > 0)

        if len(after_win_streak) >= 3:
            wr = sum(after_win_streak) / len(after_win_streak) * 100
            print(f"    After {streak_len}W streak → next trade: {wr:.1f}% WR (n={len(after_win_streak)})")

    for streak_len in (1, 2, 3):
        # After N losses in a row
        after_loss_streak = []
        for i in range(streak_len, len(trades)):
            if all(trades[i - j - 1]["pnl_pct"] <= 0 for j in range(streak_len)):
                after_loss_streak.append(trades[i]["pnl_pct"] > 0)

        if len(after_loss_streak) >= 3:
            wr = sum(after_loss_streak) / len(after_loss_streak) * 100
            print(f"    After {streak_len}L streak → next trade: {wr:.1f}% WR (n={len(after_loss_streak)})")

    # ── Trade Clustering Analysis ──
    print(f"\n  EXIT REASON BREAKDOWN:")
    reasons = defaultdict(lambda: {"count": 0, "wins": 0, "total_pnl": 0.0})
    for t in trades:
        r = t["reason"]
        reasons[r]["count"] += 1
        if t["pnl_pct"] > 0:
            reasons[r]["wins"] += 1
        reasons[r]["total_pnl"] += t["pnl_pct"]

    for reason, stats in sorted(reasons.items(), key=lambda x: -x[1]["count"]):
        wr = stats["wins"] / stats["count"] * 100 if stats["count"] else 0
        avg = stats["total_pnl"] / stats["count"] if stats["count"] else 0
        print(f"    {reason:<12}: {stats['count']:>3} trades, {wr:.0f}% WR, avg {avg:+.1f}%")

    # ── PnL Distribution by Position in Streak ──
    print(f"\n  PNL BY POSITION WITHIN WIN STREAK:")
    streak_position_pnls = defaultdict(list)
    current_win_pos = 0
    for t in trades:
        if t["pnl_pct"] > 0:
            current_win_pos += 1
            streak_position_pnls[current_win_pos].append(t["pnl_pct"])
        else:
            current_win_pos = 0

    for pos in sorted(streak_position_pnls.keys()):
        if pos <= 8 and len(streak_position_pnls[pos]) >= 2:
            pnls = streak_position_pnls[pos]
            print(f"    Win #{pos} in streak: avg {statistics.mean(pnls):+.1f}%, "
                  f"n={len(pnls)}")

    # ── Reversion Analysis: Do big trades mean-revert? ──
    print(f"\n  MEAN REVERSION TEST (does the next trade revert?):")
    # Sort trades by absolute PnL, check if largest trades are followed by opposite
    for quantile_label, threshold_fn in [
        ("Top 10% wins", lambda ps: sorted(ps, reverse=True)[max(0, len(ps)//10)]),
        ("Top 25% wins", lambda ps: sorted(ps, reverse=True)[max(0, len(ps)//4)]),
        ("Bottom 10% losses", lambda ps: sorted(ps)[max(0, len(ps)//10)]),
        ("Bottom 25% losses", lambda ps: sorted(ps)[max(0, len(ps)//4)]),
    ]:
        win_pnls = [t["pnl_pct"] for t in trades if t["pnl_pct"] > 0]
        loss_pnls = [t["pnl_pct"] for t in trades if t["pnl_pct"] < 0]

        if "win" in quantile_label.lower() and win_pnls:
            threshold = threshold_fn(win_pnls)
            qualifying = [i for i, t in enumerate(trades)
                         if t["pnl_pct"] >= threshold and t["pnl_pct"] > 0]
        elif loss_pnls:
            threshold = threshold_fn([abs(p) for p in loss_pnls])
            qualifying = [i for i, t in enumerate(trades)
                         if t["pnl_pct"] < 0 and abs(t["pnl_pct"]) >= threshold]
        else:
            continue

        next_trades = [trades[i+1] for i in qualifying if i+1 < len(trades)]
        if next_trades:
            next_wr = sum(1 for t in next_trades if t["pnl_pct"] > 0) / len(next_trades) * 100
            next_avg = statistics.mean([t["pnl_pct"] for t in next_trades])
            print(f"    {quantile_label}: next trade {next_wr:.0f}% WR, avg {next_avg:+.1f}% (n={len(next_trades)})")


def analyze_skim_timing(trades: list, label: str):
    """Analyze whether skimming after big wins vs every win changes outcome."""
    if not trades or len(trades) < 10:
        return

    all_pnls = [t["pnl_pct"] for t in trades]
    win_pnls = sorted([p for p in all_pnls if p > 0], reverse=True)

    if not win_pnls:
        return

    print(f"\n  [{label}] SKIM TIMING ANALYSIS:")

    # Simulate different skim strategies on the trade sequence
    for skim_name, skim_fn in [
        ("Every win 10%", lambda t, all_p: 0.10 if t["pnl_pct"] > 0 else 0),
        ("Big wins only 20%", lambda t, all_p: 0.20 if t["_size_class"] == "BIG_WIN" else 0),
        ("After 2+ win streak 15%", lambda t, all_p: 0.15 if t["win_streak"] >= 2 else 0),
        ("After 3+ win streak 25%", lambda t, all_p: 0.25 if t["win_streak"] >= 3 else 0),
    ]:
        capital = 200.0
        vault = 0.0
        peak = 200.0
        max_dd = 0.0

        for t in trades:
            pnl_dollar = t["net_pnl"]  # Use actual dollar PnL
            capital += pnl_dollar
            capital = max(capital, 0)

            skim_pct = skim_fn(t, all_pnls)
            if skim_pct > 0 and pnl_dollar > 0:
                extract = pnl_dollar * skim_pct
                capital -= extract
                vault += extract

            if capital > peak:
                peak = capital
            if peak > 0:
                dd = (peak - capital) / peak
                max_dd = max(max_dd, dd)

        total_value = capital + vault
        print(f"    {skim_name:<28}: Capital=${capital:.0f}, Vault=${vault:.0f}, "
              f"Total=${total_value:.0f}, MaxDD={max_dd*100:.0f}%")


def main():
    import sys as _sys

    # Default to compiled matrix, fall back to R6
    if len(_sys.argv) > 1:
        matrix_file = _sys.argv[1]
    else:
        # Try compiled first, then R6
        compiled_path = os.path.join(RESULTS_DIR, "strategy_matrix_compiled.json")
        if os.path.exists(compiled_path):
            matrix_file = "strategy_matrix_compiled.json"
        else:
            matrix_file = "strategy_matrix_r6.json"

    matrix_path = os.path.join(RESULTS_DIR, matrix_file)

    if not os.path.exists(matrix_path):
        print(f"ERROR: {matrix_path} not found")
        print("Run: venv/bin/python -m backtester.realistic_simulator --mode compiled")
        return

    with open(matrix_path) as f:
        data = json.load(f)

    # Check if trade_log exists
    sample = next(iter(data.values()))
    if "trade_log" not in sample.get("scalper", {}):
        print("No trade_log in results. Re-run with trade logging enabled.")
        return

    print("=" * 70)
    print(f"  TRADE SEQUENCE ANALYSIS — {matrix_file}")
    print("=" * 70)

    # Analyze all strategies in the matrix
    for strategy in data:
        print(f"\n{'=' * 70}")
        print(f"  STRATEGY: {strategy}")
        print(f"{'=' * 70}")

        for fund in ("scalper", "longterm"):
            if fund in data[strategy] and "trade_log" in data[strategy][fund]:
                trades = data[strategy][fund]["trade_log"]
                analyze_post_event_behavior(trades, f"{fund.upper()}")
                analyze_skim_timing(trades, f"{fund.upper()}")

    print(f"\n{'=' * 70}")
    print("  ANALYSIS COMPLETE")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
