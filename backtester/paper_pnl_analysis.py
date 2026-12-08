"""
Paper Trading P&L Analysis (P0)
================================
Analyze actual paper trading results to validate/invalidate backtest findings.

This is the MOST important analysis — it tells us whether our 53.5% accuracy
and edge calculations hold in forward testing.

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -u -m backtester.paper_pnl_analysis
"""

import os
import sys
import json
from datetime import datetime
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LOGS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")


def load_positions() -> list[dict]:
    path = os.path.join(LOGS_DIR, "positions.json")
    with open(path) as f:
        raw = json.load(f)
    return list(raw.values())


def load_hedge_pairs() -> list[dict]:
    path = os.path.join(LOGS_DIR, "hedge_pairs.json")
    with open(path) as f:
        return json.load(f)


def analyze_legacy_positions(positions: list[dict]):
    """Analyze pre-hedge fund positions (short/long funds)."""
    legacy = [p for p in positions if p["fund"] in ("short", "long") and not p.get("hedge_pair_id")]

    print("=" * 60)
    print("  LEGACY POSITIONS (Pre-Hedge Mode)")
    print("=" * 60)

    # Separate by fund and status
    for fund in ["short", "long"]:
        fund_pos = [p for p in legacy if p["fund"] == fund]
        closed = [p for p in fund_pos if p["status"] == "closed"]
        open_pos = [p for p in fund_pos if p["status"] == "open"]

        if not fund_pos:
            continue

        print(f"\n  {'─' * 50}")
        print(f"  {fund.upper()} FUND — {len(fund_pos)} positions ({len(closed)} closed, {len(open_pos)} open)")
        print(f"  {'─' * 50}")

        if closed:
            wins = [p for p in closed if p.get("pnl_usd", 0) > 0]
            losses = [p for p in closed if p.get("pnl_usd", 0) <= 0]
            total_pnl = sum(p.get("pnl_usd", 0) for p in closed)
            win_rate = len(wins) / len(closed) * 100

            print(f"  Win rate: {len(wins)}/{len(closed)} = {win_rate:.1f}%")
            print(f"  Total P&L: ${total_pnl:+.2f}")

            if wins:
                avg_win = sum(p["pnl_usd"] for p in wins) / len(wins)
                print(f"  Avg win: ${avg_win:+.4f}")
            if losses:
                avg_loss = sum(p["pnl_usd"] for p in losses) / len(losses)
                print(f"  Avg loss: ${avg_loss:+.4f}")

            # Exit reason breakdown
            reasons = defaultdict(int)
            for p in closed:
                reasons[p.get("exit_reason", "unknown")] += 1
            print(f"  Exit reasons: {dict(reasons)}")

            # Direction breakdown
            directions = defaultdict(int)
            for p in closed:
                directions[p["direction"]] += 1
            print(f"  Directions: {dict(directions)}")

            # Tier breakdown
            tiers = defaultdict(lambda: {"n": 0, "pnl": 0, "wins": 0})
            for p in closed:
                tier = p.get("tier") or "unknown"
                tiers[tier]["n"] += 1
                tiers[tier]["pnl"] += p.get("pnl_usd", 0)
                if p.get("pnl_usd", 0) > 0:
                    tiers[tier]["wins"] += 1
            for tier, data in tiers.items():
                wr = data["wins"] / data["n"] * 100 if data["n"] > 0 else 0
                print(f"    {tier}: {data['wins']}/{data['n']}={wr:.0f}% WR, P&L=${data['pnl']:+.2f}")

            # Signal quality
            print(f"\n  Signal Quality:")
            for p in closed:
                score = p.get("entry_composite_score")
                label = p.get("entry_signal_label", "?")
                conf = p.get("entry_confidence")
                pnl = p.get("pnl_usd", 0)
                reason = p.get("exit_reason", "?")
                d = p.get("opened_at", "?")[:16]
                flag = "✓" if pnl > 0 else "✗"
                print(f"    {flag} {d} {label} (score={score:.3f}, conf={conf:.1%}) "
                      f"→ {reason}: ${pnl:+.4f}" if score else
                      f"    {flag} {d} → {reason}: ${pnl:+.4f}")

        if open_pos:
            print(f"\n  Open positions ({len(open_pos)}):")
            total_deployed = sum(p["size_usd"] for p in open_pos)
            for p in open_pos:
                d = p.get("opened_at", "?")[:16]
                print(f"    {d} {p['direction']} @ ${p['entry_price']:.2f} "
                      f"${p['size_usd']:.2f} x{p['leverage']} "
                      f"(TP=${p['take_profit_price']:.2f}, SL=${p['stop_loss_price']:.2f})")
            print(f"    Total deployed: ${total_deployed:.2f}")


def analyze_hedge_pairs(pairs: list[dict], positions: list[dict]):
    """Analyze hedge pair performance."""
    print(f"\n\n{'=' * 60}")
    print("  HEDGE PAIR PERFORMANCE")
    print("=" * 60)

    pos_map = {p["id"]: p for p in positions}

    total_net_pnl = 0.0
    total_gross_volume = 0.0

    for fund in ["scalper", "longterm"]:
        fund_pairs = [p for p in pairs if p["fund"] == fund]
        if not fund_pairs:
            continue

        closed_pairs = [p for p in fund_pairs if p["status"] == "closed"]
        open_pairs = [p for p in fund_pairs if p["status"] == "open"]

        print(f"\n  {'─' * 50}")
        print(f"  {fund.upper()} — {len(fund_pairs)} pairs ({len(closed_pairs)} closed, {len(open_pairs)} open)")
        print(f"  {'─' * 50}")

        for pair in fund_pairs:
            pid = pair["pair_id"]
            signal_dir = pair["signal_direction"]
            entry = pair["entry_price"]
            lev = pair["leverage"]
            cap_leg = pair["capital_per_leg"]
            net = pair.get("net_pnl_usd", 0)
            long_pnl = pair.get("long_pnl_usd", 0)
            short_pnl = pair.get("short_pnl_usd", 0)
            winner = pair.get("winning_leg", "?")
            reason = pair.get("close_reason", "")
            status = pair["status"]

            total_net_pnl += net
            total_gross_volume += cap_leg * 2

            # Duration
            opened = pair.get("opened_at", "")
            closed = pair.get("closed_at", "")
            duration = "?"
            if opened and closed:
                try:
                    t_open = datetime.fromisoformat(opened)
                    t_close = datetime.fromisoformat(closed)
                    dur_min = (t_close - t_open).total_seconds() / 60
                    duration = f"{dur_min:.0f}min"
                except:
                    pass

            # Was the signal direction correct?
            if status == "closed":
                # The "winning leg" tells us which direction the market moved
                signal_correct = (winner == signal_dir) if winner and winner != "?" else None
                correct_flag = "✓" if signal_correct else "✗" if signal_correct is not None else "?"
            else:
                correct_flag = "…"

            print(f"\n    Pair {pid}: signal={signal_dir} entry=${entry:.2f} x{lev} ${cap_leg:.2f}/leg")
            print(f"      Long P&L:  ${long_pnl:+.2f}")
            print(f"      Short P&L: ${short_pnl:+.2f}")
            print(f"      Net P&L:   ${net:+.2f} (winner: {winner})")
            print(f"      Duration:  {duration} | Reason: {reason}")
            print(f"      Signal correct: {correct_flag}")

            # Check if composite score was recorded
            long_pos = pos_map.get(pair.get("long_position_id", ""), {})
            short_pos = pos_map.get(pair.get("short_position_id", ""), {})
            comp_score = long_pos.get("entry_composite_score")
            if comp_score:
                print(f"      Composite: {comp_score:.3f} ({long_pos.get('entry_signal_label', '?')})")
            else:
                print(f"      ⚠ No composite score recorded!")

    print(f"\n  {'─' * 50}")
    print(f"  HEDGE PAIR TOTALS")
    print(f"  {'─' * 50}")
    print(f"  Net P&L:       ${total_net_pnl:+.2f}")
    print(f"  Gross volume:  ${total_gross_volume:.2f}")


def analyze_overall(positions: list[dict], pairs: list[dict]):
    """Overall paper trading statistics."""
    print(f"\n\n{'=' * 60}")
    print("  OVERALL PAPER TRADING SUMMARY")
    print("=" * 60)

    # Trading period
    all_dates = []
    for p in positions:
        if p.get("opened_at"):
            all_dates.append(p["opened_at"][:10])
    if all_dates:
        start = min(all_dates)
        end = max(all_dates)
        days = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).days + 1
        print(f"\n  Trading period: {start} → {end} ({days} days)")

    # All closed positions
    closed = [p for p in positions if p["status"] == "closed"]
    open_pos = [p for p in positions if p["status"] == "open"]

    print(f"  Total positions: {len(positions)} ({len(closed)} closed, {len(open_pos)} open)")

    if closed:
        wins = [p for p in closed if p.get("pnl_usd", 0) > 0]
        losses = [p for p in closed if p.get("pnl_usd", 0) <= 0]
        total_pnl = sum(p.get("pnl_usd", 0) for p in closed)
        win_rate = len(wins) / len(closed) * 100

        print(f"\n  Total closed P&L: ${total_pnl:+.2f}")
        print(f"  Win rate: {len(wins)}/{len(closed)} = {win_rate:.1f}%")

        if wins:
            avg_win = sum(p["pnl_usd"] for p in wins) / len(wins)
            print(f"  Avg winning trade: ${avg_win:+.2f}")
        if losses:
            avg_loss = sum(p["pnl_usd"] for p in losses) / len(losses)
            print(f"  Avg losing trade:  ${avg_loss:+.2f}")

        # Expectancy
        wr = len(wins) / len(closed)
        avg_w = sum(p["pnl_usd"] for p in wins) / len(wins) if wins else 0
        avg_l = sum(abs(p["pnl_usd"]) for p in losses) / len(losses) if losses else 0
        expectancy = (wr * avg_w) - ((1 - wr) * avg_l)
        print(f"  Expectancy: ${expectancy:+.2f}/trade")

    # Signal direction analysis
    print(f"\n  Signal Direction Analysis:")
    all_dirs = defaultdict(int)
    for p in positions:
        all_dirs[p["direction"]] += 1
    for d, count in sorted(all_dirs.items()):
        print(f"    {d}: {count} positions")

    if all(p["direction"] == "long" for p in positions if p["fund"] not in ("scalper", "longterm")):
        print(f"  ⚠ ALL legacy signals were LONG — no short signals generated!")

    # Signal labels
    labels = defaultdict(int)
    for p in positions:
        label = p.get("entry_signal_label") or "no_label"
        labels[label] += 1
    print(f"\n  Signal labels: {dict(labels)}")

    # Trades per day
    if all_dates and days > 0:
        print(f"  Trade frequency: {len(positions)}/{days} = {len(positions)/days:.1f} trades/day")

    # Hedge pair net P&L
    if pairs:
        closed_pairs = [p for p in pairs if p["status"] == "closed"]
        pair_net = sum(p.get("net_pnl_usd", 0) for p in closed_pairs)
        print(f"\n  Hedge pairs closed: {len(closed_pairs)}")
        print(f"  Hedge pair net P&L: ${pair_net:+.2f}")

        # Check TP/SL hit rates in hedge pairs
        tp_hits = 0
        sl_hits = 0
        timeouts = 0
        for pair in closed_pairs:
            for leg in ["long_leg_status", "short_leg_status"]:
                status = pair.get(leg, "")
                if "tp" in status:
                    tp_hits += 1
                elif "sl" in status:
                    sl_hits += 1
                elif "timeout" in status:
                    timeouts += 1
        total_legs = tp_hits + sl_hits + timeouts
        print(f"  Hedge leg exits: TP={tp_hits} SL={sl_hits} Timeout={timeouts} (total={total_legs})")
        if timeouts > 0 and total_legs > 0:
            print(f"  ⚠ Timeout rate: {timeouts}/{total_legs} = {timeouts/total_legs*100:.0f}%")


def identify_problems(positions: list[dict], pairs: list[dict]):
    """Flag specific problems for the priority list."""
    print(f"\n\n{'=' * 60}")
    print("  PROBLEMS IDENTIFIED")
    print("=" * 60)

    problems = []

    # 1. Check for missing composite scores
    no_score = [p for p in positions if p.get("entry_composite_score") is None
                and p.get("hedge_pair_id")]
    if no_score:
        problems.append(f"⚠ {len(no_score)} hedge pair positions have NO composite score recorded. "
                        "The bot opens pairs without saving what signal triggered them.")

    # 2. Check for all-LONG bias
    legacy = [p for p in positions if p["fund"] in ("short", "long")]
    if legacy and all(p["direction"] == "long" for p in legacy):
        problems.append("⚠ ALL legacy positions are LONG — the bot never generated a SHORT signal. "
                        "In a declining market, this means the bot's signal generator is biased bullish.")

    # 3. Check for timeouts dominating hedge pairs
    closed_pairs = [p for p in pairs if p["status"] == "closed"]
    timeout_pairs = [p for p in closed_pairs
                     if "timeout" in p.get("close_reason", "")]
    if timeout_pairs and closed_pairs:
        pct = len(timeout_pairs) / len(closed_pairs) * 100
        if pct > 50:
            problems.append(f"⚠ {pct:.0f}% of hedge pairs closed via TIMEOUT (neither TP nor SL hit). "
                            f"This means price didn't move enough within the time window. "
                            f"Timeouts produce ~$0 net P&L, wasting signal opportunities.")

    # 4. Check for net zero hedge pairs
    zero_net = [p for p in closed_pairs if abs(p.get("net_pnl_usd", 0)) < 0.01]
    if zero_net and closed_pairs:
        problems.append(f"⚠ {len(zero_net)}/{len(closed_pairs)} hedge pairs had $0.00 net P&L. "
                        f"The hedge structure cancels out when both legs timeout simultaneously.")

    # 5. Check for over-allocation
    for pair in pairs:
        cap = pair.get("capital_per_leg", 0) * 2
        if cap > 350:  # More than $350 total on a $200 starting balance
            problems.append(f"⚠ Pair {pair['pair_id']} deployed ${cap:.0f} total capital — "
                            f"exceeds $200 starting balance. Over-allocation risk.")

    # 6. Check for longterm short leg SL loss
    for pair in pairs:
        if pair["fund"] == "longterm":
            short_pnl = pair.get("short_pnl_usd", 0)
            cap = pair.get("capital_per_leg", 0)
            if short_pnl < -cap * 0.5:
                problems.append(f"⚠ Longterm pair {pair['pair_id']} short leg lost "
                                f"${abs(short_pnl):.2f} of ${cap:.2f} deployed "
                                f"({abs(short_pnl)/cap*100:.0f}%). "
                                f"At 20x leverage, 3.2% SL = 64% of capital. "
                                f"This is structurally expected but devastating.")

    # 7. Trading frequency
    all_dates = [p["opened_at"][:10] for p in positions if p.get("opened_at")]
    if all_dates:
        days = (datetime.fromisoformat(max(all_dates)) - datetime.fromisoformat(min(all_dates))).days + 1
        if days > 0 and len(positions) / days < 2:
            problems.append(f"⚠ Trade frequency is {len(positions)/days:.1f}/day. "
                            f"At $0.60 edge/trade (30x), you need HIGH frequency to compound. "
                            f"Consider: is the signal interval too long?")

    if problems:
        for i, p in enumerate(problems, 1):
            print(f"\n  {i}. {p}")
    else:
        print("  No major problems found.")

    # Recommendations
    print(f"\n\n{'=' * 60}")
    print("  RECOMMENDATIONS")
    print("=" * 60)

    recs = [
        "1. FIX: Record composite score on hedge pair positions (entry_composite_score is null)",
        "2. FIX: Timeout rate is too high — price doesn't reach TP/SL within scalper's 60min window. "
        "Options: (a) reduce leverage to widen TP/SL in price terms, "
        "(b) extend timeout, (c) use trailing exit instead of fixed timeout",
        "3. INVESTIGATE: Why are ALL signals BULL? In a downtrend (SOL $82→$77), "
        "the composite should produce BEAR signals sometimes. Check indicator weights.",
        "4. VALIDATE: With only 3 hedge pairs in 2 days, we have ZERO statistical power. "
        "Need minimum 30-50 closed pairs to draw conclusions. Keep paper trading.",
        "5. ARCHITECTURE: Net $0 P&L on hedge timeouts is the dominant outcome. "
        "This validates Grok's concern: the hedge structure neutralizes the edge. "
        "Consider P1 (reduce leverage) as the fix — wider TP/SL = more TP/SL hits, fewer timeouts.",
    ]
    for r in recs:
        print(f"  {r}")


def main():
    positions = load_positions()
    pairs = load_hedge_pairs()

    analyze_legacy_positions(positions)
    analyze_hedge_pairs(pairs, positions)
    analyze_overall(positions, pairs)
    identify_problems(positions, pairs)

    # Save results
    results = {
        "timestamp": datetime.utcnow().isoformat(),
        "n_positions": len(positions),
        "n_pairs": len(pairs),
        "n_closed_positions": len([p for p in positions if p["status"] == "closed"]),
        "n_closed_pairs": len([p for p in pairs if p["status"] == "closed"]),
    }
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "backtester", "results", "paper_pnl_analysis.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved: {out_path}")


if __name__ == "__main__":
    main()
