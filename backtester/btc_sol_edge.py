"""
BTC-SOL Correlation Edge Analyzer
==================================
The user hypothesis: BTC and SOL are correlated. Can we exploit the
correlation structure for alpha? Specifically:

1. Lead-lag: Does BTC consistently move before SOL? How often? How much?
2. Spread dynamics: Does the BTC/SOL ratio mean-revert? (Pairs trading)
3. Asymmetric response: When BTC moves X%, SOL moves Y% — is beta stable?
4. Decoupling signals: When correlation breaks, what predicts reconnection?
5. Directional edge: After BTC moves, can we predict SOL's next move?
6. Practical strategy: Simulate a BTC-leads-SOL entry signal

The standard is: does the data show an EXPLOITABLE edge (>55% accuracy
with favorable risk/reward), or is it noise? We're brutal about this.

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -u -m backtester.btc_sol_edge
"""

import os
import sys
import json
import math
import statistics
from datetime import date, timedelta
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtester.data_cache import load_all

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def build_return_maps(data: dict) -> tuple[dict, dict, dict, dict]:
    """Build date→return and date→close maps for SOL and BTC."""
    sol_map, btc_map = {}, {}
    sol_close_map, btc_close_map = {}, {}

    for rec in data.get("sol", []):
        d = rec["date"] if isinstance(rec["date"], str) else rec["date"].isoformat()
        sol_close_map[d] = rec["close"]

    for rec in data.get("btc", []):
        d = rec["date"] if isinstance(rec["date"], str) else rec["date"].isoformat()
        btc_close_map[d] = rec["close"]

    # Build daily returns
    sol_dates = sorted(sol_close_map.keys())
    for i in range(1, len(sol_dates)):
        d, prev_d = sol_dates[i], sol_dates[i - 1]
        if sol_close_map[prev_d] > 0:
            sol_map[d] = (sol_close_map[d] - sol_close_map[prev_d]) / sol_close_map[prev_d] * 100

    btc_dates = sorted(btc_close_map.keys())
    for i in range(1, len(btc_dates)):
        d, prev_d = btc_dates[i], btc_dates[i - 1]
        if btc_close_map[prev_d] > 0:
            btc_map[d] = (btc_close_map[d] - btc_close_map[prev_d]) / btc_close_map[prev_d] * 100

    return sol_map, btc_map, sol_close_map, btc_close_map


def pearson_r(x: list, y: list) -> float:
    """Pearson correlation coefficient."""
    n = len(x)
    if n < 3:
        return 0.0
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((xi - mx) ** 2 for xi in x) / n)
    sy = math.sqrt(sum((yi - my) ** 2 for yi in y) / n)
    if sx < 1e-10 or sy < 1e-10:
        return 0.0
    cov = sum((x[i] - mx) * (y[i] - my) for i in range(n)) / n
    return cov / (sx * sy)


# ── Study 1: Lead-Lag Analysis ──────────────────────────────────────────────

def study_lead_lag(sol_ret: dict, btc_ret: dict, sol_close: dict, btc_close: dict) -> dict:
    """
    Does BTC move before SOL? Test at multiple windows.

    For each day, check if BTC's return on day T predicts SOL's return
    on day T+1, T+2, etc. Also test the reverse (SOL leads BTC).
    """
    dates = sorted(set(sol_ret.keys()) & set(btc_ret.keys()))
    results = {"btc_leads_sol": {}, "sol_leads_btc": {}}

    for lag in [1, 2, 3, 5]:
        # BTC today → SOL in 'lag' days
        pairs_btc_sol = []
        for i in range(len(dates) - lag):
            d_now = dates[i]
            d_lag = dates[i + lag]
            if d_now in btc_ret and d_lag in sol_ret:
                pairs_btc_sol.append((btc_ret[d_now], sol_ret[d_lag]))

        # SOL today → BTC in 'lag' days
        pairs_sol_btc = []
        for i in range(len(dates) - lag):
            d_now = dates[i]
            d_lag = dates[i + lag]
            if d_now in sol_ret and d_lag in btc_ret:
                pairs_sol_btc.append((sol_ret[d_now], btc_ret[d_lag]))

        # Direction accuracy: when BTC goes up, does SOL go up N days later?
        same_dir_btc = sum(1 for b, s in pairs_btc_sol if b * s > 0) / max(1, len(pairs_btc_sol))
        same_dir_sol = sum(1 for s, b in pairs_sol_btc if s * b > 0) / max(1, len(pairs_sol_btc))

        # Only count large moves (>1% to filter noise)
        large_btc_sol = [(b, s) for b, s in pairs_btc_sol if abs(b) > 1.0]
        large_sol_btc = [(s, b) for s, b in pairs_sol_btc if abs(s) > 1.0]
        large_dir_btc = sum(1 for b, s in large_btc_sol if b * s > 0) / max(1, len(large_btc_sol))
        large_dir_sol = sum(1 for s, b in large_sol_btc if s * b > 0) / max(1, len(large_sol_btc))

        corr_btc = pearson_r([p[0] for p in pairs_btc_sol], [p[1] for p in pairs_btc_sol])
        corr_sol = pearson_r([p[0] for p in pairs_sol_btc], [p[1] for p in pairs_sol_btc])

        results["btc_leads_sol"][f"lag_{lag}d"] = {
            "correlation": round(corr_btc, 4),
            "direction_accuracy_all": round(same_dir_btc * 100, 1),
            "direction_accuracy_large": round(large_dir_btc * 100, 1),
            "n_pairs": len(pairs_btc_sol),
            "n_large_pairs": len(large_btc_sol),
        }
        results["sol_leads_btc"][f"lag_{lag}d"] = {
            "correlation": round(corr_sol, 4),
            "direction_accuracy_all": round(same_dir_sol * 100, 1),
            "direction_accuracy_large": round(large_dir_sol * 100, 1),
            "n_pairs": len(pairs_sol_btc),
            "n_large_pairs": len(large_sol_btc),
        }

    # Contemporaneous correlation (same-day)
    same_day = [(btc_ret[d], sol_ret[d]) for d in dates if d in btc_ret and d in sol_ret]
    results["same_day_correlation"] = round(pearson_r([p[0] for p in same_day], [p[1] for p in same_day]), 4)
    results["n_days"] = len(dates)

    return results


# ── Study 2: Spread / Ratio Dynamics ────────────────────────────────────────

def study_spread_dynamics(sol_close: dict, btc_close: dict) -> dict:
    """
    Analyze the SOL/BTC ratio for mean-reversion properties.
    If the spread mean-reverts, pairs trading is viable.
    """
    dates = sorted(set(sol_close.keys()) & set(btc_close.keys()))
    ratios = []
    ratio_map = {}
    for d in dates:
        if btc_close[d] > 0:
            r = sol_close[d] / btc_close[d]
            ratios.append(r)
            ratio_map[d] = r

    if len(ratios) < 60:
        return {"error": "insufficient data"}

    # Z-score of ratio
    mean_r = statistics.mean(ratios)
    std_r = statistics.stdev(ratios)

    # Rolling 30-day mean/std
    zscore_map = {}
    for i in range(30, len(dates)):
        window = [ratio_map[dates[j]] for j in range(i - 30, i) if dates[j] in ratio_map]
        if len(window) < 20:
            continue
        wm = statistics.mean(window)
        ws = statistics.stdev(window) if len(window) > 1 else 0.001
        if ws > 0:
            zscore_map[dates[i]] = (ratio_map.get(dates[i], wm) - wm) / ws

    # Test mean reversion: after z > +1.5, does ratio come back within 10d?
    reversion_tests = {"extreme_long": [], "extreme_short": []}
    sorted_z_dates = sorted(zscore_map.keys())
    for i, d in enumerate(sorted_z_dates):
        z = zscore_map[d]
        if abs(z) >= 1.5:
            # Look forward 10 days
            future_z = []
            for j in range(1, min(11, len(sorted_z_dates) - i)):
                future_d = sorted_z_dates[i + j]
                if future_d in zscore_map:
                    future_z.append(zscore_map[future_d])

            if len(future_z) >= 5:
                min_z = min(future_z)
                max_z = max(future_z)
                if z > 1.5:
                    reverted = min_z < 0.5  # came back below 0.5
                    reversion_tests["extreme_long"].append({
                        "date": d, "z": round(z, 2), "reverted": reverted,
                        "min_z_next_10d": round(min_z, 2),
                    })
                elif z < -1.5:
                    reverted = max_z > -0.5
                    reversion_tests["extreme_short"].append({
                        "date": d, "z": round(z, 2), "reverted": reverted,
                        "max_z_next_10d": round(max_z, 2),
                    })

    long_rev_rate = sum(1 for t in reversion_tests["extreme_long"] if t["reverted"]) / max(1, len(reversion_tests["extreme_long"]))
    short_rev_rate = sum(1 for t in reversion_tests["extreme_short"] if t["reverted"]) / max(1, len(reversion_tests["extreme_short"]))

    return {
        "ratio_mean": round(mean_r, 8),
        "ratio_std": round(std_r, 8),
        "ratio_range": [round(min(ratios), 8), round(max(ratios), 8)],
        "total_days": len(ratios),
        "mean_reversion": {
            "after_z_above_1.5": {
                "n_events": len(reversion_tests["extreme_long"]),
                "reversion_rate_10d": round(long_rev_rate * 100, 1),
                "events": reversion_tests["extreme_long"][:10],  # Sample
            },
            "after_z_below_neg1.5": {
                "n_events": len(reversion_tests["extreme_short"]),
                "reversion_rate_10d": round(short_rev_rate * 100, 1),
                "events": reversion_tests["extreme_short"][:10],
            },
        },
        "verdict": "MEAN_REVERTING" if (long_rev_rate > 0.6 and short_rev_rate > 0.6)
                   else "PARTIAL" if (long_rev_rate > 0.5 or short_rev_rate > 0.5)
                   else "NOT_MEAN_REVERTING",
    }


# ── Study 3: Beta Analysis ─────────────────────────────────────────────────

def study_beta(sol_ret: dict, btc_ret: dict) -> dict:
    """
    SOL beta to BTC: when BTC moves 1%, SOL moves beta%.
    Is beta stable? Or does it shift in regimes?
    """
    dates = sorted(set(sol_ret.keys()) & set(btc_ret.keys()))
    pairs = [(btc_ret[d], sol_ret[d]) for d in dates]

    # Overall beta (OLS)
    btc_vals = [p[0] for p in pairs]
    sol_vals = [p[1] for p in pairs]
    n = len(btc_vals)
    if n < 30:
        return {"error": "insufficient data"}

    mx, my = sum(btc_vals) / n, sum(sol_vals) / n
    cov = sum((btc_vals[i] - mx) * (sol_vals[i] - my) for i in range(n)) / n
    var = sum((btc_vals[i] - mx) ** 2 for i in range(n)) / n
    beta = cov / var if var > 0 else 0

    # Rolling 30-day beta
    betas = []
    for i in range(30, len(dates)):
        window_pairs = [(btc_ret.get(dates[j], 0), sol_ret.get(dates[j], 0))
                        for j in range(i - 30, i)
                        if dates[j] in btc_ret and dates[j] in sol_ret]
        if len(window_pairs) < 20:
            continue
        bx = [p[0] for p in window_pairs]
        by = [p[1] for p in window_pairs]
        wmx = sum(bx) / len(bx)
        wcov = sum((bx[k] - wmx) * (by[k] - sum(by) / len(by)) for k in range(len(bx))) / len(bx)
        wvar = sum((bx[k] - wmx) ** 2 for k in range(bx.__len__())) / len(bx)
        wb = wcov / wvar if wvar > 0 else 0
        betas.append({"date": dates[i], "beta": round(wb, 3)})

    beta_values = [b["beta"] for b in betas]

    # Beta by BTC move size
    up_big = [(b, s) for b, s in pairs if b > 3]
    up_med = [(b, s) for b, s in pairs if 1 < b <= 3]
    down_med = [(b, s) for b, s in pairs if -3 <= b < -1]
    down_big = [(b, s) for b, s in pairs if b < -3]

    def avg_response(bucket):
        if not bucket:
            return {"n": 0, "avg_btc": 0, "avg_sol": 0, "beta": 0}
        ab = sum(p[0] for p in bucket) / len(bucket)
        as_ = sum(p[1] for p in bucket) / len(bucket)
        return {
            "n": len(bucket),
            "avg_btc_move_pct": round(ab, 2),
            "avg_sol_move_pct": round(as_, 2),
            "effective_beta": round(as_ / ab, 3) if abs(ab) > 0.01 else 0,
        }

    return {
        "overall_beta": round(beta, 3),
        "beta_stability": {
            "mean": round(statistics.mean(beta_values), 3) if beta_values else 0,
            "stdev": round(statistics.stdev(beta_values), 3) if len(beta_values) > 1 else 0,
            "min": round(min(beta_values), 3) if beta_values else 0,
            "max": round(max(beta_values), 3) if beta_values else 0,
            "n_windows": len(betas),
        },
        "beta_by_move_size": {
            "btc_up_big_gt3pct": avg_response(up_big),
            "btc_up_med_1_3pct": avg_response(up_med),
            "btc_down_med_1_3pct": avg_response(down_med),
            "btc_down_big_lt_neg3pct": avg_response(down_big),
        },
    }


# ── Study 4: Decoupling Analysis ───────────────────────────────────────────

def study_decoupling(sol_ret: dict, btc_ret: dict, sol_close: dict, btc_close: dict) -> dict:
    """
    When BTC and SOL decouple (move in opposite directions on big moves),
    what happens next? Does SOL "catch up" to BTC or does BTC follow SOL?

    This is the KEY question for exploitability.
    """
    dates = sorted(set(sol_ret.keys()) & set(btc_ret.keys()))

    decoupling_events = []
    for i, d in enumerate(dates):
        b = btc_ret.get(d, 0)
        s = sol_ret.get(d, 0)

        # Significant opposite-direction move
        if abs(b) > 2 and abs(s) > 1 and (b * s < 0):
            # Look at SOL's next 1, 3, 5 day returns
            future_sol = {}
            for fwd in [1, 2, 3, 5]:
                if i + fwd < len(dates):
                    fd = dates[i + fwd]
                    if fd in sol_close and d in sol_close and sol_close[d] > 0:
                        future_sol[f"sol_{fwd}d_pct"] = round(
                            (sol_close[fd] - sol_close[d]) / sol_close[d] * 100, 2)

            future_btc = {}
            for fwd in [1, 2, 3, 5]:
                if i + fwd < len(dates):
                    fd = dates[i + fwd]
                    if fd in btc_close and d in btc_close and btc_close[d] > 0:
                        future_btc[f"btc_{fwd}d_pct"] = round(
                            (btc_close[fd] - btc_close[d]) / btc_close[d] * 100, 2)

            decoupling_events.append({
                "date": d,
                "btc_move_pct": round(b, 2),
                "sol_move_pct": round(s, 2),
                "btc_direction": "up" if b > 0 else "down",
                "sol_direction": "up" if s > 0 else "down",
                **future_sol,
                **future_btc,
            })

    # Analyze: after BTC up + SOL down, does SOL catch up?
    btc_up_sol_down = [e for e in decoupling_events if e["btc_direction"] == "up"]
    btc_down_sol_up = [e for e in decoupling_events if e["btc_direction"] == "down"]

    def catch_up_stats(events, btc_dir):
        if not events:
            return {"n": 0}

        # "Catch up" means SOL moves toward BTC's direction in the next 3-5 days
        sol_catches_up_3d = 0
        sol_catches_up_5d = 0
        avg_sol_3d = []
        avg_sol_5d = []

        for e in events:
            sol_3d = e.get("sol_3d_pct", 0)
            sol_5d = e.get("sol_5d_pct", 0)
            avg_sol_3d.append(sol_3d)
            avg_sol_5d.append(sol_5d)

            if btc_dir == "up" and sol_3d > 0:
                sol_catches_up_3d += 1
            elif btc_dir == "down" and sol_3d < 0:
                sol_catches_up_3d += 1

            if btc_dir == "up" and sol_5d > 0:
                sol_catches_up_5d += 1
            elif btc_dir == "down" and sol_5d < 0:
                sol_catches_up_5d += 1

        return {
            "n": len(events),
            "sol_catches_up_3d_pct": round(sol_catches_up_3d / len(events) * 100, 1),
            "sol_catches_up_5d_pct": round(sol_catches_up_5d / len(events) * 100, 1),
            "avg_sol_3d_return": round(sum(avg_sol_3d) / len(avg_sol_3d), 2) if avg_sol_3d else 0,
            "avg_sol_5d_return": round(sum(avg_sol_5d) / len(avg_sol_5d), 2) if avg_sol_5d else 0,
            "events": events[:8],
        }

    return {
        "total_decoupling_events": len(decoupling_events),
        "btc_up_sol_down": catch_up_stats(btc_up_sol_down, "up"),
        "btc_down_sol_up": catch_up_stats(btc_down_sol_up, "down"),
    }


# ── Study 5: BTC Large Move → SOL Prediction ───────────────────────────────

def study_btc_signal(sol_ret: dict, btc_ret: dict, sol_close: dict) -> dict:
    """
    Simulate a concrete trading strategy:
    When BTC has a large move (>2% in a day), go in the same direction on SOL
    the next day. What's the accuracy and P&L?

    Also test: BTC momentum (2+ consecutive days same direction).
    """
    dates = sorted(set(sol_ret.keys()) & set(btc_ret.keys()))

    strategies = {}

    # Strategy A: BTC >2% up → long SOL next day
    trades_a = []
    for i in range(len(dates) - 1):
        d = dates[i]
        next_d = dates[i + 1]
        btc_move = btc_ret.get(d, 0)

        if abs(btc_move) > 2.0:
            direction = "long" if btc_move > 0 else "short"
            sol_next = sol_ret.get(next_d, 0)
            win = (sol_next > 0 and direction == "long") or (sol_next < 0 and direction == "short")
            trades_a.append({
                "date": d, "btc_move": round(btc_move, 2),
                "direction": direction, "sol_next_day": round(sol_next, 2),
                "win": win,
            })

    wins_a = sum(1 for t in trades_a if t["win"])
    avg_return_a = statistics.mean([
        t["sol_next_day"] if t["direction"] == "long" else -t["sol_next_day"]
        for t in trades_a
    ]) if trades_a else 0

    strategies["btc_large_move_follow"] = {
        "description": "After BTC >2% move, enter SOL same direction next day",
        "n_trades": len(trades_a),
        "accuracy_pct": round(wins_a / max(1, len(trades_a)) * 100, 1),
        "avg_return_per_trade_pct": round(avg_return_a, 2),
        "sample_trades": trades_a[:10],
    }

    # Strategy B: BTC >3% up → long SOL next day (higher threshold)
    trades_b = [t for t in trades_a if abs(t["btc_move"]) > 3.0]
    wins_b = sum(1 for t in trades_b if t["win"])
    avg_return_b = statistics.mean([
        t["sol_next_day"] if t["direction"] == "long" else -t["sol_next_day"]
        for t in trades_b
    ]) if trades_b else 0

    strategies["btc_very_large_move_follow"] = {
        "description": "After BTC >3% move, enter SOL same direction next day",
        "n_trades": len(trades_b),
        "accuracy_pct": round(wins_b / max(1, len(trades_b)) * 100, 1),
        "avg_return_per_trade_pct": round(avg_return_b, 2),
    }

    # Strategy C: BTC 2-day momentum → SOL
    trades_c = []
    for i in range(1, len(dates) - 1):
        d_prev = dates[i - 1]
        d = dates[i]
        next_d = dates[i + 1]
        b_prev = btc_ret.get(d_prev, 0)
        b_now = btc_ret.get(d, 0)

        if b_prev > 1 and b_now > 1:
            sol_next = sol_ret.get(next_d, 0)
            trades_c.append({"direction": "long", "sol_next_day": round(sol_next, 2),
                            "win": sol_next > 0, "btc_2d": round(b_prev + b_now, 2)})
        elif b_prev < -1 and b_now < -1:
            sol_next = sol_ret.get(next_d, 0)
            trades_c.append({"direction": "short", "sol_next_day": round(sol_next, 2),
                            "win": sol_next < 0, "btc_2d": round(b_prev + b_now, 2)})

    wins_c = sum(1 for t in trades_c if t["win"])
    avg_return_c = statistics.mean([
        t["sol_next_day"] if t["direction"] == "long" else -t["sol_next_day"]
        for t in trades_c
    ]) if trades_c else 0

    strategies["btc_2day_momentum"] = {
        "description": "After 2 consecutive BTC >1% same-direction days, enter SOL",
        "n_trades": len(trades_c),
        "accuracy_pct": round(wins_c / max(1, len(trades_c)) * 100, 1),
        "avg_return_per_trade_pct": round(avg_return_c, 2),
    }

    # Strategy D: BTC-SOL divergence reversal (mean reversion play)
    # When BTC up but SOL down: go long SOL (expect catch-up)
    trades_d = []
    for i in range(len(dates) - 1):
        d = dates[i]
        next_d = dates[i + 1]
        b = btc_ret.get(d, 0)
        s = sol_ret.get(d, 0)

        if b > 2 and s < -1:
            sol_next = sol_ret.get(next_d, 0)
            trades_d.append({"direction": "long", "btc": round(b, 2), "sol_today": round(s, 2),
                            "sol_next_day": round(sol_next, 2), "win": sol_next > 0})
        elif b < -2 and s > 1:
            sol_next = sol_ret.get(next_d, 0)
            trades_d.append({"direction": "short", "btc": round(b, 2), "sol_today": round(s, 2),
                            "sol_next_day": round(sol_next, 2), "win": sol_next < 0})

    wins_d = sum(1 for t in trades_d if t["win"])
    avg_return_d = statistics.mean([
        t["sol_next_day"] if t["direction"] == "long" else -t["sol_next_day"]
        for t in trades_d
    ]) if trades_d else 0

    strategies["divergence_reversal"] = {
        "description": "BTC up >2% but SOL down >1%: long SOL next day (catch-up bet)",
        "n_trades": len(trades_d),
        "accuracy_pct": round(wins_d / max(1, len(trades_d)) * 100, 1),
        "avg_return_per_trade_pct": round(avg_return_d, 2),
        "sample_trades": trades_d[:10],
    }

    return strategies


# ── Study 6: Rolling Correlation Breakdown ──────────────────────────────────

def study_correlation_regimes(sol_ret: dict, btc_ret: dict) -> dict:
    """
    Track rolling 20-day correlation. When does it break down?
    When correlation drops below 0.3, what happens to returns?
    """
    dates = sorted(set(sol_ret.keys()) & set(btc_ret.keys()))

    rolling_corr = []
    for i in range(20, len(dates)):
        window_dates = dates[i - 20:i]
        bx = [btc_ret.get(d, 0) for d in window_dates]
        sx = [sol_ret.get(d, 0) for d in window_dates]
        r = pearson_r(bx, sx)
        rolling_corr.append({"date": dates[i], "corr_20d": round(r, 3)})

    corr_values = [c["corr_20d"] for c in rolling_corr]
    if not corr_values:
        return {"error": "insufficient data for rolling correlation"}

    # Identify low-correlation periods
    low_corr_periods = []
    in_low = False
    start_idx = 0
    for i, c in enumerate(rolling_corr):
        if c["corr_20d"] < 0.3 and not in_low:
            in_low = True
            start_idx = i
        elif c["corr_20d"] >= 0.3 and in_low:
            in_low = False
            low_corr_periods.append({
                "start": rolling_corr[start_idx]["date"],
                "end": rolling_corr[i]["date"],
                "duration_days": i - start_idx,
                "min_corr": round(min(rolling_corr[j]["corr_20d"] for j in range(start_idx, i)), 3),
            })

    # What's the average next-10d SOL volatility after correlation drops below 0.3?
    post_breakdown_vol = []
    for i, c in enumerate(rolling_corr):
        if c["corr_20d"] < 0.3 and (i == 0 or rolling_corr[i-1]["corr_20d"] >= 0.3):
            # First day of breakdown
            future_returns = []
            for j in range(1, 11):
                if i + j < len(rolling_corr):
                    fd = rolling_corr[i + j]["date"]
                    if fd in sol_ret:
                        future_returns.append(sol_ret[fd])
            if len(future_returns) >= 5:
                avg_abs = sum(abs(r) for r in future_returns) / len(future_returns)
                post_breakdown_vol.append(round(avg_abs, 2))

    # Overall avg daily vol for comparison
    all_sol_ret = [sol_ret[d] for d in dates if d in sol_ret]
    avg_daily_vol = sum(abs(r) for r in all_sol_ret) / len(all_sol_ret) if all_sol_ret else 0

    return {
        "correlation_stats": {
            "mean_20d": round(statistics.mean(corr_values), 3),
            "stdev_20d": round(statistics.stdev(corr_values), 3) if len(corr_values) > 1 else 0,
            "min_20d": round(min(corr_values), 3),
            "max_20d": round(max(corr_values), 3),
            "pct_below_0.5": round(sum(1 for v in corr_values if v < 0.5) / len(corr_values) * 100, 1),
            "pct_below_0.3": round(sum(1 for v in corr_values if v < 0.3) / len(corr_values) * 100, 1),
        },
        "low_correlation_periods": low_corr_periods[:10],
        "post_breakdown_analysis": {
            "n_breakdowns": len(post_breakdown_vol),
            "avg_daily_abs_return_post_breakdown": round(
                statistics.mean(post_breakdown_vol), 2) if post_breakdown_vol else 0,
            "avg_daily_abs_return_overall": round(avg_daily_vol, 2),
            "vol_ratio": round(
                statistics.mean(post_breakdown_vol) / avg_daily_vol, 2
            ) if post_breakdown_vol and avg_daily_vol > 0 else 0,
        },
    }


# ── Study 7: Practical BTC Trading Strategy ────────────────────────────────

def study_btc_trading_edge(btc_ret: dict, btc_close: dict, sol_ret: dict, sol_close: dict) -> dict:
    """
    Can we profitably trade BTC directly? Compare:
    - BTC momentum (2-day trend following)
    - BTC mean-reversion (after -3%, long BTC)
    - Simultaneous BTC+SOL trades when aligned
    """
    dates = sorted(set(btc_ret.keys()) & set(sol_ret.keys()))

    # Strategy: BTC momentum — after 2 days of >1% same direction, continue
    btc_momentum_trades = []
    for i in range(1, len(dates) - 1):
        d_prev = dates[i - 1]
        d = dates[i]
        next_d = dates[i + 1]
        b_prev = btc_ret.get(d_prev, 0)
        b_now = btc_ret.get(d, 0)
        b_next = btc_ret.get(next_d, 0)

        if b_prev > 1 and b_now > 1:
            btc_momentum_trades.append({
                "direction": "long", "btc_next": round(b_next, 2), "win": b_next > 0,
            })
        elif b_prev < -1 and b_now < -1:
            btc_momentum_trades.append({
                "direction": "short", "btc_next": round(b_next, 2), "win": b_next < 0,
            })

    wins_mom = sum(1 for t in btc_momentum_trades if t["win"])
    avg_mom = statistics.mean([
        t["btc_next"] if t["direction"] == "long" else -t["btc_next"]
        for t in btc_momentum_trades
    ]) if btc_momentum_trades else 0

    # Strategy: BTC mean reversion — after -3%, long BTC
    btc_mr_trades = []
    for i in range(len(dates) - 1):
        d = dates[i]
        next_d = dates[i + 1]
        b = btc_ret.get(d, 0)
        b_next = btc_ret.get(next_d, 0)

        if b < -3:
            btc_mr_trades.append({"direction": "long", "btc_drop": round(b, 2),
                                  "btc_next": round(b_next, 2), "win": b_next > 0})
        elif b > 3:
            btc_mr_trades.append({"direction": "short", "btc_spike": round(b, 2),
                                  "btc_next": round(b_next, 2), "win": b_next < 0})

    wins_mr = sum(1 for t in btc_mr_trades if t["win"])
    avg_mr = statistics.mean([
        t["btc_next"] if t["direction"] == "long" else -t["btc_next"]
        for t in btc_mr_trades
    ]) if btc_mr_trades else 0

    # Strategy: Dual trade — when BTC+SOL signals align, trade BOTH
    dual_trades = []
    for i in range(1, len(dates) - 1):
        d_prev = dates[i - 1]
        d = dates[i]
        next_d = dates[i + 1]
        b_prev = btc_ret.get(d_prev, 0)
        b_now = btc_ret.get(d, 0)
        s_now = sol_ret.get(d, 0)

        # Both BTC and SOL trending same direction (confirmation)
        if b_prev > 1 and b_now > 1 and s_now > 1:
            b_next = btc_ret.get(next_d, 0)
            s_next = sol_ret.get(next_d, 0)
            combined_return = (b_next + s_next) / 2  # Equal weight
            dual_trades.append({
                "direction": "long", "combined_return": round(combined_return, 2),
                "btc_next": round(b_next, 2), "sol_next": round(s_next, 2),
                "win": combined_return > 0,
            })
        elif b_prev < -1 and b_now < -1 and s_now < -1:
            b_next = btc_ret.get(next_d, 0)
            s_next = sol_ret.get(next_d, 0)
            combined_return = -(b_next + s_next) / 2
            dual_trades.append({
                "direction": "short", "combined_return": round(combined_return, 2),
                "btc_next": round(b_next, 2), "sol_next": round(s_next, 2),
                "win": combined_return > 0,
            })

    wins_dual = sum(1 for t in dual_trades if t["win"])
    avg_dual = statistics.mean([t["combined_return"] for t in dual_trades]) if dual_trades else 0

    return {
        "btc_momentum_2day": {
            "n_trades": len(btc_momentum_trades),
            "accuracy_pct": round(wins_mom / max(1, len(btc_momentum_trades)) * 100, 1),
            "avg_return_pct": round(avg_mom, 2),
        },
        "btc_mean_reversion_3pct": {
            "n_trades": len(btc_mr_trades),
            "accuracy_pct": round(wins_mr / max(1, len(btc_mr_trades)) * 100, 1),
            "avg_return_pct": round(avg_mr, 2),
        },
        "dual_btc_sol_aligned": {
            "n_trades": len(dual_trades),
            "accuracy_pct": round(wins_dual / max(1, len(dual_trades)) * 100, 1),
            "avg_return_pct": round(avg_dual, 2),
            "sample_trades": dual_trades[:5],
        },
    }


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  BTC-SOL CORRELATION EDGE ANALYZER")
    print("  Is there an exploitable edge?")
    print("=" * 60)

    data = load_all()
    sol_ret, btc_ret, sol_close, btc_close = build_return_maps(data)
    print(f"\nData: {len(sol_ret)} SOL days, {len(btc_ret)} BTC days\n")

    results = {}

    # Study 1: Lead-Lag
    print("─" * 50)
    print("Study 1: Lead-Lag Analysis")
    print("─" * 50)
    ll = study_lead_lag(sol_ret, btc_ret, sol_close, btc_close)
    results["lead_lag"] = ll
    print(f"  Same-day correlation: {ll['same_day_correlation']}")
    for lag_key, lag_data in ll["btc_leads_sol"].items():
        print(f"  BTC→SOL {lag_key}: corr={lag_data['correlation']}, "
              f"dir_acc={lag_data['direction_accuracy_all']}% (all), "
              f"{lag_data['direction_accuracy_large']}% (large moves, n={lag_data['n_large_pairs']})")
    for lag_key, lag_data in ll["sol_leads_btc"].items():
        print(f"  SOL→BTC {lag_key}: corr={lag_data['correlation']}, "
              f"dir_acc={lag_data['direction_accuracy_all']}% (all), "
              f"{lag_data['direction_accuracy_large']}% (large moves)")

    # Study 2: Spread Dynamics
    print(f"\n{'─' * 50}")
    print("Study 2: SOL/BTC Spread Mean Reversion")
    print("─" * 50)
    spread = study_spread_dynamics(sol_close, btc_close)
    results["spread_dynamics"] = spread
    if "error" not in spread:
        print(f"  Verdict: {spread['verdict']}")
        mr = spread["mean_reversion"]
        print(f"  After z>1.5: {mr['after_z_above_1.5']['reversion_rate_10d']}% revert in 10d "
              f"(n={mr['after_z_above_1.5']['n_events']})")
        print(f"  After z<-1.5: {mr['after_z_below_neg1.5']['reversion_rate_10d']}% revert in 10d "
              f"(n={mr['after_z_below_neg1.5']['n_events']})")

    # Study 3: Beta
    print(f"\n{'─' * 50}")
    print("Study 3: SOL Beta to BTC")
    print("─" * 50)
    beta = study_beta(sol_ret, btc_ret)
    results["beta_analysis"] = beta
    if "error" not in beta:
        print(f"  Overall beta: {beta['overall_beta']} (SOL moves {beta['overall_beta']}x BTC)")
        bs = beta["beta_stability"]
        print(f"  Stability: mean={bs['mean']}, std={bs['stdev']}, range=[{bs['min']}, {bs['max']}]")
        for size_key, size_data in beta["beta_by_move_size"].items():
            if size_data["n"] > 0:
                print(f"  {size_key}: beta={size_data['effective_beta']}, "
                      f"avg BTC={size_data['avg_btc_move_pct']}%, "
                      f"avg SOL={size_data['avg_sol_move_pct']}% (n={size_data['n']})")

    # Study 4: Decoupling
    print(f"\n{'─' * 50}")
    print("Study 4: Decoupling Analysis (The Key Question)")
    print("─" * 50)
    decouple = study_decoupling(sol_ret, btc_ret, sol_close, btc_close)
    results["decoupling"] = decouple
    print(f"  Total decoupling events: {decouple['total_decoupling_events']}")
    for key in ["btc_up_sol_down", "btc_down_sol_up"]:
        d = decouple[key]
        if d["n"] > 0:
            print(f"  {key}: n={d['n']}, SOL catches up 3d={d['sol_catches_up_3d_pct']}%, "
                  f"5d={d['sol_catches_up_5d_pct']}%, avg 5d={d['avg_sol_5d_return']}%")

    # Study 5: Trading Strategies
    print(f"\n{'─' * 50}")
    print("Study 5: Concrete SOL Trading Strategies Using BTC Signal")
    print("─" * 50)
    strats = study_btc_signal(sol_ret, btc_ret, sol_close)
    results["sol_trading_strategies"] = strats
    for name, s in strats.items():
        print(f"  {name}: {s['accuracy_pct']}% accuracy, "
              f"avg {s['avg_return_per_trade_pct']}%/trade (n={s['n_trades']})")

    # Study 6: Correlation Regimes
    print(f"\n{'─' * 50}")
    print("Study 6: Rolling Correlation Analysis")
    print("─" * 50)
    corr_reg = study_correlation_regimes(sol_ret, btc_ret)
    results["correlation_regimes"] = corr_reg
    cs = corr_reg["correlation_stats"]
    print(f"  20d correlation: mean={cs['mean_20d']}, min={cs['min_20d']}, max={cs['max_20d']}")
    print(f"  Below 0.5: {cs['pct_below_0.5']}% of time | Below 0.3: {cs['pct_below_0.3']}% of time")
    pb = corr_reg["post_breakdown_analysis"]
    print(f"  Post-breakdown volatility: {pb['avg_daily_abs_return_post_breakdown']}% vs "
          f"overall {pb['avg_daily_abs_return_overall']}% ({pb['vol_ratio']}x)")

    # Study 7: BTC Direct Trading
    print(f"\n{'─' * 50}")
    print("Study 7: BTC Direct Trading Edge")
    print("─" * 50)
    btc_edge = study_btc_trading_edge(btc_ret, btc_close, sol_ret, sol_close)
    results["btc_trading_edge"] = btc_edge
    for name, s in btc_edge.items():
        print(f"  {name}: {s['accuracy_pct']}% accuracy, "
              f"avg {s['avg_return_pct']}%/trade (n={s['n_trades']})")

    # ── Final Verdict ───────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("  VERDICT: EXPLOITABLE EDGES")
    print("=" * 60)

    edges_found = []
    noise_found = []

    # Check each strategy for exploitability (>55% acc + positive avg return)
    all_strategies = {**strats, **btc_edge}
    for name, s in all_strategies.items():
        n = s.get("n_trades", 0)
        acc = s.get("accuracy_pct", 0)
        avg_r = s.get("avg_return_pct", s.get("avg_return_per_trade_pct", 0))
        if n >= 10 and acc >= 55 and avg_r > 0:
            edges_found.append(f"  ✓ {name}: {acc}% accuracy, +{avg_r}%/trade (n={n})")
        elif n >= 10:
            noise_found.append(f"  ✗ {name}: {acc}% accuracy, {avg_r}%/trade (n={n})")
        else:
            noise_found.append(f"  ? {name}: insufficient data (n={n})")

    # Check spread mean reversion
    if "error" not in spread and spread["verdict"] == "MEAN_REVERTING":
        edges_found.append(f"  ✓ SOL/BTC spread mean-reverts (pairs trading viable)")

    # Check decoupling catch-up
    for key in ["btc_up_sol_down", "btc_down_sol_up"]:
        d = decouple[key]
        if d["n"] >= 5 and d.get("sol_catches_up_5d_pct", 0) >= 60:
            edges_found.append(f"  ✓ {key}: SOL catches up {d['sol_catches_up_5d_pct']}% in 5d (n={d['n']})")

    if edges_found:
        print("\nEXPLOITABLE (>55% accuracy + positive return):")
        for e in edges_found:
            print(e)
    else:
        print("\n  No clear exploitable edges found meeting >55% threshold.")

    if noise_found:
        print("\nNOISE or MARGINAL:")
        for n in noise_found:
            print(n)

    results["verdict"] = {
        "exploitable_edges": edges_found,
        "noise_or_marginal": noise_found,
    }

    # Save
    out_path = os.path.join(RESULTS_DIR, "btc_sol_edge.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Results saved: {out_path}")


if __name__ == "__main__":
    main()
