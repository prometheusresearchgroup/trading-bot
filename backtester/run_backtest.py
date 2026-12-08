"""
Run Backtest — Main Entry Point

Steps:
  1. Fetch and cache all historical data (skipped if cache already exists)
  2. Run day-by-day prediction replay (2025-01-01 → yesterday)
  3. Attach actual price outcomes
  4. Analyze accuracy, per-indicator credit, confidence calibration
  5. Run weight optimizer (dry run by default — use --apply to write weights)
  6. Save results and print full report

Usage:
    venv/bin/python -m backtester.run_backtest
    venv/bin/python -m backtester.run_backtest --refresh        # Re-fetch data
    venv/bin/python -m backtester.run_backtest --apply          # Write optimized weights
    venv/bin/python -m backtester.run_backtest --start 2025-06-01  # Custom start date
    venv/bin/python -m backtester.run_backtest --no-optimize    # Skip weight optimizer
"""

import sys
import os
import json
import asyncio
import argparse
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Silence indicator-level warnings during replay (8 unavailable indicators
# log "returning neutral" for every day — suppressed for clean backtest output)
import logging
logging.getLogger("indicators.base").setLevel(logging.ERROR)
logging.getLogger("indicators").setLevel(logging.ERROR)
logging.basicConfig(level=logging.ERROR)

from backtester.data_cache import fetch_all, load_all
from backtester.backtest_engine import run_backtest, save_predictions, load_predictions
from backtester.results_analyzer import attach_outcomes, analyze, print_report
from backtester.weight_optimizer import run_optimizer

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def parse_args():
    p = argparse.ArgumentParser(description="Wiggleworm indicator backtest")
    p.add_argument("--refresh",    action="store_true", help="Re-fetch all data even if cached")
    p.add_argument("--apply",      action="store_true", help="Write optimized weights to strategy JSON")
    p.add_argument("--no-optimize",action="store_true", help="Skip weight optimization step")
    p.add_argument("--start",      default="2025-01-01", help="Backtest start date YYYY-MM-DD")
    p.add_argument("--end",        default=None, help="Backtest end date (default: 7 days ago)")
    p.add_argument("--assets",     default="SOL,BTC", help="Comma-separated assets (SOL,BTC)")
    p.add_argument("--funds",      default="short,long", help="Comma-separated funds (short,long)")
    p.add_argument("--load",       action="store_true", help="Load existing predictions (skip replay)")
    return p.parse_args()


async def main():
    args = parse_args()

    start_date = date.fromisoformat(args.start)
    # End 7 days before today so all 7-day outcomes are available
    end_date   = date.fromisoformat(args.end) if args.end \
                 else date.today() - timedelta(days=8)
    assets     = [a.strip().upper() for a in args.assets.split(",")]
    funds      = [f.strip().lower() for f in args.funds.split(",")]

    print("\n" + "═" * 60)
    print("  WIGGLEWORM BACKTEST PLATFORM")
    print(f"  Period: {start_date} → {end_date}")
    print(f"  Assets: {assets}   Funds: {funds}")
    print("═" * 60)

    # ── Step 1: Data ──────────────────────────────────────────────────────────
    print("\n[Step 1/5] Data Cache")
    cache = await fetch_all(force=args.refresh)

    # ── Step 2: Backtest Replay ───────────────────────────────────────────────
    pred_path = os.path.join(RESULTS_DIR, "predictions.json")

    if args.load and os.path.exists(pred_path):
        print("\n[Step 2/5] Loading existing predictions...")
        records = load_predictions(pred_path)
        print(f"  Loaded {len(records)} records from {pred_path}")
    else:
        print("\n[Step 2/5] Running backtest replay...")
        records = run_backtest(
            start_date=start_date,
            end_date=end_date,
            assets=assets,
            funds=funds,
            cache=cache,
            verbose=True,
        )
        save_predictions(records, pred_path)

    # ── Step 3: Attach Outcomes ───────────────────────────────────────────────
    print("\n[Step 3/5] Attaching price outcomes...")
    records = attach_outcomes(records, cache)
    save_predictions(records, pred_path)   # Save enriched version
    print(f"  Outcomes attached for {len(records)} records")

    # ── Step 4: Analyze ───────────────────────────────────────────────────────
    print("\n[Step 4/5] Analyzing results...")
    report = analyze(records)

    # Save report JSON
    report_path = os.path.join(RESULTS_DIR, "analysis_report.json")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    report_dict = {
        "date_range":             report.date_range,
        "total_predictions":      report.total_predictions,
        "accuracy_by_asset_fund": report.accuracy_by_asset_fund,
        "confident_vs_guess":     report.confident_vs_guess,
        "calibration":            report.calibration,
        "indicator_credit":       report.indicator_credit,
        "btc_sol_lead_lag":       report.btc_sol_lead_lag,
        "worst_periods":          report.worst_periods,
    }
    with open(report_path, "w") as f:
        json.dump(report_dict, f, indent=2)
    print(f"  Report saved to {report_path}")

    # ── Step 5: Optimize Weights ──────────────────────────────────────────────
    opt_results = {}
    if not args.no_optimize:
        print("\n[Step 5/5] Optimizing indicator weights...")
        opt_results = run_optimizer(
            records,
            apply=args.apply,
            dry_run=not args.apply,
            verbose=True,
        )

        # Save optimization results
        opt_path = os.path.join(RESULTS_DIR, "optimization_results.json")
        opt_dict = {}
        for fund, res in opt_results.items():
            opt_dict[fund] = {
                "best_weights":        res.best_weights,
                "best_accuracy":       res.best_accuracy,
                "baseline_accuracy":   res.baseline_accuracy,
                "improvement_pct":     res.improvement_pct,
                "target_window":       res.target_window,
                "n_combinations":      res.n_combinations_tested,
                "best_lead_alpha":     res.best_lead_alpha,
            }
        with open(opt_path, "w") as f:
            json.dump(opt_dict, f, indent=2)
        print(f"  Optimization results saved to {opt_path}")
    else:
        print("\n[Step 5/5] Weight optimization skipped (--no-optimize)")

    # ── Print Reports ─────────────────────────────────────────────────────────
    for fund in funds:
        print_report(report, fund=fund)

    # Summary
    print("\n" + "═" * 60)
    print("  SUMMARY")
    print("═" * 60)
    print(f"  Predictions file: {pred_path}")
    print(f"  Analysis report:  {report_path}")

    if opt_results:
        for fund, res in opt_results.items():
            sign = "+" if res.improvement_pct >= 0 else ""
            print(f"  {fund.capitalize()} fund optimization: "
                  f"{res.baseline_accuracy*100:.1f}% → {res.best_accuracy*100:.1f}% "
                  f"({sign}{res.improvement_pct:.1f}%)")
        if not args.apply:
            print("\n  Run with --apply to write optimized weights to strategy files.")
    print()


if __name__ == "__main__":
    asyncio.run(main())
