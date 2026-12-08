"""
Backtester — historical replay platform for indicator weight training.

Usage:
    venv/bin/python -m backtester.run_backtest [--refresh] [--start 2025-01-01]

Steps:
    1. data_cache.py        — fetch and store all historical market data
    2. historical_indicators.py — compute indicator scores from cache (no live API calls)
    3. backtest_engine.py   — day-by-day replay, forced UP/DOWN predictions
    4. results_analyzer.py  — accuracy analysis, per-indicator credit
    5. weight_optimizer.py  — grid-search for optimal indicator weights
    6. run_backtest.py      — orchestrates all steps, prints report
"""
