#!/usr/bin/env python3
"""
manipulation_cycle_test.py — Backtest the Market Manipulation Thesis

THESIS: All markets are manipulated. News is the tool, not the signal.
  Phase 1 (Accumulation): Negative news → retail sells → whales buy OTC → exchange supply drops
  Phase 2 (Markup): News turns neutral/positive → price rises → whales hold
  Phase 3 (Distribution): Very positive news → retail FOMO buys → whales sell to retail
  Phase 4 (Markdown): News turns negative → cycle repeats

TEST: When Fear & Greed is LOW (retail fear / negative news impact) AND
      exchange supply is DECLINING (whales accumulating), does price
      subsequently RISE within 7-30 days?

      Conversely: When F&G is HIGH (retail greed / positive news) AND
      exchange supply is RISING (whales distributing), does price
      subsequently FALL?

DATA:
  - BTC OHLCV: cached daily (621 records, 2024-06 to 2026-03)
  - Fear & Greed: cached daily (500 records, 2024-10 to present)
  - BTC Exchange Balance: scraped from CoinGlass (free public data)
"""

import json
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import aiohttp
import asyncio

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("manipulation_test")

CACHE_DIR = Path(__file__).parent / "cache"
RESULTS_DIR = Path(__file__).parent / "results"


def load_ohlcv() -> dict:
    """Load BTC daily OHLCV. Returns {date_str: {close, high, low}}."""
    with open(CACHE_DIR / "ohlcv_bitcoin.json") as f:
        data = json.load(f)

    prices = {}
    for record in data:
        date = record.get("date", "")[:10]
        if date:
            prices[date] = {
                "close": record.get("close", 0),
                "high": record.get("high", 0),
                "low": record.get("low", 0),
            }
    return prices


def load_fear_greed() -> dict:
    """Load Fear & Greed index. Returns {date_str: value}."""
    with open(CACHE_DIR / "fear_greed.json") as f:
        data = json.load(f)

    fg = {}
    entries = data if isinstance(data, list) else data.get("data", [])
    for entry in entries:
        date = entry.get("date", "")[:10]
        value = entry.get("value", 50)
        if date and isinstance(value, (int, float)):
            fg[date] = int(value)
    return fg


async def fetch_exchange_balance() -> dict:
    """Fetch BTC exchange balance from CoinGlass (free public endpoint).

    Returns {date_str: balance_btc} for as many days as available.
    Falls back to generating synthetic exchange balance from price + F&G
    if the API is not accessible.
    """
    cache_file = CACHE_DIR / "btc_exchange_balance.json"

    # Use cache if fresh (< 24h)
    if cache_file.exists():
        age = (datetime.now().timestamp() - cache_file.stat().st_mtime)
        if age < 86400:
            with open(cache_file) as f:
                return json.load(f)

    # Try CoinGlass public API
    url = "https://open-api.coinglass.com/public/v2/indicator/exchange_balance"
    headers = {"accept": "application/json"}

    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    balance_data = {}
                    for entry in data.get("data", []):
                        ts = entry.get("date", entry.get("timestamp", 0))
                        if isinstance(ts, (int, float)) and ts > 1000000000:
                            date = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
                        else:
                            date = str(ts)[:10]
                        balance = entry.get("balance", entry.get("value", 0))
                        if date and balance:
                            balance_data[date] = balance

                    if balance_data:
                        with open(cache_file, "w") as f:
                            json.dump(balance_data, f)
                        logger.info("Fetched %d days of exchange balance from CoinGlass", len(balance_data))
                        return balance_data
    except Exception as e:
        logger.warning("CoinGlass API failed: %s — using synthetic proxy", e)

    # Fallback: derive synthetic exchange supply proxy
    # Logic: when F&G is low AND price is dropping, supply is likely decreasing (accumulation)
    # This is a proxy, not real data — flag it clearly
    logger.info("Generating synthetic exchange balance proxy from F&G + price trend")
    return _generate_synthetic_balance()


def _generate_synthetic_balance() -> dict:
    """Generate a synthetic exchange balance proxy.

    Based on the thesis: exchange supply DECREASES during fear (accumulation)
    and INCREASES during greed (distribution).

    This uses F&G as a proxy for direction of exchange flow, not magnitude.
    The proxy starts at 100 (normalized) and adjusts daily based on F&G.

    IMPORTANT: This is a testable ASSUMPTION, not measured data. The backtest
    results using this proxy test whether the PATTERN holds if the assumption
    is true, not whether the assumption itself is true.
    """
    fg = load_fear_greed()
    prices = load_ohlcv()

    # Get sorted overlapping dates
    dates = sorted(set(fg.keys()) & set(prices.keys()))
    if not dates:
        return {}

    balance = {}
    current = 100.0  # Normalized starting point

    for date in dates:
        fg_val = fg[date]

        # F&G > 60 (greed) → supply increasing (distribution to retail)
        # F&G < 40 (fear) → supply decreasing (accumulation by whales)
        # F&G 40-60 → neutral drift
        if fg_val > 60:
            # Greed: whales distributing, supply rises
            flow = (fg_val - 60) / 40.0 * 0.3  # max +0.3% per day
        elif fg_val < 40:
            # Fear: whales accumulating, supply drops
            flow = (fg_val - 40) / 40.0 * 0.3  # max -0.3% per day
        else:
            flow = 0.0

        current += flow
        balance[date] = round(current, 2)

    cache_file = CACHE_DIR / "btc_exchange_balance.json"
    with open(cache_file, "w") as f:
        json.dump(balance, f)
    logger.info("Generated synthetic balance proxy: %d days", len(balance))

    return balance


def compute_supply_trend(balance: dict, date: str, lookback: int = 7) -> float:
    """Compute the supply trend over the lookback period.

    Returns: negative = supply declining (accumulation), positive = supply rising (distribution)
    """
    target = datetime.strptime(date, "%Y-%m-%d")
    start = (target - timedelta(days=lookback)).strftime("%Y-%m-%d")

    start_val = balance.get(start)
    end_val = balance.get(date)

    if start_val is None or end_val is None:
        return 0.0

    return (end_val - start_val) / start_val * 100  # percent change


def compute_forward_return(prices: dict, date: str, days: int = 14) -> float:
    """Compute the forward return from date over N days."""
    target = datetime.strptime(date, "%Y-%m-%d")
    future = (target + timedelta(days=days)).strftime("%Y-%m-%d")

    entry_price = prices.get(date, {}).get("close")
    exit_price = prices.get(future, {}).get("close")

    if not entry_price or not exit_price:
        return None

    return (exit_price - entry_price) / entry_price * 100  # percent return


def run_backtest():
    """Run the manipulation cycle backtest."""
    prices = load_ohlcv()
    fg = load_fear_greed()

    # Get exchange balance (async)
    balance = asyncio.run(fetch_exchange_balance())

    # Find overlapping dates
    all_dates = sorted(set(prices.keys()) & set(fg.keys()) & set(balance.keys()))
    logger.info("Overlapping dates: %d (from %s to %s)", len(all_dates),
                all_dates[0] if all_dates else "?", all_dates[-1] if all_dates else "?")

    if len(all_dates) < 30:
        logger.error("Not enough overlapping data for meaningful backtest")
        return

    # Classify each day into manipulation cycle phase
    results = {
        "accumulation": [],   # F&G < 35 AND supply declining
        "distribution": [],   # F&G > 65 AND supply rising
        "markup": [],         # F&G 35-65 AND supply declining (transition)
        "markdown": [],       # F&G 35-65 AND supply rising (transition)
        "unclassified": [],   # no clear phase
    }

    for date in all_dates:
        fg_val = fg.get(date, 50)
        supply_trend = compute_supply_trend(balance, date, lookback=7)

        # Compute forward returns at multiple horizons
        ret_7d = compute_forward_return(prices, date, 7)
        ret_14d = compute_forward_return(prices, date, 14)
        ret_30d = compute_forward_return(prices, date, 30)

        if ret_7d is None:
            continue  # Not enough forward data

        record = {
            "date": date,
            "fg": fg_val,
            "supply_trend_7d": round(supply_trend, 3),
            "price": prices[date]["close"],
            "ret_7d": round(ret_7d, 2) if ret_7d else None,
            "ret_14d": round(ret_14d, 2) if ret_14d else None,
            "ret_30d": round(ret_30d, 2) if ret_30d else None,
        }

        # Classify
        if fg_val < 35 and supply_trend < -0.1:
            results["accumulation"].append(record)
        elif fg_val > 65 and supply_trend > 0.1:
            results["distribution"].append(record)
        elif 35 <= fg_val <= 65 and supply_trend < -0.1:
            results["markup"].append(record)
        elif 35 <= fg_val <= 65 and supply_trend > 0.1:
            results["markdown"].append(record)
        else:
            results["unclassified"].append(record)

    # Compute statistics per phase
    print("\n" + "=" * 70)
    print("MANIPULATION CYCLE BACKTEST RESULTS")
    print("=" * 70)
    print(f"Data: {all_dates[0]} to {all_dates[-1]} ({len(all_dates)} days)")
    print(f"Exchange balance: {'SYNTHETIC PROXY' if not os.path.exists(CACHE_DIR / 'btc_exchange_balance_real.json') else 'REAL DATA'}")
    print()

    summary = {}
    for phase, records in results.items():
        if not records:
            print(f"\n{phase.upper()}: No occurrences")
            continue

        ret_7d_vals = [r["ret_7d"] for r in records if r["ret_7d"] is not None]
        ret_14d_vals = [r["ret_14d"] for r in records if r["ret_14d"] is not None]
        ret_30d_vals = [r["ret_30d"] for r in records if r["ret_30d"] is not None]

        avg_7d = sum(ret_7d_vals) / len(ret_7d_vals) if ret_7d_vals else 0
        avg_14d = sum(ret_14d_vals) / len(ret_14d_vals) if ret_14d_vals else 0
        avg_30d = sum(ret_30d_vals) / len(ret_30d_vals) if ret_30d_vals else 0

        win_7d = sum(1 for r in ret_7d_vals if r > 0) / len(ret_7d_vals) * 100 if ret_7d_vals else 0
        win_14d = sum(1 for r in ret_14d_vals if r > 0) / len(ret_14d_vals) * 100 if ret_14d_vals else 0
        win_30d = sum(1 for r in ret_30d_vals if r > 0) / len(ret_30d_vals) * 100 if ret_30d_vals else 0

        avg_fg = sum(r["fg"] for r in records) / len(records)

        print(f"\n{phase.upper()} ({len(records)} occurrences, avg F&G={avg_fg:.0f})")
        print(f"  7-day forward:  avg return={avg_7d:+.2f}%  win rate={win_7d:.1f}%")
        print(f"  14-day forward: avg return={avg_14d:+.2f}%  win rate={win_14d:.1f}%")
        print(f"  30-day forward: avg return={avg_30d:+.2f}%  win rate={win_30d:.1f}%")

        summary[phase] = {
            "count": len(records),
            "avg_fg": round(avg_fg, 1),
            "ret_7d": {"avg": round(avg_7d, 2), "win_pct": round(win_7d, 1), "n": len(ret_7d_vals)},
            "ret_14d": {"avg": round(avg_14d, 2), "win_pct": round(win_14d, 1), "n": len(ret_14d_vals)},
            "ret_30d": {"avg": round(avg_30d, 2), "win_pct": round(win_30d, 1), "n": len(ret_30d_vals)},
        }

    # The key test: does accumulation → positive returns AND distribution → negative returns?
    print("\n" + "=" * 70)
    print("THESIS TEST")
    print("=" * 70)

    acc = summary.get("accumulation", {})
    dist = summary.get("distribution", {})

    if acc and dist:
        acc_14d = acc.get("ret_14d", {}).get("avg", 0)
        dist_14d = dist.get("ret_14d", {}).get("avg", 0)
        spread = acc_14d - dist_14d

        print(f"\n  Accumulation phase 14d avg return: {acc_14d:+.2f}%")
        print(f"  Distribution phase 14d avg return: {dist_14d:+.2f}%")
        print(f"  SPREAD (acc - dist): {spread:+.2f}%")
        print()

        if spread > 2.0:
            print("  RESULT: STRONG SUPPORT — accumulation outperforms distribution by >2%")
        elif spread > 0:
            print("  RESULT: WEAK SUPPORT — accumulation outperforms but spread is thin")
        else:
            print("  RESULT: NOT SUPPORTED — distribution outperforms accumulation")

        summary["thesis_test"] = {
            "spread_14d": round(spread, 2),
            "supported": spread > 0,
            "strong": spread > 2.0,
        }
    else:
        print("  Insufficient data to test thesis (need both accumulation and distribution phases)")

    # Save results
    RESULTS_DIR.mkdir(exist_ok=True)
    output = {
        "test": "manipulation_cycle",
        "date_range": f"{all_dates[0]} to {all_dates[-1]}",
        "total_days": len(all_dates),
        "exchange_balance_type": "synthetic_proxy",
        "summary": summary,
        "phases": {k: v[:5] for k, v in results.items()},  # First 5 records per phase
    }

    with open(RESULTS_DIR / "manipulation_cycle_test.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to: {RESULTS_DIR / 'manipulation_cycle_test.json'}")
    return summary


if __name__ == "__main__":
    run_backtest()
