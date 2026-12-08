"""
Intraday Cache — Fetch 5-minute klines from Binance Spot API
=============================================================
Fetches SOLUSDT and BTCUSDT 5m candles for the last 365 days.
~105K candles per asset. Paginated (1000 candles/request).

Binance public API — no key required (spot, not fapi).

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -m backtester.intraday_cache
"""

import os
import sys
import json
import time
import urllib.request
from datetime import datetime, timezone, timedelta

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def _cache_path(name: str) -> str:
    return os.path.join(CACHE_DIR, f"{name}.json")


def fetch_5m_klines(
    symbol: str,
    cache_key: str,
    days: int = 365,
    force: bool = False,
) -> list[dict]:
    """
    Fetch 5-minute klines from Binance Spot API.
    Returns list of {ts, open, high, low, close, volume} sorted by ts.

    ~105K candles for 365 days. Fetches in pages of 1000.
    Rate limit: ~200ms sleep between requests (well under Binance 1200/min).
    """
    path = _cache_path(cache_key)
    if not force and os.path.exists(path):
        print(f"  [cache] {cache_key}.json exists — loading from disk")
        with open(path) as f:
            return json.load(f)

    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = end_ms - days * 24 * 3600 * 1000
    limit = 1000

    all_candles = []
    cursor = start_ms
    total_expected = days * 24 * 12  # 12 five-min candles per hour

    print(f"  [fetch] Binance {symbol} 5m ({days}d, ~{total_expected} candles expected)...")

    while cursor < end_ms:
        url = (
            f"https://api.binance.com/api/v3/klines"
            f"?symbol={symbol}&interval=5m"
            f"&startTime={cursor}&endTime={end_ms}&limit={limit}"
        )
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "trading-bot/1.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    raw = json.loads(r.read())
                break
            except Exception as e:
                wait = 5 * (attempt + 1)
                print(f"    [retry] {e} — waiting {wait}s (attempt {attempt+1}/3)")
                time.sleep(wait)
        else:
            print(f"    [error] Failed after 3 attempts at cursor {cursor}")
            break

        if not raw:
            break

        for c in raw:
            all_candles.append({
                "ts": int(c[0]),
                "o": round(float(c[1]), 4),
                "h": round(float(c[2]), 4),
                "l": round(float(c[3]), 4),
                "c": round(float(c[4]), 4),
                "v": round(float(c[5]), 2),
            })

        cursor = raw[-1][0] + 1  # Next candle after last received

        if len(all_candles) % 10000 < 1000:
            pct = len(all_candles) / total_expected * 100
            print(f"    {len(all_candles):,} candles ({pct:.0f}%)")

        time.sleep(0.2)  # Rate limit: 5 req/sec is safe

    # Deduplicate by timestamp
    seen = set()
    deduped = []
    for c in all_candles:
        if c["ts"] not in seen:
            seen.add(c["ts"])
            deduped.append(c)
    deduped.sort(key=lambda x: x["ts"])

    # Save
    with open(path, "w") as f:
        json.dump(deduped, f, separators=(",", ":"))
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"  [done] {symbol} 5m: {len(deduped):,} candles, {size_mb:.1f} MB")
    return deduped


def load_5m(cache_key: str) -> list[dict]:
    """Load cached 5m klines from disk."""
    path = _cache_path(cache_key)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cache file '{cache_key}.json' not found. Run fetch first.")
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    force = "--force" in sys.argv
    print("\n=== INTRADAY CACHE: 5-MINUTE KLINES ===\n")
    sol = fetch_5m_klines("SOLUSDT", "klines_5m_sol", days=365, force=force)
    print()
    btc = fetch_5m_klines("BTCUSDT", "klines_5m_btc", days=365, force=force)
    print(f"\n=== DONE: SOL={len(sol):,} BTC={len(btc):,} candles ===\n")
