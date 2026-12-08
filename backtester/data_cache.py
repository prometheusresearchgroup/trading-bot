"""
Data Cache
Fetches all historical market data needed for the backtest and stores it
as JSON files in backtester/cache/. Run once; subsequent runs reuse cache.

Sources:
  - CoinGecko free API  → SOL and BTC daily OHLCV
  - yfinance            → SPY, QQQ, ^VIX, GLD daily closes
  - Alternative.me      → Fear & Greed Index (up to 500 days, free)

All data fetched from 2024-07-01 onwards — 6-month buffer before backtest
start of 2025-01-01 ensures indicators with 200-day lookbacks are warm.
"""

import os
import sys
import json
import time
import asyncio
import aiohttp
from datetime import date, datetime, timedelta, timezone

import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CACHE_DIR  = os.path.join(os.path.dirname(__file__), "cache")
FETCH_FROM = date(2024, 7, 1)   # Buffer start — 6mo before backtest window

os.makedirs(CACHE_DIR, exist_ok=True)


def _cache_path(name: str) -> str:
    return os.path.join(CACHE_DIR, f"{name}.json")


def _load(name: str) -> dict | list | None:
    path = _cache_path(name)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def _save(name: str, data) -> None:
    with open(_cache_path(name), "w") as f:
        json.dump(data, f, indent=2)
    print(f"  [cache] saved {name}.json ({os.path.getsize(_cache_path(name)) // 1024} KB)")


# ── CoinGecko ─────────────────────────────────────────────────────────────────

async def fetch_crypto_ohlcv(symbol: str, cache_key: str, force: bool = False) -> list[dict]:
    """
    Fetch daily OHLCV from CryptoCompare (free, no key, 2000+ day history).
    symbol:    e.g. "SOL" or "BTC"
    cache_key: e.g. "ohlcv_solana" or "ohlcv_bitcoin"
    Returns list of {date, close, volume}.
    """
    if not force and _load(cache_key):
        print(f"  [cache] {cache_key}.json already exists — skipping fetch")
        return _load(cache_key)

    days_needed = (date.today() - FETCH_FROM).days + 10

    url    = "https://min-api.cryptocompare.com/data/v2/histoday"
    params = {"fsym": symbol, "tsym": "USD", "limit": days_needed}

    print(f"  [fetch] CryptoCompare {symbol}/USD daily OHLCV (last {days_needed} days)...")

    async with aiohttp.ClientSession() as session:
        for attempt in range(3):
            try:
                async with session.get(url, params=params,
                                        timeout=aiohttp.ClientTimeout(total=30)) as resp:
                    if resp.status == 200:
                        raw = await resp.json()
                        break
                    elif resp.status == 429:
                        wait = 60 * (attempt + 1)
                        print(f"  [rate limit] waiting {wait}s...")
                        await asyncio.sleep(wait)
                        continue
                    else:
                        text = await resp.text()
                        print(f"  [error] CryptoCompare {resp.status}: {text[:100]}")
                        return []
            except Exception as e:
                print(f"  [error] CryptoCompare fetch attempt {attempt+1}: {e}")
                await asyncio.sleep(10)
        else:
            return []

    data_list = raw.get("Data", {}).get("Data", [])
    records   = []
    for entry in data_list:
        ts    = int(entry.get("time", 0))
        d     = datetime.fromtimestamp(ts, tz=__import__("datetime").timezone.utc).date().isoformat()
        close = float(entry.get("close", 0))
        vol   = float(entry.get("volumefrom", 0))
        high  = float(entry.get("high",  close))
        low   = float(entry.get("low",   close))
        if close > 0:
            records.append({"date": d, "high": high, "low": low, "close": close, "volume": vol})

    # Deduplicate by date (keep last entry per day)
    by_date = {}
    for r in records:
        by_date[r["date"]] = r
    records = sorted(by_date.values(), key=lambda x: x["date"])

    _save(cache_key, records)
    print(f"  [done] {symbol}: {len(records)} daily records")
    return records


# ── yfinance ──────────────────────────────────────────────────────────────────

def fetch_yfinance(ticker: str, force: bool = False) -> list[dict]:
    """
    Fetch daily closes from Yahoo Finance using yfinance.
    Returns list of {date, close}.
    """
    cache_name = f"yf_{ticker.replace('^', '')}"
    if not force and _load(cache_name):
        print(f"  [cache] {cache_name}.json already exists — skipping fetch")
        return _load(cache_name)

    print(f"  [fetch] yfinance {ticker} ({FETCH_FROM} → today)...")
    try:
        data = yf.download(
            ticker,
            start=FETCH_FROM.isoformat(),
            end=date.today().isoformat(),
            progress=False,
            auto_adjust=True,
        )
        if data.empty:
            print(f"  [warn] yfinance returned empty for {ticker}")
            return []

        closes  = data["Close"].squeeze()
        volumes = data["Volume"].squeeze() if "Volume" in data.columns else {}
        records = []
        for idx, val in closes.dropna().items():
            rec = {"date": str(idx.date()), "close": float(val)}
            if hasattr(volumes, "__getitem__") and idx in volumes:
                rec["volume"] = float(volumes[idx])
            records.append(rec)
        _save(cache_name, records)
        print(f"  [done] {ticker}: {len(records)} daily records")
        return records
    except Exception as e:
        print(f"  [error] yfinance {ticker}: {e}")
        return []


# ── Alternative.me Fear & Greed ───────────────────────────────────────────────

async def fetch_fear_greed(force: bool = False) -> list[dict]:
    """
    Fetch historical Fear & Greed index (up to 500 days).
    Returns list of {date, value, label} sorted oldest→newest.
    """
    cache_name = "fear_greed"
    if not force and _load(cache_name):
        print(f"  [cache] {cache_name}.json already exists — skipping fetch")
        return _load(cache_name)

    print("  [fetch] Alternative.me Fear & Greed history (500 days)...")
    url = "https://api.alternative.me/fng/?limit=500&format=json"

    async with aiohttp.ClientSession() as session:
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status != 200:
                    print(f"  [error] F&G API status {resp.status}")
                    return []
                raw = await resp.json()
        except Exception as e:
            print(f"  [error] F&G fetch: {e}")
            return []

    entries = raw.get("data", [])
    records = []
    for entry in entries:
        ts   = int(entry.get("timestamp", 0))
        d    = datetime.utcfromtimestamp(ts).date().isoformat()
        val  = int(entry.get("value", 50))
        lbl  = entry.get("value_classification", "Neutral")
        records.append({"date": d, "value": val, "label": lbl})

    # Sort oldest → newest
    records.sort(key=lambda x: x["date"])
    _save(cache_name, records)
    print(f"  [done] Fear & Greed: {len(records)} daily records")
    return records


# ── Binance Derivatives ───────────────────────────────────────────────────────

async def fetch_binance_derivatives(symbol: str, cache_key: str, force: bool = False) -> list[dict]:
    """
    Fetch historical derivatives data from Binance fapi (free, no key).
    Collects three daily signals:
      - funding_rate_8h_avg : average of the three 8h funding rates that day
      - ls_ratio            : top trader long/short position ratio (daily)
      - oi                  : sum open interest in contracts (daily, for OI change calc)

    Returns list of {date, funding_rate_8h_avg?, ls_ratio?, oi?} sorted oldest→newest.
    Missing fields on a given day are omitted (handled gracefully in historical indicator).
    """
    if not force and _load(cache_key):
        print(f"  [cache] {cache_key}.json already exists — skipping fetch")
        return _load(cache_key)

    print(f"  [fetch] Binance derivatives history for {symbol}...")
    BASE      = "https://fapi.binance.com"
    start_ms  = int(datetime(FETCH_FROM.year, FETCH_FROM.month, FETCH_FROM.day,
                             tzinfo=timezone.utc).timestamp() * 1000)
    end_ms    = int(datetime.now(timezone.utc).timestamp() * 1000)

    async with aiohttp.ClientSession() as session:

        # ── Funding Rate (8h intervals → aggregate to daily avg) ──────────────
        funding_by_date: dict[str, list[float]] = {}
        cursor = start_ms
        while cursor < end_ms:
            try:
                async with session.get(
                    f"{BASE}/fapi/v1/fundingRate",
                    params={"symbol": symbol, "startTime": cursor, "limit": 1000},
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as resp:
                    if resp.status != 200:
                        print(f"  [warn] fundingRate {resp.status} — stopping pagination")
                        break
                    data = await resp.json()
                    if not data or not isinstance(data, list):
                        break
                    for rec in data:
                        ts   = int(rec["fundingTime"])
                        d    = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).date().isoformat()
                        rate = float(rec.get("fundingRate", 0))
                        funding_by_date.setdefault(d, []).append(rate)
                    if len(data) < 1000:
                        break
                    cursor = int(data[-1]["fundingTime"]) + 1
            except Exception as e:
                print(f"  [error] fundingRate fetch: {e}")
                break
            await asyncio.sleep(0.3)

        daily_funding = {d: sum(rates) / len(rates) for d, rates in funding_by_date.items()}
        print(f"  [deriv] {symbol} funding rate: {len(daily_funding)} days")

        # ── Long/Short Ratio (daily) ───────────────────────────────────────────
        # Note: Binance caps period=1d history at ~30 days regardless of startTime.
        # Fetch what's available (no startTime pagination — it causes 400 errors).
        ls_by_date: dict[str, float] = {}
        try:
            async with session.get(
                f"{BASE}/futures/data/topLongShortPositionRatio",
                params={"symbol": symbol, "period": "1d", "limit": 500},
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if data and isinstance(data, list):
                        for rec in data:
                            ts = int(rec["timestamp"])
                            d  = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).date().isoformat()
                            ls_by_date[d] = float(rec.get("longShortRatio", 1.0))
                else:
                    print(f"  [warn] topLongShortPositionRatio {resp.status}")
        except Exception as e:
            print(f"  [error] topLongShortPositionRatio fetch: {e}")
        await asyncio.sleep(0.3)

        print(f"  [deriv] {symbol} L/S ratio: {len(ls_by_date)} days (Binance ~30d limit)")

        # ── Open Interest History (daily) ──────────────────────────────────────
        # Same 30-day cap applies to openInterestHist with period=1d.
        oi_by_date: dict[str, float] = {}
        try:
            async with session.get(
                f"{BASE}/futures/data/openInterestHist",
                params={"symbol": symbol, "period": "1d", "limit": 500},
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if data and isinstance(data, list):
                        for rec in data:
                            ts = int(rec["timestamp"])
                            d  = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).date().isoformat()
                            oi_by_date[d] = float(rec.get("sumOpenInterest", 0))
                else:
                    print(f"  [warn] openInterestHist {resp.status}")
        except Exception as e:
            print(f"  [error] openInterestHist fetch: {e}")
        await asyncio.sleep(0.3)

        print(f"  [deriv] {symbol} open interest: {len(oi_by_date)} days (Binance ~30d limit)")

    # Merge into per-day records
    all_dates = sorted(
        set(daily_funding.keys()) | set(ls_by_date.keys()) | set(oi_by_date.keys())
    )
    records = []
    for d in all_dates:
        rec: dict = {"date": d}
        if d in daily_funding:
            rec["funding_rate_8h_avg"] = daily_funding[d]
        if d in ls_by_date:
            rec["ls_ratio"] = ls_by_date[d]
        if d in oi_by_date:
            rec["oi"] = oi_by_date[d]
        if len(rec) > 1:   # at least one signal present
            records.append(rec)

    _save(cache_key, records)
    print(f"  [done] {symbol} derivatives: {len(records)} daily records")
    return records


# ── Master fetch ──────────────────────────────────────────────────────────────

async def fetch_all(force: bool = False) -> dict:
    """
    Fetch all data sources. Returns dict of named data arrays.
    Pass force=True to re-download even if cache exists.
    """
    print("\n=== DATA CACHE FETCH ===")
    print(f"Cache dir: {CACHE_DIR}")
    print(f"Date range: {FETCH_FROM} → {date.today()}\n")

    # CryptoCompare: sequential to be polite (free tier, no key needed)
    sol = await fetch_crypto_ohlcv("SOL", "ohlcv_solana", force=force)
    await asyncio.sleep(2)
    btc = await fetch_crypto_ohlcv("BTC", "ohlcv_bitcoin", force=force)
    await asyncio.sleep(2)

    # yfinance: can run concurrently (different domain)
    loop = asyncio.get_running_loop()
    spy_f  = loop.run_in_executor(None, fetch_yfinance, "SPY",  force)
    qqq_f  = loop.run_in_executor(None, fetch_yfinance, "QQQ",  force)
    vix_f  = loop.run_in_executor(None, fetch_yfinance, "^VIX", force)
    gld_f  = loop.run_in_executor(None, fetch_yfinance, "GLD",  force)

    spy, qqq, vix, gld = await asyncio.gather(spy_f, qqq_f, vix_f, gld_f)

    # Fear & Greed
    fng = await fetch_fear_greed(force=force)

    # Binance Derivatives (sequential, polite rate)
    await asyncio.sleep(1)
    deriv_sol = await fetch_binance_derivatives("SOLUSDT", "deriv_sol", force=force)
    await asyncio.sleep(2)
    deriv_btc = await fetch_binance_derivatives("BTCUSDT", "deriv_btc", force=force)

    result = {
        "sol": sol, "btc": btc,
        "spy": spy, "qqq": qqq, "vix": vix, "gld": gld,
        "fng": fng,
        "deriv_sol": deriv_sol, "deriv_btc": deriv_btc,
    }

    print("\n=== CACHE SUMMARY ===")
    for k, v in result.items():
        print(f"  {k:8s}: {len(v):4d} records")
    print()
    return result


def load_all() -> dict:
    """Load all cached data from disk (no network calls)."""
    names = {
        "sol": "ohlcv_solana", "btc": "ohlcv_bitcoin",
        "spy": "yf_SPY",       "qqq": "yf_QQQ",
        "vix": "yf_VIX",       "gld": "yf_GLD",
        "fng": "fear_greed",
        "deriv_sol": "deriv_sol", "deriv_btc": "deriv_btc",
    }
    out = {}
    for key, fname in names.items():
        data = _load(fname)
        if data is None:
            raise FileNotFoundError(
                f"Cache file '{fname}.json' not found. Run fetch_all() first."
            )
        out[key] = data
    return out


def build_close_map(records: list[dict]) -> dict[str, float]:
    """Convert list of {date, close} records to {date_str: close_price} dict."""
    return {r["date"]: r["close"] for r in records}


def build_volume_map(records: list[dict]) -> dict[str, float]:
    """Convert list of {date, close, volume} records to {date_str: volume} dict."""
    return {r["date"]: r.get("volume", 0) for r in records}


def get_closes_up_to(close_map: dict, target_date: date, n: int) -> list[float]:
    """
    Return the most recent n closing prices up to and including target_date.
    Prevents look-ahead bias by only using data available at target_date.
    """
    dates = sorted(d for d in close_map if d <= target_date.isoformat())
    selected = dates[-n:]
    return [close_map[d] for d in selected]


def get_volumes_up_to(vol_map: dict, target_date: date, n: int) -> list[float]:
    dates = sorted(d for d in vol_map if d <= target_date.isoformat())
    selected = dates[-n:]
    return [vol_map[d] for d in selected]


def build_high_map(records: list[dict]) -> dict[str, float]:
    """Convert list of OHLCV records to {date_str: daily_high} dict."""
    return {r["date"]: r.get("high", r["close"]) for r in records}


def build_low_map(records: list[dict]) -> dict[str, float]:
    """Convert list of OHLCV records to {date_str: daily_low} dict."""
    return {r["date"]: r.get("low", r["close"]) for r in records}


def get_highs_up_to(high_map: dict, target_date: date, n: int) -> list[float]:
    """Return the most recent n daily highs up to and including target_date."""
    dates = sorted(d for d in high_map if d <= target_date.isoformat())
    return [high_map[d] for d in dates[-n:]]


def get_lows_up_to(low_map: dict, target_date: date, n: int) -> list[float]:
    """Return the most recent n daily lows up to and including target_date."""
    dates = sorted(d for d in low_map if d <= target_date.isoformat())
    return [low_map[d] for d in dates[-n:]]


if __name__ == "__main__":
    asyncio.run(fetch_all(force="--refresh" in sys.argv))
