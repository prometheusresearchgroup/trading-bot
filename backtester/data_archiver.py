"""
Data Archiver — Daily snapshots of ephemeral market data.

Archives data that Binance/CFGI.io APIs only keep for limited windows:
  - Binance L/S ratio: ~30 days available → snapshot daily before old data rolls off
  - Binance OI history: ~30 days available → snapshot daily
  - CFGI.io SOL Fear & Greed: real-time only → snapshot hourly component scores
  - Grok daily sentiment: real-time only → snapshot once at noon UTC

Storage: backtester/archive/ as JSONL (one line per snapshot, append-only).
Consumed by: historical_indicators.py for extended backtest coverage.

Designed for cron:
  # Every 12 hours - archive Binance L/S ratio + OI
  0 */12 * * * (see crontab entries below)
  # Every 6 hours - archive CFGI.io SOL F&G
  # Daily at 12:00 UTC - archive Grok sentiment
"""

import os
import sys
import json
import asyncio
import aiohttp
import re
import argparse
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ARCHIVE_DIR = os.path.join(os.path.dirname(__file__), "archive")
os.makedirs(ARCHIVE_DIR, exist_ok=True)


def _archive_path(name: str) -> str:
    return os.path.join(ARCHIVE_DIR, f"{name}.jsonl")


def _append(name: str, record: dict):
    """Append a single JSON record to the archive file."""
    with open(_archive_path(name), "a") as f:
        f.write(json.dumps(record) + "\n")


def load_archive(name: str) -> list[dict]:
    """Load all records from an archive file."""
    path = _archive_path(name)
    if not os.path.exists(path):
        return []
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_archive_as_map(name: str, date_key: str = "date", value_key: str = None) -> dict:
    """Load archive into {date: record} map for backtest consumption."""
    records = load_archive(name)
    result = {}
    for r in records:
        d = r.get(date_key)
        if d:
            if value_key:
                result[d] = r.get(value_key)
            else:
                result[d] = r
    return result


# ─── Binance L/S Ratio + OI ──────────────────────────────────────────────────

async def archive_binance_derivatives():
    """Snapshot Binance L/S ratio and OI for SOL and BTC."""
    now = datetime.now(timezone.utc)
    date_str = now.strftime("%Y-%m-%d")
    hour_str = now.strftime("%H")

    async with aiohttp.ClientSession() as session:
        for symbol, label in [("SOLUSDT", "sol"), ("BTCUSDT", "btc")]:
            record = {
                "date": date_str,
                "hour": hour_str,
                "timestamp": now.isoformat(),
                "symbol": symbol,
            }

            # L/S Ratio (top trader positions)
            try:
                url = "https://fapi.binance.com/futures/data/topLongShortPositionRatio"
                params = {"symbol": symbol, "period": "1d", "limit": 1}
                async with session.get(url, params=params,
                                       timeout=aiohttp.ClientTimeout(total=15)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        if data:
                            record["ls_ratio"] = float(data[0].get("longShortRatio", 0))
                            record["long_account"] = float(data[0].get("longAccount", 0))
                            record["short_account"] = float(data[0].get("shortAccount", 0))
            except Exception as e:
                record["ls_error"] = str(e)

            # Open Interest
            try:
                url = "https://fapi.binance.com/futures/data/openInterestHist"
                params = {"symbol": symbol, "period": "1d", "limit": 1}
                async with session.get(url, params=params,
                                       timeout=aiohttp.ClientTimeout(total=15)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        if data:
                            record["open_interest"] = float(data[0].get("sumOpenInterest", 0))
                            record["oi_value"] = float(data[0].get("sumOpenInterestValue", 0))
            except Exception as e:
                record["oi_error"] = str(e)

            # Funding rate (latest)
            try:
                url = "https://fapi.binance.com/fapi/v1/fundingRate"
                params = {"symbol": symbol, "limit": 1}
                async with session.get(url, params=params,
                                       timeout=aiohttp.ClientTimeout(total=15)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        if data:
                            record["funding_rate"] = float(data[0].get("fundingRate", 0))
            except Exception as e:
                record["funding_error"] = str(e)

            _append(f"binance_deriv_{label}", record)
            print(f"  [archive] binance_deriv_{label}: {date_str} {hour_str}:00 "
                  f"L/S={record.get('ls_ratio', '?')} OI={record.get('open_interest', '?')}")


# ─── CFGI.io SOL Fear & Greed ─────────────────────────────────────────────────

async def archive_cfgi_sol():
    """Snapshot CFGI.io SOL-native Fear & Greed score + all 10 components."""
    now = datetime.now(timezone.utc)

    try:
        async with aiohttp.ClientSession() as session:
            headers = {"User-Agent": "Mozilla/5.0 (compatible; trading-bot/1.0)"}
            async with session.get("https://cfgi.io/SOL/1h",
                                   timeout=aiohttp.ClientTimeout(total=15),
                                   headers=headers) as resp:
                if resp.status != 200:
                    print(f"  [archive] cfgi_sol: HTTP {resp.status}")
                    return

                html = await resp.text()
                match = re.search(r'window\.MAIN\s*=\s*(\{.*?\});', html)
                if not match:
                    print("  [archive] cfgi_sol: could not parse window.MAIN")
                    return

                data = json.loads(match.group(1))
                score = data.get("cfgi", 50)
                label = str(data.get("cfgi_val", "NEUTRAL")).title()

                record = {
                    "date": now.strftime("%Y-%m-%d"),
                    "hour": now.strftime("%H"),
                    "timestamp": now.isoformat(),
                    "score": int(score),
                    "label": label,
                }

                # Extract 10 component scores
                for comp_key in ["precio", "volatilidad", "volumen", "impulso",
                                 "tecnico", "social", "dominancia", "trends",
                                 "whales", "ordenes"]:
                    comp = data.get(comp_key, {})
                    if isinstance(comp, dict):
                        record[f"comp_{comp_key}"] = comp.get("0", comp.get(0))
                    else:
                        record[f"comp_{comp_key}"] = comp

                _append("cfgi_sol_fg", record)
                print(f"  [archive] cfgi_sol_fg: {now.strftime('%Y-%m-%d %H:%M')} "
                      f"score={score} ({label})")

    except Exception as e:
        print(f"  [archive] cfgi_sol: error: {e}")


# ─── Grok Daily Sentiment ─────────────────────────────────────────────────────

async def archive_grok_sentiment():
    """Snapshot daily Grok sentiment analysis for SOL."""
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), "../config/.env"))

    grok_key = os.getenv("GROK_API_KEY", "")
    if not grok_key:
        print("  [archive] grok: GROK_API_KEY not set — skipping")
        return

    now = datetime.now(timezone.utc)

    prompt = (
        "You are a crypto market analyst. Analyze the current SOL/Solana market "
        "sentiment RIGHT NOW. Return ONLY valid JSON with these fields:\n"
        '{"score": 0.0-1.0 (0=very bearish, 1=very bullish), '
        '"sol_sentiment": "one sentence", '
        '"market_sentiment": "one sentence", '
        '"key_factors": ["factor1", "factor2", "factor3"], '
        '"risk_level": "low/medium/high"}'
    )

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                "https://api.x.ai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {grok_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "grok-3-latest",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                    "max_tokens": 300,
                },
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                if resp.status != 200:
                    print(f"  [archive] grok: HTTP {resp.status}")
                    return

                result = await resp.json()
                content = result["choices"][0]["message"]["content"]

                # Extract JSON from response
                json_match = re.search(r'\{.*\}', content, re.DOTALL)
                if json_match:
                    sentiment = json.loads(json_match.group())
                else:
                    sentiment = {"raw": content}

                record = {
                    "date": now.strftime("%Y-%m-%d"),
                    "hour": now.strftime("%H"),
                    "timestamp": now.isoformat(),
                    **sentiment,
                }

                _append("grok_sentiment", record)
                print(f"  [archive] grok_sentiment: {now.strftime('%Y-%m-%d %H:%M')} "
                      f"score={sentiment.get('score', '?')}")

    except Exception as e:
        print(f"  [archive] grok: error: {e}")


# ─── Entry point ──────────────────────────────────────────────────────────────

async def archive_all():
    """Run all archivers."""
    await archive_binance_derivatives()
    await archive_cfgi_sol()
    await archive_grok_sentiment()


def main():
    parser = argparse.ArgumentParser(description="Data Archiver — snapshot ephemeral market data")
    parser.add_argument("--binance", action="store_true", help="Archive Binance L/S ratio + OI")
    parser.add_argument("--cfgi", action="store_true", help="Archive CFGI.io SOL F&G")
    parser.add_argument("--grok", action="store_true", help="Archive Grok daily sentiment")
    parser.add_argument("--all", action="store_true", help="Archive everything")
    args = parser.parse_args()

    if args.all or not any([args.binance, args.cfgi, args.grok]):
        asyncio.run(archive_all())
    else:
        async def selective():
            if args.binance:
                await archive_binance_derivatives()
            if args.cfgi:
                await archive_cfgi_sol()
            if args.grok:
                await archive_grok_sentiment()
        asyncio.run(selective())


if __name__ == "__main__":
    main()
