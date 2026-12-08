#!/usr/bin/env python3
"""
scrape_historical_exchange_balance.py — Build historical BTC exchange balance
timeline from X posts via Grok search.

Strategy: Search X for historical exchange balance data points month by month.
Crypto Twitter accounts (Glassnode, CryptoQuant, Ki Young Ju, whalemap, etc.)
regularly post exchange reserve charts with specific numbers.

We ask Grok to find these posts and extract: date, total BTC on exchanges,
trend direction. This builds a sparse but REAL dataset we can interpolate.
"""

import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("scrape_exchange_balance")

CACHE_DIR = Path(__file__).parent / "cache"
OUTPUT_FILE = CACHE_DIR / "btc_exchange_balance_historical.json"


async def scrape_month(year: int, month: int) -> list[dict]:
    """Ask Grok to find BTC exchange balance data points for a specific month."""
    api_key = os.getenv("GROK_API_KEY") or os.getenv("XAI_API_KEY")
    if not api_key:
        logger.error("No GROK_API_KEY set")
        return []

    month_name = datetime(year, month, 1).strftime("%B %Y")

    prompt = (
        f"Search X for posts from {month_name} about Bitcoin exchange reserves, "
        f"BTC balance on exchanges, exchange supply data. Look for posts from "
        f"Glassnode, CryptoQuant, Ki Young Ju, whale_alert, whalemap, or any "
        f"on-chain analyst sharing actual numbers or charts about BTC on exchanges.\n\n"
        f"Extract ALL data points you can find. For each, provide:\n"
        f"- date (YYYY-MM-DD)\n"
        f"- btc_on_exchanges (total BTC, as a number like 2400000)\n"
        f"- trend (declining/increasing/stable)\n"
        f"- source_account (who posted it)\n\n"
        f"Return ONLY valid JSON array: "
        f'[{{"date": "YYYY-MM-DD", "btc_on_exchanges": <number>, '
        f'"trend": "declining"|"increasing"|"stable", '
        f'"source_account": "<handle>"}}]\n\n'
        f"If you cannot find specific data points for {month_name}, return an empty array []."
    )

    try:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=api_key, base_url="https://api.x.ai/v1")

        response = await client.responses.create(
            model="grok-4",
            input=[{"role": "user", "content": prompt}],
            tools=[{"type": "x_search"}],
            max_output_tokens=1000,
        )

        text = ""
        for item in response.output:
            if hasattr(item, "content"):
                for c in item.content:
                    if hasattr(c, "text"):
                        text += c.text
        text = text.strip()

        # Parse JSON array
        start = text.find("[")
        end = text.rfind("]") + 1
        if start >= 0 and end > start:
            data = json.loads(text[start:end])
            logger.info("  %s: found %d data points", month_name, len(data))
            return data
        else:
            logger.info("  %s: no data points found", month_name)
            return []

    except Exception as e:
        logger.error("  %s: Grok search failed: %s", month_name, e)
        return []


async def scrape_all():
    """Scrape exchange balance data for each month in our backtest range."""
    all_data = []

    # Cover Oct 2024 → Mar 2026 (our F&G data range)
    months = []
    for year in [2024, 2025, 2026]:
        start_month = 10 if year == 2024 else 1
        end_month = 12 if year < 2026 else 3
        for month in range(start_month, end_month + 1):
            months.append((year, month))

    logger.info("Scraping %d months of exchange balance data from X...", len(months))

    for year, month in months:
        data_points = await scrape_month(year, month)
        for dp in data_points:
            dp["scrape_month"] = f"{year}-{month:02d}"
        all_data.extend(data_points)

        # Rate limit: don't hammer the API
        await asyncio.sleep(2)

    # Sort by date
    all_data.sort(key=lambda x: x.get("date", ""))

    # Save
    CACHE_DIR.mkdir(exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(all_data, f, indent=2)

    logger.info("Total data points scraped: %d", len(all_data))
    logger.info("Saved to: %s", OUTPUT_FILE)

    # Print summary
    if all_data:
        dates = [d["date"] for d in all_data if d.get("date")]
        print(f"\nDate range: {min(dates)} to {max(dates)}")
        print(f"Total data points: {len(all_data)}")

        # Show trend distribution
        trends = {}
        for d in all_data:
            t = d.get("trend", "unknown")
            trends[t] = trends.get(t, 0) + 1
        print(f"Trends: {trends}")

        # Show sample
        print("\nSample data points:")
        for dp in all_data[:5]:
            print(f"  [{dp.get('date')}] {dp.get('btc_on_exchanges', '?'):>10} BTC | "
                  f"{dp.get('trend', '?'):10s} | via @{dp.get('source_account', '?')}")

    return all_data


if __name__ == "__main__":
    asyncio.run(scrape_all())
