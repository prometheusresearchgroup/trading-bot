"""
Rangefinder Indicator
Measures where price sits within its recent liquidation range.

Core thesis: Price moves in ranges bounded by liquidation walls.
  - Near top of range  → short liquidation cluster above → price likely grabs those shorts (bullish)
  - Near bottom of range → long liquidation cluster below → price likely grabs those longs (bearish)
  - After hitting a wall → mean reversion expected back toward range midpoint

Two tests combined into a single directional signal:
  1. Range position:  (close - N_day_low) / (N_day_high - N_day_low) → 0.0 to 1.0
  2. Prior day momentum: confirms or contradicts the range-position signal

BTC Correlation Layer (altcoin mode only):
  When computing an altcoin (e.g. SOL), BTC's range position is fetched concurrently.
  BTC zone agreement → confidence boosted (same direction = stronger conviction)
  BTC zone conflict  → confidence reduced (divergence = uncertainty)
  BTC neutral middle → no adjustment

Signal matrix (N=14 days):
  pos > 0.80 + momentum UP   → approaching short wall, continuation → bullish  (0.72)
  pos > 0.80 + momentum DOWN → rejection from top, mean-reversion  → bearish  (0.30)
  pos < 0.20 + momentum DOWN → approaching long wall, continuation → bearish  (0.28)
  pos < 0.20 + momentum UP   → bounce off long wall, mean-reversion → bullish  (0.70)
  0.60–0.80  + UP            → trending toward short wall           → mild bullish (0.62)
  0.60–0.80  + DOWN          → retreating from top half             → mild bearish (0.42)
  0.40–0.60  (either)        → range midpoint, no clear bias        → neutral (0.50)
  0.20–0.40  + DOWN          → trending toward long wall            → mild bearish (0.40)
  0.20–0.40  + UP            → recovering from lower zone           → mild bullish (0.58)

Range source priority:
  1. Grok X heatmap walls — grok-4 + x_search Responses API, live X posts (best)
  2. OHLC 14-day high/low  — actual candle high/low (always available fallback)

Data source: CryptoCompare (free, no key) + Grok API (grok-4, optional)
Timeframe: short (1-day signals)
"""

import os
import time
import json
import aiohttp
import asyncio
from openai import AsyncOpenAI
from dotenv import load_dotenv
from .base import IndicatorResult, neutral_result, clamp

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

GROK_API_KEY       = os.getenv("GROK_API_KEY", "")
LOOKBACK           = 14
CRYPTOCOMPARE_BASE = "https://min-api.cryptocompare.com/data/v2"

# Cache grok x_search wall results per symbol for 2 hours.
# Invalidated early if current price breaks outside cached walls.
_WALL_TTL = 2 * 3600  # 2 hours
_wall_cache: dict[str, dict] = {}  # symbol → {top, bottom, ts, anchor}


def _base_symbol(symbol: str) -> str:
    """Convert 'SOLUSDT' → 'SOL', 'BTCUSDT' → 'BTC'."""
    return symbol.replace("USDT", "").replace("USD", "")


def range_position(close: float, high: float, low: float) -> float:
    """
    Normalized position of close within [low, high].
    Returns 0.0 (at low) to 1.0 (at high). Clamped for breakouts.
    """
    spread = high - low
    if spread <= 0:
        return 0.5
    return clamp((close - low) / spread)


def score_rangefinder(position: float, momentum_pct: float) -> tuple[float, float, str]:
    """
    Derive a directional score and confidence from range position + momentum.
    Returns (score, confidence, label).
    """
    up = momentum_pct >= 0

    if position > 0.80:
        if up:
            score, conf, label = 0.72, 0.68, "short_wall_approach"
        else:
            score, conf, label = 0.30, 0.65, "top_rejection"
    elif position < 0.20:
        if not up:
            score, conf, label = 0.28, 0.68, "long_wall_approach"
        else:
            score, conf, label = 0.70, 0.65, "bottom_bounce"
    elif position > 0.60:
        if up:
            score, conf, label = 0.62, 0.55, "trending_to_short_wall"
        else:
            score, conf, label = 0.42, 0.53, "retreating_from_top"
    elif position < 0.40:
        if not up:
            score, conf, label = 0.40, 0.55, "trending_to_long_wall"
        else:
            score, conf, label = 0.58, 0.53, "recovering_from_bottom"
    else:
        score, conf, label = 0.50, 0.45, "range_middle"

    # Scale confidence by momentum magnitude — stronger moves = clearer signal
    mom_factor = min(1.2, 1.0 + abs(momentum_pct) / 10.0)
    conf = min(0.80, conf * mom_factor)

    return clamp(score), conf, label


def btc_correlation_adjustment(
    asset_position: float,
    asset_momentum: float,
    btc_position: float,
    btc_momentum: float,
) -> tuple[float, str]:
    """
    Compute a confidence adjustment factor based on BTC zone agreement with the asset.

    Zones: HIGH (>0.60), LOW (<0.40), MID (0.40–0.60)
    Agreement:  both HIGH or both LOW → boost  (+0.20 factor, capped at 0.90 final)
    Conflict:   one HIGH, one LOW     → reduce (-0.25 factor)
    Neutral:    either in MID         → minor or no adjustment

    Momentum alignment (both same direction) adds +0.05, conflict subtracts -0.03.

    Returns (adjustment_delta, correlation_label).
    """
    def zone(p: float) -> str:
        if p > 0.60:
            return "high"
        if p < 0.40:
            return "low"
        return "mid"

    az = zone(asset_position)
    bz = zone(btc_position)

    if az == "mid" or bz == "mid":
        # BTC or asset in neutral territory — no strong directional signal from BTC
        zone_adj = 0.0
        zone_label = "btc_neutral"
    elif az == bz:
        # Both zones agree (both trending toward same type of wall)
        zone_adj = 0.15
        zone_label = "btc_confirms"
    else:
        # Zones conflict — asset and BTC pulling in opposite directions
        zone_adj = -0.20
        zone_label = "btc_conflicts"

    # Momentum alignment: do both assets move the same direction today?
    asset_up = asset_momentum >= 0
    btc_up   = btc_momentum   >= 0
    mom_adj  = 0.05 if (asset_up == btc_up) else -0.03
    mom_label = "btc_mom_align" if (asset_up == btc_up) else "btc_mom_diverge"

    total_adj = zone_adj + mom_adj
    label = f"{zone_label}+{mom_label}"
    return total_adj, label


async def grok_heatmap_walls(symbol: str, current_price: float) -> tuple[float | None, float | None]:
    """
    Query Grok (grok-4 + live X search) for the nearest liquidation wall levels.

    Uses xAI's Responses API with the x_search server-side tool to find real-time
    X posts from traders sharing liquidation heatmaps. Returns the nearest significant
    clusters above and below current price, or (None, None) if unavailable.

    grok-4 required — only the grok-4 family supports server-side tools.
    current_price anchors the search to actual market level.

    Returns: (top_wall, bottom_wall) in USD — top > current price, bottom < current price.

    Cache: walls cached per symbol for 2 hours, or until price breaks outside cached walls.
    """
    if not GROK_API_KEY:
        return None, None

    # Check cache: return cached walls if fresh AND price is still between them
    cached = _wall_cache.get(symbol)
    if cached is not None:
        age = time.time() - cached["ts"]
        top, bottom = cached["top"], cached["bottom"]
        if age < _WALL_TTL and bottom < current_price < top:
            return top, bottom
        # Cache stale or price broke outside walls — evict and refetch
        del _wall_cache[symbol]

    base = _base_symbol(symbol)
    client = AsyncOpenAI(api_key=GROK_API_KEY, base_url="https://api.x.ai/v1")

    prompt = (
        f"{base} is currently at ${current_price:.2f} USD. "
        f"Search X for posts in the last 24 hours about {base}/USD or {base}USDT liquidation "
        f"heatmaps, liq walls, or liquidation clusters near ${current_price:.2f}. "
        f"Find the single most significant: "
        f"(1) short-liquidation cluster ABOVE ${current_price:.2f} — where shorts get liquidated "
        f"(bullish price magnet), and "
        f"(2) long-liquidation cluster BELOW ${current_price:.2f} — where longs get liquidated "
        f"(bearish price magnet). "
        f"Use the midpoint of any cited range. Both must be within 30% of ${current_price:.2f}. "
        f"Return ONLY valid JSON, nothing else: "
        f'{{\"top_wall\": <number or null>, \"bottom_wall\": <number or null>}}'
    )

    try:
        response = await client.responses.create(
            model="grok-4",
            input=[{"role": "user", "content": prompt}],
            tools=[{"type": "x_search"}],
            max_output_tokens=120,
        )
        text = ""
        for item in response.output:
            if hasattr(item, "content"):
                for c in item.content:
                    if hasattr(c, "text"):
                        text += c.text
        text  = text.strip()
        start = text.find("{")
        end   = text.rfind("}") + 1
        if start >= 0 and end > start:
            parsed      = json.loads(text[start:end])
            top_wall    = parsed.get("top_wall")
            bottom_wall = parsed.get("bottom_wall")
            if (isinstance(top_wall, (int, float))
                    and isinstance(bottom_wall, (int, float))
                    and top_wall > current_price > bottom_wall > 0
                    and top_wall    < current_price * 1.30
                    and bottom_wall > current_price * 0.70):
                top_wall = float(top_wall)
                bottom_wall = float(bottom_wall)
                _wall_cache[symbol] = {"top": top_wall, "bottom": bottom_wall,
                                       "ts": time.time(), "anchor": current_price}
                return top_wall, bottom_wall
    except Exception:
        pass

    return None, None


async def _fetch_ohlcv(base: str) -> list[dict]:
    """Fetch OHLCV candles from CryptoCompare (free, no key)."""
    async with aiohttp.ClientSession() as session:
        try:
            async with session.get(
                f"{CRYPTOCOMPARE_BASE}/histoday",
                params={"fsym": base, "tsym": "USD", "limit": LOOKBACK + 2},
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                if resp.status != 200:
                    return []
                raw = await resp.json()
        except Exception:
            return []
    candles = raw.get("Data", {}).get("Data", [])
    return [c for c in candles if c.get("close", 0) > 0]


def _compute_range(candles: list[dict]) -> tuple[float, float, float, float, float]:
    """
    Compute range metrics from a candle list.
    Returns (close, prev_close, ohlc_high, ohlc_low, momentum_pct).
    """
    window     = candles[-(LOOKBACK + 1):-1]
    close      = candles[-1]["close"]
    prev_close = candles[-2]["close"]
    ohlc_high  = max(c["high"] for c in window)
    ohlc_low   = min(c["low"]  for c in window)
    momentum   = (close - prev_close) / prev_close * 100 if prev_close > 0 else 0.0
    return close, prev_close, ohlc_high, ohlc_low, momentum


async def fetch(symbol: str = "SOLUSDT") -> IndicatorResult:
    NAME = "rangefinder"
    base = _base_symbol(symbol)
    is_altcoin = (base != "BTC")

    # ── Step 1: Fetch OHLCV for asset (+ BTC if altcoin) concurrently ──────────
    if is_altcoin:
        asset_candles, btc_candles = await asyncio.gather(
            _fetch_ohlcv(base),
            _fetch_ohlcv("BTC"),
        )
    else:
        asset_candles = await _fetch_ohlcv(base)
        btc_candles   = []

    if len(asset_candles) < LOOKBACK + 1:
        return neutral_result(NAME, "short", f"Insufficient candle data ({len(asset_candles)} candles)")

    close, prev_close, ohlc_high, ohlc_low, momentum_pct = _compute_range(asset_candles)

    # ── Step 2: Grok heatmap walls (asset + BTC concurrently if altcoin) ───────
    btc_price = btc_candles[-1]["close"] if len(btc_candles) >= LOOKBACK + 1 else None

    if is_altcoin and btc_price:
        (top_wall, bottom_wall), (btc_top, btc_bottom) = await asyncio.gather(
            grok_heatmap_walls(symbol, close),
            grok_heatmap_walls("BTCUSDT", btc_price),
        )
    else:
        (top_wall, bottom_wall) = await grok_heatmap_walls(symbol, close)
        btc_top = btc_bottom = None

    # ── Step 3: Resolve asset range ────────────────────────────────────────────
    if top_wall is not None and bottom_wall is not None and top_wall > close > bottom_wall > 0:
        range_high  = top_wall
        range_low   = bottom_wall
        data_source = "grok_x_heatmap"
    else:
        range_high  = ohlc_high
        range_low   = ohlc_low
        data_source = "ohlcv_proxy"

    position = range_position(close, range_high, range_low)
    score, conf, label = score_rangefinder(position, momentum_pct)

    # ── Step 4: BTC correlation confidence adjustment ──────────────────────────
    btc_corr_label = "btc_unavailable"
    btc_position   = None
    if is_altcoin and btc_price and len(btc_candles) >= LOOKBACK + 1:
        _, _, btc_ohlc_high, btc_ohlc_low, btc_momentum = _compute_range(btc_candles)

        if btc_top is not None and btc_bottom is not None and btc_top > btc_price > btc_bottom > 0:
            btc_range_high = btc_top
            btc_range_low  = btc_bottom
        else:
            btc_range_high = btc_ohlc_high
            btc_range_low  = btc_ohlc_low

        btc_position = range_position(btc_price, btc_range_high, btc_range_low)
        adj, btc_corr_label = btc_correlation_adjustment(
            position, momentum_pct, btc_position, btc_momentum
        )
        conf = clamp(min(0.90, conf + adj))

    # ── Step 5: Build result ───────────────────────────────────────────────────
    raw_data = {
        "range_position":   round(position, 3),
        "range_high_14d":   round(range_high, 4),
        "range_low_14d":    round(range_low, 4),
        "range_spread_pct": round((range_high - range_low) / range_low * 100, 2),
        "close":            round(close, 4),
        "momentum_pct_1d":  round(momentum_pct, 3),
        "signal_label":     label,
        "data_source":      data_source,
        "btc_correlation":  btc_corr_label,
    }
    if top_wall is not None:
        raw_data["grok_top_wall"]    = round(top_wall, 4)
        raw_data["grok_bottom_wall"] = round(bottom_wall, 4)
    if btc_top is not None:
        raw_data["btc_grok_top_wall"]    = round(btc_top, 4)
        raw_data["btc_grok_bottom_wall"] = round(btc_bottom, 4)
    if btc_position is not None:
        raw_data["btc_close"]    = round(btc_price, 2)
        raw_data["btc_position"] = round(btc_position, 3)

    return IndicatorResult(
        name=NAME,
        score=score,
        confidence=conf,
        timeframe="short",
        raw_data=raw_data,
    )
