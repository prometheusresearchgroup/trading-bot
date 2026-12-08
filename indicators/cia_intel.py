"""
CIA Intelligence Risk Appetite Indicator
Data source: CIA Intelligence Service (port 8102) — structured multi-source event data
Timeframe: both

Pulls real intelligence events from the CIA Intel service (75 sources, 15,500+ articles,
12,000+ events) and derives a market risk-appetite score. Unlike the standalone Grok
geopolitical indicators, this uses structured, multi-source, fact-checked intelligence
rather than a single LLM call.

Scoring dimensions:
  - Military escalation intensity (wars, strikes, troop deployments)
  - Financial market stress signals (selloffs, bond moves, energy spikes)
  - Political instability (sanctions, trade wars, regulatory shifts)
  - Crypto-specific events (regulation, adoption, CFTC/SEC actions)
  - Intel brief flags (significance-scored key developments)

Score: 0.0 = extreme risk-off (war, oil disruption, market panic)
       0.5 = neutral
       1.0 = risk-on (stability, positive regulation, adoption)

Cache: 2 hours (geopolitical events shift on hours, not minutes).
"""

import json
import logging
import time
import urllib.request
from datetime import datetime, timezone, timedelta
from .base import IndicatorResult, neutral_result, clamp

logger = logging.getLogger(__name__)

CIA_INTEL_BASE = "http://localhost:8102"
_CACHE_TTL = 2 * 3600  # 2 hours
_cache: dict = {"result": None, "ts": 0.0}

# Keywords that signal market risk-off (bearish for risk assets)
RISK_OFF_KEYWORDS = {
    "war", "strike", "bomb", "attack", "missile", "troops", "invasion",
    "nuclear", "sanctions", "embargo", "oil surge", "energy spike",
    "tumble", "plummet", "crash", "selloff", "sell-off", "panic",
    "inflation", "recession", "default", "crisis", "collapse",
    "tariff", "trade war", "ban", "crackdown", "shutdown",
    "strait of hormuz", "blockade", "escalation",
}

# Keywords that signal market risk-on (bullish for risk assets)
RISK_ON_KEYWORDS = {
    "ceasefire", "peace", "agreement", "deal", "rally", "surge",
    "adoption", "approval", "legalize", "etf approved", "bullish",
    "growth", "recovery", "stimulus", "rate cut", "easing",
    "deregulation", "crypto-friendly", "stablecoin", "institutional",
}

# Brief flags that carry strong market signals
BRIEF_FLAG_RISK_OFF = {
    "OIL MARKET DISRUPTION", "ESCALATION RISK: CRITICAL",
    "TRADE WAR ESCALATION", "NATO COHESION RISK",
    "FINANCIAL CRISIS", "SYSTEMIC RISK",
}
BRIEF_FLAG_RISK_ON = {
    "CEASEFIRE", "DE-ESCALATION", "TRADE AGREEMENT",
    "REGULATORY CLARITY", "INSTITUTIONAL ADOPTION",
}


def _fetch_json(path: str, timeout: int = 10) -> dict | None:
    """Fetch JSON from CIA Intel API."""
    try:
        url = f"{CIA_INTEL_BASE}{path}"
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception as e:
        logger.debug("CIA Intel API %s failed: %s", path, e)
        return None


def _score_events(events: list[dict], hours: int = 72) -> tuple[float, dict]:
    """
    Score a list of events for market risk sentiment.
    Returns (risk_off_pressure, stats_dict).
    Higher risk_off_pressure = more bearish signals.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
    risk_off_hits = 0
    risk_on_hits = 0
    multi_source_events = 0
    total_recent = 0

    for event in events:
        # Filter to recent events
        first_seen = event.get("first_seen", "")
        try:
            ts = datetime.fromisoformat(first_seen.replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            if ts < cutoff:
                continue
        except (ValueError, TypeError):
            continue

        total_recent += 1
        summary = event.get("summary", "").lower()
        source_count = event.get("source_count", 1)
        confidence = event.get("confidence", 0.45)

        # Multi-source events carry more weight
        weight = 1.0
        if source_count >= 3:
            weight = 2.0
            multi_source_events += 1
        elif source_count >= 2:
            weight = 1.5
            multi_source_events += 1

        if confidence >= 0.7:
            weight *= 1.3

        # Skip propaganda-flagged events
        if event.get("propaganda_flag"):
            weight *= 0.3

        for kw in RISK_OFF_KEYWORDS:
            if kw in summary:
                risk_off_hits += weight
                break

        for kw in RISK_ON_KEYWORDS:
            if kw in summary:
                risk_on_hits += weight
                break

    stats = {
        "recent_events": total_recent,
        "multi_source_events": multi_source_events,
        "risk_off_signals": round(risk_off_hits, 1),
        "risk_on_signals": round(risk_on_hits, 1),
    }
    return risk_off_hits, risk_on_hits, stats


def _score_brief(brief_data: dict) -> tuple[float, float, dict]:
    """
    Extract risk signals from the latest intelligence brief.
    Returns (risk_off_pressure, risk_on_pressure, brief_stats).
    """
    import re

    briefs = brief_data.get("briefs", [])
    if not briefs:
        return 0, 0, {"brief_available": False}

    brief = briefs[0]
    brief_json_str = brief.get("brief_json", "{}")
    try:
        brief_content = json.loads(brief_json_str)
    except json.JSONDecodeError:
        return 0, 0, {"brief_available": False, "parse_error": True}

    # Handle nested raw_brief string (may be truncated JSON)
    raw_text = ""
    if "raw_brief" in brief_content:
        raw = brief_content["raw_brief"]
        if isinstance(raw, str):
            raw_text = raw
            try:
                brief_content = json.loads(raw)
            except json.JSONDecodeError:
                # Truncated JSON — extract what we can via regex
                brief_content = {}

    risk_off = 0.0
    risk_on = 0.0
    flags_found = []
    key_devs = []

    # Extract key developments from parsed JSON or via regex fallback
    developments = brief_content.get("key_developments", [])
    if developments:
        for dev in developments:
            sig = dev.get("significance", 5)
            headline = dev.get("headline", "")
            flags = dev.get("flags", [])
            key_devs.append({"headline": headline[:80], "significance": sig})

            for flag in flags:
                flag_upper = flag.upper() if isinstance(flag, str) else ""
                for rf in BRIEF_FLAG_RISK_OFF:
                    if rf in flag_upper:
                        risk_off += sig * 0.5
                        flags_found.append(flag)
                for rf in BRIEF_FLAG_RISK_ON:
                    if rf in flag_upper:
                        risk_on += sig * 0.5
                        flags_found.append(flag)

            if sig >= 8 and any(kw in headline.lower() for kw in ("strike", "war", "military", "conflict", "attack")):
                risk_off += sig * 0.3
    elif raw_text:
        # Regex fallback for truncated JSON
        flag_arrays = re.findall(r'"flags"\s*:\s*\[([^\]]+)\]', raw_text)
        for fa in flag_arrays:
            for flag_match in re.findall(r'"([^"]+)"', fa):
                flag_upper = flag_match.upper()
                for rf in BRIEF_FLAG_RISK_OFF:
                    if rf in flag_upper:
                        risk_off += 5.0
                        flags_found.append(flag_match)
                for rf in BRIEF_FLAG_RISK_ON:
                    if rf in flag_upper:
                        risk_on += 5.0
                        flags_found.append(flag_match)

        # Extract significance scores
        for sig_match in re.findall(r'"significance"\s*:\s*(\d+)', raw_text):
            sig = int(sig_match)
            if sig >= 8:
                risk_off += sig * 0.2

        # Extract headlines
        for hl in re.findall(r'"headline"\s*:\s*"([^"]{10,80})"', raw_text):
            key_devs.append({"headline": hl[:80], "significance": 0})

    # Check executive summary for risk signals
    exec_summary = brief_content.get("executive_summary", {})
    # Also try regex from raw_text if exec_summary is empty
    summary_texts = []
    for key in ("paragraph_1", "paragraph_2", "paragraph_3"):
        if exec_summary.get(key):
            summary_texts.append(exec_summary[key].lower())
    if not summary_texts and raw_text:
        for para in re.findall(r'"paragraph_\d+"\s*:\s*"([^"]{50,})"', raw_text):
            summary_texts.append(para.lower())

    for text in summary_texts:
        for kw in RISK_OFF_KEYWORDS:
            if kw in text:
                risk_off += 1.0
        for kw in RISK_ON_KEYWORDS:
            if kw in text:
                risk_on += 1.0

    stats = {
        "brief_available": True,
        "brief_id": brief.get("id", ""),
        "key_developments": key_devs[:5],
        "flags": flags_found[:10],
        "brief_risk_off": round(risk_off, 1),
        "brief_risk_on": round(risk_on, 1),
    }
    return risk_off, risk_on, stats


def _compute_score() -> tuple[float, float, dict]:
    """
    Query CIA Intel and compute market risk-appetite score.
    Returns (score, confidence, raw_data).
    """
    raw_data = {"source": "cia_intel_8102"}

    # Fetch recent events across market-relevant categories
    categories = ["financial", "military", "political", "technological"]
    total_risk_off = 0.0
    total_risk_on = 0.0
    all_event_stats = {}
    api_ok = False

    for cat in categories:
        data = _fetch_json(f"/events?category={cat}&limit=100")
        if data is None:
            continue
        api_ok = True
        risk_off, risk_on, stats = _score_events(data.get("events", []))
        total_risk_off += risk_off
        total_risk_on += risk_on
        stats["total_in_db"] = data.get("total", 0)
        all_event_stats[cat] = stats

    if not api_ok:
        return 0.5, 0.0, {"error": "CIA Intel service unreachable"}

    raw_data["event_stats"] = all_event_stats

    # Fetch latest brief for high-level risk assessment
    brief_data = _fetch_json("/briefs?limit=1")
    brief_risk_off = 0.0
    brief_risk_on = 0.0
    if brief_data:
        brief_risk_off, brief_risk_on, brief_stats = _score_brief(brief_data)
        total_risk_off += brief_risk_off
        total_risk_on += brief_risk_on
        raw_data["brief"] = brief_stats

    # Fetch financial correlations for extra signal
    corr_data = _fetch_json("/correlations?limit=10")
    if corr_data:
        fin_corrs = [c for c in corr_data.get("correlations", [])
                     if c.get("correlation_type") == "financial"]
        raw_data["financial_correlations"] = len(fin_corrs)

    # Compute final score
    # Net pressure: positive = risk-off dominant, negative = risk-on dominant
    net_pressure = total_risk_off - total_risk_on

    raw_data["total_risk_off"] = round(total_risk_off, 1)
    raw_data["total_risk_on"] = round(total_risk_on, 1)
    raw_data["net_pressure"] = round(net_pressure, 1)

    # Map net pressure to 0-1 score
    # net_pressure = 0 → score 0.5 (neutral)
    # net_pressure > 0 → score < 0.5 (bearish / risk-off)
    # net_pressure < 0 → score > 0.5 (bullish / risk-on)
    # Sigmoid-like mapping with saturation around +/-30
    import math
    score = 0.5 - 0.5 * math.tanh(net_pressure / 20.0)
    score = clamp(score, 0.05, 0.95)

    raw_data["score"] = round(score, 4)

    # Confidence based on data quality
    total_recent = sum(s.get("recent_events", 0) for s in all_event_stats.values())
    multi_source = sum(s.get("multi_source_events", 0) for s in all_event_stats.values())

    if total_recent >= 50:
        confidence = 0.75
    elif total_recent >= 20:
        confidence = 0.65
    elif total_recent >= 5:
        confidence = 0.50
    else:
        confidence = 0.30

    # Boost confidence if we have multi-source corroboration
    if multi_source >= 5:
        confidence = min(0.85, confidence + 0.10)

    # Boost if brief is available
    if raw_data.get("brief", {}).get("brief_available"):
        confidence = min(0.85, confidence + 0.05)

    raw_data["confidence"] = round(confidence, 3)
    raw_data["recent_events_count"] = total_recent
    raw_data["multi_source_count"] = multi_source

    return score, confidence, raw_data


async def fetch() -> IndicatorResult:
    NAME = "cia_intel"

    # Return cached result if fresh
    if _cache["result"] is not None and (time.time() - _cache["ts"]) < _CACHE_TTL:
        return _cache["result"]

    import asyncio
    score, confidence, raw = await asyncio.to_thread(_compute_score)

    if confidence == 0.0:
        return neutral_result(NAME, "both", raw.get("error", "CIA Intel unavailable"))

    # Build a human-readable summary for logging
    event_stats = raw.get("event_stats", {})
    mil = event_stats.get("military", {}).get("recent_events", 0)
    fin = event_stats.get("financial", {}).get("recent_events", 0)
    brief_flags = raw.get("brief", {}).get("flags", [])

    logger.info(
        "[CIA Intel] score=%.3f conf=%.2f | mil=%d fin=%d events | "
        "risk_off=%.1f risk_on=%.1f | flags=%s",
        score, confidence, mil, fin,
        raw.get("total_risk_off", 0), raw.get("total_risk_on", 0),
        brief_flags[:3] if brief_flags else "none",
    )

    result = IndicatorResult(
        name=NAME,
        score=score,
        confidence=confidence,
        timeframe="both",
        raw_data=raw,
    )
    _cache["result"] = result
    _cache["ts"] = time.time()
    return result
