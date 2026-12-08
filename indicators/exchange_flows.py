"""
Exchange Flows Indicator
Data source: GlassNode API (exchange net flows, reserves, SOPR)

Status: DISABLED — GlassNode API key not in use.
Returns neutral result. Re-enable by restoring API calls and setting GLASSNODE_API_KEY in .env.
"""

from .base import IndicatorResult, neutral_result


async def fetch(asset: str = "BTC") -> IndicatorResult:
    return neutral_result(
        "exchange_flows", "both",
        "Disabled — GLASSNODE_API_KEY not configured"
    )
