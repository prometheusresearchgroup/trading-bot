"""
Whale Activity + Liquidation Heatmap Indicator
Data sources: GlassNode (whale accumulation) + CoinGlass (liquidation heatmap)

Status: DISABLED — GlassNode and CoinGlass API keys not in use.
Returns neutral result. Re-enable by restoring API calls and setting keys in .env.
"""

from .base import IndicatorResult, neutral_result


async def fetch(asset: str = "BTC", sol_symbol: str = "SOL") -> IndicatorResult:
    return neutral_result(
        "whale_activity", "both",
        "Disabled — GlassNode and CoinGlass keys not configured"
    )
