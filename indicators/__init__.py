"""
Indicator modules for the Claude Crypto Trading Bot.

Each module exposes a single async fetch() function that returns IndicatorResult.
"""

from .base import IndicatorResult, neutral_result, clamp

__all__ = ["IndicatorResult", "neutral_result", "clamp"]
