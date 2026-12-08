"""
Base indicator interface for the Claude Crypto Trading Bot.
All indicators return a standardized IndicatorResult.

Score scale:
  0.0 = Maximum bearish
  0.5 = Neutral
  1.0 = Maximum bullish

Confidence scale:
  0.0 = No confidence (data unavailable or unreliable)
  1.0 = Full confidence
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class IndicatorResult:
    name: str
    score: float                        # 0.0 (bearish) → 1.0 (bullish)
    confidence: float                   # 0.0 → 1.0
    timeframe: str                      # "short", "long", or "both"
    timestamp: datetime = field(default_factory=datetime.utcnow)
    raw_data: dict = field(default_factory=dict)
    error: Optional[str] = None

    def __post_init__(self):
        self.score = max(0.0, min(1.0, self.score))
        self.confidence = max(0.0, min(1.0, self.confidence))

    @property
    def signal_label(self) -> str:
        if self.score >= 0.80:
            return "STRONG_BULL"
        elif self.score >= 0.65:
            return "BULL"
        elif self.score >= 0.45:
            return "NEUTRAL"
        elif self.score >= 0.25:
            return "BEAR"
        else:
            return "STRONG_BEAR"

    @property
    def is_valid(self) -> bool:
        return self.error is None and self.confidence > 0.0

    def __repr__(self):
        return (
            f"[{self.name}] {self.signal_label} | "
            f"score={self.score:.2f} confidence={self.confidence:.2f} | "
            f"timeframe={self.timeframe}"
        )


def neutral_result(name: str, timeframe: str, reason: str) -> IndicatorResult:
    """Return a neutral result when data is unavailable."""
    logger.warning(f"{name}: returning neutral — {reason}")
    return IndicatorResult(
        name=name,
        score=0.5,
        confidence=0.0,
        timeframe=timeframe,
        error=reason
    )


def clamp(value: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    return max(min_val, min(max_val, value))
