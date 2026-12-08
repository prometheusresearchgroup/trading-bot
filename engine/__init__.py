"""
Trading Bot Engine
Composite scoring → Signal generation → Trade decisions
"""

from .composite_score import CompositeResult, run_all_indicators
from .signal_generator import TradingSignal, generate_signal
from .weights import load_strategy, normalize_weights

__all__ = [
    "CompositeResult", "run_all_indicators",
    "TradingSignal", "generate_signal",
    "load_strategy", "normalize_weights",
]
