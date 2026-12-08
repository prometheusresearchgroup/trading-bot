"""
Weight configuration loader and validator.

Loads strategy JSON files, normalizes weights to sum to 1.0,
and validates all 12 indicators are accounted for.
Weights can be overridden at runtime for live tuning.
"""

import os
import json
import logging
from typing import Literal
from copy import deepcopy

logger = logging.getLogger(__name__)

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "../config")

# All valid indicator names — must match filenames in indicators/
ALL_INDICATORS = [
    "technical",
    "derivatives",
    "rangefinder",
    "sentiment_grok",
    "drift_liquidations",
    "exchange_flows",
    "whale_activity",
    "whale_money_flow",
    "stock_market",
    "qqq",
    "domestic_market",
    "geopolitical",
    "intl_relations",
    "intl_trade",
    "orderbook_imbalance",
    "volume_anomaly",
    "cia_intel",
    "manipulation_detector",
]

FundType = Literal["short", "long", "scalper", "longterm"]


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    """
    Ensure all 12 indicators are present and weights sum to exactly 1.0.
    Missing indicators are added with weight 0.0.
    Zero-sum weights return equal distribution.
    """
    # Fill missing indicators with 0
    full = {ind: weights.get(ind, 0.0) for ind in ALL_INDICATORS}

    total = sum(full.values())
    if total == 0.0:
        # All zero — distribute equally among non-zero intended indicators
        n = len([v for v in full.values() if v >= 0])
        equal = 1.0 / len(ALL_INDICATORS)
        return {k: equal for k in full}

    # Normalize
    return {k: v / total for k, v in full.items()}


def load_strategy(fund: FundType) -> dict:
    """
    Load strategy config from JSON file.
    Returns full strategy dict with normalized weights.
    """
    filename = f"strategy_{fund}.json"
    path = os.path.join(CONFIG_DIR, filename)

    if not os.path.exists(path):
        logger.error(f"Strategy file not found: {path}")
        raise FileNotFoundError(f"Missing strategy config: {path}")

    with open(path, "r") as f:
        strategy = json.load(f)

    # Normalize weights
    raw_weights = strategy.get("weights", {})
    strategy["weights"] = normalize_weights(raw_weights)

    logger.info(f"Loaded strategy '{fund}' — active indicators: "
                f"{[k for k, v in strategy['weights'].items() if v > 0]}")

    return strategy


def get_active_indicators(strategy: dict) -> list[str]:
    """Return indicators with non-zero weight for this strategy."""
    return [k for k, v in strategy["weights"].items() if v > 0.001]


def override_weight(strategy: dict, indicator: str, new_weight: float) -> dict:
    """
    Runtime weight override. Adjusts one indicator's weight and
    re-normalizes all others proportionally to preserve total = 1.0.
    Returns new strategy dict (does not mutate original).
    """
    if indicator not in ALL_INDICATORS:
        raise ValueError(f"Unknown indicator: {indicator}. Valid: {ALL_INDICATORS}")

    new_weight = max(0.0, min(1.0, new_weight))
    updated = deepcopy(strategy)
    updated["weights"][indicator] = new_weight
    updated["weights"] = normalize_weights(updated["weights"])
    return updated


def print_weight_table(strategy: dict, fund: FundType):
    """Pretty-print weight breakdown for logging/dashboard."""
    weights = strategy["weights"]
    print(f"\n{'─'*45}")
    print(f"  Strategy: {fund.upper()}-TERM FUND")
    print(f"{'─'*45}")
    for ind in ALL_INDICATORS:
        w = weights.get(ind, 0.0)
        bar = "█" * int(w * 30)
        print(f"  {ind:<22} {w:5.1%}  {bar}")
    print(f"{'─'*45}\n")
