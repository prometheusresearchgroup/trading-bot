"""
Backtest Engine
Day-by-day replay from start_date to end_date.
For each day and each asset (SOL, BTC), computes indicator scores from cached
historical data, composes a weighted signal, and forces a binary UP/DOWN call.

The bot never sees actual prices during prediction — it only sees indicator
scores (0.0-1.0). Price data is used AFTER prediction to measure accuracy.

Output: list of PredictionRecord (one per day per asset per fund)
"""

import sys
import os
import json
from dataclasses import dataclass, field, asdict
from datetime import date, timedelta
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indicators.base import IndicatorResult, neutral_result
from engine.weights import load_strategy, ALL_INDICATORS
from engine.composite_score import dampen_weight

from backtester.historical_indicators import compute_all_historical
from backtester.data_cache import load_all, build_close_map

# ── Config ────────────────────────────────────────────────────────────────────

CONFIDENCE_THRESHOLD = 0.50   # Below = "guess", above = "confident call"
LEAD_ALPHA           = 0.40   # How much the long-fund 7-day outlook biases short-fund predictions
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class PredictionRecord:
    date:                  str          # ISO date string
    asset:                 str          # "SOL" or "BTC"
    fund:                  str          # "short" or "long"
    composite_score:       float
    composite_confidence:  float
    is_guess:              bool         # confidence < CONFIDENCE_THRESHOLD
    prediction:            str          # "UP" or "DOWN" (always forced)
    indicator_scores:      dict         # {name: {"score": float, "confidence": float, "eff_weight": float}}

    # Long-fund 7-day lead signal blended into short-fund predictions
    # Stored separately so the optimizer can re-test different lead_alpha values
    lead_composite_score: float = 0.0   # Long fund composite for this day (0 if not short fund)
    lead_alpha_used:      float = 0.0   # Alpha value used when blending (0 = no lead)

    # Filled in by results_analyzer
    actual_price:     float = 0.0
    pct_change_1d:    float = 0.0      # % change from this day's close to next day's close
    pct_change_3d:    float = 0.0
    pct_change_7d:    float = 0.0
    correct_1d:       Optional[str] = None   # "correct" | "wrong" | "inconclusive"
    correct_3d:       Optional[str] = None
    correct_7d:       Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


# ── Composite score computation ────────────────────────────────────────────────

def compose_score(
    indicator_results: dict[str, IndicatorResult],
    strategy: dict,
    fund: str,
) -> tuple[float, float, dict]:
    """
    Compute weighted composite score from indicator results.
    Mirrors the logic in engine/composite_score.py but synchronous.

    Returns: (composite_score, composite_confidence, per_indicator_details_dict)
    """
    weights = strategy.get("weights", {})
    indicator_details = {}

    weighted_score_sum  = 0.0
    effective_weight_sum = 0.0
    conf_weighted_sum   = 0.0

    for name in ALL_INDICATORS:
        result = indicator_results.get(name)
        if result is None:
            continue

        raw_weight    = weights.get(name, 0.0)
        eff_weight    = dampen_weight(raw_weight, result.confidence, min_confidence=0.30)

        weighted_score_sum   += result.score * eff_weight
        effective_weight_sum += eff_weight
        conf_weighted_sum    += result.confidence * eff_weight

        indicator_details[name] = {
            "score":       round(result.score, 4),
            "confidence":  round(result.confidence, 4),
            "raw_weight":  round(raw_weight, 4),
            "eff_weight":  round(eff_weight, 4),
            "contribution": round(result.score * eff_weight, 4),
        }

    if effective_weight_sum < 0.01:
        return 0.5, 0.0, indicator_details

    composite_score      = max(0.0, min(1.0, weighted_score_sum / effective_weight_sum))
    composite_confidence = max(0.0, min(1.0, conf_weighted_sum / effective_weight_sum))

    return composite_score, composite_confidence, indicator_details


# ── Day prediction ─────────────────────────────────────────────────────────────

def predict_day(
    target_date: date,
    asset: str,
    fund: str,
    strategy: dict,
    cache: dict,
    lead_strategy: Optional[dict] = None,
    lead_alpha: float = 0.0,
) -> Optional[PredictionRecord]:
    """
    Generate a prediction for a single day, asset, and fund.

    If lead_strategy is provided (for the short fund), the long fund's composite
    score is computed from the same indicators and blended in as a 7-day lead signal:
        final_score = short_score * (1 - lead_alpha) + long_score * lead_alpha

    The long composite is stored in lead_composite_score so the optimizer can
    re-test different alpha values without re-running the full replay.

    Returns None if insufficient data.
    """
    # Compute historical indicator scores (no price access) — shared for both composites
    indicator_results = compute_all_historical(target_date, asset, cache)

    # Short-fund composite
    composite_score, composite_confidence, details = compose_score(
        indicator_results, strategy, fund
    )

    # Long-fund 7-day lead blend (short fund only)
    lead_composite = 0.0
    alpha_used     = 0.0
    if lead_strategy is not None and fund == "short" and lead_alpha > 0:
        lead_score, _, _ = compose_score(indicator_results, lead_strategy, "long")
        lead_composite   = lead_score
        alpha_used       = lead_alpha
        composite_score  = max(0.0, min(1.0,
            composite_score * (1.0 - lead_alpha) + lead_composite * lead_alpha
        ))

    # Force binary prediction — always UP or DOWN, never hold
    prediction = "UP" if composite_score >= 0.50 else "DOWN"
    is_guess   = composite_confidence < CONFIDENCE_THRESHOLD

    return PredictionRecord(
        date=target_date.isoformat(),
        asset=asset,
        fund=fund,
        composite_score=round(composite_score, 4),
        composite_confidence=round(composite_confidence, 4),
        is_guess=is_guess,
        prediction=prediction,
        indicator_scores=details,
        lead_composite_score=round(lead_composite, 4),
        lead_alpha_used=round(alpha_used, 2),
    )


# ── Main backtest loop ─────────────────────────────────────────────────────────

def run_backtest(
    start_date: date,
    end_date: date,
    assets: list[str] = None,
    funds: list[str] = None,
    cache: dict = None,
    verbose: bool = True,
) -> list[PredictionRecord]:
    """
    Run the full backtest across all dates, assets, and funds.

    Parameters:
        start_date: First prediction date
        end_date:   Last prediction date (predictions need 7 days after for outcome)
        assets:     List of ["SOL", "BTC"] (default both)
        funds:      List of ["short", "long"] (default both)
        cache:      Pre-loaded data cache dict (loaded if None)

    Returns:
        List of PredictionRecord with composite scores and predictions filled in.
        (Actual price outcomes added by results_analyzer separately.)
    """
    if assets is None:
        assets = ["SOL", "BTC"]
    if funds is None:
        funds = ["short", "long"]

    if cache is None:
        if verbose:
            print("Loading data cache...")
        cache = load_all()

    # Load strategies
    strategies = {fund: load_strategy(fund) for fund in funds}

    # Use long fund as a 7-day lead signal for short fund predictions
    # Requires both funds to be in the run; lead_alpha set by LEAD_ALPHA constant
    long_strategy_for_lead = strategies.get("long") if "long" in strategies else None

    # Generate all trading dates in range
    all_dates = []
    d = start_date
    while d <= end_date:
        all_dates.append(d)
        d += timedelta(days=1)

    total = len(all_dates) * len(assets) * len(funds)
    done  = 0
    records: list[PredictionRecord] = []

    if verbose:
        print(f"\nRunning backtest: {start_date} → {end_date}")
        print(f"  {len(all_dates)} days × {len(assets)} assets × {len(funds)} funds = {total} predictions")
        if long_strategy_for_lead and "short" in funds:
            print(f"  Lead signal: long fund 7-day outlook blended at {LEAD_ALPHA:.0%} into short fund\n")
        else:
            print()

    for target_date in all_dates:
        for asset in assets:
            for fund in funds:
                try:
                    record = predict_day(
                        target_date,
                        asset,
                        fund,
                        strategies[fund],
                        cache,
                        lead_strategy=long_strategy_for_lead if fund == "short" else None,
                        lead_alpha=LEAD_ALPHA if fund == "short" else 0.0,
                    )
                    if record:
                        records.append(record)
                except Exception as e:
                    if verbose:
                        print(f"  [warn] {target_date} {asset}/{fund}: {e}")

                done += 1
                if verbose and done % 100 == 0:
                    pct = done / total * 100
                    print(f"  Progress: {done}/{total} ({pct:.0f}%) — last: {target_date} {asset}/{fund}")

    if verbose:
        print(f"\nBacktest complete: {len(records)} predictions generated")

    return records


# ── Persistence ───────────────────────────────────────────────────────────────

def save_predictions(records: list[PredictionRecord], path: str = None) -> str:
    """Save prediction records to JSON file."""
    if path is None:
        path = os.path.join(RESULTS_DIR, "predictions.json")
    data = [r.to_dict() for r in records]
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Predictions saved to {path} ({len(data)} records)")
    return path


def load_predictions(path: str = None) -> list[PredictionRecord]:
    """Load prediction records from JSON file."""
    if path is None:
        path = os.path.join(RESULTS_DIR, "predictions.json")
    with open(path) as f:
        data = json.load(f)
    records = []
    for d in data:
        r = PredictionRecord(**d)
        records.append(r)
    return records
