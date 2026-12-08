"""
Weight Optimizer
Uses backtest prediction records to find indicator weight combinations that
maximize directional accuracy. Runs a grid search over the 4 available
indicators (technical, stock_market, qqq, sentiment_grok).

Optimization targets:
  - short fund: maximize 1-day accuracy (hourly/daily trading)
  - long  fund: maximize 7-day accuracy (weekly macro trading)

Output: updated strategy JSON files with new weights (originals preserved as .bak).
"""

import sys
import os
import json
import itertools
from dataclasses import dataclass
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.weights import load_strategy, normalize_weights, ALL_INDICATORS
from backtester.backtest_engine import PredictionRecord
from backtester.results_analyzer import classify_outcome, CORRECT_THRESHOLD_PCT

# Indicators available in backtest (have real historical data)
# derivatives: funding rate 600d (L/S + OI last 31d only)
# rangefinder: close-price proxy for liquidation range (600d)
AVAILABLE_INDICATORS = [
    "technical", "stock_market", "qqq", "sentiment_grok",
    "domestic_market", "derivatives", "rangefinder",
]

# Weight grid step (10% increments — coarse but fast with 4 indicators)
STEP = 0.10


@dataclass
class OptimizationResult:
    fund:          str
    target_window: str    # "1d" or "7d"
    best_weights:  dict
    best_accuracy: float
    baseline_accuracy: float
    improvement_pct: float
    n_combinations_tested: int
    asset:         str    # Which asset was optimized on
    best_lead_alpha: float = 0.0   # Optimal long-lead blend coefficient for short fund


# ── Grid generation ───────────────────────────────────────────────────────────

def generate_weight_grids(n_indicators: int, step: float = STEP) -> list[tuple]:
    """
    Generate all weight combinations for n_indicators that sum to 1.0.
    Uses step-sized increments. Returns list of weight tuples.
    """
    steps_per_dim = round(1.0 / step) + 1
    candidates = []
    raw_steps = [round(i * step, 4) for i in range(steps_per_dim)]

    for combo in itertools.product(raw_steps, repeat=n_indicators):
        total = sum(combo)
        if abs(total - 1.0) < 0.001:   # Allow tiny float rounding
            candidates.append(combo)

    return candidates


# ── Score a weight set ────────────────────────────────────────────────────────

def score_weights(
    records: list[PredictionRecord],
    weights: dict,
    asset: str,
    fund: str,
    window: str,       # "1d", "3d", "7d"
    lead_alpha: float = 0.0,
) -> Optional[float]:
    """
    Re-score predictions using new weights and return directional accuracy.
    Re-computes the composite score from each record's raw indicator scores,
    applies the new weights, and checks if the re-derived prediction was correct.

    lead_alpha: for short fund only — blend in the stored long-fund lead composite
        final_score = indicator_composite * (1 - lead_alpha) + lead_composite * lead_alpha
    """
    correct_attr = f"correct_{window}"
    pct_attr     = f"pct_change_{window}"

    subset = [r for r in records
              if r.asset == asset and r.fund == fund
              and getattr(r, correct_attr) is not None]

    if len(subset) < 10:
        return None

    n_correct  = 0
    n_decisive = 0

    for r in subset:
        # Re-compute composite score with new weights
        weighted_sum   = 0.0
        effective_sum  = 0.0

        for name, w in weights.items():
            details = r.indicator_scores.get(name, {})
            conf    = details.get("confidence", 0.0)

            # Reapply dampen_weight logic inline
            min_conf = 0.30
            if conf < min_conf:
                eff_w = 0.0
            else:
                scale = (conf - min_conf) / (1.0 - min_conf)
                eff_w = w * scale

            score = details.get("score", 0.5)
            weighted_sum  += score * eff_w
            effective_sum += eff_w

        if effective_sum < 0.01:
            indicator_composite = 0.5
        else:
            indicator_composite = max(0.0, min(1.0, weighted_sum / effective_sum))

        # Blend in the long-fund lead signal if alpha > 0
        if lead_alpha > 0 and hasattr(r, "lead_composite_score") and r.lead_composite_score > 0:
            new_score = max(0.0, min(1.0,
                indicator_composite * (1.0 - lead_alpha) + r.lead_composite_score * lead_alpha
            ))
        else:
            new_score = indicator_composite

        new_prediction = "UP" if new_score >= 0.5 else "DOWN"
        pct_chg        = getattr(r, pct_attr)
        outcome        = classify_outcome(new_prediction, pct_chg)

        if outcome == "correct":
            n_correct  += 1
            n_decisive += 1
        elif outcome == "wrong":
            n_decisive += 1
        # inconclusive: don't count

    if n_decisive == 0:
        return None

    return n_correct / n_decisive


# ── Optimize for one fund ─────────────────────────────────────────────────────

def optimize_fund(
    records: list[PredictionRecord],
    fund: str,
    asset: str = "SOL",
    verbose: bool = True,
) -> OptimizationResult:
    """
    Grid search for best indicator weights for a given fund.
    Short fund optimizes 1-day accuracy; long fund optimizes 7-day accuracy.
    """
    window = "1d" if fund == "short" else "7d"

    # Load current weights as baseline
    current_strategy = load_strategy(fund)
    current_weights  = {k: current_strategy["weights"].get(k, 0.0)
                        for k in AVAILABLE_INDICATORS}
    # Normalize current weights to sum to 1 across available indicators only
    cw_total = sum(current_weights.values())
    if cw_total > 0:
        current_weights_norm = {k: v / cw_total for k, v in current_weights.items()}
    else:
        current_weights_norm = {k: 0.25 for k in AVAILABLE_INDICATORS}

    baseline = score_weights(records, current_weights_norm, asset, fund, window)

    if verbose:
        print(f"\n  Optimizing {fund} fund ({asset}, {window} accuracy)")
        print(f"  Baseline accuracy: {baseline*100:.1f}%" if baseline else "  Baseline: N/A")

    # Grid search
    n = len(AVAILABLE_INDICATORS)
    grids = generate_weight_grids(n, step=STEP)

    # For short fund: also sweep lead_alpha (how much the long-fund 7-day outlook
    # biases short-fund predictions). Long fund predictions don't use a lead signal.
    lead_alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7] if fund == "short" else [0.0]
    n_combos    = len(grids) * len(lead_alphas)

    if verbose:
        print(f"  Testing {len(grids)} weight combinations × {len(lead_alphas)} lead-alpha values = {n_combos} total...")

    best_acc        = baseline or 0.0
    best_combo      = None
    best_lead_alpha = 0.0

    for alpha in lead_alphas:
        for combo in grids:
            weights = dict(zip(AVAILABLE_INDICATORS, combo))
            acc = score_weights(records, weights, asset, fund, window, lead_alpha=alpha)
            if acc is not None and acc > best_acc:
                best_acc        = acc
                best_combo      = weights
                best_lead_alpha = alpha

    if best_combo is None:
        best_combo      = current_weights_norm
        best_acc        = baseline or 0.0
        best_lead_alpha = 0.0

    improvement = (best_acc - (baseline or best_acc)) * 100

    if verbose:
        print(f"  Best accuracy:     {best_acc*100:.1f}%  "
              f"({'+' if improvement >= 0 else ''}{improvement:.1f}% vs baseline)")
        print(f"  Best weights:      {best_combo}")
        if fund == "short":
            print(f"  Best lead alpha:   {best_lead_alpha:.1f}  "
                  f"({'no lead' if best_lead_alpha == 0.0 else f'{best_lead_alpha:.0%} long-fund bias'})")

    return OptimizationResult(
        fund=fund,
        target_window=window,
        best_weights=best_combo,
        best_accuracy=round(best_acc, 4),
        baseline_accuracy=round(baseline, 4) if baseline else 0.0,
        improvement_pct=round(improvement, 2),
        n_combinations_tested=n_combos,
        asset=asset,
        best_lead_alpha=round(best_lead_alpha, 2),
    )


# ── Apply optimized weights ───────────────────────────────────────────────────

def apply_weights(result: OptimizationResult, dry_run: bool = False) -> str:
    """
    Merge optimized weights back into the strategy JSON file.
    Unavailable indicators (8 of 12) retain their original weights but are
    normalized relative to the new available-indicator weights.
    Saves a .bak backup of the original file first.
    """
    config_dir  = os.path.abspath(os.path.join(os.path.dirname(__file__), "../config"))
    config_path = os.path.join(config_dir, f"strategy_{result.fund}.json")

    with open(config_path) as f:
        strategy = json.load(f)

    # Build merged weight dict:
    # - Available indicators: use optimized weights (sum to 1.0 among themselves)
    # - Unavailable indicators: keep their original relative weights, but scale
    #   them proportionally so the full set sums to 1.0

    orig_weights = strategy.get("weights", {})

    # Sum of original weights for unavailable indicators
    unavail_names = [k for k in ALL_INDICATORS if k not in AVAILABLE_INDICATORS]
    unavail_sum   = sum(orig_weights.get(k, 0.0) for k in unavail_names)

    # Available indicators should occupy (1 - unavail_fraction) of total weight
    # Keep the same relative balance between available vs unavailable as original
    avail_orig_sum = sum(orig_weights.get(k, 0.0) for k in AVAILABLE_INDICATORS)
    total_orig     = avail_orig_sum + unavail_sum
    avail_fraction = avail_orig_sum / total_orig if total_orig > 0 else 0.50

    # Scale optimized weights by avail_fraction
    new_weights = {}
    for name in AVAILABLE_INDICATORS:
        new_weights[name] = round(result.best_weights.get(name, 0.0) * avail_fraction, 4)

    # Scale unavailable indicators proportionally
    for name in unavail_names:
        orig_w    = orig_weights.get(name, 0.0)
        scaled    = (orig_w / unavail_sum * (1.0 - avail_fraction)) if unavail_sum > 0 else 0.0
        new_weights[name] = round(scaled, 4)

    # Final normalize to ensure exact sum=1.0
    new_weights = normalize_weights(new_weights)

    if dry_run:
        print(f"\n  [DRY RUN] Would write new weights for {result.fund} fund:")
        for name, w in sorted(new_weights.items(), key=lambda x: -x[1]):
            old_w = orig_weights.get(name, 0.0)
            delta = w - old_w
            print(f"    {name:20s}: {w:.3f}  (was {old_w:.3f}, {'+' if delta>=0 else ''}{delta:.3f})")
        return config_path

    # Backup original
    bak_path = config_path.replace(".json", ".bak.json")
    with open(bak_path, "w") as f:
        json.dump(strategy, f, indent=2)

    # Write updated weights
    strategy["weights"] = new_weights
    if result.best_lead_alpha > 0:
        strategy["_lead_alpha"] = result.best_lead_alpha
    strategy["_optimization_meta"] = {
        "optimized_at":       __import__("datetime").datetime.utcnow().isoformat(),
        "optimized_for":      result.target_window,
        "on_asset":           result.asset,
        "accuracy_before":    result.baseline_accuracy,
        "accuracy_after":     result.best_accuracy,
        "improvement_pct":    result.improvement_pct,
        "n_tested":           result.n_combinations_tested,
        "lead_alpha":         result.best_lead_alpha,
    }

    with open(config_path, "w") as f:
        json.dump(strategy, f, indent=2)

    print(f"\n  Updated {config_path}")
    print(f"  Backup  {bak_path}")
    return config_path


# ── Run optimizer for both funds ──────────────────────────────────────────────

def run_optimizer(
    records: list[PredictionRecord],
    apply: bool = False,
    dry_run: bool = True,
    verbose: bool = True,
) -> dict[str, OptimizationResult]:
    """
    Optimize weights for both short and long funds.
    apply=True writes results to strategy JSON files.
    dry_run=True (default) prints what would change without writing.
    """
    results = {}

    for fund in ("short", "long"):
        result = optimize_fund(records, fund, asset="SOL", verbose=verbose)
        results[fund] = result

        if apply or dry_run:
            apply_weights(result, dry_run=dry_run)

    return results
