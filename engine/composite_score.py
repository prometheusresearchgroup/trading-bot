"""
Composite Scorer
Runs all active indicators in parallel, applies fund-specific weights,
and produces a single CompositeResult with full breakdown.

Key behaviors:
  - Indicators run concurrently (asyncio.gather) — total fetch time = slowest single indicator
  - Low-confidence indicators have their weight dampened automatically
  - If an indicator errors/times out it returns a neutral 0.5 — no crash
  - Liquidation wall data is extracted from whale_activity and passed to signal generator
  - Per-indicator contribution is logged for transparency
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from indicators.base import IndicatorResult, neutral_result
from engine.weights import load_strategy, get_active_indicators, FundType

# Import all indicator fetch functions
from indicators import technical, derivatives, sentiment_grok, drift_liquidations
from indicators import exchange_flows, whale_activity, stock_market, qqq
from indicators import domestic_market, geopolitical, intl_relations, intl_trade
from indicators import rangefinder, orderbook_imbalance, volume_anomaly, cia_intel
from indicators import manipulation_detector, whale_money_flow

logger = logging.getLogger(__name__)


# ─── Result container ──────────────────────────────────────────────────────────

@dataclass
class IndicatorContribution:
    name: str
    raw_score: float
    weight: float
    confidence: float
    effective_weight: float        # Weight after confidence dampening
    weighted_contribution: float   # Actual score contribution
    signal_label: str
    error: Optional[str] = None


@dataclass
class CompositeResult:
    fund: str                                          # "short" or "long"
    composite_score: float                             # 0.0 → 1.0
    composite_confidence: float                        # 0.0 → 1.0
    signal_label: str                                  # STRONG_BULL, BULL, NEUTRAL, BEAR, STRONG_BEAR
    contributions: list[IndicatorContribution]         # Per-indicator breakdown
    liquidation_data: dict                             # Extracted from whale_activity
    strategy: dict                                     # Full strategy config used
    timestamp: datetime = field(default_factory=datetime.utcnow)
    fetch_duration_sec: float = 0.0
    indicators_available: int = 0
    indicators_total: int = 16
    # QM enrichment (parallel to classical scoring)
    qm_probability: float = 0.0          # Born rule probability
    qm_phase_coherence: float = 0.0      # How aligned all indicators are (0=mixed, 1=unanimous)
    qm_decoherence: float = 0.0          # Evidence weight (0=no data, →1=lots of data)
    qm_direction: str = "mixed"          # "confirming" (bullish) / "disconfirming" (bearish) / "mixed"

    def summary(self) -> str:
        lines = [
            f"\n{'═'*55}",
            f"  COMPOSITE SCORE  [{self.fund.upper()}-TERM FUND]",
            f"{'═'*55}",
            f"  Score:      {self.composite_score:.3f}  →  {self.signal_label}",
            f"  Confidence: {self.composite_confidence:.1%}",
            f"  QM:         P={self.qm_probability:.3f}  coherence={self.qm_phase_coherence:.2f}  {self.qm_direction}",
            f"  Indicators: {self.indicators_available}/{self.indicators_total} live",
            f"  Fetch time: {self.fetch_duration_sec:.1f}s",
            f"{'─'*55}",
            f"  {'INDICATOR':<24} {'SCORE':>6}  {'WEIGHT':>7}  {'CONTRIB':>7}",
            f"{'─'*55}",
        ]
        for c in sorted(self.contributions, key=lambda x: -x.effective_weight):
            if c.effective_weight < 0.001:
                continue
            flag = "⚠ " if c.error else "  "
            lines.append(
                f"  {flag}{c.name:<22} {c.raw_score:>6.3f}  "
                f"{c.effective_weight:>6.1%}  {c.weighted_contribution:>+7.4f}"
            )
        lines.append(f"{'═'*55}\n")
        return "\n".join(lines)


# ─── Indicator runner map ──────────────────────────────────────────────────────

async def _run_indicator(name: str) -> IndicatorResult:
    """Run a single indicator, catching all exceptions."""
    try:
        if name == "technical":
            return await technical.fetch()
        elif name == "derivatives":
            return await derivatives.fetch()
        elif name == "sentiment_grok":
            return await sentiment_grok.fetch()
        elif name == "drift_liquidations":
            return await drift_liquidations.fetch()
        elif name == "exchange_flows":
            return await exchange_flows.fetch()
        elif name == "whale_activity":
            return await whale_activity.fetch()
        elif name == "stock_market":
            return await stock_market.fetch()
        elif name == "qqq":
            return await qqq.fetch()
        elif name == "domestic_market":
            return await domestic_market.fetch()
        elif name == "geopolitical":
            return await geopolitical.fetch()
        elif name == "intl_relations":
            return await intl_relations.fetch()
        elif name == "intl_trade":
            return await intl_trade.fetch()
        elif name == "rangefinder":
            return await rangefinder.fetch()
        elif name == "orderbook_imbalance":
            return await orderbook_imbalance.fetch()
        elif name == "volume_anomaly":
            return await volume_anomaly.fetch()
        elif name == "cia_intel":
            return await cia_intel.fetch()
        elif name == "manipulation_detector":
            return await manipulation_detector.fetch()
        elif name == "whale_money_flow":
            return await whale_money_flow.fetch()
        else:
            return neutral_result(name, "both", f"Unknown indicator: {name}")
    except Exception as e:
        logger.error(f"Indicator '{name}' threw unhandled exception: {e}")
        return neutral_result(name, "both", f"Exception: {str(e)[:80]}")


# ─── Confidence dampening ──────────────────────────────────────────────────────

def dampen_weight(raw_weight: float, confidence: float,
                  min_confidence: float = 0.30) -> float:
    """
    Reduce the effective weight of low-confidence indicators.
    Below min_confidence threshold → weight drops to 0 (excluded).
    Between min_confidence and 1.0 → linearly scales from 0 to raw_weight.

    This prevents a failed API (confidence=0) from pulling the score toward 0.5
    with its full weight applied.
    """
    if confidence < min_confidence:
        return 0.0
    scale = (confidence - min_confidence) / (1.0 - min_confidence)
    return raw_weight * scale


# ─── Main composite runner ─────────────────────────────────────────────────────

async def run_all_indicators(fund: FundType = "short",
                              custom_strategy: dict = None) -> CompositeResult:
    """
    Run all indicators concurrently, apply weights, return CompositeResult.

    Args:
        fund: "short" or "long" — selects strategy config
        custom_strategy: Optional override strategy dict (from runtime weight changes)
    """
    strategy = custom_strategy or load_strategy(fund)
    weights = strategy["weights"]
    thresholds = strategy["signal_thresholds"]
    min_confidence = strategy["position_sizing"].get("min_confidence", 0.35)

    active = get_active_indicators(strategy)
    logger.info(f"Running {len(active)} active indicators for {fund}-term fund...")

    t_start = time.monotonic()

    # Run ALL indicators in parallel — inactive ones still run but get 0 weight
    # (Cheaper to run all than check; avoids startup delay for weight changes)
    all_names = list(weights.keys())
    tasks = [_run_indicator(name) for name in all_names]
    results: list[IndicatorResult] = await asyncio.gather(*tasks)

    fetch_duration = time.monotonic() - t_start

    # ─── Regime-aware weight adjustment ──────────────────────────────────────
    try:
        from engine.regime_detector import detect_regime, apply_regime_adjustments
        regime_result = await detect_regime()
        if regime_result.weight_adjustments:
            weights = apply_regime_adjustments(weights, regime_result.weight_adjustments)
            logger.info("Regime: %s — weights adjusted", regime_result.regime)
    except Exception as e:
        logger.debug("Regime detector unavailable (using base weights): %s", e)

    # ─── Adaptive learning weight adjustment ──────────────────────────────────
    regime_name = "unknown"
    try:
        regime_name = regime_result.regime if 'regime_result' in dir() else "unknown"
    except Exception:
        pass

    try:
        from engine.learning_tracker import get_tracker
        tracker = get_tracker()
        adapted = tracker.compute_adapted_weights(weights, regime_name)
        if adapted:
            logger.info("[Adaptive] Weights adapted for %s regime: %s",
                       regime_name,
                       {k: f"{weights.get(k,0):.3f}→{v:.3f}" for k, v in adapted.items()
                        if abs(weights.get(k, 0) - v) > 0.005})
            weights = adapted
    except Exception as e:
        logger.debug("Adaptive learning unavailable: %s", e)

    # ─── Weight and score each result ─────────────────────────────────────────
    contributions = []
    weighted_score_sum = 0.0
    effective_weight_sum = 0.0
    available_count = 0

    # Extract liquidation wall data from whale_activity result
    liquidation_data = {}
    for name, result in zip(all_names, results):
        if name == "whale_activity" and result.raw_data:
            liquidation_data = {
                k: v for k, v in result.raw_data.items()
                if "wall" in k or "liq" in k or "heatmap" in k or "price" in k
            }

    # ─── Live learner adjustments (hot-reloaded, no restart) ────
    try:
        from engine.live_learner import get_confidence_adjustment, get_weight_adjustment
        _has_learner = True
    except Exception:
        _has_learner = False

    for name, result in zip(all_names, results):
        raw_weight = weights.get(name, 0.0)

        # Apply live-learned WEIGHT adjustment (shifts allocation based on performance)
        if _has_learner:
            weight_mult = get_weight_adjustment(name)
            raw_weight *= weight_mult

        # Apply live-learned confidence adjustment (multiplier from memory lessons)
        adj_confidence = result.confidence
        if _has_learner:
            adj_confidence *= get_confidence_adjustment(name)
            adj_confidence = max(0.0, min(1.0, adj_confidence))

        # Dampen weight by confidence
        eff_weight = dampen_weight(raw_weight, adj_confidence, min_confidence)

        # Weighted contribution to composite score
        contribution = result.score * eff_weight

        weighted_score_sum += contribution
        effective_weight_sum += eff_weight

        if result.is_valid:
            available_count += 1

        contributions.append(IndicatorContribution(
            name=name,
            raw_score=result.score,
            weight=raw_weight,
            confidence=result.confidence,
            effective_weight=eff_weight,
            weighted_contribution=contribution,
            signal_label=result.signal_label,
            error=result.error,
        ))

    # ─── Final composite score ─────────────────────────────────────────────────
    if effective_weight_sum < 0.01:
        # No reliable data — return neutral
        logger.warning(f"All indicators low confidence for {fund} fund — returning neutral")
        composite_score = 0.5
        composite_confidence = 0.0
    else:
        composite_score = weighted_score_sum / effective_weight_sum
        # Composite confidence = weighted average of individual confidences
        conf_sum = sum(
            c.confidence * c.effective_weight
            for c in contributions if c.effective_weight > 0
        )
        composite_confidence = conf_sum / effective_weight_sum

    composite_score = max(0.0, min(1.0, composite_score))
    composite_confidence = max(0.0, min(1.0, composite_confidence))

    # ─── QM interference scoring (parallel enrichment) ────────────────────────
    qm_prob = 0.0
    qm_coherence = 0.0
    qm_decoherence = 0.0
    qm_dir = "mixed"
    try:
        import sys as _sys
        _pt = "/root/rhetroiluso/Wiggle Worm Media/Productivity Tools"
        if _pt not in _sys.path:
            _sys.path.insert(0, _pt)
        from memory.qm_probability import QMState

        qm = QMState(label=f"composite_{fund}")
        for c in contributions:
            if c.effective_weight < 0.001:
                continue
            # Map indicator score to QM phase:
            #   >0.6 = bullish (confirming), <0.4 = bearish (disconfirming), else ambiguous
            if c.raw_score > 0.6:
                ev_type = "confirming"
            elif c.raw_score < 0.4:
                ev_type = "disconfirming"
            else:
                ev_type = "ambiguous"
            qm.add_evidence(
                confidence=c.confidence,
                evidence_type=ev_type,
                source=c.name,
                weight=c.effective_weight,
            )

        if qm.amplitudes:
            qm_prob = qm.probability
            qm_coherence = qm.phase_coherence
            qm_decoherence = qm.decoherence
            qm_dir = qm.dominant_direction

            # Log when QM diverges significantly from classical
            if abs(qm_prob - composite_score) > 0.15:
                logger.info(
                    "[QM] Interference divergence: classical=%.3f qm=%.3f "
                    "coherence=%.2f direction=%s — %s",
                    composite_score, qm_prob, qm_coherence, qm_dir,
                    "indicators are fighting" if qm_coherence < 0.4
                    else "hidden amplification",
                )
    except Exception as e:
        logger.debug("QM scoring unavailable: %s", e)

    # ─── Signal label ──────────────────────────────────────────────────────────
    if composite_score >= thresholds["strong_buy"]:
        label = "STRONG_BULL"
    elif composite_score >= thresholds["buy"]:
        label = "BULL"
    elif composite_score >= thresholds["neutral_low"]:
        label = "NEUTRAL"
    elif composite_score >= thresholds["sell"]:
        label = "BEAR"
    else:
        label = "STRONG_BEAR"

    result = CompositeResult(
        fund=fund,
        composite_score=composite_score,
        composite_confidence=composite_confidence,
        signal_label=label,
        contributions=contributions,
        liquidation_data=liquidation_data,
        strategy=strategy,
        fetch_duration_sec=round(fetch_duration, 2),
        indicators_available=available_count,
        indicators_total=len(all_names),
        qm_probability=qm_prob,
        qm_phase_coherence=qm_coherence,
        qm_decoherence=qm_decoherence,
        qm_direction=qm_dir,
    )

    logger.info(result.summary())

    # Store signal snapshot in FAISS memory (fire-and-forget)
    try:
        from memory_bridge import store_composite
        store_composite(result)
    except Exception:
        pass

    # Publish raw indicator data as market context snapshot (fire-and-forget)
    try:
        from memory_bridge import publish_market_snapshot
        indicator_pairs = list(zip(all_names, results))
        publish_market_snapshot(fund, indicator_pairs)
    except Exception:
        pass

    # Enrich with hypothesis context (non-blocking, informational)
    try:
        from memory_bridge import get_hypothesis_context
        hyp_ctx = get_hypothesis_context(result)
        if hyp_ctx.get("warnings"):
            logger.warning(
                "[Hypothesis] Signal %s has %d conflicting active hypotheses: %s",
                label, len(hyp_ctx["warnings"]),
                "; ".join(w["prediction"] for w in hyp_ctx["warnings"]),
            )
        result.hypothesis_context = hyp_ctx
    except Exception:
        pass

    return result
