"""
Signal Generator
Converts a CompositeResult into a fully actionable TradingSignal.

Outputs per signal:
  - Action: BUY / SELL / HOLD / CLOSE_LONG / CLOSE_SHORT
  - Position size (% of $200 capital baseline)
  - Entry price guidance
  - Stop loss level (liquidation-wall-aware)
  - Take profit level(s)
  - Leverage recommendation (1x–5x)
  - Liquidation price at recommended leverage
  - Risk/reward ratio
  - Wall warnings: nearest liquidation walls and their distances
  - Trade validity window (how long signal stays valid)

Liquidation wall logic:
  The market hunts leveraged liquidation clusters. We use this in two ways:
    1. AVOID: Never place our stop loss AT a major wall (we'll get swept)
    2. TARGET: When a large wall is near, price will likely reach it — factor into TP
    3. PROTECT: Calculate our own liquidation price and ensure it clears walls
"""

import os
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional, Literal
from dotenv import load_dotenv

from engine.composite_score import CompositeResult

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

logger = logging.getLogger(__name__)

CAPITAL_BASELINE = float(os.getenv("CAPITAL_BASELINE_USD", "200"))

Action = Literal["BUY", "SELL", "HOLD", "CLOSE_LONG", "CLOSE_SHORT"]


# ─── Signal container ──────────────────────────────────────────────────────────

@dataclass
class LiquidationWallInfo:
    long_wall_price: Optional[float]        # Nearest long liq wall above price
    short_wall_price: Optional[float]       # Nearest short liq wall below price
    long_wall_distance_pct: Optional[float] # % above current price
    short_wall_distance_pct: Optional[float]# % below current price
    dominant_wall: Optional[str]            # "longs", "shorts", or "balanced"
    wall_score: float                       # From heatmap analysis (0.0–1.0)
    heatmap_available: bool

    def nearest_wall_distance(self, direction: str) -> Optional[float]:
        """Return distance to most relevant wall for our trade direction."""
        if direction == "long":
            return self.short_wall_distance_pct   # Short walls threaten our longs
        elif direction == "short":
            return self.long_wall_distance_pct    # Long walls threaten our shorts
        return None

    def wall_warning(self, direction: str, stop_loss_pct: float) -> Optional[str]:
        """Warn if stop loss lands near a liquidation wall."""
        if not self.heatmap_available:
            return None
        dist = self.nearest_wall_distance(direction)
        if dist is None:
            return None
        if abs(dist - stop_loss_pct) < 1.0:
            return (f"⚠ Stop loss ({stop_loss_pct:.1f}%) is within 1% of a "
                    f"major liquidation wall ({dist:.1f}% away). "
                    f"Recommend adjusting SL by ±1.5%.")
        return None


@dataclass
class TradingSignal:
    # Identity
    fund: str
    action: Action
    timestamp: datetime = field(default_factory=datetime.utcnow)

    # Score context
    composite_score: float = 0.5
    composite_confidence: float = 0.0
    signal_label: str = "NEUTRAL"

    # Position
    position_size_usd: float = 0.0
    position_size_pct: float = 0.0
    leverage: int = 1
    direction: str = "none"            # "long", "short", or "none"

    # Price levels
    entry_price: Optional[float] = None
    stop_loss_price: Optional[float] = None
    stop_loss_pct: Optional[float] = None
    take_profit_price: Optional[float] = None
    take_profit_pct: Optional[float] = None
    take_profit_2_price: Optional[float] = None  # Secondary TP (partial close)
    liquidation_price: Optional[float] = None    # Our position's liquidation level

    # Risk metrics
    risk_reward_ratio: Optional[float] = None
    max_loss_usd: Optional[float] = None
    max_gain_usd: Optional[float] = None

    # Wall awareness
    walls: Optional[LiquidationWallInfo] = None
    wall_warning: Optional[str] = None

    # Validity
    valid_until: Optional[datetime] = None
    reason: str = ""                   # Human-readable reasoning

    # Tier assignment (PositionTier instance; imported lazily to avoid circular deps)
    tier: Optional[object] = None

    # Full breakdown
    composite_result: Optional[CompositeResult] = None

    def __str__(self):
        lines = [
            f"\n{'═'*55}",
            f"  TRADING SIGNAL  [{self.fund.upper()}-TERM FUND]",
            f"{'═'*55}",
            f"  Action:     {self.action}  ({self.direction.upper()})",
            f"  Score:      {self.composite_score:.3f}  →  {self.signal_label}",
            f"  Confidence: {self.composite_confidence:.1%}",
            f"  Tier:       {self.tier.name.upper() if self.tier else 'N/A'}",
            f"  Leverage:   {self.leverage}x",
            f"  Position:   ${self.position_size_usd:.2f}  ({self.position_size_pct:.0%} of capital)",
        ]
        if self.entry_price:
            lines.append(f"  Entry:      ${self.entry_price:.4f}")
        if self.stop_loss_price:
            lines.append(f"  Stop Loss:  ${self.stop_loss_price:.4f}  ({self.stop_loss_pct:+.1f}%)")
        if self.take_profit_price:
            lines.append(f"  Take Profit:${self.take_profit_price:.4f}  ({self.take_profit_pct:+.1f}%)")
        if self.take_profit_2_price:
            lines.append(f"  TP2 (50%):  ${self.take_profit_2_price:.4f}")
        if self.liquidation_price:
            lines.append(f"  Liq. Price: ${self.liquidation_price:.4f}")
        if self.risk_reward_ratio:
            lines.append(f"  R:R Ratio:  1:{self.risk_reward_ratio:.1f}")
        if self.max_loss_usd:
            lines.append(f"  Max Loss:   ${self.max_loss_usd:.2f}")
        if self.max_gain_usd:
            lines.append(f"  Max Gain:   ${self.max_gain_usd:.2f}")
        if self.wall_warning:
            lines.append(f"\n  {self.wall_warning}")
        if self.walls and self.walls.heatmap_available:
            if self.walls.long_wall_price:
                lines.append(f"  Long Wall:  ${self.walls.long_wall_price:.4f}  "
                              f"({self.walls.long_wall_distance_pct:+.1f}%)")
            if self.walls.short_wall_price:
                lines.append(f"  Short Wall: ${self.walls.short_wall_price:.4f}  "
                              f"({-self.walls.short_wall_distance_pct:+.1f}%)")
        lines.append(f"\n  Reason: {self.reason}")
        if self.valid_until:
            lines.append(f"  Valid until: {self.valid_until.strftime('%Y-%m-%d %H:%M UTC')}")
        lines.append(f"{'═'*55}\n")
        return "\n".join(lines)


# ─── Helper functions ──────────────────────────────────────────────────────────

def calculate_liquidation_price(entry: float, leverage: int, direction: str,
                                 maintenance_margin: float = 0.05) -> float:
    """
    Estimate position liquidation price.
    maintenance_margin: fraction of position that triggers liquidation (default 5%).
    For long: liq = entry * (1 - 1/leverage + maintenance_margin)
    For short: liq = entry * (1 + 1/leverage - maintenance_margin)
    """
    if leverage <= 1:
        return 0.0 if direction == "long" else float("inf")

    if direction == "long":
        return entry * (1 - (1 / leverage) + maintenance_margin)
    else:
        return entry * (1 + (1 / leverage) - maintenance_margin)


def adjust_sl_for_walls(proposed_sl_pct: float, walls: LiquidationWallInfo,
                         direction: str, buffer_pct: float) -> tuple[float, Optional[str]]:
    """
    Check if our stop loss lands at a liquidation wall and adjust if so.
    Returns (adjusted_sl_pct, warning_message_or_None).
    """
    warning = None
    dist = walls.nearest_wall_distance(direction)
    if dist is None:
        return proposed_sl_pct, None

    # If SL is within buffer_pct of a wall, move SL past the wall
    if abs(proposed_sl_pct - dist) < buffer_pct:
        adjusted = dist + buffer_pct
        warning = (
            f"⚠ SL adjusted from {proposed_sl_pct:.1f}% to {adjusted:.1f}% — "
            f"original SL was within {buffer_pct:.1f}% of liquidation wall at {dist:.1f}%"
        )
        return adjusted, warning

    return proposed_sl_pct, None


def extract_wall_info(liquidation_data: dict) -> LiquidationWallInfo:
    return LiquidationWallInfo(
        long_wall_price=liquidation_data.get("nearest_long_wall"),
        short_wall_price=liquidation_data.get("nearest_short_wall"),
        long_wall_distance_pct=liquidation_data.get("long_wall_distance_pct"),
        short_wall_distance_pct=liquidation_data.get("short_wall_distance_pct"),
        dominant_wall=liquidation_data.get("dominant_wall"),
        wall_score=liquidation_data.get("wall_score", 0.5),
        heatmap_available=liquidation_data.get("heatmap_available", False),
    )


def fetch_current_price(liquidation_data: dict) -> Optional[float]:
    return liquidation_data.get("current_price") or liquidation_data.get("sol_price")


# ─── Core signal generator ─────────────────────────────────────────────────────

def generate_signal(composite: CompositeResult,
                    current_price: Optional[float] = None,
                    direction_only: bool = False) -> TradingSignal:
    """
    Convert a CompositeResult into a TradingSignal with full position parameters.

    current_price: Live price of asset (USD). If None, price levels are skipped.
    direction_only: When True, return signal with direction but skip position
                    sizing and tier assignment (caller handles sizing).
    """
    strategy = composite.strategy
    thresholds = strategy["signal_thresholds"]
    sizing = strategy["position_sizing"]
    risk = strategy["risk"]

    score = composite.composite_score
    confidence = composite.composite_confidence
    label = composite.signal_label
    fund = composite.fund

    # QM coherence check: when indicators deeply conflict, dampen confidence
    qm_coherence = getattr(composite, "qm_phase_coherence", 1.0)
    qm_dir = getattr(composite, "qm_direction", "mixed")
    qm_prob = getattr(composite, "qm_probability", 0.0)
    if qm_coherence < 0.30:
        # Indicators are fighting hard — reduce confidence by up to 15%
        coherence_penalty = (0.30 - qm_coherence) * 0.50  # max 0.15 at coherence=0
        confidence = max(0.0, confidence - coherence_penalty)
        logger.warning(
            "[QM] Low phase coherence %.2f — confidence dampened by %.1f%% to %.1f%%",
            qm_coherence, coherence_penalty * 100, confidence * 100,
        )

    # Extract wall data
    walls = extract_wall_info(composite.liquidation_data)

    # Use price from liquidation data if not supplied
    if current_price is None:
        current_price = fetch_current_price(composite.liquidation_data)

    # ─── Determine action and direction ───────────────────────────────────────
    min_conf = sizing["min_confidence"]

    if confidence < min_conf:
        return TradingSignal(
            fund=fund,
            action="HOLD",
            direction="none",
            composite_score=score,
            composite_confidence=confidence,
            signal_label=label,
            walls=walls,
            reason=f"Confidence {confidence:.1%} below threshold {min_conf:.0%} — holding",
            composite_result=composite,
        )

    if label == "STRONG_BULL":
        action, direction = "BUY", "long"
        size_pct = sizing["strong_buy_pct"]
    elif label == "BULL":
        action, direction = "BUY", "long"
        size_pct = sizing["buy_pct"]
    elif label == "STRONG_BEAR":
        action, direction = "SELL", "short"
        size_pct = sizing["strong_sell_pct"]
    elif label == "BEAR":
        action, direction = "SELL", "short"
        size_pct = sizing["sell_pct"]
    else:
        return TradingSignal(
            fund=fund,
            action="HOLD",
            direction="none",
            composite_score=score,
            composite_confidence=confidence,
            signal_label=label,
            walls=walls,
            reason="Score in neutral zone — no trade",
            composite_result=composite,
        )

    # ─── Direction-only mode: return signal without sizing/tier ──────────────
    if direction_only:
        top_contributors = sorted(
            [c for c in composite.contributions if c.effective_weight > 0.01],
            key=lambda x: -abs(x.raw_score - 0.5)
        )[:3]
        top_names = ", ".join(
            f"{c.name}({c.raw_score:.2f})" for c in top_contributors
        )
        reason = (
            f"Composite {score:.3f} → {label} | "
            f"Confidence {confidence:.1%} | "
            f"Top drivers: {top_names}"
        )
        signal = TradingSignal(
            fund=fund,
            action=action,
            direction=direction,
            composite_score=score,
            composite_confidence=confidence,
            signal_label=label,
            position_size_pct=size_pct,
            entry_price=current_price,
            walls=extract_wall_info(composite.liquidation_data),
            reason=reason,
            composite_result=composite,
        )
        logger.info(str(signal))
        return signal

    # ─── Position size ────────────────────────────────────────────────────────
    # Scale size by confidence (higher confidence = closer to full size_pct)
    conf_scale = min(1.0, confidence / 0.85)
    effective_size_pct = size_pct * conf_scale
    position_size_usd = round(CAPITAL_BASELINE * effective_size_pct, 2)

    # ─── Leverage ─────────────────────────────────────────────────────────────
    preferred_lev = risk["preferred_leverage"]
    max_lev = risk["max_leverage"]

    # Boost leverage slightly on STRONG signals with high confidence
    if label in ("STRONG_BULL", "STRONG_BEAR") and confidence >= 0.70:
        leverage = min(max_lev, preferred_lev + 1)
    else:
        leverage = preferred_lev

    # ─── Price levels ─────────────────────────────────────────────────────────
    sl_pct = risk["stop_loss_pct"]
    tp_pct = risk["take_profit_pct"]
    wall_buffer = risk["liq_wall_buffer_pct"]

    stop_loss_price = None
    take_profit_price = None
    take_profit_2_price = None
    liquidation_price_calc = None
    rr_ratio = None
    max_loss = None
    max_gain = None
    wall_warning_msg = None

    if current_price and current_price > 0:
        entry = current_price

        # Adjust SL for liquidation walls
        sl_pct_adjusted, wall_warning_msg = adjust_sl_for_walls(
            sl_pct, walls, direction, wall_buffer
        )

        if direction == "long":
            stop_loss_price = round(entry * (1 - sl_pct_adjusted / 100), 6)
            take_profit_price = round(entry * (1 + tp_pct / 100), 6)
            # Secondary TP at halfway — close 50% there, let rest run
            take_profit_2_price = round(entry * (1 + (tp_pct / 2) / 100), 6)
        else:  # short
            stop_loss_price = round(entry * (1 + sl_pct_adjusted / 100), 6)
            take_profit_price = round(entry * (1 - tp_pct / 100), 6)
            take_profit_2_price = round(entry * (1 - (tp_pct / 2) / 100), 6)

        # Our position's liquidation level
        if leverage > 1:
            liquidation_price_calc = round(
                calculate_liquidation_price(entry, leverage, direction), 6
            )

        # Risk/reward
        sl_dist = abs(entry - stop_loss_price)
        tp_dist = abs(take_profit_price - entry)
        if sl_dist > 0:
            rr_ratio = round(tp_dist / sl_dist, 2)

        # Dollar P&L
        max_loss = round(position_size_usd * leverage * (sl_pct_adjusted / 100), 2)
        max_gain = round(position_size_usd * leverage * (tp_pct / 100), 2)

    # ─── Tier assignment ──────────────────────────────────────────────────────
    # Local import to avoid circular: engine → funds/__init__ → paper_portfolio → engine
    from funds.position_tier import assign_tier as _assign_tier
    strong_buy_threshold = thresholds.get("strong_buy", 0.72)
    signal_tier = _assign_tier(confidence, score, strong_buy_threshold, fund=fund) if fund == "short" else None

    # ─── Trade validity window ─────────────────────────────────────────────────
    max_hrs = risk.get("max_trade_duration_hrs", 24)
    valid_until = datetime.utcnow() + timedelta(hours=max_hrs)

    # ─── Reason string ────────────────────────────────────────────────────────
    top_contributors = sorted(
        [c for c in composite.contributions if c.effective_weight > 0.01],
        key=lambda x: -abs(x.raw_score - 0.5)
    )[:3]
    top_names = ", ".join(
        f"{c.name}({c.raw_score:.2f})" for c in top_contributors
    )
    qm_note = ""
    if qm_coherence < 0.40:
        qm_note = f" | QM: incoherent({qm_coherence:.2f})"
    elif qm_coherence > 0.80:
        qm_note = f" | QM: strong consensus({qm_coherence:.2f})"

    reason = (
        f"Composite {score:.3f} → {label} | "
        f"Confidence {confidence:.1%} | "
        f"Top drivers: {top_names}{qm_note}"
    )

    signal = TradingSignal(
        fund=fund,
        action=action,
        direction=direction,
        composite_score=score,
        composite_confidence=confidence,
        signal_label=label,
        position_size_usd=position_size_usd,
        position_size_pct=effective_size_pct,
        leverage=leverage,
        entry_price=current_price,
        stop_loss_price=stop_loss_price,
        stop_loss_pct=(-sl_pct if direction == "long" else sl_pct) if stop_loss_price else None,
        take_profit_price=take_profit_price,
        take_profit_pct=(tp_pct if direction == "long" else -tp_pct) if take_profit_price else None,
        take_profit_2_price=take_profit_2_price,
        liquidation_price=liquidation_price_calc,
        risk_reward_ratio=rr_ratio,
        max_loss_usd=max_loss,
        max_gain_usd=max_gain,
        walls=walls,
        wall_warning=wall_warning_msg,
        valid_until=valid_until,
        reason=reason,
        tier=signal_tier,
        composite_result=composite,
    )

    logger.info(str(signal))
    return signal
