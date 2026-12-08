"""
Short-Term Fund — multi-tier concurrent trading
Signal cycle and tier parameters are ADAPTIVE — learned from trade outcomes.

Default biases (short timeframes):
  • SCALP    — ~15-min hold, TP 0.5%, SL 0.3% (adaptive: 5m–2h)
  • INTRADAY — ~4h hold,   TP 3.0%, SL 1.5% (adaptive: 1h–12h)
  • SWING    — ~3-day hold, TP 8.0%, SL 4.0% (adaptive: 12h–7d)

Signal frequency: default 30min, adaptive range 5min–2h.
Position check: every 5 minutes (fast enough for scalps).

The bot can trade on 5-minute or 1-hour charts as it sees fit,
constrained only by risk guardrails (SL/TP, Kelly, consecutive loss
circuit breaker).
"""

import logging
from funds.base_fund import BaseFund
from funds.position_manager import PositionManager

logger = logging.getLogger(__name__)

SHORT_CHECK_INTERVAL_SEC   = 5 * 60    # 5 minutes — fast enough for scalps


class ShortTermFund(BaseFund):
    """
    Multi-tier short-term momentum/mean-reversion fund.

    Signal recalc: ADAPTIVE (default 30min, range 5min–2h).
    Position check (trailing SL + SL/TP): every 5 minutes.
    Max simultaneous positions: adaptive (default 5).
    """

    @property
    def fund_name(self) -> str:
        return "short"

    @property
    def signal_interval_seconds(self) -> int:
        """Adaptive signal interval — learned from trade outcomes."""
        try:
            from engine.adaptive_params import get_adaptive_manager
            return get_adaptive_manager().get_signal_interval("short")
        except Exception:
            return 30 * 60  # 30min default

    @property
    def position_check_interval_seconds(self) -> int:
        return SHORT_CHECK_INTERVAL_SEC

    def describe(self) -> str:
        interval = self.signal_interval_seconds
        try:
            from engine.adaptive_params import get_adaptive_manager
            mgr = get_adaptive_manager()
            params = mgr.get_params("short")
            tiers = params.tiers
            tier_desc = " · ".join(
                f"{t.upper()}({p.max_hold_minutes}m/{p.max_concurrent}c)"
                for t, p in tiers.items()
            )
            mode = "DEFAULT" if params.in_default_mode else "ADAPTIVE"
        except Exception:
            tier_desc = "SCALP · INTRADAY · SWING"
            mode = "DEFAULT"
        return (
            f"Short-Term Fund | Signal: {interval/60:.0f}min ({mode}) | "
            f"Check: 5min | Tiers: {tier_desc} | "
            f"Sizing: Half-Kelly | Max positions: adaptive"
        )
