"""
Session Filter — Time-of-Day Kelly Multiplier
==============================================
Based on 90-day Binance validation (2026-02-23, peak_times_test.py).

Validated findings:
  • 14-16 UTC    → +60% above avg volume (peak centre)
  • 13-17 UTC    → peak window overall  (+60% avg volume)
  • 19-21 UTC    → secondary US close spike (+13% vs avg, SOL only)
  • 02-07 UTC    → deep lull (–50% below peak)
  • Saturday     → SOL dead day (–34% vol vs weekday; 5m backtest: worst TP rate 6.7%)
  • Sunday       → –20% vs weekday avg

Applies to SCALP tier only.
INTRADAY and SWING hold through multiple sessions — no session filter.

Multiplier table:
  SESSION_PEAK        (13-17 UTC Mon-Fri)     → 1.00  (full Kelly)
  SESSION_LATE_US     (19-21 UTC Mon-Fri)     → 0.80
  SESSION_OFFPEAK     (other hours, Mon-Fri)  → 0.60
  SESSION_SATURDAY                            → 0.25  (reduced from 0.50 — 5m backtest: 6.7% TP, -57% PnL)
  SESSION_SUNDAY                              → 0.60
  SESSION_DEAD_ZONE   (02-07 UTC any day)     → 0.00  (skip scalp)
"""

from datetime import datetime, timezone

# Session labels
SESSION_PEAK      = "PEAK"        # 13-17 UTC weekday
SESSION_LATE_US   = "LATE_US"     # 19-21 UTC weekday
SESSION_DEAD_ZONE = "DEAD_ZONE"   # 02-07 UTC — no new scalps
SESSION_SATURDAY  = "SATURDAY"
SESSION_SUNDAY    = "SUNDAY"
SESSION_OFFPEAK   = "OFFPEAK"     # everything else

KELLY_MULTIPLIERS: dict[str, float] = {
    SESSION_PEAK:      1.00,
    SESSION_LATE_US:   0.80,
    SESSION_OFFPEAK:   0.60,
    SESSION_SATURDAY:  0.25,
    SESSION_SUNDAY:    0.60,
    SESSION_DEAD_ZONE: 0.00,   # hard skip
}


def get_session(dt: datetime | None = None) -> str:
    """Return the current market session label."""
    if dt is None:
        dt = datetime.now(timezone.utc)
    hour    = dt.hour
    weekday = dt.weekday()   # 0=Mon … 6=Sun

    # Dead zone overrides everything — worst fill quality regardless of day
    if 2 <= hour < 8:
        return SESSION_DEAD_ZONE

    if weekday == 5:
        return SESSION_SATURDAY
    if weekday == 6:
        return SESSION_SUNDAY

    # Weekday session windows
    if 13 <= hour < 17:
        return SESSION_PEAK
    if 19 <= hour < 21:
        return SESSION_LATE_US

    return SESSION_OFFPEAK


def scalp_kelly_multiplier(dt: datetime | None = None) -> float:
    """
    Kelly multiplier for a new SCALP entry at the given UTC time.
    Returns 0.0 to skip the trade, 0.5-1.0 to scale it.
    """
    return KELLY_MULTIPLIERS[get_session(dt)]


def scalp_allowed(dt: datetime | None = None) -> bool:
    """True if a new scalp entry is permitted right now."""
    return scalp_kelly_multiplier(dt) > 0.0
