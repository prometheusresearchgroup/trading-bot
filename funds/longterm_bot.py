"""
Long-Term Directional Bot — S21 Polished Gem
5x base leverage (dynamic: 2-7x), 10.0% TP (trailing) / 5.0% SL, 4-hour signals.

S21 features: confidence leverage, regime leverage, asymmetric beta,
geometric sizing, vol scaling, offpeak sizing, choppy skip.
"""

import os
import logging
from datetime import datetime, timedelta
from typing import Optional

from funds.base_fund import BaseFund, fetch_sol_price
from funds.position_manager import PositionManager
from funds.paper_portfolio import PaperPortfolio
from funds.daily_risk_manager import DailyRiskManager
from engine.composite_score import run_all_indicators
from engine.signal_generator import generate_signal
from trading.position_executor import PositionExecutor

logger = logging.getLogger(__name__)

SOL_TX_FEE_RESERVE = float(os.getenv("SOL_TX_FEE_RESERVE", "0.10"))


class LongtermBot(BaseFund):
    """Longterm directional bot: S21 5x base (dynamic 2-7x), trailing TP, 4h signals."""

    def __init__(self, position_manager: PositionManager,
                 executor: PositionExecutor = None,
                 live_trader=None,
                 starting_capital: float = None,
                 live_executor: PositionExecutor = None,
                 live_paper: PaperPortfolio = None,
                 cell_manager=None):
        self._pm = position_manager
        self._executor = executor
        self._live_executor = live_executor
        self._live_paper = live_paper
        self._cell_manager = cell_manager
        self._starting_capital = starting_capital or float(
            os.getenv("LONGTERM_STARTING_CAPITAL", "200"))

        super().__init__(position_manager=position_manager, live_trader=live_trader)
        self.paper = PaperPortfolio(
            self.fund_name, position_manager, starting_capital=self._starting_capital)

        self._strategy = None
        self._daily_risk = DailyRiskManager()

        # Same-direction cooldown tracking
        self._last_loss_direction: str = None
        self._last_loss_time: datetime = None

        # Signal re-evaluation tracking (CHAMPION_NOTRAIL R11)
        self._reeval_exits: int = 0
        self._last_reeval_time: datetime = None

    @property
    def fund_name(self) -> str:
        return "longterm"

    @property
    def signal_interval_seconds(self) -> int:
        base = 14400
        if self._strategy:
            base = self._strategy.get("schedule", {}).get("signal_interval_sec", 14400)
        # Prometheus: adaptive interval — use cached volatility multiplier
        try:
            from funds.prometheus_modifiers import _adaptive_state
            prometheus_cfg = self._load_strategy().get("s21", {}).get("prometheus", {})
            adapt_cfg = prometheus_cfg.get("adaptive_interval", {})
            if adapt_cfg.get("enabled", False):
                mult = _adaptive_state.get("cached_mult", 1.0)
                return int(base * mult)
        except Exception:
            pass
        return base

    @property
    def position_check_interval_seconds(self) -> int:
        if self._strategy:
            return self._strategy.get("schedule", {}).get("position_check_sec", 1800)
        return 1800

    def _load_strategy(self):
        if self._strategy is None:
            from engine.weights import load_strategy
            self._strategy = load_strategy("longterm")
        return self._strategy

    # ─── Signal re-evaluation (CHAMPION_NOTRAIL R11) ───────────────────────────

    async def _check_signal_reeval(self, current_price: float, cfg: dict,
                                   events: dict) -> None:
        """Re-evaluate composite signal while position is open.

        If signal flips (BULL→BEAR or vice versa) or goes NEUTRAL, close early.
        Minimum hold time prevents whipsaw. Check interval prevents over-polling.
        """
        min_hold = timedelta(minutes=cfg.get("min_hold_minutes", 360))
        check_interval = cfg.get("check_interval_sec", 1800)

        # Rate-limit re-eval checks
        now = datetime.utcnow()
        if self._last_reeval_time and (now - self._last_reeval_time).total_seconds() < check_interval:
            return

        # Get open positions from paper executor
        open_positions = self._executor.pm.get_open_positions(fund="longterm")
        if not open_positions:
            return

        for pos in open_positions:
            # Check minimum hold time
            opened_at = pos.opened_at if isinstance(pos.opened_at, datetime) else datetime.fromisoformat(str(pos.opened_at))
            if now - opened_at < min_hold:
                continue

            # Run fresh composite scorer
            try:
                composite = await run_all_indicators(fund="longterm")
                signal = generate_signal(composite, current_price, direction_only=True)
            except Exception as e:
                logger.warning("[longterm] Re-eval signal failed: %s", e)
                continue

            self._last_reeval_time = now

            # Determine if signal flipped or went neutral
            entry_dir = pos.direction  # "long" or "short"
            signal_label = signal.signal_label
            signal_dir = signal.direction  # "long", "short", or "none"

            flipped = (
                (entry_dir == "long" and signal_dir == "short"
                 and signal_label in ("BEAR", "STRONG_BEAR"))
                or (entry_dir == "short" and signal_dir == "long"
                    and signal_label in ("BULL", "STRONG_BULL"))
            )
            neutral = signal_label == "NEUTRAL" or signal.action == "HOLD"

            close_reason = None
            if cfg.get("flip_close", True) and flipped:
                close_reason = "reeval_flip"
            elif cfg.get("neutral_close", True) and neutral:
                close_reason = "reeval_neutral"

            if close_reason:
                logger.info("[longterm] SIGNAL RE-EVAL: %s → closing %s position "
                            "(entry_dir=%s, new_signal=%s, held=%s)",
                            close_reason, pos.id[:8], entry_dir, signal_label,
                            str(now - opened_at).split('.')[0])

                # Close via paper executor
                close_events = await self._executor.close_position(pos.id, current_price, close_reason)
                if close_events:
                    events["position_events"].extend(
                        close_events if isinstance(close_events, list) else [close_events])

                # Close via live executor too
                if self._live_executor:
                    try:
                        live_close = await self._live_executor.close_position(
                            pos.id, current_price, close_reason)
                        if live_close:
                            events["position_events"].extend(
                                live_close if isinstance(live_close, list) else [live_close])
                    except Exception as e:
                        logger.error("[longterm] Live re-eval close failed: %s", e)

                self._reeval_exits += 1

    @property
    def reeval_exits(self) -> int:
        return self._reeval_exits

    # ─── Main tick ─────────────────────────────────────────────────────────────

    async def run_once(self) -> dict:
        """
        Longterm tick:
        1. Fetch SOL price
        2. Check active positions for SL/TP/trailing/timeout
        3. If slot open and signal interval elapsed → run scorer → open position
        """
        events = {
            "fund": self.fund_name,
            "timestamp": datetime.utcnow().isoformat(),
            "mode": self.mode,
            "price": None,
            "position_events": [],
            "signal": None,
            "action": None,
        }

        current_price = await fetch_sol_price()
        events["price"] = current_price

        if current_price is None:
            logger.warning("[longterm] Could not fetch SOL price — skipping tick")
            return events

        # Sync paper balance from cell manager aggregate
        if self._cell_manager:
            self.paper.virtual_balance = self._cell_manager.total_paper_balance

        # Step 1: Check active positions
        if self._cell_manager:
            position_events = await self._cell_manager.check_all_positions(current_price)
        else:
            position_events = await self._executor.check_positions(current_price)
            if self._live_executor:
                position_events.extend(await self._live_executor.check_positions(current_price))
        events["position_events"] = position_events

        # Record settled PnL into daily risk manager + track losses for cooldown
        for evt in position_events:
            if isinstance(evt, dict):
                pnl = evt.get("pnl_usd", 0)
                self._daily_risk.record_pnl(pnl, self.paper.virtual_balance)
                if pnl < 0:
                    loss_dir = evt.get("direction")
                    if loss_dir:
                        self._last_loss_direction = loss_dir
                        self._last_loss_time = datetime.utcnow()
                        logger.info("[longterm] Loss recorded: %s direction, cooldown started",
                                    loss_dir)

        # Step 1.5: Signal re-evaluation (CHAMPION_NOTRAIL — R11 biggest discovery)
        # If we have an open position, re-check the signal. Exit on flip or neutral.
        reeval_cfg = self._load_strategy().get("signal_reeval", {})
        if reeval_cfg.get("enabled", False) and self._executor.active_count() > 0:
            await self._check_signal_reeval(current_price, reeval_cfg, events)

        # Step 2: Should we generate a new signal?
        if not self._should_run_signal():
            return events

        # Step 3: Check concurrent position limit
        strategy = self._load_strategy()
        max_concurrent = strategy.get("risk", {}).get("max_concurrent_positions", 1)

        active = self._cell_manager.total_active_positions if self._cell_manager else self._executor.active_count()
        if active >= max_concurrent:
            logger.debug("[longterm] Max concurrent positions (%d) — skipping", max_concurrent)
            self._last_signal_time = datetime.utcnow()
            return events

        # Step 3.5: Setup scanner
        setup_result = None
        try:
            from funds.setup_scanner import scan_setups
            setup_result = await scan_setups()
            if setup_result.setups_detected:
                logger.warning("[longterm] Setup scanner: %s", setup_result.description)
        except Exception as e:
            logger.debug("[longterm] Setup scanner error (proceeding): %s", e)

        # Step 4: Run composite scorer
        logger.info("[longterm] Running composite scorer...")
        composite = await run_all_indicators(fund="longterm")
        self._last_composite = composite
        self._last_signal_time = datetime.utcnow()

        # Step 5: Generate signal (direction + label)
        signal = generate_signal(composite, current_price, direction_only=True)
        self._last_signal = signal
        events["signal"] = signal.signal_label

        if signal.action == "HOLD":
            # Prometheus: accumulation mode — micro-DCA in trending_down instead of going dark
            accum_opened = False
            try:
                from funds.prometheus_modifiers import compute_accumulation_mode
                prometheus_cfg = strategy.get("s21", {}).get("prometheus", {})
                accum_cfg = prometheus_cfg.get("accumulation_mode", {})
                from engine.regime_detector import detect_regime
                regime_accum = await detect_regime()
                accum = compute_accumulation_mode(
                    self.fund_name, regime_accum.regime, signal.signal_label,
                    composite.composite_score, accum_cfg)
                if accum.get("active"):
                    accum_label = f"ACCUM_{accum['direction'].upper()}"
                    events["signal"] = accum_label
                    events["action"] = accum["direction"].upper()
                    # Open micro-position directly — skip normal filters
                    risk = strategy.get("risk", {})
                    accum_leverage = max(1, risk.get("leverage", 5) // 2)  # Half leverage for DCA
                    accum_sl = risk.get("sl_pct", 5.0)
                    accum_tp = risk.get("tp_pct", 10.0)
                    available = self.paper.available_capital - SOL_TX_FEE_RESERVE
                    accum_capital = available * accum["capital_fraction"]
                    accum_capital = min(accum_capital, max(0, available))
                    if accum_capital >= 5.0:
                        pos = await self._executor.open_position(
                            direction=accum["direction"],
                            capital=accum_capital,
                            leverage=accum_leverage,
                            entry_price=current_price,
                            tp_pct=accum_tp,
                            sl_pct=accum_sl,
                            timeout_minutes=10080,  # 7 days
                            composite_score=composite.composite_score,
                            signal_label=accum_label,
                            composite_confidence=composite.composite_confidence,
                        )
                        if pos:
                            logger.info("[longterm|paper] Accumulation: %s $%.2f x%d (%s)",
                                        accum["direction"], accum_capital, accum_leverage,
                                        accum.get("reason", ""))
                            accum_opened = True
                    else:
                        logger.debug("[longterm] Accumulation: insufficient capital $%.2f", accum_capital)
            except Exception as e:
                logger.debug("[longterm] Accumulation mode error: %s", e)
            if not accum_opened:
                logger.info("[longterm] HOLD — no trade this tick")
            return events

        # Step 5.0: Log prediction (shadow mode — never blocks trading)
        _pred_logger = None
        try:
            from engine.prediction_logger import get_logger as _get_pred_logger
            _pred_logger = _get_pred_logger()
            _pred_logger.log_prediction(
                composite=composite, signal=signal, current_price=current_price,
                regime_result=None, passed_gates=True, gate_blocked_by="",
            )
        except Exception:
            pass

        # Helper: record blocked signal to Cortex (non-trade learning)
        def _record_block(gate_name: str, regime: str = "unknown"):
            try:
                from memory_bridge import record_blocked_signal
                record_blocked_signal(
                    fund="longterm", direction=signal.direction,
                    signal_label=signal.signal_label,
                    composite_score=composite.composite_score,
                    composite_confidence=composite.composite_confidence,
                    gate_blocked_by=gate_name, current_price=current_price,
                    contributions=composite.contributions, regime=regime,
                )
            except Exception:
                pass

        # Step 5.05: Prometheus signal compatibility voting
        try:
            from funds.prometheus_modifiers import check_signal_compatibility
            prometheus_cfg = strategy.get("s21", {}).get("prometheus", {})
            compat_cfg = prometheus_cfg.get("signal_compatibility", {})
            should_trade, compat_reason = check_signal_compatibility(
                composite.contributions, composite.composite_score, compat_cfg)
            if not should_trade:
                logger.info("[longterm] Signal compatibility blocked: %s", compat_reason)
                if _pred_logger:
                    try:
                        _pred_logger.update_last(passed_gates=False,
                                                  gate_blocked_by="signal_compatibility")
                    except Exception:
                        pass
                _record_block("signal_compatibility")
                return events
        except Exception as e:
            logger.debug("[longterm] Signal compatibility error (proceeding): %s", e)

        # Step 5.06: Prometheus inconclusive-as-transition tracking
        try:
            from funds.prometheus_modifiers import track_inconclusive
            prometheus_cfg = strategy.get("s21", {}).get("prometheus", {})
            inc_cfg = prometheus_cfg.get("inconclusive_transition", {})
            inc_result = track_inconclusive(signal.signal_label, inc_cfg)
            if inc_result.get("regime_cache_bust"):
                try:
                    from engine.regime_detector import _cache as _regime_cache
                    _regime_cache["result"] = None
                    _regime_cache["ts"] = 0
                    logger.info("[longterm] Inconclusive transition detected — regime cache busted")
                except Exception:
                    pass
        except Exception as e:
            logger.debug("[longterm] Inconclusive tracking error (proceeding): %s", e)

        # Step 5.1: Regime-adaptive signal filter
        try:
            from engine.regime_detector import detect_regime
            regime_for_filter = await detect_regime()
            regime_name = regime_for_filter.regime

            # Update prediction with regime context
            if _pred_logger:
                try:
                    recs = _pred_logger._load_recent(hours=1)
                    for r in reversed(recs):
                        if r["id"] == _pred_logger._last_prediction_id:
                            r["regime"] = regime_name
                            r["regime_confidence"] = round(regime_for_filter.confidence, 3)
                            break
                    _pred_logger._rewrite_recent(recs, hours=1)
                except Exception:
                    pass

            if regime_name == "trending_down":
                if signal.signal_label not in ("STRONG_BULL", "STRONG_BEAR"):
                    logger.info("[longterm] Regime signal filter: %s blocked in %s regime "
                                "(only STRONG signals allowed)",
                                signal.signal_label, regime_name)
                    if _pred_logger:
                        try:
                            _pred_logger.update_last(passed_gates=False, gate_blocked_by="regime_filter")
                        except Exception:
                            pass
                    _record_block("regime_filter", regime_name)
                    return events

                # Guard A: Raised threshold for STRONG signals in downtrend
                downtrend_threshold = strategy.get("signal_thresholds", {}).get(
                    "downtrend_strong_buy", 0.70)
                if composite.composite_score < downtrend_threshold:
                    logger.info("[longterm] Regime filter: STRONG %s score %.3f below downtrend "
                                "threshold %.2f — blocked",
                                signal.signal_label, composite.composite_score, downtrend_threshold)
                    if _pred_logger:
                        try:
                            _pred_logger.update_last(passed_gates=False,
                                                     gate_blocked_by="downtrend_threshold")
                        except Exception:
                            pass
                    _record_block("downtrend_threshold", regime_name)
                    return events

                # Guard B: Require multi-indicator confirmation in downtrend
                min_agreeing = strategy.get("signal_thresholds", {}).get(
                    "min_agreeing_indicators", 2)
                if signal.direction == "long":
                    agreeing = [c for c in composite.contributions
                                if c.raw_score > 0.60 and c.effective_weight > 0.05]
                else:
                    agreeing = [c for c in composite.contributions
                                if c.raw_score < 0.40 and c.effective_weight > 0.05]
                if len(agreeing) < min_agreeing:
                    names = [c.name for c in agreeing]
                    logger.info("[longterm] Regime filter: only %d/%d indicators agree "
                                "(%s) in %s — need %d+, blocked",
                                len(agreeing), min_agreeing, names, regime_name, min_agreeing)
                    if _pred_logger:
                        try:
                            _pred_logger.update_last(passed_gates=False,
                                                     gate_blocked_by="multi_indicator")
                        except Exception:
                            pass
                    _record_block("multi_indicator", regime_name)
                    return events
            elif regime_name == "choppy":
                regime_min_conf = 0.70
                if composite.composite_confidence < regime_min_conf:
                    logger.info("[longterm] Regime signal filter: confidence %.0f%% < %.0f%% "
                                "in choppy regime — skipping",
                                composite.composite_confidence * 100, regime_min_conf * 100)
                    if _pred_logger:
                        try:
                            _pred_logger.update_last(passed_gates=False, gate_blocked_by="regime_confidence")
                        except Exception:
                            pass
                    _record_block("regime_confidence", regime_name)
                    return events
        except Exception as e:
            logger.debug("[longterm] Regime signal filter error (proceeding): %s", e)

        # Step 5.15: Prometheus adaptive interval — update ATR cache for next tick
        try:
            prometheus_cfg = strategy.get("s21", {}).get("prometheus", {})
            adapt_cfg = prometheus_cfg.get("adaptive_interval", {})
            if adapt_cfg.get("enabled", False):
                from funds.volatility_gate import check_volatility_gate
                from funds.prometheus_modifiers import compute_adaptive_interval_mult
                _, vol_meta = await check_volatility_gate()
                atr = vol_meta.get("atr_pct")
                if atr is not None:
                    base_interval = strategy.get("schedule", {}).get("signal_interval_sec", 14400)
                    compute_adaptive_interval_mult(base_interval, adapt_cfg, atr_pct=atr)
        except Exception as e:
            logger.debug("[longterm] Adaptive interval update error: %s", e)

        # Step 5.2: Same-direction re-entry cooldown
        if self._last_loss_direction and self._last_loss_time:
            cooldown_hours = strategy.get("cooldown", {}).get("same_direction_hours", 8)
            elapsed_hours = (datetime.utcnow() - self._last_loss_time).total_seconds() / 3600
            if signal.direction == self._last_loss_direction and elapsed_hours < cooldown_hours:
                remaining = cooldown_hours - elapsed_hours
                logger.info("[longterm] Same-direction cooldown: %s blocked (%.1fh remaining "
                            "after %s loss)", signal.direction, remaining,
                            self._last_loss_direction)
                if _pred_logger:
                    try:
                        _pred_logger.update_last(passed_gates=False, gate_blocked_by="cooldown")
                    except Exception:
                        pass
                _record_block("cooldown")
                return events
            if elapsed_hours >= cooldown_hours:
                self._last_loss_direction = None
                self._last_loss_time = None

        # Step 5.5: Setup scanner gates
        if setup_result and setup_result.setups_detected:
            if signal.direction in setup_result.blocked_directions:
                logger.info("[longterm] Setup scanner blocked %s direction", signal.direction)
                if _pred_logger:
                    try:
                        _pred_logger.update_last(passed_gates=False, gate_blocked_by="setup_scanner")
                    except Exception:
                        pass
                _record_block("setup_scanner")
                return events
            if composite.composite_confidence < setup_result.confidence_threshold:
                logger.info("[longterm] Setup scanner raised confidence bar — skipping")
                if _pred_logger:
                    try:
                        _pred_logger.update_last(passed_gates=False, gate_blocked_by="setup_scanner_conf")
                    except Exception:
                        pass
                _record_block("setup_scanner_conf")
                return events

        # Step 5.6: Exhaustion gate — block entries after extended moves
        try:
            from funds.exhaustion_gate import check_exhaustion_gate
            exhaustion_cfg = strategy.get("exhaustion_gate", {})
            exh_ok, exh_meta = await check_exhaustion_gate(
                direction=signal.direction,
                current_price=current_price,
                threshold_12h_pct=exhaustion_cfg.get("threshold_12h_pct", 6.0),
                threshold_4h_pct=exhaustion_cfg.get("threshold_4h_pct", 4.0),
            )
            if not exh_ok:
                logger.info("[longterm] Exhaustion gate: %s — %s",
                            exh_meta.get("gate", "?"), exh_meta.get("reason", ""))
                if _pred_logger:
                    try:
                        _pred_logger.update_last(passed_gates=False, gate_blocked_by="exhaustion")
                    except Exception:
                        pass
                _record_block("exhaustion")
                return events
        except Exception as e:
            logger.debug("[longterm] Exhaustion gate error (proceeding): %s", e)

        # Step 5.7: Daily risk gate
        risk_ok, risk_reason = self._daily_risk.allow_entry(
            self.paper.virtual_balance,
            composite.composite_confidence,
            signal.signal_label,
        )
        if not risk_ok:
            logger.info("[longterm] Daily risk gate: %s — skipping", risk_reason)
            if _pred_logger:
                try:
                    _pred_logger.update_last(passed_gates=False, gate_blocked_by="daily_risk")
                except Exception:
                    pass
            _record_block("daily_risk")
            return events

        # Step 6: Position sizing
        risk = strategy.get("risk", {})
        leverage = risk.get("leverage", 5)
        tp_pct = risk.get("tp_pct", 10.0)
        sl_pct = risk.get("sl_pct", 5.0)
        base_timeout = 10080  # 7 days default

        # Dynamic timeout
        if signal.signal_label in ("STRONG_BULL", "STRONG_BEAR"):
            timeout_min = int(base_timeout * 1.5)
        elif signal.signal_label in ("BULL", "BEAR"):
            timeout_min = base_timeout
        else:
            timeout_min = int(base_timeout * 0.5)

        available = self.paper.available_capital - SOL_TX_FEE_RESERVE
        size_pct = signal.position_size_pct or 0.6
        capital = available * size_pct

        # Setup scanner reduction
        if setup_result and setup_result.position_size_mult < 1.0:
            capital *= setup_result.position_size_mult
            logger.info("[longterm] Setup scanner reduced capital to $%.2f", capital)

        # BTC confirmation boost
        if (setup_result and setup_result.btc_confirmation == "long"
                and signal.direction == "long"):
            capital *= 1.15
            logger.info("[longterm] BTC confirmation boost: +15%% → $%.2f", capital)

        # Regime transition warning
        regime_name = "unknown"
        try:
            from engine.regime_detector import detect_regime
            regime = await detect_regime()
            regime_name = regime.regime
            if regime.transition_warning:
                capital *= 0.50
                logger.warning("[longterm] Regime transition warning (%s) — reducing to 50%%",
                               regime.transition_type)
        except Exception:
            pass

        # Step 6.5: S21 Polished Gem modifiers
        s21_config = strategy.get("s21", {})
        if s21_config:
            try:
                from funds.s21_modifiers import apply_all_modifiers
                capital, leverage, tp_pct, sl_pct, should_skip, _range = await apply_all_modifiers(
                    capital=capital,
                    leverage=leverage,
                    tp_pct=tp_pct,
                    sl_pct=sl_pct,
                    direction=signal.direction,
                    signal_label=signal.signal_label,
                    regime_name=regime_name,
                    account_balance=self.paper.virtual_balance,
                    s21_config=s21_config,
                    contributions=composite.contributions,
                )
                if should_skip:
                    logger.info("[longterm] S21 modifier blocked entry (choppy skip)")
                    return events
            except Exception as e:
                logger.warning("[longterm] S21 modifiers error (proceeding with base): %s", e)

        # Cap at available
        capital = min(capital, max(0, available))

        # Step 6.1: Per-trade max loss cap — no single trade wipes the base capital
        max_loss_pct = risk.get("max_loss_per_trade_pct", 0.30)
        base_capital = float(os.getenv("LONGTERM_BASE_CAPITAL", "50"))
        max_loss_usd = base_capital * max_loss_pct
        max_size = max_loss_usd / (leverage * sl_pct / 100) if sl_pct > 0 else capital
        if capital > max_size:
            logger.info("[longterm] Max loss cap: $%.2f → $%.2f (max loss $%.2f at %dx/%s%% SL)",
                        capital, max_size, max_loss_usd, leverage, sl_pct)
            capital = max_size

        if capital < 5.0:
            logger.warning("[longterm] Insufficient capital ($%.2f) — skipping", capital)
            return events

        # Step 7: Open directional position
        events["action"] = signal.direction.upper()

        if self._cell_manager:
            # Cell division: dispatch to all cells with sizing function
            eff_pct = capital / max(available, 1.0)
            opened = await self._cell_manager.dispatch_signal(
                direction=signal.direction,
                current_price=current_price,
                leverage=leverage, tp_pct=tp_pct, sl_pct=sl_pct,
                timeout_minutes=timeout_min,
                composite_score=composite.composite_score,
                signal_label=signal.signal_label,
                composite_confidence=composite.composite_confidence,
                kelly_size_fn=lambda avail: min(
                    max(avail - SOL_TX_FEE_RESERVE, 0) * eff_pct, max_size),
            )
            if opened:
                logger.info("[longterm] Cell dispatch: %d positions across %d cells",
                            len(opened), len(self._cell_manager.cells))
        else:
            pos = await self._executor.open_position(
                direction=signal.direction,
                capital=capital,
                leverage=leverage,
                entry_price=current_price,
                tp_pct=tp_pct,
                sl_pct=sl_pct,
                timeout_minutes=timeout_min,
                composite_score=composite.composite_score,
                signal_label=signal.signal_label,
                composite_confidence=composite.composite_confidence,
            )

            if pos:
                logger.info("[longterm|paper] Opened %s position %s: $%.2f x%d",
                            signal.direction, pos.id, capital, leverage)

            # Step 8: Mirror on live executor (if configured)
            if self._live_executor and self._live_paper:
                live_available = self._live_paper.available_capital - SOL_TX_FEE_RESERVE
                live_size_pct = size_pct
                live_capital = live_available * live_size_pct

                if setup_result and setup_result.position_size_mult < 1.0:
                    live_capital *= setup_result.position_size_mult

                live_capital = min(live_capital, max(0, live_available))

                if live_capital >= 5.0:
                    live_pos = await self._live_executor.open_position(
                        direction=signal.direction,
                        capital=live_capital,
                        leverage=leverage,
                        entry_price=current_price,
                        tp_pct=tp_pct,
                        sl_pct=sl_pct,
                        timeout_minutes=timeout_min,
                        composite_score=composite.composite_score,
                        signal_label=signal.signal_label,
                        composite_confidence=composite.composite_confidence,
                    )
                    if live_pos:
                        logger.info("[longterm|live] Opened %s position %s: $%.2f x%d",
                                    signal.direction, live_pos.id, live_capital, leverage)
                else:
                    logger.debug("[longterm|live] Insufficient live capital ($%.2f)", live_capital)

        return events

    # ─── Capital injection from scalper profit cycle ─────────────────────────

    def receive_capital(self, amount_usd: float, source: str = "scalper_profit"):
        """Receive capital transfer from scalper bot's profit pull."""
        self.paper.virtual_balance += amount_usd
        logger.info("[longterm] Received $%.2f from %s (new balance: $%.2f)",
                    amount_usd, source, self.paper.virtual_balance)

    # ─── Status ──────────────────────────────────────────────────────────────

    def status(self) -> dict:
        base = super().status()
        base["executor_stats"] = self._executor.stats()
        if self._cell_manager:
            base["cell_division"] = self._cell_manager.status()
        return base
