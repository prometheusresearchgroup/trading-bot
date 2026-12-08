"""
Scalper Bot — S21 Polished Gem Directional Momentum Trading
10x base leverage (dynamic: 5-15x), 4.0% TP (trailing) / 2.0% SL, 15-minute signals.

S21 features: confidence leverage, regime leverage, asymmetric beta,
geometric sizing, vol scaling, offpeak sizing, choppy skip.
"""

import os
import logging
from datetime import datetime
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


class ScalperBot(BaseFund):
    """Scalper directional bot: S21 10x base (dynamic 5-15x), trailing TP, 15-min signals."""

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
            os.getenv("SCALPER_STARTING_CAPITAL", "200"))

        super().__init__(position_manager=position_manager, live_trader=live_trader)
        self.paper = PaperPortfolio(
            self.fund_name, position_manager, starting_capital=self._starting_capital)

        self._strategy = None
        self._daily_risk = DailyRiskManager()

        # Same-direction cooldown tracking
        self._last_loss_direction: str = None
        self._last_loss_time: datetime = None

    @property
    def fund_name(self) -> str:
        return "scalper"

    @property
    def signal_interval_seconds(self) -> int:
        """Dynamic: 15 min during peak/late_US, 30 min off-peak."""
        from funds.session_filter import get_session, SESSION_PEAK, SESSION_LATE_US
        session = get_session()
        if session in (SESSION_PEAK, SESSION_LATE_US):
            return 900
        return 1800

    @property
    def position_check_interval_seconds(self) -> int:
        if self._strategy:
            return self._strategy.get("schedule", {}).get("position_check_sec", 60)
        return 60

    def _load_strategy(self):
        if self._strategy is None:
            from engine.weights import load_strategy
            self._strategy = load_strategy("scalper")
        return self._strategy

    # ─── Main tick ─────────────────────────────────────────────────────────────

    async def run_once(self) -> dict:
        """
        Scalper tick:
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
            logger.warning("[scalper] Could not fetch SOL price — skipping tick")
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
                # Track direction of losing trades for same-direction cooldown
                if pnl < 0:
                    loss_dir = evt.get("direction")
                    if loss_dir:
                        self._last_loss_direction = loss_dir
                        self._last_loss_time = datetime.utcnow()
                        logger.info("[scalper] Loss recorded: %s direction, cooldown started",
                                    loss_dir)

        # Step 2: Should we generate a new signal?
        if not self._should_run_signal():
            return events

        # Step 3: Check concurrent position limit
        strategy = self._load_strategy()
        max_concurrent = strategy.get("risk", {}).get("max_concurrent_positions", 1)

        active = self._cell_manager.total_active_positions if self._cell_manager else self._executor.active_count()
        if active >= max_concurrent:
            logger.debug("[scalper] Max concurrent positions (%d) — skipping", max_concurrent)
            self._last_signal_time = datetime.utcnow()
            return events

        # Step 4: Reduced hours check
        hour_utc = datetime.utcnow().hour
        peak_hours = strategy.get("peak_hours", {})
        reduced_hours = peak_hours.get("reduced_utc", list(range(0, 8)))
        if hour_utc in reduced_hours:
            logger.debug("[scalper] Reduced hours (UTC %d) — skipping signal", hour_utc)
            self._last_signal_time = datetime.utcnow()
            return events

        # Step 4.5: Daily circuit breaker
        if self._daily_risk._circuit_breaker:
            logger.debug("[scalper] Daily circuit breaker active — skipping")
            self._last_signal_time = datetime.utcnow()
            return events

        # Step 4.6: Volatility gate
        try:
            from funds.volatility_gate import check_volatility_gate
            vol_ok, vol_meta = await check_volatility_gate()
            if not vol_ok:
                logger.info("[scalper] Volatility gate: %s (ATR %.4f%%, ratio %.2f) — skipping",
                            vol_meta.get("gate", "?"), vol_meta.get("atr_pct", 0),
                            vol_meta.get("atr_ratio", 0))
                self._last_signal_time = datetime.utcnow()
                return events
        except Exception as e:
            logger.debug("[scalper] Volatility gate error (proceeding): %s", e)

        # Step 4.7: Setup scanner
        setup_result = None
        try:
            from funds.setup_scanner import scan_setups
            setup_result = await scan_setups()
            if setup_result.setups_detected:
                logger.warning("[scalper] Setup scanner: %s (size_mult=%.2f, conf=%.2f, blocked=%s)",
                               setup_result.description, setup_result.position_size_mult,
                               setup_result.confidence_threshold, setup_result.blocked_directions)
        except Exception as e:
            logger.debug("[scalper] Setup scanner error (proceeding): %s", e)

        # Step 4.8: Prometheus f² decoherence kill — scalper dormant in trending_down
        try:
            prometheus_cfg = strategy.get("s21", {}).get("prometheus", {})
            f2_cfg = prometheus_cfg.get("f2_decoherence_kill", {})
            if f2_cfg.get("enabled", False):
                from engine.regime_detector import detect_regime
                from funds.prometheus_modifiers import should_f2_kill_scalper
                regime_pre = await detect_regime()
                if should_f2_kill_scalper(self.fund_name, regime_pre.regime, f2_cfg):
                    self._last_signal_time = datetime.utcnow()
                    return events
        except Exception as e:
            logger.debug("[scalper] f² decoherence kill error (proceeding): %s", e)

        # Step 5: Run composite scorer
        logger.info("[scalper] Running composite scorer...")
        composite = await run_all_indicators(fund="scalper")
        self._last_composite = composite
        self._last_signal_time = datetime.utcnow()

        # Step 6: Generate signal (direction + label, sizing handled here)
        signal = generate_signal(composite, current_price, direction_only=True)
        self._last_signal = signal
        events["signal"] = signal.signal_label

        if signal.action == "HOLD":
            logger.info("[scalper] HOLD — no trade this tick")
            return events

        # Step 6.0: Log prediction (shadow mode — never blocks trading)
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
                    fund="scalper", direction=signal.direction,
                    signal_label=signal.signal_label,
                    composite_score=composite.composite_score,
                    composite_confidence=composite.composite_confidence,
                    gate_blocked_by=gate_name, current_price=current_price,
                    contributions=composite.contributions, regime=regime,
                )
            except Exception:
                pass

        # Step 6.05: Prometheus signal compatibility voting
        try:
            from funds.prometheus_modifiers import check_signal_compatibility
            prometheus_cfg = strategy.get("s21", {}).get("prometheus", {})
            compat_cfg = prometheus_cfg.get("signal_compatibility", {})
            should_trade, compat_reason = check_signal_compatibility(
                composite.contributions, composite.composite_score, compat_cfg)
            if not should_trade:
                logger.info("[scalper] Signal compatibility blocked: %s", compat_reason)
                if _pred_logger:
                    try:
                        _pred_logger.update_last(passed_gates=False,
                                                  gate_blocked_by="signal_compatibility")
                    except Exception:
                        pass
                _record_block("signal_compatibility")
                return events
        except Exception as e:
            logger.debug("[scalper] Signal compatibility error (proceeding): %s", e)

        # Step 6.06: Prometheus inconclusive-as-transition tracking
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
                    logger.info("[scalper] Inconclusive transition detected — regime cache busted")
                except Exception:
                    pass
        except Exception as e:
            logger.debug("[scalper] Inconclusive tracking error (proceeding): %s", e)

        # Step 6.1: Regime-adaptive signal filter
        # In trending_down, only STRONG signals pass. In choppy, raise confidence floor.
        try:
            from engine.regime_detector import detect_regime
            regime_for_filter = await detect_regime()
            regime_name = regime_for_filter.regime

            # Update prediction with regime context
            if _pred_logger:
                try:
                    _pred_logger.update_last(passed_gates=True, gate_blocked_by="")
                    # Patch regime into the last record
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
                    logger.info("[scalper] Regime signal filter: %s blocked in %s regime "
                                "(only STRONG signals allowed)",
                                signal.signal_label, regime_name)
                    if _pred_logger:
                        try:
                            _pred_logger.update_last(passed_gates=False, gate_blocked_by="regime_filter")
                        except Exception:
                            pass
                    _record_block("regime_filter", regime_name)
                    return events
            elif regime_name == "choppy":
                regime_min_conf = 0.65
                if composite.composite_confidence < regime_min_conf:
                    logger.info("[scalper] Regime signal filter: confidence %.0f%% < %.0f%% "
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
            logger.debug("[scalper] Regime signal filter error (proceeding): %s", e)

        # Step 6.2: Same-direction re-entry cooldown
        if self._last_loss_direction and self._last_loss_time:
            cooldown_hours = strategy.get("cooldown", {}).get("same_direction_hours", 4)
            elapsed_hours = (datetime.utcnow() - self._last_loss_time).total_seconds() / 3600
            if signal.direction == self._last_loss_direction and elapsed_hours < cooldown_hours:
                remaining = cooldown_hours - elapsed_hours
                logger.info("[scalper] Same-direction cooldown: %s blocked (%.1fh remaining "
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

        # Step 6.3: Setup scanner — block directions and raise confidence bar
        if setup_result and setup_result.setups_detected:
            if signal.direction in setup_result.blocked_directions:
                logger.info("[scalper] Setup scanner blocked %s direction (%s)",
                            signal.direction, setup_result.description)
                if _pred_logger:
                    try:
                        _pred_logger.update_last(passed_gates=False, gate_blocked_by="setup_scanner")
                    except Exception:
                        pass
                _record_block("setup_scanner")
                return events
            if composite.composite_confidence < setup_result.confidence_threshold:
                logger.info("[scalper] Setup scanner raised confidence bar to %.0f%% "
                            "(current %.0f%%) — skipping",
                            setup_result.confidence_threshold * 100,
                            composite.composite_confidence * 100)
                if _pred_logger:
                    try:
                        _pred_logger.update_last(passed_gates=False, gate_blocked_by="setup_scanner_conf")
                    except Exception:
                        pass
                _record_block("setup_scanner_conf")
                return events

        # Step 6.4: Exhaustion gate — block entries after extended moves
        try:
            from funds.exhaustion_gate import check_exhaustion_gate
            exhaustion_cfg = strategy.get("exhaustion_gate", {})
            exh_ok, exh_meta = await check_exhaustion_gate(
                direction=signal.direction,
                current_price=current_price,
                threshold_12h_pct=exhaustion_cfg.get("threshold_12h_pct", 4.0),
                threshold_4h_pct=exhaustion_cfg.get("threshold_4h_pct", 2.5),
            )
            if not exh_ok:
                logger.info("[scalper] Exhaustion gate: %s — %s",
                            exh_meta.get("gate", "?"), exh_meta.get("reason", ""))
                if _pred_logger:
                    try:
                        _pred_logger.update_last(passed_gates=False, gate_blocked_by="exhaustion")
                    except Exception:
                        pass
                _record_block("exhaustion")
                return events
        except Exception as e:
            logger.debug("[scalper] Exhaustion gate error (proceeding): %s", e)

        # Step 6.5: Daily risk gate
        risk_ok, risk_reason = self._daily_risk.allow_entry(
            self.paper.virtual_balance,
            composite.composite_confidence,
            signal.signal_label,
        )
        if not risk_ok:
            logger.info("[scalper] Daily risk gate: %s — skipping", risk_reason)
            if _pred_logger:
                try:
                    _pred_logger.update_last(passed_gates=False, gate_blocked_by="daily_risk")
                except Exception:
                    pass
            _record_block("daily_risk")
            return events

        # Step 6.6: ML direction gate (DISABLED — model val_acc=51.87%, blocking all trades)
        # TODO: Re-enable after retraining with more data or better features
        # try:
        #     from engine.ml_gate import check_ml_gate
        #     ml_ok, ml_meta = await check_ml_gate(signal.direction)
        #     if not ml_ok:
        #         logger.info("[scalper] ML gate blocked: composite=%s but ML p_up=%.3f — skipping",
        #                     signal.direction, ml_meta.get("p_up", 0))
        #         return events
        # except Exception as e:
        #     logger.debug("[scalper] ML gate error (proceeding): %s", e)

        # Step 7: Position sizing — use full capital pool (not split into legs)
        risk = strategy.get("risk", {})
        leverage = risk.get("leverage", 10)
        tp_pct = risk.get("tp_pct", 4.0)
        sl_pct = risk.get("sl_pct", 2.0)
        schedule = strategy.get("schedule", {})
        timeout_min = schedule.get("timeout_base_minutes",
                                   schedule.get("signal_interval_sec", 900) * 48 // 60)  # 18h from config, fallback 12h

        # Dynamic timeout: strong signals get more time
        if signal.signal_label in ("STRONG_BULL", "STRONG_BEAR"):
            timeout_min = int(timeout_min * 1.5)
        elif signal.signal_label not in ("BULL", "BEAR"):
            timeout_min = int(timeout_min * 0.5)

        available = self.paper.available_capital - SOL_TX_FEE_RESERVE
        size_pct = signal.position_size_pct or 0.5
        capital = available * size_pct

        # Apply setup scanner position size reduction
        if setup_result and setup_result.position_size_mult < 1.0:
            capital *= setup_result.position_size_mult
            logger.info("[scalper] Setup scanner reduced capital to $%.2f (%.0f%%)",
                        capital, setup_result.position_size_mult * 100)

        # BTC confirmation boost
        if (setup_result and setup_result.btc_confirmation == "long"
                and signal.direction == "long"):
            capital *= 1.15
            logger.info("[scalper] BTC confirmation boost: +15%% → $%.2f", capital)

        # Regime transition warning
        regime_name = "unknown"
        try:
            from engine.regime_detector import detect_regime
            regime = await detect_regime()
            regime_name = regime.regime
            if regime.transition_warning:
                capital *= 0.50
                logger.warning("[scalper] Regime transition warning (%s) — reducing to 50%%",
                               regime.transition_type)
        except Exception:
            pass

        # Step 7.5: S21 Polished Gem modifiers
        s21_config = strategy.get("s21", {})
        range_result: dict = {}
        if s21_config:
            try:
                # Fetch rangefinder raw data for range mode (cached, no extra API call)
                rangefinder_data = None
                if regime_name == "choppy" and s21_config.get("range_mode", {}).get("enabled"):
                    try:
                        from indicators.rangefinder import fetch as rf_fetch
                        rf_result = await rf_fetch()
                        rangefinder_data = rf_result.raw_data
                    except Exception as e:
                        logger.debug("[scalper] Rangefinder fetch for range mode: %s", e)

                from funds.s21_modifiers import apply_all_modifiers
                capital, leverage, tp_pct, sl_pct, should_skip, range_result = await apply_all_modifiers(
                    capital=capital,
                    leverage=leverage,
                    tp_pct=tp_pct,
                    sl_pct=sl_pct,
                    direction=signal.direction,
                    signal_label=signal.signal_label,
                    regime_name=regime_name,
                    account_balance=self.paper.virtual_balance,
                    s21_config=s21_config,
                    rangefinder_data=rangefinder_data,
                    contributions=composite.contributions,
                )
                if should_skip:
                    if range_result.get("should_skip"):
                        logger.info("[scalper] Range mode: mid-range — skipping")
                    else:
                        logger.info("[scalper] S21 modifier blocked entry (choppy skip)")
                    return events

                # Range mode: override direction and use price-based TP/SL
                if range_result.get("active"):
                    signal_direction = range_result["direction"]
                    logger.info("[scalper] RANGE MODE ACTIVE: %s", range_result.get("entry_info", ""))
                else:
                    signal_direction = signal.direction
            except Exception as e:
                logger.warning("[scalper] S21 modifiers error (proceeding with base): %s", e)
                signal_direction = signal.direction
        else:
            signal_direction = signal.direction

        # Cap at available
        capital = min(capital, max(0, available))

        # Step 7.1: Per-trade max loss cap — no single trade wipes the base capital
        max_loss_pct = risk.get("max_loss_per_trade_pct", 0.30)
        base_capital = float(os.getenv("SCALPER_BASE_CAPITAL", "50"))
        max_loss_usd = base_capital * max_loss_pct
        max_size = max_loss_usd / (leverage * sl_pct / 100) if sl_pct > 0 else capital
        if capital > max_size:
            logger.info("[scalper] Max loss cap: $%.2f → $%.2f (max loss $%.2f at %dx/%s%% SL)",
                        capital, max_size, max_loss_usd, leverage, sl_pct)
            capital = max_size

        if capital < 5.0:
            logger.warning("[scalper] Insufficient capital ($%.2f) — skipping", capital)
            return events

        # Step 8: Open directional position
        # Range mode may override direction and timeout
        if range_result.get("active"):
            range_timeout = s21_config.get("range_mode", {}).get("timeout_minutes", 720)
            timeout_min = range_timeout
            signal_label_for_pos = f"RANGE_{signal_direction.upper()}"
        else:
            signal_label_for_pos = signal.signal_label

        events["action"] = signal_direction.upper()

        if self._cell_manager:
            # Cell division: dispatch to all cells with sizing function
            eff_pct = capital / max(available, 1.0)
            opened = await self._cell_manager.dispatch_signal(
                direction=signal_direction,
                current_price=current_price,
                leverage=leverage, tp_pct=tp_pct, sl_pct=sl_pct,
                timeout_minutes=timeout_min,
                composite_score=composite.composite_score,
                signal_label=signal_label_for_pos,
                composite_confidence=composite.composite_confidence,
                kelly_size_fn=lambda avail: min(
                    max(avail - SOL_TX_FEE_RESERVE, 0) * eff_pct, max_size),
            )
            if opened:
                logger.info("[scalper] Cell dispatch: %d positions across %d cells",
                            len(opened), len(self._cell_manager.cells))
        else:
            pos = await self._executor.open_position(
                direction=signal_direction,
                capital=capital,
                leverage=leverage,
                entry_price=current_price,
                tp_pct=tp_pct,
                sl_pct=sl_pct,
                timeout_minutes=timeout_min,
                composite_score=composite.composite_score,
                signal_label=signal_label_for_pos,
                composite_confidence=composite.composite_confidence,
            )

            if pos:
                logger.info("[scalper|paper] Opened %s position %s: $%.2f x%d",
                            signal.direction, pos.id, capital, leverage)

            # Step 9: Mirror on live executor (if configured)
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
                        logger.info("[scalper|live] Opened %s position %s: $%.2f x%d",
                                    signal.direction, live_pos.id, live_capital, leverage)
                else:
                    logger.debug("[scalper|live] Insufficient live capital ($%.2f)", live_capital)

        return events

    # ─── Status ──────────────────────────────────────────────────────────────

    def status(self) -> dict:
        base = super().status()
        base["executor_stats"] = self._executor.stats()
        base["daily_risk"] = self._daily_risk.status()
        if self._cell_manager:
            base["cell_division"] = self._cell_manager.status()
        return base
