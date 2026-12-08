"""
Historical Replay Engine — True Paper Trading on Real Data
==========================================================
Runs the ACTUAL indicator pipeline against historical 5-min candle data.
No assumed accuracy — the bot's indicators make real predictions, and we
measure actual P&L. This is the closest to "paper trading on last year's
data, hyper sped up."

Available indicators (7 of 14):
  - technical (RSI, MACD, Bollinger, SMA, volume) — from OHLC
  - derivatives (funding rate, L/S ratio, OI) — from Binance cache
  - rangefinder (14-day high/low + BTC correlation) — from OHLC
  - sentiment_grok (Fear & Greed index) — from CFGI.io cache
  - stock_market (SPY, VIX, GLD) — from yfinance cache
  - qqq (QQQ MA, ROC, rel strength) — from yfinance cache
  - domestic_market (ETF money flow) — from yfinance cache

Missing indicators return neutral (zero weight after dampening):
  - orderbook_imbalance, geopolitical, intl_relations, etc.

Run:
  cd "/root/rhetroiluso/Market App/trading_bot"
  venv/bin/python -u -m backtester.historical_replay
"""

import os
import sys
import json
import math
import statistics
from datetime import datetime, date, timezone, timedelta
from dataclasses import dataclass, field, asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indicators.base import IndicatorResult, neutral_result, clamp
from backtester.data_cache import load_all
from backtester.historical_indicators import compute_all_historical

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Strategy parameters (from optimizer + live bot config) ───────────────────

STARTING_CAPITAL = 200.0
MAX_NOTIONAL_USD = 500_000
BASE_SLIPPAGE_BPS = 1.0
SOL_DAILY_VOLUME = 3_000_000_000
FUNDING_RATE_8H = 0.0001

# Session definitions (match live bot)
def get_session(hour: int, weekday: int) -> str:
    if 2 <= hour < 8:
        return "DEAD_ZONE"
    if weekday == 5:
        return "SATURDAY"
    if weekday == 6:
        return "SUNDAY"
    if 13 <= hour < 17:
        return "PEAK"
    if 19 <= hour < 21:
        return "LATE_US"
    return "OFFPEAK"

KELLY_MULT = {
    "PEAK": 1.00, "LATE_US": 0.80, "OFFPEAK": 0.60,
    "SATURDAY": 0.25, "SUNDAY": 0.60, "DEAD_ZONE": 0.00,
}


def calc_slippage(notional: float) -> float:
    market_impact = notional / SOL_DAILY_VOLUME
    return BASE_SLIPPAGE_BPS / 10000 + 0.5 * math.sqrt(market_impact)


# ── Composite scoring (mirrors engine/composite_score.py) ────────────────────

def dampen_weight(raw_weight: float, confidence: float, min_confidence: float = 0.30) -> float:
    """Zero weight if confidence below threshold."""
    if confidence < min_confidence:
        return 0.0
    return raw_weight * confidence


def compute_composite(indicator_results: dict, strategy: dict, fund: str) -> dict:
    """
    Compute composite score from indicator results using strategy weights.
    Returns dict with score, confidence, signal_label, contributions.
    """
    weights = strategy.get("weights", {})
    weighted_sum = 0.0
    conf_sum = 0.0
    total_weight = 0.0
    contributions = []

    for name, result in indicator_results.items():
        raw_w = weights.get(name, 0.0)
        if raw_w <= 0:
            continue
        eff_w = dampen_weight(raw_w, result.confidence)
        contribution = result.score * eff_w
        weighted_sum += contribution
        conf_sum += result.confidence * eff_w
        total_weight += eff_w
        contributions.append({
            "name": name,
            "score": round(result.score, 4),
            "confidence": round(result.confidence, 4),
            "weight": raw_w,
            "effective_weight": round(eff_w, 4),
            "contribution": round(contribution, 4),
        })

    if total_weight < 0.01:
        return {"score": 0.5, "confidence": 0.0, "signal_label": "NEUTRAL",
                "contributions": contributions}

    composite = clamp(weighted_sum / total_weight)
    confidence = clamp(conf_sum / total_weight)

    # Signal label thresholds (from strategy)
    thresholds = strategy.get("signal_thresholds", {})
    strong_buy = thresholds.get("strong_buy", 0.72)
    buy = thresholds.get("buy", 0.60)
    neutral_low = thresholds.get("neutral_low", 0.42)
    sell = thresholds.get("sell", 0.30)
    strong_sell = thresholds.get("strong_sell", 0.20)

    if composite >= strong_buy:
        label = "STRONG_BULL"
    elif composite >= buy:
        label = "BULL"
    elif composite >= neutral_low:
        label = "NEUTRAL"
    elif composite >= sell:
        label = "BEAR"
    elif composite >= strong_sell:
        label = "STRONG_BEAR"
    else:
        label = "STRONG_BEAR"

    return {
        "score": round(composite, 4),
        "confidence": round(confidence, 4),
        "signal_label": label,
        "contributions": sorted(contributions, key=lambda c: c["contribution"], reverse=True),
    }


def signal_direction(composite: dict) -> str:
    """Convert composite to trade direction. NEUTRAL = no trade."""
    label = composite["signal_label"]
    if label in ("STRONG_BULL", "BULL"):
        return "long"
    elif label in ("STRONG_BEAR", "BEAR"):
        return "short"
    return "none"


# ── Trade tracking ───────────────────────────────────────────────────────────

@dataclass
class Trade:
    trade_id: int
    entry_idx: int
    entry_price: float
    entry_date: str
    direction: str
    capital: float
    notional: float
    leverage: int
    tp_pct: float
    sl_pct: float
    signal_label: str
    composite_score: float
    confidence: float
    # Filled on close:
    exit_idx: int = 0
    exit_price: float = 0.0
    exit_date: str = ""
    exit_reason: str = ""
    pnl_usd: float = 0.0
    pnl_pct: float = 0.0
    fees: float = 0.0
    slippage: float = 0.0
    funding: float = 0.0


# ── Main replay engine ──────────────────────────────────────────────────────

@dataclass
class ReplayConfig:
    """Configuration for a single replay run."""
    name: str
    leverage: int = 20
    tp_pct: float = 1.0
    sl_pct: float = 0.7
    fee_rate: float = 0.0002  # maker
    timeout_candles: int = 14  # ~70 min at 5-min candles
    position_size: float = 0.10  # 10% of capital per trade
    strategy_file: str = "scalper"


def run_replay(candles: list[dict], daily_cache: dict, config: ReplayConfig) -> dict:
    """
    Run one historical replay using REAL indicators.

    Flow for each signal check:
    1. Determine current date from candle timestamp
    2. Compute all 7 historical indicators for that date
    3. Build composite score using strategy weights
    4. If directional signal (not NEUTRAL) → enter trade
    5. Track TP/SL/timeout on subsequent candles
    6. Record P&L
    """
    # Load strategy
    strategy_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "config", f"strategy_{config.strategy_file}.json"
    )
    with open(strategy_path) as f:
        strategy = json.load(f)

    n = len(candles)
    capital = STARTING_CAPITAL
    peak_capital = capital
    max_drawdown = 0.0
    trades: list[Trade] = []
    trade_id = 0
    equity_curve = []

    # Daily tracking
    current_day = ""
    daily_pnl = 0.0
    daily_circuit_breaker = False
    signals_generated = 0
    correct_predictions = 0

    in_trade = False
    current_trade = None
    last_signal_idx = -6  # allow first signal quickly
    last_indicator_date = ""
    cached_composite = None

    # Precompute candle metadata
    print(f"  [{config.name}] Pre-computing candle metadata...")
    candle_dates = []
    candle_sessions = []
    for c in candles:
        dt = datetime.fromtimestamp(c["ts"] / 1000, tz=timezone.utc)
        candle_dates.append(dt)
        candle_sessions.append(get_session(dt.hour, dt.weekday()))

    # Vol gate precompute
    vol_blocked = [False] * n
    for i in range(288, n):
        price = candles[i]["c"]
        if price <= 0:
            vol_blocked[i] = True
            continue
        trs = []
        for j in range(i - 288, i):
            h = candles[j + 1]["h"]
            l = candles[j + 1]["l"]
            pc = candles[j]["c"]
            tr = max(h - l, abs(h - pc), abs(l - pc))
            trs.append(tr)
        atr_short = sum(trs[-12:]) / 12
        atr_long = sum(trs) / 288
        atr_pct = atr_short / price * 100
        if atr_pct < 0.15 or (atr_short / atr_long if atr_long > 0 else 1) > 2.5:
            vol_blocked[i] = True

    print(f"  [{config.name}] Starting replay: {n:,} candles, ${capital:.0f} capital, "
          f"{config.leverage}x leverage, TP {config.tp_pct}%/SL {config.sl_pct}%")

    for idx in range(288, n):
        candle = candles[idx]
        dt = candle_dates[idx]
        session = candle_sessions[idx]
        kelly = KELLY_MULT.get(session, 0)
        day_str = dt.strftime("%Y-%m-%d")

        # Daily reset
        if day_str != current_day:
            current_day = day_str
            daily_pnl = 0.0
            daily_circuit_breaker = False

        # Record equity every hour
        if idx % 12 == 0:
            equity_curve.append({"idx": idx, "capital": round(capital, 2),
                                 "date": dt.isoformat()})

        # ── Check active trade ───────────────────────────────────────────
        if in_trade and current_trade:
            elapsed = idx - current_trade.entry_idx
            entry_price = current_trade.entry_price
            high = candle["h"]
            low = candle["l"]
            close_price = candle["c"]

            if current_trade.direction == "long":
                up_move = (high - entry_price) / entry_price * 100
                down_move = (entry_price - low) / entry_price * 100
            else:
                up_move = (entry_price - low) / entry_price * 100
                down_move = (high - entry_price) / entry_price * 100

            tp_hit = up_move >= config.tp_pct
            sl_hit = down_move >= config.sl_pct
            timeout = elapsed >= config.timeout_candles

            # Conservative: SL wins on same candle
            if tp_hit and sl_hit:
                tp_hit = False

            if tp_hit or sl_hit or timeout:
                notional = current_trade.notional
                fee = notional * config.fee_rate * 2
                slip = calc_slippage(notional) * notional * 2
                funding_periods = elapsed / 96
                funding = notional * FUNDING_RATE_8H * funding_periods

                if tp_hit:
                    raw_pnl = config.tp_pct / 100 * config.leverage * current_trade.capital
                    reason = "TP"
                    exit_price = entry_price * (1 + config.tp_pct / 100) if current_trade.direction == "long" \
                        else entry_price * (1 - config.tp_pct / 100)
                elif sl_hit:
                    raw_pnl = -config.sl_pct / 100 * config.leverage * current_trade.capital
                    reason = "SL"
                    exit_price = entry_price * (1 - config.sl_pct / 100) if current_trade.direction == "long" \
                        else entry_price * (1 + config.sl_pct / 100)
                else:
                    if current_trade.direction == "long":
                        move = (close_price - entry_price) / entry_price
                    else:
                        move = (entry_price - close_price) / entry_price
                    raw_pnl = move * config.leverage * current_trade.capital
                    reason = "TIMEOUT"
                    exit_price = close_price

                net_pnl = raw_pnl - fee - funding - slip

                # Determine if prediction was correct
                if current_trade.direction == "long":
                    actual_up = close_price > entry_price
                else:
                    actual_up = close_price < entry_price
                if actual_up:
                    correct_predictions += 1

                current_trade.exit_idx = idx
                current_trade.exit_price = round(exit_price, 4)
                current_trade.exit_date = dt.isoformat()
                current_trade.exit_reason = reason
                current_trade.pnl_usd = round(net_pnl, 4)
                current_trade.pnl_pct = round(net_pnl / current_trade.capital * 100, 2) if current_trade.capital > 0 else 0
                current_trade.fees = round(fee, 4)
                current_trade.slippage = round(slip, 4)
                current_trade.funding = round(funding, 4)
                trades.append(current_trade)

                capital += net_pnl
                daily_pnl += net_pnl
                in_trade = False
                current_trade = None

                # Drawdown
                if capital > peak_capital:
                    peak_capital = capital
                dd = (peak_capital - capital) / peak_capital * 100 if peak_capital > 0 else 0
                max_drawdown = max(max_drawdown, dd)

                # Daily risk
                from funds.daily_risk_manager import DailyRiskManager
                loss_limit_pct = 0.20  # simple
                for threshold, limit in [(500, 0.20), (2000, 0.12), (5000, 0.08), (float("inf"), 0.05)]:
                    if capital < threshold:
                        loss_limit_pct = limit
                        break
                if daily_pnl <= -(capital * loss_limit_pct):
                    daily_circuit_breaker = True

                if capital <= 0:
                    capital = 0
                    break

        # ── Check for new signal ─────────────────────────────────────────
        dynamic_interval = 3 if session in ("PEAK", "LATE_US") else 6
        if (not in_trade
                and kelly > 0
                and not vol_blocked[idx]
                and not daily_circuit_breaker
                and idx - last_signal_idx >= dynamic_interval
                and capital > 5.0):

            last_signal_idx = idx

            # Compute indicators for today (cache per day — same day = same indicators)
            if day_str != last_indicator_date:
                target_date = dt.date()
                try:
                    indicator_results = compute_all_historical(target_date, "SOL", daily_cache)
                    cached_composite = compute_composite(indicator_results, strategy, config.strategy_file)
                    last_indicator_date = day_str
                except Exception as e:
                    continue

            if cached_composite is None:
                continue

            direction = signal_direction(cached_composite)
            signals_generated += 1

            if direction == "none":
                continue

            # Confidence gate
            if cached_composite["confidence"] < 0.55:
                continue

            # Size the trade
            trade_capital = config.position_size * capital * kelly
            if trade_capital < 2.0:
                continue

            raw_notional = trade_capital * config.leverage
            notional = min(raw_notional, MAX_NOTIONAL_USD)
            if raw_notional > MAX_NOTIONAL_USD:
                trade_capital = MAX_NOTIONAL_USD / config.leverage

            trade_id += 1
            current_trade = Trade(
                trade_id=trade_id,
                entry_idx=idx,
                entry_price=candle["o"],
                entry_date=dt.isoformat(),
                direction=direction,
                capital=trade_capital,
                notional=notional,
                leverage=config.leverage,
                tp_pct=config.tp_pct,
                sl_pct=config.sl_pct,
                signal_label=cached_composite["signal_label"],
                composite_score=cached_composite["score"],
                confidence=cached_composite["confidence"],
            )
            in_trade = True

    # ── Results ──────────────────────────────────────────────────────────────
    total_pnl_pct = (capital - STARTING_CAPITAL) / STARTING_CAPITAL * 100
    wins = [t for t in trades if t.pnl_usd > 0]
    losses_list = [t for t in trades if t.pnl_usd <= 0]
    tp_trades = [t for t in trades if t.exit_reason == "TP"]
    sl_trades = [t for t in trades if t.exit_reason == "SL"]
    to_trades = [t for t in trades if t.exit_reason == "TIMEOUT"]

    pnl_values = [t.pnl_usd for t in trades]
    if len(pnl_values) > 1:
        sharpe = statistics.mean(pnl_values) / statistics.stdev(pnl_values) * math.sqrt(len(pnl_values))
    else:
        sharpe = 0

    accuracy = correct_predictions / len(trades) * 100 if trades else 0

    return {
        "config": config.name,
        "starting_capital": STARTING_CAPITAL,
        "ending_capital": round(capital, 2),
        "total_pnl_pct": round(total_pnl_pct, 2),
        "total_trades": len(trades),
        "signals_generated": signals_generated,
        "wins": len(wins),
        "losses": len(losses_list),
        "win_rate": round(len(wins) / len(trades) * 100, 1) if trades else 0,
        "accuracy": round(accuracy, 1),
        "tp_count": len(tp_trades),
        "sl_count": len(sl_trades),
        "timeout_count": len(to_trades),
        "tp_rate": round(len(tp_trades) / len(trades) * 100, 1) if trades else 0,
        "avg_win_usd": round(statistics.mean(t.pnl_usd for t in wins), 2) if wins else 0,
        "avg_loss_usd": round(statistics.mean(t.pnl_usd for t in losses_list), 2) if losses_list else 0,
        "max_drawdown": round(max_drawdown, 2),
        "sharpe": round(sharpe, 3),
        "total_fees": round(sum(t.fees for t in trades), 2),
        "total_slippage": round(sum(t.slippage for t in trades), 2),
        "total_funding": round(sum(t.funding for t in trades), 2),
        "equity_curve": equity_curve,
        "trade_log": [asdict(t) for t in trades[:100]],  # First 100 for inspection
        "trade_count_by_month": _trades_by_month(trades),
    }


def _trades_by_month(trades: list[Trade]) -> dict:
    """Group trade stats by month."""
    months = {}
    for t in trades:
        month = t.entry_date[:7]  # YYYY-MM
        if month not in months:
            months[month] = {"trades": 0, "wins": 0, "pnl_usd": 0.0}
        months[month]["trades"] += 1
        if t.pnl_usd > 0:
            months[month]["wins"] += 1
        months[month]["pnl_usd"] += t.pnl_usd
    for m in months:
        months[m]["pnl_usd"] = round(months[m]["pnl_usd"], 2)
        months[m]["win_rate"] = round(months[m]["wins"] / months[m]["trades"] * 100, 1) if months[m]["trades"] > 0 else 0
    return months


def print_replay_results(result: dict):
    """Print comprehensive replay results."""
    print(f"\n{'='*90}")
    print(f"  HISTORICAL REPLAY RESULTS — REAL INDICATORS, REAL DATA")
    print(f"{'='*90}")
    print(f"  Config:          {result['config']}")
    print(f"  Capital:         ${result['starting_capital']:.0f} → ${result['ending_capital']:,.2f} "
          f"({result['total_pnl_pct']:+.1f}%)")
    print(f"  Max Drawdown:    {result['max_drawdown']:.1f}%")
    print(f"  Sharpe:          {result['sharpe']:.3f}")
    print()
    print(f"  Signals generated: {result['signals_generated']}")
    print(f"  Trades taken:      {result['total_trades']}")
    print(f"  Direction accuracy:{result['accuracy']:.1f}%")
    print(f"  Win rate:          {result['win_rate']:.1f}%")
    print(f"  TP rate:           {result['tp_rate']:.1f}% ({result['tp_count']} TP / {result['sl_count']} SL / {result['timeout_count']} TO)")
    print(f"  Avg win:           ${result['avg_win_usd']:+.2f}")
    print(f"  Avg loss:          ${result['avg_loss_usd']:+.2f}")
    print()
    print(f"  Total fees:        ${result['total_fees']:.2f}")
    print(f"  Total slippage:    ${result['total_slippage']:.2f}")
    print(f"  Total funding:     ${result['total_funding']:.2f}")

    print(f"\n  Monthly Breakdown:")
    print(f"  {'Month':<10} {'Trades':>7} {'Wins':>6} {'WR%':>6} {'PnL$':>10}")
    print(f"  {'-'*42}")
    for month, stats in sorted(result.get("trade_count_by_month", {}).items()):
        print(f"  {month:<10} {stats['trades']:>7} {stats['wins']:>6} "
              f"{stats['win_rate']:>5.1f}% ${stats['pnl_usd']:>+9.2f}")

    # Sample trades
    trade_log = result.get("trade_log", [])
    if trade_log:
        print(f"\n  Sample Trades (first 10):")
        print(f"  {'#':>4} {'Date':>12} {'Dir':>6} {'Signal':>12} {'Entry$':>8} "
              f"{'Exit':>4} {'PnL$':>8} {'Conf':>5}")
        print(f"  {'-'*70}")
        for t in trade_log[:10]:
            print(f"  {t['trade_id']:>4} {t['entry_date'][5:16]:>12} {t['direction']:>6} "
                  f"{t['signal_label']:>12} ${t['entry_price']:>7.2f} "
                  f"{t['exit_reason']:>4} ${t['pnl_usd']:>+7.2f} {t['confidence']:>4.2f}")

    print()


def main():
    print(f"\n{'='*90}")
    print(f"  HISTORICAL REPLAY ENGINE — TRUE PAPER TRADING")
    print(f"  Running actual indicators against 1 year of real SOL data")
    print(f"{'='*90}\n")

    # Load daily cache for indicators
    print("  Loading daily indicator cache...")
    daily_cache = load_all()
    print(f"  Daily cache loaded: SOL {len(daily_cache.get('sol', []))} days, "
          f"BTC {len(daily_cache.get('btc', []))} days, "
          f"F&G {len(daily_cache.get('fng', []))} records")

    # Load 5-min candles
    from backtester.intraday_cache import load_5m
    try:
        candles = load_5m("klines_5m_sol")
    except FileNotFoundError:
        print("  ERROR: Run `python -m backtester.intraday_cache` first.")
        sys.exit(1)
    print(f"  5-min candles loaded: {len(candles):,}")

    # Run multiple configurations
    configs = [
        ReplayConfig("Scalper_20x_TP1.0_maker", leverage=20, tp_pct=1.0, sl_pct=0.7,
                      fee_rate=0.0002, timeout_candles=14, position_size=0.10),
        ReplayConfig("Scalper_15x_TP1.0_maker", leverage=15, tp_pct=1.0, sl_pct=0.7,
                      fee_rate=0.0002, timeout_candles=14, position_size=0.10),
        ReplayConfig("Scalper_20x_TP0.7_maker", leverage=20, tp_pct=0.7, sl_pct=0.49,
                      fee_rate=0.0002, timeout_candles=10, position_size=0.10),
        ReplayConfig("Scalper_10x_TP1.0_maker", leverage=10, tp_pct=1.0, sl_pct=0.7,
                      fee_rate=0.0002, timeout_candles=14, position_size=0.10),
        ReplayConfig("Scalper_20x_TP1.0_taker", leverage=20, tp_pct=1.0, sl_pct=0.7,
                      fee_rate=0.0005, timeout_candles=14, position_size=0.10),
    ]

    all_results = []
    for config in configs:
        print(f"\n  Running: {config.name}")
        result = run_replay(candles, daily_cache, config)
        print_replay_results(result)
        all_results.append(result)

    # Summary comparison
    print(f"\n{'='*90}")
    print(f"  COMPARISON — ALL CONFIGS")
    print(f"{'='*90}")
    print(f"  {'Config':<30} {'PnL%':>8} {'End$':>10} {'Trades':>7} {'WR%':>6} {'Acc%':>6} {'DD%':>6} {'TP%':>6}")
    print(f"  {'-'*82}")
    for r in sorted(all_results, key=lambda x: x["total_pnl_pct"], reverse=True):
        print(f"  {r['config']:<30} {r['total_pnl_pct']:>+7.1f}% ${r['ending_capital']:>9.2f} "
              f"{r['total_trades']:>7} {r['win_rate']:>5.1f}% {r['accuracy']:>5.1f}% "
              f"{r['max_drawdown']:>5.1f}% {r['tp_rate']:>5.1f}%")

    # Save results (without equity curves for smaller file)
    save_results = []
    for r in all_results:
        save_r = {k: v for k, v in r.items() if k != "equity_curve"}
        save_results.append(save_r)

    out_path = os.path.join(RESULTS_DIR, "historical_replay.json")
    with open(out_path, "w") as f:
        json.dump(save_results, f, indent=2)
    print(f"\n  Results saved to {out_path}\n")


if __name__ == "__main__":
    main()
