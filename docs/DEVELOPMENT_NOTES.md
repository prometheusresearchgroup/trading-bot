# Trading Bot — Development Notes
# (Working brief kept for the AI coding assistant during the build. Published as-is apart from infrastructure redactions.)
# Last updated: 2026-02-21

## Project Overview
Autonomous SOL trading bot. Two funds running concurrently:
- **Short fund**: Multi-tier momentum trades (scalp 15min / intraday 4h / swing 3d). Kelly-sized, trailing SL, up to 5 concurrent positions.
- **Long fund**: Lending-first macro strategy. Default state: JupSOL staking (~7.5% APY). Trades on extreme signals (STRONG_BULL/BEAR only), parking in Drift vault (~5% APY) between entries.

Paper mode by default. Live when keys are set. Tax tracked from day 1.

## Directory Layout
```
trading_bot/
├── config/
│   ├── strategy_short.json   # Short fund weights (R7, 2026-02-21) + position_tiers block
│   ├── strategy_long.json    # Long fund weights  (R7, 2026-02-21) + lending block
│   └── .env                  # API keys — never commit
├── indicators/               # 13 market indicators (each returns IndicatorResult)
│   ├── base.py               # IndicatorResult, neutral_result(), clamp()
│   ├── technical.py          # RSI/MACD/Bollinger/SMA/Volume — live ✓
│   ├── stock_market.py       # SPY trend, VIX, GLD divergence — live ✓
│   ├── qqq.py                # QQQ MA stack, ROC, relative strength — live ✓
│   ├── sentiment_grok.py     # CFGI.io SOL F&G (primary) + Grok API — live ✓
│   ├── domestic_market.py    # FRED macro — live ✓ (FRED_API_KEY set)
│   ├── derivatives.py        # Binance futures funding/OI/L-S ratio — live ✓
│   ├── rangefinder.py        # 14-day liq range + momentum + BTC correlation — live ✓
│   ├── geopolitical.py       # Grok news analysis — live ✓ (GROK_API_KEY set)
│   ├── intl_relations.py     # Grok international analysis — live ✓ (GROK_API_KEY set)
│   ├── intl_trade.py         # FRED trade balance + DXY + Grok — live ✓
│   ├── drift_liquidations.py # Drift perp funding/OI/liquidations — not yet tested
│   ├── whale_activity.py     # GlassNode on-chain + CoinGlass liq heatmap — needs keys
│   └── exchange_flows.py     # GlassNode exchange net flows + SOPR — needs key
├── engine/
│   ├── weights.py            # load_strategy(), normalize_weights(), ALL_INDICATORS (13)
│   ├── composite_score.py    # dampen_weight(), IndicatorContribution
│   └── signal_generator.py  # TradingSignal dataclass, generate_signal(), tier assignment
├── funds/
│   ├── base_fund.py          # BaseFund — Kelly sizing, trailing SL, multi-tier dispatch
│   ├── short_term_fund.py    # 30min signal / 15min check / 5-position multi-tier
│   ├── long_term_fund.py     # Lending state machine (LENDING_SOL ↔ LENDING_USDC)
│   ├── position_tier.py      # SCALP/INTRADAY/SWING tier definitions + kelly_size()
│   ├── paper_portfolio.py    # Virtual P&L, accrue_yield(), multi-concurrent support
│   └── position_manager.py  # Position dataclass + JSONL persistence (tier/trailing fields)
├── trading/
│   ├── trader.py             # SolanaTrader: routes spot (Jupiter) vs perp (Drift)
│   ├── jupiter_client.py     # Spot swap execution
│   ├── drift_client.py       # Perpetual futures execution
│   ├── tax_tracker.py        # TaxEvent log (JSONL), FIFO cost basis, Koinly CSV export
│   └── profit_allocator.py  # Daily 60/40 P&L allocation (60% USDC reserve, 40% reinvest)
├── scheduler/main.py         # BotScheduler — entry point; daily allocation + yield loops
├── dashboard/api_server.py  # FastAPI REST, port 8080, 15 endpoints, bearer token auth
├── backtester/               # Offline historical replay system
│   ├── data_cache.py         # Fetch/cache: CryptoCompare, yfinance, F&G, Binance deriv
│   ├── historical_indicators.py  # Backtest versions (derivatives, rangefinder + BTC corr)
│   ├── backtest_engine.py    # Day-by-day replay; LEAD_ALPHA optimized per run
│   ├── results_analyzer.py   # Accuracy analysis, per-indicator credit
│   ├── weight_optimizer.py   # Grid search over weights × lead_alpha (7 indicators)
│   ├── run_backtest.py       # Entry point
│   ├── cache/                # JSON data files — do not edit by hand
│   └── results/              # predictions.json, analysis_report.json, optimization_results.json
└── venv/                     # Python virtual environment (PEP 668 — always use this)
```

## Running
```bash
cd "trading_bot"
venv/bin/python -m scheduler.main                          # Start bot (paper mode)
venv/bin/python -m backtester.run_backtest                 # Full backtest (re-run predictions)
venv/bin/python -m backtester.run_backtest --load          # Skip replay, re-analyze only
venv/bin/python -m backtester.run_backtest --apply         # Write optimized weights
venv/bin/python -m backtester.run_backtest --refresh       # Re-fetch all cached data
venv/bin/python -m backtester.run_backtest --no-optimize   # Skip weight optimizer
```

## Indicator Status
| Indicator          | Live | Backtest | Notes                                                     |
|--------------------|------|----------|-----------------------------------------------------------|
| technical          | ✓    | ✓        | RSI, MACD, Bollinger, SMA, Volume                        |
| stock_market       | ✓    | ✓        | SPY, VIX, GLD                                            |
| qqq                | ✓    | ✓        | QQQ MA stack, ROC, relative strength                     |
| sentiment_grok     | ✓    | ✓ (F&G)  | CFGI.io SOL-native 1h (primary); Alternative.me fallback |
| domestic_market    | ✓    | ✓ (ETF)  | FRED_API_KEY set ✓                                       |
| derivatives        | ✓    | ✓ (600d) | L/S+OI capped at 31d (Binance limit)|
| rangefinder        | ✓    | ✓ (600d) | OHLC high/low + Grok X heatmap + BTC correlation (R7)    |
| geopolitical       | ✓    | ✗        | GROK_API_KEY set ✓ — no historical backtest version yet  |
| intl_relations     | ✓    | ✗        | GROK_API_KEY set ✓ — no historical backtest version yet  |
| intl_trade         | ✓    | ✓        | FRED_API_KEY + GROK_API_KEY both set ✓                   |
| drift_liquidations | ✗    | ✗        | not yet tested                         |
| whale_activity     | —    | ✗        | DISABLED — stubbed to neutral (GlassNode + CoinGlass not in use) |
| exchange_flows     | —    | ✗        | DISABLED — stubbed to neutral (GlassNode not in use)     |

## .env Keys Status (2026-02-22)
```
SOLANA_PRIVATE_KEY=SET ✓     # Mainnet wallet
GROK_API_KEY=SET ✓           # xAI — rangefinder heatmap + sentiment + geopolitical + intl_relations + intl_trade
FRED_API_KEY=SET ✓           # domestic_market live + intl_trade live
COINGLASS_API_KEY=DISABLED   # whale_activity stubbed out — not subscribing
GLASSNODE_API_KEY=DISABLED   # whale_activity + exchange_flows stubbed out — not subscribing
SWEEP_DESTINATION_ADDRESS=   # not set — cold wallet address for profit reserve transfers
BOT_API_TOKEN=               # not set — bearer token for iOS dashboard API
GEMINI_API_KEY=              # not needed — superseded by Grok
```

## Binance notes
- `allForceOrders` DEPRECATED by Binance — liquidation flow unavailable

## Backtest Configuration
- Period: 2025-01-01 → 2026-02-12  (408 days × 2 assets × 2 funds = 1632 records)
- Correct threshold: price move > 1% in predicted direction (< 1% = inconclusive)
- Confidence threshold: < 0.50 → "guess" flag; dampen_weight zeros conf < 0.30
- Binance cache: funding_rate 600d; L/S ratio + OI capped at 31d (Binance API limit)

### Lead Signal Architecture
Short fund can blend its own signal with the long fund's 7-day outlook:
```
short_final = (1-α) × short_composite  +  α × long_composite
```
- Lead alpha optimized per run (8 values: 0.0 → 0.7)
- R7 result: alpha = 0.0 — short fund is now fully independent

### Optimization History
| Run | Short 1d SOL | Long 7d SOL | Key change                                                  |
|-----|-------------|-------------|-------------------------------------------------------------|
| R1  | 51.3%       | 52.4%       | Zeroed technical; F&G→90% (4 indicators)                    |
| R2  | 50.0%       | 52.2%       | Added domestic_market (ETF flow) + improved F&G             |
| R3  | 51.3%       | 52.2%       | Added 7d lead signal at 40%; converged ✓                    |
| R4  | 51.4%       | 52.3%       | Added derivatives (only funding rate helps)                 |
| R5  | 52.7%       | 54.2%       | Added rangefinder; optimizer expanded to 7 indicators ✓     |
| R6  | 53.0%       | 54.2%       | OHLC high/low for rangefinder; Grok X heatmap walls live ✓  |
| R7  | 53.5%       | 53.9%       | BTC correlation in rangefinder_historical; lead_alpha → 0.0 |

### Converged Weights (R7, 2026-02-21)
**Short fund**: sentiment_grok 10% + domestic_market 10% + derivatives 20% + rangefinder 60% (lead_alpha=0.0)
**Long fund**: sentiment_grok 10% + derivatives 90%

Key insights:
- Technical and QQQ zeroed out by optimizer — noise at 1d horizon
- Derivatives (funding rate) dominance: validated by quant literature; best short/medium-term proxy
- Rangefinder anchors short fund at 60% — individual credit is -1.778 but ensemble effect is positive
- BTC correlation raised rangefinder confidence enough to eliminate long-fund borrowing (lead_alpha 0.70→0.0)

## Position Sizing & Risk (2026-02-21)
- **Method**: Half-Kelly (kelly_fraction=0.5), hard cap 20% per position
- **Win rate source**: Live paper data (once ≥10 trades); falls back to R7 baseline (53.5%)
- **Tier Kelly estimates** (at 53.5% WR, $200 bankroll):
  - SCALP (R:R 1.67): ~$25–30 per trade
  - INTRADAY (R:R 2.0): ~$30 per trade
  - SWING (R:R 2.0): ~$30 per trade
- **Max portfolio risk**: 50% of capital at risk simultaneously
- **Trailing SL**: Triggers at 0.25% (scalp) / 1.5% (intraday) / 4.0% (swing) unrealized gain

## Long Fund Lending State Machine
```
LENDING_SOL (default)
  ↓ on STRONG_BEAR signal
LENDING_USDC (Drift vault)
  ↓ on STRONG_BULL signal
LENDING_SOL
```
- JupSOL yield: 7.5% APY simulated (paper) / real JupSOL in live mode
- Drift vault yield: 5.0% APY simulated (paper)
- Accrued daily at midnight UTC; logged as YIELD_EARNED tax events (ordinary income, US)

## Tax Tracking (2026-02-21)
- **Storage**: `logs/tax_events.json` (JSONL, append-only)
- **Cost basis**: FIFO per asset
- **Event types**: BUY, SELL, STOP_LOSS, TAKE_PROFIT, PROFIT_ALLOCATION, LENDING_DEPOSIT, LENDING_WITHDRAWAL, YIELD_EARNED
- **Export**: Koinly Universal CSV via `GET /tax/koinly.csv` dashboard endpoint
- **Profit allocation**: `logs/profit_allocations.json`; 60% USDC reserve + 40% reinvest; runs midnight UTC

## Dashboard Endpoints (15 total)
**Existing:** `/status`, `/positions`, `/positions/history`, `/pnl`, `/signals/latest`, `/indicators/last`, `/weights/{fund}`, `POST /weights/{fund}`, `POST /mode`, `/wallet`

**New (2026-02-21):** `/tax/events`, `/tax/koinly.csv`, `/portfolio/equity-curve`, `/portfolio/allocation`, `/lending/status`

## Design Constraints (Architectural Invariants)
1. **Scalper fund: NO blocking human approval gates.** The scalper strategy has max_hold_min=15 for scalp trades. Any blocking human review would kill the strategy. Safety must be automated: kill switches, position limits, confidence thresholds (all already implemented).
2. **Degraded mode:** When exchange connectivity fails (Drift RPC errors, Solana RPC 429s), the bot should transition to DEGRADED_MODE: no new positions opened, existing positions can be closed/managed, alert sent to Hub. The watchdog already monitors connectivity — it sets a flag file at `logs/degraded_mode.flag` when critical checks fail.
3. **Live mode requires all safety systems active:** Kill switch (circuit breaker), watchdog, position limits, trailing stops. Do not bypass any of these for "performance" reasons.

## Key Architecture Notes
- `dampen_weight()` zeros indicators with confidence < 0.30
- 13 indicators in `engine/weights.py:ALL_INDICATORS` — add new slot when adding a new indicator
- When a new indicator goes live: add `_historical()` version → add to `AVAILABLE_INDICATORS` → re-run backtest
- `domestic_market`: live = FRED macro; backtest = ETF flow proxy
- `rangefinder` live: OHLC high/low (CryptoCompare) + Grok X heatmap walls (concurrent) + BTC correlation
- `rangefinder` Grok: `client.responses.create(model="grok-4", tools=[{"type":"x_search"}])` — grok-4 only
- `rangefinder` BTC correlation: zone agreement → +0.15 conf; conflict → -0.20 conf; neutral → no change; capped at 0.90
- Strategy JSONs backed up as `.bak.json` before each `--apply` run
- `profit_sweep.py` retained but superseded by `profit_allocator.py` (daily 60/40 vs weekly sweep)

## Next Steps (priority order)
1. ~~Upgrade sentiment_grok.py~~ DONE — CFGI.io SOL 1h (primary) + Alternative.me fallback
2. ~~Set FRED_API_KEY~~ DONE — domestic_market + intl_trade live
3. ~~BTC correlation in rangefinder_historical~~ DONE — R7: short 53.5%, long 53.9%
4. ~~Architecture redesign~~ DONE — tax, Kelly, multi-tier, lending, 60/40 allocation
5. ~~Competitive analysis~~ DONE — 2026-02-22 (see context log)
6. ~~GlassNode + CoinGlass~~ DISABLED — whale_activity + exchange_flows stubbed (2026-02-22)
7. ~~Grok caching~~ DONE (2026-02-22) — geo/intl/trade @ 4h TTL; rangefinder x_search @ 2h TTL w/ price-invalidation → ~$37/month savings
8. **Paper trade ≥ 1 week** → review equity curve, calibrate daily targets
9. **Fix `profit_sweep._sweep_usdc()`** — SPL USDC transfer (production blocker for live mode)
10. **Jito bundle submission** — MEV protection for bot's own trades
11. **Add live Sharpe/Sortino/max drawdown** to dashboard
12. **Upgrade RPC** to staked provider (Helius/QuickNode) for better execution
13. Expand iOS Swift app to full dashboard (weight adjustment UI, trade history, equity curve)
