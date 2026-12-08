# Strategy Catalogue — Universal vs Bot-Specific
# Last updated: 2026-02-28
# Source: Code audit of scalper_bot.py, longterm_bot.py, S21 modifiers, all gates

## A) UNIVERSAL (Both Bots, Identical Logic)

| Feature | Description | Source |
|---------|-------------|--------|
| Composite Scoring | Weighted indicator ensemble: rangefinder 60%, derivatives 20%, sentiment_grok 10%, domestic_market 10% | engine/composite_score.py |
| Regime Detection | Detects trending_up/trending_down/choppy. Used for signal filtering + leverage adjustment | engine/regime_detector.py |
| Regime Signal Filter | Blocks non-STRONG in trending_down; raises confidence floor in choppy | Both bots inline |
| Setup Scanner | Detects liquidation cascades, squeezes, BTC divergences. Returns size mult + blocked directions | funds/setup_scanner.py |
| Daily Risk Manager | Capital-scaled daily loss circuit breaker (5-20% tiers) + 15% profit target gate | funds/daily_risk_manager.py |
| S21 Modifiers (11-step) | Confidence leverage, regime leverage, correlation gate, vol TP/SL, asymmetric beta, geometric sizing, vol scaling, offpeak sizing, halving bias, post-chop caution, choppy skip | funds/s21_modifiers.py |
| Max Concurrent Positions | 1 position per bot (configurable) | strategy JSON |
| Max Loss Per Trade | 30% of base capital (configurable) | strategy JSON |
| Profit Skim | 10% of each win extracted. Scalper -> wallet USDC. Longterm -> stock fund | trading/profit_reset.py |
| Cell Division (R14) | Auto-split at $250 threshold, sub-accounts 10-17 (scalper) / 20-27 (longterm) | funds/cell_manager.py |

## B) SCALPER-ONLY

| Feature | Description | Parameters |
|---------|-------------|-----------|
| Volatility Gate | Blocks if 5m ATR < 0.15% (too quiet) or 1h ATR > 2.5x avg (too erratic) | MIN_ATR: 0.15%, MAX_RATIO: 2.5 |
| Session Filter | Time-of-day Kelly multiplier: peak 1.0, late_US 0.8, offpeak 0.6, Saturday 0.25, dead_zone 0.0 | funds/session_filter.py |
| Reduced Hours Skip | Skips signals UTC 0-7 | strategy JSON |
| 15-min signal interval | Peak/late_US: 900s, offpeak: 1800s | Dynamic property |
| 60s position check | Tight monitoring for short-duration trades | strategy JSON |

## C) LONGTERM-ONLY

| Feature | Description | Parameters |
|---------|-------------|-----------|
| Signal Re-Evaluation (R11) | Re-checks composite every 30min while holding. Exit on flip/neutral after 6h min hold. 97% WR. | strategy JSON, enabled=true |
| 4h signal interval | 14,400 seconds between signal generation runs | strategy JSON |
| 30-min position check | Less frequent monitoring for multi-day holds | strategy JSON |
| Lending State Machine | Default: JupSOL 7.5% APY. On STRONG_BEAR -> Drift vault 5% APY. On STRONG_BULL -> back to JupSOL | strategy JSON |
| Capital Injection | Receives transfers from scalper profit pull via receive_capital() | longterm_bot.py |

## D) SHARED LOGIC, DIFFERENT PARAMETERS

| Parameter | Scalper | Longterm | Rationale |
|-----------|---------|----------|-----------|
| Base leverage | 10x | 5x | Scalper exits fast; longterm needs wider buffer |
| TP / SL | 4.0% / 2.0% | 10.0% / 5.0% | 2.5x wider for multi-day swings |
| Dynamic timeout | 18h base (27h STRONG) | 7d base (10.5d STRONG) | Matches holding period |
| Same-dir cooldown | 4 hours | 8 hours | Longterm avoids whipsaw |
| Position size % | 50% of available | 60% of available | Longterm more concentrated |
| Exhaustion gate 12h | 4.0% | 6.0% | Scalper stricter |
| Exhaustion gate 4h | 2.5% | 4.0% | Scalper stricter |
| Choppy conf floor | 65% | 70% | Longterm more selective |
| Base capital env | SCALPER_BASE_CAPITAL=$50 | LONGTERM_BASE_CAPITAL=$50 | Same default |

## E) S21 MODIFIERS (11-Step Pipeline, Both Bots, Same Order)

1. **Choppy Skip** — Block ALL entries if regime=choppy and enabled
2. **Confidence Leverage** — STRONG: 1.5x, weak: 0.5x
3. **Correlation Gate** — SOL-BTC 20d corr: r>0.85 -> 0.50x, r<0.70 -> 1.30x
4. **Regime Leverage** — trending_up: 1.2x, choppy: 0.5x
5. **Vol Regime TP/SL** — High vol: widen 1.30x, low vol: tighten 0.75x
6. **Asymmetric Beta** — Short TP/SL 1.30x wider (SOL downside beta 1.49x)
7. **Post-Chop Caution** — After choppy ends: long capital 0.70x, short SL 1.15x for 48h
8. **Geometric Sizing** — Scale with account growth, cap 2.5x
9. **Vol Scaling** — Inverse to realized vol, target 2.5% daily
10. **Offpeak Sizing** — 0.60x during offpeak hours
11. **Halving Cycle Bias** — Bull phase: short 0.87x; bear phase: long 0.87x

## F) GATE EXECUTION ORDER (Both Bots)

1. Daily Circuit Breaker (hard block)
2. Volatility Gate (SCALPER ONLY)
3. Setup Scanner (size reduction + direction block)
4. Regime Signal Filter (STRONG-only in trending_down)
5. Same-Direction Cooldown (4h / 8h)
6. Setup Scanner Confidence Threshold
7. Exhaustion Gate (4%/2.5% or 6%/4%)
8. Daily Risk Gate (account state + STRONG-only after profit target)
9. ML Direction Gate (DISABLED — 51.87% accuracy)

## G) R14 CELL DIVISION ADDITIONS

| Parameter | Scalper | Longterm |
|-----------|---------|----------|
| Division threshold | $250 | $250 |
| Max cells | 4 | 4 |
| Sub-account range | 0,1,3,4 (skip 2=lending) | 0,1,2,3 |
| Signal dispatch | Once, all cells | Once, all cells |
| Division check | Every 5 min | Every 5 min |
| State file | logs/cell_state_scalper.json | logs/cell_state_longterm.json |

## Key Insights

1. **Indicator weights are identical** — both bots use the same 4 indicators at same weights
2. **S21 is fully universal** — all 11 modifiers apply identically to both bots
3. **Gates are shared logic, different thresholds** — only numbers change
4. **Signal Re-Eval is longterm's killer feature** — 97% WR, biggest single innovation
5. **Volatility Gate + Session Filter are scalper-only** — intraday-specific timing concerns
6. **Architecture is DRY** — universal logic centralized, bot-specific params in JSON
