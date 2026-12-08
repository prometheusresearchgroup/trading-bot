# Strategy Simulation Findings — Rounds 4-11
# Last updated: 2026-02-28

## Verified & Optimized (Applied to Baseline)

| Parameter | Value | Tested In | Impact |
|-----------|-------|-----------|--------|
| Base leverage (scalper) | 10x | R5 | Above 10x = liquidation cliff |
| Base leverage (longterm) | 5x | R9 | 7x gets liquidations, 3x underperforms |
| Confidence leverage (STRONG) | 1.5x | R2-R3 | 15x effective max, proven |
| Scalper TP/SL | 4.0%/2.0% | R1-R3 | Optimized early |
| Scalper timeout | 18h (216 candles) | R7 | +40% TotalVal vs 12h baseline |
| 10% skim profit extraction | 10% of each win | R6 | Optimal extraction rate, 6% cost |
| Trend longs | regime_allow_trend_longs=True | R4 | Best directional filter |
| Geometric sizing | cap=2.5x | R3, R8 | Confirmed in ablation |
| Confidence floor | 0.60 | R10 | +$275 TotalVal, both funds improve |
| Starting capital | $200/fund | R6 | Stepped up from $50 |

## Tested & Rejected

| Parameter | Tested In | Result |
|-----------|-----------|--------|
| Leverage >10x base | R5 | 16 strategies, ALL above 10x got liquidated |
| Full profit reset | R6 | Destroys 72% of returns |
| Skim >10% | R6, R8 | Linear degradation: each +10% costs 6-8% returns |
| Streak leverage boost | R7 | Causes liquidations even at 80% WR windows |
| Streak sizing boost | R7 | Geometric already handles it |
| Loss streak caution | R7 | Counterproductive (80% bounce-back rate) |
| Sniper-only mode | R6 | Loses to volume at $200 scale |
| Ratchet profit mode | R6 | 85% drawdown despite high returns |
| 24h timeout (scalper) | R7, R8 | WR improves but DD jumps to 18% |
| Vol-regime TP/SL | R10 | Destroys scalper (-$870), causes liquidation |
| Fakeout detector | R10 | Hurts both funds (-$548) |
| Trend shorts | R10 | Devastates longterm (-$562) |
| Halving cycle bias | R10 | Slightly worse (-$266) |
| Post-chop caution | R10 | No effect ($0) |
| LT allow choppy trades | R10 | Worse (-$245) |
| LT raise exhaustion thresholds | R10 | Worse (-$71 to -$116) |
| LT remove session gating | R10 | No effect (positions span sessions anyway) |
| LT all gate overrides | R10 | Worst gate combo (-$211) |

## R9 Longterm Fund Findings (NOT YET APPLIED)

### Timeout (biggest lever for longterm)
| Timeout | L PnL | L WR | L DD | L Sharpe | TotalVal |
|---------|-------|------|------|----------|----------|
| 18h | $3,127 | 79% | **8%** | **5.52** | $7,528 |
| 24h | $3,179 | **90%** | 23% | 4.36 | $7,585 |
| 36h | $3,095 | 82% | 27% | 4.07 | $7,496 |
| 48h | $2,502 | 78% | 16% | 3.76 | $6,923 |
| 3d | $2,363 | 70% | 22% | 3.39 | $6,776 |
| 5d | $1,771 | 58% | 20% | 2.87 | $6,197 |
| 7d (default) | $2,153 | 62% | 26% | 3.07 | $6,557 |

### TP/SL at 5x leverage
- SL is the dominant factor (TP10/SL3 = TP5/SL3 in results)
- TP7/SL4: $7,101 TotalVal (+$544 vs baseline)
- Current TP10/SL5: 5% SL = 25% capital loss per trade (too much)

### Trailing stops
- Current 10%/2% barely ever triggers on longterm
- Trailing OFF produces best raw TotalVal
- Lower triggers (5/1) boost WR but increase DD

### R9 Champion Combos
| Combo | L PnL | L WR | L DD | L Sharpe | TotalVal |
|-------|-------|------|------|----------|----------|
| T36H + TP7/SL4 | **$3,577** | 80% | 24% | 3.86 | **$7,950** |
| T48H + Trail 5/1 | $2,772 | **83%** | **15%** | **5.49** | $7,187 |
| T18H (pure) | $3,127 | 79% | 8% | 5.52 | $7,528 |

## R10 Untested Parameter Findings

### Only winner: Confidence floor at 60%
- Scalper: WR 76%→78%, PnL +$131
- Longterm: WR 62%→65%, PnL +$144
- Filters out low-confidence noise trades
- **Applied to R11 baseline**

### All gate overrides for longterm: no improvement
The existing gates are well-tuned. No per-fund override helps.

## R11: Signal Re-evaluation + Staged Entry (COMPLETE)

### Signal Re-evaluation — BIGGEST DISCOVERY
| Variant | L WR | L DD | L Sharpe | TotalVal |
|---------|------|------|----------|----------|
| Baseline (no re-eval) | 62% | 26% | 3.07 | $6,832 |
| Flip close only | 80% | 20% | 4.20 | $7,900 |
| **Flip + neutral close** | **97%** | **18%** | **4.86** | **$8,803** |
| Tighten SL instead | 65% | 25% | 3.30 | $6,950 |
| 24h minimum hold | 75% | 22% | 3.80 | $7,500 |

### Staged Entry — ALL FAILED
| Variant | L WR | TotalVal | Issue |
|---------|------|----------|-------|
| 50% + 12h confirm | 59% | worse | Half upside on winners |
| 50% + 6h confirm | 50% | worse | Too fast, high rejection |
| 33% + 12h confirm | 42% | worse | Too little initial exposure |
| Hold partial on reject | 62% | same | No improvement |

### R11 Champion
**R11_REEVAL_FLIP_NEUT**: $8,803 TotalVal (97% L WR, Sharpe 4.86)
Signal re-evaluation is the single biggest improvement across all rounds.

## R12: Setup Scanner + Volume Anomaly (COMPLETE)

### Setup Scanner Patterns — NO IMPROVEMENT
| Variant | S PnL | L PnL | TotalVal | Delta |
|---------|-------|-------|----------|-------|
| Baseline (no scanner) | $4,510 | $2,297 | $6,832 | — |
| Full scanner | $4,367 | $2,202 | $6,604 | -$228 |
| Size reduction only | $4,367 | $2,202 | $6,604 | -$228 |
| BTC divergence only | $4,367 | $2,202 | $6,604 | -$228 |
| Funding only | $4,510 | $2,297 | $6,832 | $0 |

### Volume Anomaly — NEGLIGIBLE
| Variant | TotalVal | Delta |
|---------|----------|-------|
| Default (1.8x) | $6,791 | -$41 |
| Tight (1.5x) | $6,791 | -$41 |
| Loose (2.0x) | $6,778 | -$54 |

### R12 Combos with R11 Winner
| Variant | L WR | TotalVal | vs R11 Winner |
|---------|------|----------|---------------|
| Re-eval + scanner | 97% | $8,616 | -$187 |
| Full stack (all) | 97% | $8,526 | -$277 |
| Champion (+ R9 LT) | 90% | $8,532 | -$271 |
| **R11 winner (reference)** | **97%** | **$8,803** | **BEST** |

### R12 Conclusion
Neither setup scanner nor volume anomaly improves on the existing strategy.
The gate system + confidence floor already provides the protective benefits.
R11's signal re-evaluation remains the overall champion.

## R13: Combined Leverage Cap (COMPLETE)

### Hypothesis (Musketeers)
Both funds on SOL perps = correlated ruin risk. Cap combined leverage at 7.5x.

### Counter-hypothesis (Jonathan)
Independent capital pools = independent risk. Cap just nerfs each fund.

### Results
| Cap Level | S PnL | L PnL | TotalVal | vs No Cap |
|-----------|-------|-------|----------|-----------|
| No cap (CHAMPION_NOTRAIL) | $5,177 | $4,588 | **$9,708** | — |
| 7.5x reduce | $5,177 | $4,588 | $9,708 | $0 |
| 7.5x block | $5,177 | $4,588 | $9,708 | $0 |
| 5x reduce | $5,165 | $4,394 | $9,512 | **-$196** |
| 10x reduce | $5,177 | $4,588 | $9,708 | $0 |
| 12.5x reduce | $5,177 | $4,588 | $9,708 | $0 |
| 15x reduce | $5,177 | $4,588 | $9,708 | $0 |

### R13 Conclusion
**Jonathan's intuition confirmed.** The 7.5x cap never triggers because funds
have independent capital pools. Only 5x is tight enough to trigger, and it
hurts (-$196, longterm DD jumps 16%→23%). Combined leverage cap is rejected.
The Musketeers' concern was valid in theory (shared margin) but inapplicable
to this architecture (separate capital pools).
