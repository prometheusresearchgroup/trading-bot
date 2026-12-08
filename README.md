# trading-bot — a post-mortem

An autonomous Solana trading system built in early 2026 as a learning experiment.
**It did not find a durable edge.** This repository is published as an honest record of what was
built, what was measured, and what I learned — not as a strategy anyone should run with money.

> ⚠️ Nothing here is financial advice. If you run this code live you will most likely lose money,
> as I did.

## What it was

Two funds running side by side on SOL, plus a small tokenized-stock sleeve:

- **Scalper fund** — multi-tier momentum trades (scalp / intraday / swing) on Drift perpetuals,
  half-Kelly sizing, trailing stops, up to 5 concurrent positions.
- **Long-term fund** — a lending-first state machine: sit in liquid-staked SOL, rotate to a USDC
  vault on strong bearish signals, trade only on extreme readings.
- **Stock fund** — swing trades on tokenized TSLA / MSTR via Jupiter.

Signals came from a weighted composite of 13 indicators: technicals, SPY/QQQ/VIX/GLD, FRED macro,
fear & greed, Binance funding/open-interest, a liquidity "rangefinder", and LLM (Grok) reads of news
and X sentiment.

## What was built (the part that worked)

The engineering held up even though the strategy didn't:

| Area | What's there |
|---|---|
| `indicators/` | 13 pluggable indicators, each returning a scored, confidence-weighted result |
| `engine/` | composite scoring, confidence dampening, signal + tier generation |
| `funds/` | fund logic, Kelly sizing, position manager, paper portfolio, "cell division" capital scaling |
| `trading/` | Jupiter (spot) and Drift (perp) execution, lending vault, FIFO tax tracker with Koinly export, profit allocation |
| `backtester/` | data cache, day-by-day historical replay, weight optimizer, ~15 rounds of strategy-matrix sweeps |
| `monitoring/`, `scheduler/`, `dashboard/` | watchdog with degraded mode, scheduler, FastAPI dashboard (bearer auth) |

Safety rules were architectural, not optional: paper mode by default, kill switch, position limits,
degraded mode on RPC failure, and no bypassing safety for performance.

## The results

**Backtest (2025-01-01 → 2026-02-12).** After seven optimization rounds, directional accuracy
converged at **53.5% (1-day) and ~54% (7-day)** — barely above a coin flip. The optimizer zeroed out
most indicators, including technicals and QQQ; funding rate carried most of the weight.
Round-by-round numbers are in [`docs/DEVELOPMENT_NOTES.md`](docs/DEVELOPMENT_NOTES.md) and
[`backtester/results/FINDINGS_R4_R11.md`](backtester/results/FINDINGS_R4_R11.md).

**Live (2026-02-25 → 2026-03-31), small capital, leveraged perps:**

| Fund | Trades | Win rate | Net P&L (as recorded) |
|---|---:|---:|---:|
| Scalper | 21 | 52% | +$10.79 |
| Long-term | 15 | 27% | −$84.41 |
| **Total** | **36** | | **−$73.62** |

**Paper (2026-03 → 2026-12):** 256 closed trades, net roughly flat (scalper +$41.02 on 177 trades,
long-term +$0.68 on 79). Most positions simply expired at their time limit without hitting a target
or a stop — the signal wasn't strong enough to move price in either direction within the window.

## What I learned

1. **53% is not an edge.** After fees, slippage, funding and execution, a few points above 50% in
   a backtest disappears.
2. **Tuning on the same history is curve-fitting.** Fifteen rounds of sweeps on one 408-day
   window kept "improving" — and the improvements didn't survive contact with live markets.
3. **Leverage magnifies the error, not the insight.** The backtests found a hard liquidation cliff
   above 10×; live sizing was the clearest source of loss.
4. **More indicators ≠ more signal.** The optimizer kept throwing inputs away. LLM sentiment
   reads were expensive and didn't earn their weight in backtests.
5. **The infrastructure was the real return.** Tax tracking, watchdogs, degraded modes, paper/live
   parity and a reproducible backtester are reusable — and that experience fed directly into the
   [agent ecosystem](https://github.com/prometheusresearchgroup/agent-ecosystem).

## What's not in this repo

Logs (~750 MB), the trade ledger, market-data caches, raw daily price files, wallet keys, API keys
and the old git history are excluded. `.env.example` lists the variables the code reads, all empty.

## Running it (for study)

```bash
python -m venv venv && venv/bin/pip install -r requirements.txt
cp .env.example config/.env            # fill in only what you need; leave BOT_MODE=paper
venv/bin/python -m backtester.run_backtest --refresh
venv/bin/python -m scheduler.main      # paper mode
```

Some scripts contain absolute paths from the original server; adjust them for your machine.

## How this was built

Designed and directed by me; much of the code was written with an AI coding assistant (Claude),
working from the brief in [`docs/DEVELOPMENT_NOTES.md`](docs/DEVELOPMENT_NOTES.md).

## License

MIT — see [LICENSE](LICENSE).
