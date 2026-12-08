"""
Dashboard API Server
FastAPI REST server that exposes bot state to the iOS app.

Run standalone (for development):
  uvicorn dashboard.api_server:app --host 0.0.0.0 --port 8080 --reload

In production, the scheduler starts this in a background thread.

Endpoints:
  GET  /status                   → bot health, mode, uptime
  GET  /positions                → all open positions (paper + live)
  GET  /positions/history        → closed positions with P&L
  GET  /pnl                      → P&L summary per fund
  GET  /signals/latest           → most recent signal per fund
  GET  /weights/{fund}           → current indicator weights
  POST /weights/{fund}           → update a single indicator weight
  POST /mode                     → switch BOT_MODE (paper ↔ live)
  GET  /wallet                   → live wallet balances (SOL + USDC)
  GET  /indicators/last          → last indicator scores per fund
  GET  /tax/events               → paginated tax event list
  GET  /tax/koinly.csv           → Koinly Universal CSV download
  GET  /portfolio/equity-curve   → daily value snapshots
  GET  /portfolio/allocation     → capital split (short/long/reserve/lending)
  GET  /lending/status           → JupSOL + Drift vault + yield summary
  --- Dual-bot endpoints ---
  GET  /profit-cycle             → scalper 30-day cycle status
  POST /profit-cycle/pull        → manual profit withdrawal during 24h window
  GET  /overview                 → combined dual-bot overview
  --- Monitoring endpoints ---
  GET  /reeval/stats              → signal re-evaluation exit stats (longterm)
  GET  /execution/quality         → price source distribution + execution stats

Authentication: Bearer token via BOT_API_TOKEN env var.
Leave BOT_API_TOKEN empty to disable auth (local dev only).
"""

import os
import sys
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../config/.env"))

from fastapi import FastAPI, HTTPException, Depends, Header, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# ── App & auth ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Wiggleworm Trading Bot API",
    description="Dashboard API for the Solana autonomous trading bot",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BOT_API_TOKEN = os.getenv("BOT_API_TOKEN", "")
_START_TIME   = datetime.now(timezone.utc)

# Shared state injected by the scheduler at startup
_state: dict = {
    "position_manager":   None,
    "funds":              {},     # fund_name → fund instance
    "solana":             None,
    "tax_tracker":        None,
    "profit_allocator":   None,
    "scalper_executor":   None,
    "longterm_executor":  None,
    "scalper_executor_live":  None,
    "longterm_executor_live": None,
    "profit_cycle":       None,
    "longterm_profit":    None,
    "stock_fund":         None,
    "bot_mode":           os.getenv("BOT_MODE", "paper"),
    "last_signals":       {},
    "last_indicators":    {},
    "profit_reset":       None,
    "lending_vault":      None,
    "prediction_stats":   {},
    "scalper_cell_mgr":   None,
    "longterm_cell_mgr":  None,
}


def inject_state(
    position_manager,
    funds: dict,
    solana,
    tax_tracker=None,
    profit_allocator=None,
    scalper_executor=None,
    longterm_executor=None,
    scalper_executor_live=None,
    longterm_executor_live=None,
    profit_cycle=None,
    longterm_profit=None,
    stock_fund=None,
    drift_client=None,
    drift_client_longterm=None,
    profit_reset=None,
    lending_vault=None,
    scalper_cell_mgr=None,
    longterm_cell_mgr=None,
) -> None:
    """Called by scheduler at startup to wire live objects in."""
    _state["position_manager"]  = position_manager
    _state["funds"]             = funds
    _state["solana"]            = solana
    _state["tax_tracker"]       = tax_tracker
    _state["profit_allocator"]  = profit_allocator
    _state["scalper_executor"]  = scalper_executor
    _state["longterm_executor"] = longterm_executor
    _state["scalper_executor_live"]  = scalper_executor_live
    _state["longterm_executor_live"] = longterm_executor_live
    _state["profit_cycle"]      = profit_cycle
    _state["longterm_profit"]   = longterm_profit
    _state["stock_fund"]        = stock_fund
    _state["drift_client"]      = drift_client
    _state["drift_client_longterm"] = drift_client_longterm
    _state["profit_reset"]      = profit_reset
    _state["lending_vault"]     = lending_vault
    _state["scalper_cell_mgr"]  = scalper_cell_mgr
    _state["longterm_cell_mgr"] = longterm_cell_mgr


def _require_auth(authorization: Optional[str] = Header(None)):
    if not BOT_API_TOKEN:
        return  # Auth disabled
    if not authorization or authorization != f"Bearer {BOT_API_TOKEN}":
        raise HTTPException(status_code=401, detail="Unauthorized")


# ── Status ────────────────────────────────────────────────────────────────────

@app.get("/status")
async def get_status(auth=Depends(_require_auth)):
    uptime_sec = (datetime.now(timezone.utc) - _START_TIME).total_seconds()
    pm = _state["position_manager"]
    open_count = len(pm.get_open_positions()) if pm else 0
    allocator = _state["profit_allocator"]
    from funds.session_filter import get_session, scalp_kelly_multiplier
    session = get_session()
    return {
        "status":                "running",
        "bot_mode":              _state["bot_mode"],
        "active_funds":          list(_state["funds"].keys()),
        "open_positions":        open_count,
        "usdc_reserve_usd":      allocator.usdc_reserve if allocator else 0.0,
        "uptime_seconds":        int(uptime_sec),
        "server_time_utc":       datetime.now(timezone.utc).isoformat(),
        "scalp_session":         session,
        "scalp_kelly_multiplier": scalp_kelly_multiplier(),
    }


# ── Positions ─────────────────────────────────────────────────────────────────

@app.get("/positions")
async def get_open_positions(auth=Depends(_require_auth)):
    pm = _state["position_manager"]
    if not pm:
        return {"positions": []}
    return {"positions": [_pos_to_dict(p) for p in pm.get_open_positions()]}


@app.get("/positions/history")
async def get_position_history(limit: int = 50, version: str = "", auth=Depends(_require_auth)):
    """Closed positions. Use ?version=s21 to exclude pre-s21 trades, or ?version=pre-s21 for old only."""
    pm = _state["position_manager"]
    if not pm:
        return {"positions": []}
    closed = [p for p in pm.get_all_positions() if p.status == "closed"]
    if version == "s21":
        closed = [p for p in closed if getattr(p, "bot_version", "") != "pre-s21"]
    elif version == "pre-s21":
        closed = [p for p in closed if getattr(p, "bot_version", "") == "pre-s21"]
    closed.sort(key=lambda p: p.opened_at or "", reverse=True)
    return {"positions": [_pos_to_dict(p) for p in closed[:limit]]}


# ── P&L ───────────────────────────────────────────────────────────────────────

@app.get("/pnl")
async def get_pnl(version: str = "", auth=Depends(_require_auth)):
    """P&L summary. Use ?version=s21 to exclude pre-s21 trades."""
    pm = _state["position_manager"]
    if not pm:
        return {}
    result = {}
    all_positions = list(pm.get_all_positions())
    if version == "s21":
        all_positions = [p for p in all_positions if getattr(p, "bot_version", "") != "pre-s21"]
    elif version == "pre-s21":
        all_positions = [p for p in all_positions if getattr(p, "bot_version", "") == "pre-s21"]
    # Include all fund types: legacy (short/long) + hedge (scalper/longterm) + aggregate
    for fund_name in ("short", "long", "scalper", "longterm", "all"):
        positions = [
            p for p in all_positions
            if (fund_name == "all" or p.fund == fund_name) and p.status == "closed"
        ]
        total_pnl = round(sum(p.pnl_usd or 0 for p in positions), 4)
        wins      = [p for p in positions if (p.pnl_usd or 0) > 0]
        losses    = [p for p in positions if (p.pnl_usd or 0) <= 0]
        wr        = round(len(wins) / len(positions) * 100, 1) if positions else 0
        avg_win   = round(sum(p.pnl_usd for p in wins) / len(wins), 4) if wins else 0
        avg_loss  = round(sum(p.pnl_usd for p in losses) / len(losses), 4) if losses else 0
        result[fund_name] = {
            "total_pnl_usd": total_pnl,
            "trade_count":   len(positions),
            "win_rate_pct":  wr,
            "avg_win_usd":   avg_win,
            "avg_loss_usd":  avg_loss,
        }
    return result


# ── Signals ───────────────────────────────────────────────────────────────────

@app.get("/signals/latest")
async def get_latest_signals(auth=Depends(_require_auth)):
    return _state.get("last_signals", {})


# ── Indicators ────────────────────────────────────────────────────────────────

@app.get("/indicators/last")
async def get_last_indicators(auth=Depends(_require_auth)):
    return _state.get("last_indicators", {})


# ── Weights ───────────────────────────────────────────────────────────────────

VALID_FUND_NAMES = ("short", "long", "scalper", "longterm")


@app.get("/weights/{fund}")
async def get_weights(fund: str, auth=Depends(_require_auth)):
    if fund not in VALID_FUND_NAMES:
        raise HTTPException(status_code=400, detail=f"fund must be one of {VALID_FUND_NAMES}")
    from engine.weights import load_strategy
    strategy = load_strategy(fund)
    return {"fund": fund, "weights": strategy.get("weights", {})}


class WeightUpdate(BaseModel):
    indicator: str
    weight:    float


@app.post("/weights/{fund}")
async def update_weight(fund: str, body: WeightUpdate, auth=Depends(_require_auth)):
    if fund not in VALID_FUND_NAMES:
        raise HTTPException(status_code=400, detail=f"fund must be one of {VALID_FUND_NAMES}")
    if body.weight < 0 or body.weight > 1:
        raise HTTPException(status_code=400, detail="weight must be between 0 and 1")
    from engine.weights import load_strategy, normalize_weights
    strategy = load_strategy(fund)
    strategy["weights"][body.indicator] = body.weight
    strategy["weights"] = normalize_weights(strategy["weights"])
    return {"fund": fund, "indicator": body.indicator,
            "new_weight": body.weight, "weights": strategy["weights"]}


# ── Mode switch ───────────────────────────────────────────────────────────────

class ModeUpdate(BaseModel):
    mode: str


@app.post("/mode")
async def set_mode(body: ModeUpdate, auth=Depends(_require_auth)):
    if body.mode not in ("paper", "live"):
        raise HTTPException(status_code=400, detail="mode must be 'paper' or 'live'")
    _state["bot_mode"] = body.mode
    return {"bot_mode": body.mode}


# ── Wallet ────────────────────────────────────────────────────────────────────

@app.get("/wallet")
async def get_wallet(auth=Depends(_require_auth)):
    solana = _state["solana"]
    if not solana or not solana.is_ready():
        return {"error": "Solana client not available", "sol": 0, "usdc": 0}
    sol_bal  = await solana.get_sol_balance()
    usdc_bal = await solana.get_usdc_balance()
    return {
        "sol_balance":    round(sol_bal, 6),
        "usdc_balance":   round(usdc_bal, 2),
        "wallet_address": solana.pubkey,
    }


# ── Tax events ────────────────────────────────────────────────────────────────

@app.get("/tax/events")
async def get_tax_events(
    start: Optional[str] = Query(None, description="ISO date filter (YYYY-MM-DD)"),
    end:   Optional[str] = Query(None, description="ISO date filter (YYYY-MM-DD)"),
    event_type: Optional[str] = Query(None, description="Filter by event type"),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    auth=Depends(_require_auth),
):
    tax = _state["tax_tracker"]
    if not tax:
        return {"events": [], "total": 0}

    start_dt = datetime.fromisoformat(start) if start else None
    end_dt   = datetime.fromisoformat(end)   if end   else None

    from dataclasses import asdict
    events = tax.get_events(start=start_dt, end=end_dt, event_type=event_type)
    total  = len(events)
    page   = events[offset: offset + limit]
    return {
        "events": [asdict(e) for e in page],
        "total":  total,
        "offset": offset,
        "limit":  limit,
    }


@app.get("/tax/koinly.csv")
async def get_koinly_csv(
    start: Optional[str] = Query(None, description="ISO date filter (YYYY-MM-DD)"),
    end:   Optional[str] = Query(None, description="ISO date filter (YYYY-MM-DD)"),
    auth=Depends(_require_auth),
):
    tax = _state["tax_tracker"]
    if not tax:
        raise HTTPException(status_code=503, detail="Tax tracker not available")

    start_dt = datetime.fromisoformat(start) if start else None
    end_dt   = datetime.fromisoformat(end)   if end   else None

    export_dir = Path(__file__).resolve().parent.parent / "logs"
    export_dir.mkdir(parents=True, exist_ok=True)
    date_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = export_dir / f"koinly_export_{date_tag}.csv"

    tax.export_koinly_csv(csv_path, start=start_dt, end=end_dt)
    return FileResponse(
        path=str(csv_path),
        media_type="text/csv",
        filename=f"koinly_export_{date_tag}.csv",
    )


# ── Portfolio allocation ──────────────────────────────────────────────────────

@app.get("/portfolio/allocation")
async def get_portfolio_allocation(auth=Depends(_require_auth)):
    """Current capital split: short fund / long fund / USDC reserve / lending."""
    pm        = _state["position_manager"]
    allocator = _state["profit_allocator"]
    funds     = _state["funds"]

    short_fund = funds.get("short")
    long_fund  = funds.get("long")

    short_balance = short_fund.paper.virtual_balance if short_fund else 0.0
    short_at_risk = pm.capital_at_risk(fund="short", mode="paper") if pm else 0.0

    long_balance  = long_fund.paper.virtual_balance  if long_fund  else 0.0
    jupsol_value  = getattr(long_fund, "_jupsol_value_usd", 0.0) if long_fund else 0.0
    vault_usdc    = getattr(long_fund, "_vault_usdc", 0.0)       if long_fund else 0.0

    reserve = allocator.usdc_reserve if allocator else 0.0

    return {
        "short_fund_cash_usd":  round(short_balance, 2),
        "short_fund_at_risk_usd": round(short_at_risk, 2),
        "long_fund_cash_usd":   round(long_balance, 2),
        "jupsol_value_usd":     round(jupsol_value, 2),
        "drift_vault_usdc":     round(vault_usdc, 2),
        "usdc_reserve_usd":     round(reserve, 2),
        "total_usd":            round(
            short_balance + short_at_risk + long_balance + jupsol_value + vault_usdc + reserve, 2
        ),
    }


@app.get("/portfolio/equity-curve")
async def get_equity_curve(auth=Depends(_require_auth)):
    """
    Returns daily equity snapshots from the paper trade log.
    Approximated from closed-position P&L running total.
    """
    pm = _state["position_manager"]
    if not pm:
        return {"curve": []}

    closed = sorted(
        [p for p in pm.get_all_positions() if p.status == "closed" and p.pnl_usd is not None],
        key=lambda p: p.closed_at or "",
    )

    STARTING_CAPITAL = float(os.getenv("CAPITAL_BASELINE_USD", "200"))
    running_total = STARTING_CAPITAL
    curve = []
    for p in closed:
        running_total += p.pnl_usd
        curve.append({
            "date":       (p.closed_at or "")[:10],
            "total_usd":  round(running_total, 2),
            "pnl_delta":  round(p.pnl_usd, 4),
            "fund":       p.fund,
            "reason":     p.exit_reason,
        })

    return {"curve": curve, "starting_capital": STARTING_CAPITAL}


# ── Manual position close ────────────────────────────────────────────────────

class ManualCloseRequest(BaseModel):
    price: Optional[float] = None  # defaults to current price if omitted

@app.post("/positions/{pos_id}/close")
async def close_position(pos_id: str, body: ManualCloseRequest = ManualCloseRequest(), auth=Depends(_require_auth)):
    """Manually close an open position (paper or live). Used for testing and manual intervention."""
    pm = _state["position_manager"]
    if not pm:
        raise HTTPException(status_code=503, detail="Position manager not ready")

    pos = pm.get_position(pos_id)
    if pos is None:
        raise HTTPException(status_code=404, detail=f"Position {pos_id} not found")
    if pos.status != "open":
        raise HTTPException(status_code=400, detail=f"Position {pos_id} already {pos.status}")

    # Determine the right executor
    fund_key = pos.fund  # "scalper" or "longterm"
    if pos.mode == "live":
        executor = _state.get(f"{fund_key}_executor_live")
    else:
        executor = _state.get(f"{fund_key}_executor")

    if not executor:
        raise HTTPException(status_code=503, detail=f"No executor for {fund_key}/{pos.mode}")

    # Use provided price or fetch current price
    price = body.price
    if price is None:
        try:
            from funds.base_fund import fetch_sol_price
            price = await fetch_sol_price()
        except Exception:
            raise HTTPException(status_code=500, detail="Cannot determine current price; provide price in body")

    result = await executor._close_position(pos_id, price, "manual")
    if result is None:
        raise HTTPException(status_code=500, detail="Close failed — position may already be closed")

    return {"closed": True, "position": _pos_to_dict(pm.get_position(pos_id)), "pnl": result}


# ── Drift withdraw ────────────────────────────────────────────────────────────

class WithdrawRequest(BaseModel):
    amount_usdc: float
    fund: str = "scalper"  # "scalper" or "longterm"
    sub_account_id: int = 0

@app.post("/drift/withdraw")
async def drift_withdraw(body: WithdrawRequest, auth=Depends(_require_auth)):
    """Withdraw USDC from Drift account back to wallet."""
    if body.fund == "longterm":
        drift = _state.get("drift_client_longterm")
    else:
        drift = _state.get("drift_client")
    if not drift:
        raise HTTPException(status_code=503, detail=f"Drift client for {body.fund} not available")
    if body.amount_usdc <= 0:
        raise HTTPException(status_code=400, detail="Amount must be positive")
    sig = await drift.withdraw_usdc(body.amount_usdc, sub_account_id=body.sub_account_id)
    if sig is None:
        raise HTTPException(status_code=500, detail="Withdrawal failed — check logs")
    return {"withdrawn": True, "fund": body.fund, "amount_usdc": body.amount_usdc, "sub_account_id": body.sub_account_id, "tx_sig": sig}


# ── Lending status ────────────────────────────────────────────────────────────

@app.get("/lending/status")
async def get_lending_status(auth=Depends(_require_auth)):
    long_fund = _state["funds"].get("long")
    if not long_fund:
        return {"error": "Long fund not active"}
    if not hasattr(long_fund, "lending_status"):
        return {"error": "Long fund does not support lending"}
    return long_fund.lending_status()


# ── Internal helpers ──────────────────────────────────────────────────────────

def _pos_to_dict(pos) -> dict:
    d = {
        "id":               pos.id,
        "fund":             pos.fund,
        "mode":             pos.mode,
        "status":           pos.status,
        "direction":        pos.direction,
        "symbol":           pos.symbol,
        "entry_price":      pos.entry_price,
        "exit_price":       pos.exit_price,
        "size_usd":         pos.size_usd,
        "leverage":         pos.leverage,
        "stop_loss_price":  pos.stop_loss_price,
        "take_profit_price": pos.take_profit_price,
        "pnl_usd":          pos.pnl_usd,
        "pnl_pct":          pos.pnl_pct,
        "tier":             pos.tier,
        "trailing_active":  pos.trailing_active,
        "trail_stop_loss":  pos.trail_stop_loss,
        "opened_at":        pos.opened_at,
        "closed_at":        pos.closed_at,
        "exit_reason":      pos.exit_reason,
    }
    if hasattr(pos, "hedge_pair_id") and pos.hedge_pair_id:
        d["hedge_pair_id"] = pos.hedge_pair_id
    if hasattr(pos, "bot_version") and pos.bot_version:
        d["bot_version"] = pos.bot_version
    return d


# ── Standalone run ────────────────────────────────────────────────────────────

# ── Profit cycle endpoints ────────────────────────────────────────────────────

@app.get("/profit-cycle")
async def get_profit_cycle(auth=Depends(_require_auth)):
    """Current scalper 30-day profit cycle status."""
    pc = _state.get("profit_cycle")
    if not pc:
        return {"error": "Profit cycle not active"}
    return pc.status()


@app.post("/profit-cycle/pull")
async def pull_profit_cycle(auth=Depends(_require_auth)):
    """Manual profit withdrawal during the 24h staged window."""
    pc = _state.get("profit_cycle")
    if not pc:
        raise HTTPException(status_code=503, detail="Profit cycle not active")
    result = pc.manual_pull()
    if result is None:
        raise HTTPException(status_code=400,
                            detail="Cannot pull: cycle not in staged state or no profit")
    longterm_bot = _state["funds"].get("longterm")
    if longterm_bot and hasattr(longterm_bot, "receive_capital"):
        longterm_bot.receive_capital(result["longterm_amount"], source="scalper_profit_pull")
    return result


@app.get("/overview")
async def get_overview(auth=Depends(_require_auth)):
    """Combined dual-bot overview."""
    pm = _state["position_manager"]
    funds = _state["funds"]
    scalper_ex = _state.get("scalper_executor")
    longterm_ex = _state.get("longterm_executor")
    pc = _state.get("profit_cycle")
    lp = _state.get("longterm_profit")

    scalper = funds.get("scalper")
    longterm = funds.get("longterm")

    scalper_ex_live = _state.get("scalper_executor_live")
    longterm_ex_live = _state.get("longterm_executor_live")

    result = {
        "mode": _state["bot_mode"],
        "uptime_seconds": int((datetime.now(timezone.utc) - _START_TIME).total_seconds()),
        "scalper": {
            "paper_balance": round(scalper.paper.virtual_balance, 2) if scalper else 0,
            "paper_positions": scalper_ex.active_count() if scalper_ex else 0,
            "paper_stats": scalper_ex.stats() if scalper_ex else {},
            "last_signal": scalper._last_signal.signal_label if scalper and scalper._last_signal else None,
        },
        "longterm": {
            "paper_balance": round(longterm.paper.virtual_balance, 2) if longterm else 0,
            "paper_positions": longterm_ex.active_count() if longterm_ex else 0,
            "paper_stats": longterm_ex.stats() if longterm_ex else {},
            "last_signal": longterm._last_signal.signal_label if longterm and longterm._last_signal else None,
        },
        "profit_cycle": pc.status() if pc else None,
        "longterm_profit": lp.status() if lp else None,
        "profit_reset": _state["profit_reset"].status() if _state.get("profit_reset") else None,
        "lending_vault": _state["lending_vault"].status() if _state.get("lending_vault") else None,
        "stock_fund": _state["stock_fund"].status() if _state.get("stock_fund") else None,
        "total_open_positions": len(pm.get_open_positions()) if pm else 0,
        "prediction_stats": _state.get("prediction_stats") or None,
    }

    # Add live stats if in dual/live mode
    if scalper_ex_live:
        result["scalper"]["live_balance"] = round(scalper_ex_live.paper.virtual_balance, 2)
        result["scalper"]["live_positions"] = scalper_ex_live.active_count()
        result["scalper"]["live_stats"] = scalper_ex_live.stats()
    if longterm_ex_live:
        result["longterm"]["live_balance"] = round(longterm_ex_live.paper.virtual_balance, 2)
        result["longterm"]["live_positions"] = longterm_ex_live.active_count()
        result["longterm"]["live_stats"] = longterm_ex_live.stats()

    return result


# ── Stock Fund endpoints ─────────────────────────────────────────────────

@app.get("/stock-fund")
async def get_stock_fund(auth=Depends(_require_auth)):
    """Stock fund portfolio status — USDC balance, holdings, yield, trade count."""
    sf = _state.get("stock_fund")
    if not sf:
        return {"error": "Stock fund not active (not in hedge mode)"}
    return sf.status()


@app.get("/stock-fund/trades")
async def get_stock_fund_trades(
    limit: int = Query(50, ge=1, le=500),
    auth=Depends(_require_auth),
):
    """Stock fund trade history."""
    sf = _state.get("stock_fund")
    if not sf:
        return {"trades": []}
    return {"trades": sf.trade_history(limit=limit)}


@app.get("/stock-fund/signals")
async def get_stock_fund_signals(auth=Depends(_require_auth)):
    """Latest stock fund signal evaluations (cached from last check)."""
    sf = _state.get("stock_fund")
    if not sf:
        return {"signals": {}}
    return {"signals": sf.last_signals()}


# ── Profit Reset endpoints ──────────────────────────────────────────────────

@app.get("/profit-reset")
async def get_profit_reset(auth=Depends(_require_auth)):
    """Profit reset lifetime stats — extractions, routing totals, recent events."""
    pr = _state.get("profit_reset")
    if not pr:
        return {"error": "Profit reset manager not active"}
    return pr.status()


# ── Lending Vault endpoints ────────────────────────────────────────────────

@app.get("/lending-vault")
async def get_lending_vault(auth=Depends(_require_auth)):
    """Full JitoSOL lending vault status."""
    lv = _state.get("lending_vault")
    if not lv:
        return {"error": "Lending vault not active"}
    return lv.status()


@app.get("/lending-vault/health")
async def get_lending_vault_health(auth=Depends(_require_auth)):
    """Real-time health check for the lending vault."""
    lv = _state.get("lending_vault")
    if not lv:
        return {"error": "Lending vault not active"}
    health = await lv.check_health()
    return health or {"health_ratio_pct": lv._state.health_ratio_pct, "status": lv._state.status}


@app.post("/lending-vault/deleverage")
async def lending_vault_deleverage(auth=Depends(_require_auth)):
    """Manual partial deleverage — sell some JitoSOL to reduce borrow."""
    lv = _state.get("lending_vault")
    if not lv:
        raise HTTPException(status_code=503, detail="Lending vault not active")
    result = await lv.deleverage(pct=0.25)
    return result


@app.post("/lending-vault/deleverage-full")
async def lending_vault_deleverage_full(auth=Depends(_require_auth)):
    """Emergency full unwind — sell all JitoSOL, repay all borrows."""
    lv = _state.get("lending_vault")
    if not lv:
        raise HTTPException(status_code=503, detail="Lending vault not active")
    result = await lv.deleverage_full()
    return result


# ── Learning endpoints ───────────────────────────────────────────────────────

@app.get("/learning/status")
async def get_learning_status(auth=Depends(_require_auth)):
    """Live learner status — confidence adjustments, lesson stats, last refresh."""
    try:
        from engine.live_learner import get_learner_stats
        return get_learner_stats()
    except Exception as e:
        return {"error": str(e), "status": "not_loaded"}


@app.post("/learning/refresh")
async def trigger_learning_refresh(auth=Depends(_require_auth)):
    """Force an immediate learning refresh from Memory Cortex."""
    try:
        from engine.live_learner import refresh_from_memory
        import engine.live_learner as ll
        ll._last_refresh = 0  # Reset rate limit to allow immediate refresh
        result = refresh_from_memory()
        return {"refreshed": True, **result}
    except Exception as e:
        return {"error": str(e), "refreshed": False}


@app.get("/adaptive/params")
async def get_adaptive_params(auth=Depends(_require_auth)):
    """Current adaptive trading parameters — hold times, signal intervals, concurrent limits."""
    try:
        from engine.adaptive_params import get_adaptive_manager
        return get_adaptive_manager().get_stats()
    except Exception as e:
        return {"error": str(e), "status": "not_loaded"}


# ── Prediction evaluation endpoints ──────────────────────────────────────────

@app.get("/predictions/stats")
async def get_prediction_stats(auth=Depends(_require_auth)):
    """Prediction evaluation stats — learning rate, accuracy by fund/regime/signal."""
    stats = _state.get("prediction_stats", {})
    if not stats:
        return {"status": "no_data", "message": "No predictions evaluated yet"}
    return stats


@app.get("/predictions/recent")
async def get_recent_predictions(
    limit: int = Query(20, ge=1, le=100),
    auth=Depends(_require_auth),
):
    """Recent prediction records with outcomes."""
    try:
        from engine.prediction_logger import get_logger as _get_pred_logger
        pred_logger = _get_pred_logger()
        records = pred_logger._load_recent(hours=48)
        # Return most recent first
        records.sort(key=lambda r: r.get("timestamp", ""), reverse=True)
        return {"predictions": records[:limit], "total_48h": len(records)}
    except Exception as e:
        return {"error": str(e)}


@app.get("/reports/latest")
async def get_latest_report(auth=Depends(_require_auth)):
    """Latest automated trading activity report."""
    report_path = Path(os.path.dirname(__file__)) / "../logs/reports/latest.json"
    if report_path.exists():
        return json.loads(report_path.read_text())
    return {"error": "No report generated yet"}


# ── Memory endpoints ─────────────────────────────────────────────────────────

@app.get("/memory/signals")
async def get_memory_signals(
    fund: Optional[str] = Query(None, description="Filter by fund (short/long/scalper/longterm)"),
    k: int = Query(10, ge=1, le=100),
    auth=Depends(_require_auth),
):
    """Return last K composite signal memories from FAISS. Optionally filter by fund tag."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from memory_bridge import query_signals
        results = query_signals("composite signal", k=k, fund=fund, track=True)
        return {
            "results": [
                {
                    "text": r.get("text", ""),
                    "score": r.get("score", 0),
                    "tags": r.get("tags", []),
                    "created_at": r.get("created_at", 0),
                }
                for r in results
            ],
            "count": len(results),
        }
    except Exception as e:
        logger.warning(f"Memory signals endpoint error: {e}")
        return {"results": [], "count": 0, "error": str(e)}


@app.get("/memory/search")
async def memory_search(
    q: str = Query(..., description="Semantic search query"),
    k: int = Query(5, ge=1, le=50),
    auth=Depends(_require_auth),
):
    """Semantic search across composite signals and Grok reasoning memories."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from memory_bridge import query_similar_context
        results = query_similar_context(q, k=k, track=True)
        return {
            "results": [
                {
                    "text": r.get("text", ""),
                    "score": r.get("score", 0),
                    "tier": r.get("tier", ""),
                    "tier_name": r.get("tier_name", ""),
                    "tags": r.get("tags", []),
                    "created_at": r.get("created_at", 0),
                }
                for r in results
            ],
            "count": len(results),
            "query": q,
        }
    except Exception as e:
        logger.warning(f"Memory search endpoint error: {e}")
        return {"results": [], "count": 0, "query": q, "error": str(e)}


@app.get("/memory/insights")
async def get_received_insights(auth=Depends(_require_auth)):
    """Return cross-pollination insights received from Memory Cortex push stream."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from memory_bridge import get_received_insights
        insights = get_received_insights()
        return {
            "insights": insights,
            "count": len(insights),
            "consumer_active": True,
        }
    except Exception as e:
        logger.warning(f"Memory insights endpoint error: {e}")
        return {"insights": [], "count": 0, "consumer_active": False, "error": str(e)}


@app.get("/memory/feedback-loop")
async def get_feedback_loop_status(auth=Depends(_require_auth)):
    """Return the full feedback loop status: outcomes, insights received, learner stats."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from memory_bridge import get_received_insights, get_trading_learning_report
        from engine.live_learner import get_learner_stats
        return {
            "learner_stats": get_learner_stats(),
            "received_insights_count": len(get_received_insights()),
            "learning_report": get_trading_learning_report(),
        }
    except Exception as e:
        logger.warning(f"Feedback loop status error: {e}")
        return {"error": str(e)}


# ── Market conditions endpoints ─────────────────────────────────────────────

@app.get("/market/setups")
async def market_setups(_=Depends(_require_auth)):
    """Current market setup scanner results — dangerous pattern detection."""
    try:
        from funds.setup_scanner import scan_setups
        result = await scan_setups()
        return {
            "setups_detected": result.setups_detected,
            "position_size_mult": result.position_size_mult,
            "confidence_threshold": result.confidence_threshold,
            "blocked_directions": result.blocked_directions,
            "btc_confirmation": result.btc_confirmation,
            "spread_fade_bias": result.spread_fade_bias,
            "description": result.description,
            "metrics": result.metrics,
        }
    except Exception as e:
        logger.warning(f"Setup scanner endpoint error: {e}")
        return {"setups_detected": [], "error": str(e)}


@app.get("/reeval/stats")
async def reeval_stats(_=Depends(_require_auth)):
    """Signal re-evaluation stats for longterm fund."""
    try:
        lt = _state.get("funds", {}).get("longterm")
        reeval_exits = lt.reeval_exits if lt and hasattr(lt, "reeval_exits") else 0
        # Get re-eval closed positions from PM
        pm = _state.get("position_manager")
        reeval_closed = []
        if pm:
            for p in pm.get_all_positions(fund="longterm"):
                if p.status == "closed" and p.exit_reason in ("reeval_flip", "reeval_neutral"):
                    reeval_closed.append({
                        "id": p.id,
                        "direction": p.direction,
                        "reason": p.exit_reason,
                        "pnl_usd": p.pnl_usd,
                        "opened_at": p.opened_at,
                        "closed_at": p.closed_at,
                    })
        return {
            "reeval_exits_total": reeval_exits,
            "reeval_flip": sum(1 for r in reeval_closed if r["reason"] == "reeval_flip"),
            "reeval_neutral": sum(1 for r in reeval_closed if r["reason"] == "reeval_neutral"),
            "recent": reeval_closed[-10:],
        }
    except Exception as e:
        return {"reeval_exits_total": 0, "error": str(e)}


@app.get("/execution/quality")
async def execution_quality(_=Depends(_require_auth)):
    """Price source distribution and execution quality stats."""
    try:
        from funds.base_fund import get_price_source_stats
        price_stats = get_price_source_stats()
        total = sum(price_stats.values()) or 1
        return {
            "price_source_counts": price_stats,
            "price_source_pct": {k: round(v / total * 100, 1) for k, v in price_stats.items()},
            "total_price_fetches": total,
        }
    except Exception as e:
        return {"price_source_counts": {}, "error": str(e)}


@app.get("/market/regime")
async def market_regime(_=Depends(_require_auth)):
    """Current market regime classification — trending_up/down/choppy."""
    try:
        from engine.regime_detector import detect_regime
        result = await detect_regime()
        return {
            "regime": result.regime,
            "confidence": result.confidence,
            "weight_adjustments": result.weight_adjustments,
            "metrics": result.metrics,
            "description": result.description,
            "transition_warning": result.transition_warning,
            "transition_type": result.transition_type,
        }
    except Exception as e:
        logger.warning(f"Regime detector endpoint error: {e}")
        return {"regime": "unknown", "error": str(e)}


@app.get("/cells")
async def get_cells(auth=Depends(_require_auth)):
    """Cell division status for all funds."""
    result = {"enabled": False, "funds": {}}
    for fund_key in ("scalper", "longterm"):
        mgr = _state.get(f"{fund_key}_cell_mgr")
        if mgr:
            result["enabled"] = True
            result["funds"][fund_key] = mgr.status()
    return result


@app.get("/cells/{fund}")
async def get_cells_fund(fund: str, auth=Depends(_require_auth)):
    """Detailed cell division status for a specific fund."""
    if fund not in ("scalper", "longterm"):
        raise HTTPException(status_code=400, detail="fund must be 'scalper' or 'longterm'")
    mgr = _state.get(f"{fund}_cell_mgr")
    if not mgr:
        return {"enabled": False, "fund": fund, "message": "Cell division not enabled"}
    return mgr.status()


@app.get("/watchdog")
async def get_watchdog(auth=Depends(_require_auth)):
    """Latest watchdog health check results."""
    watchdog_path = Path(__file__).parent.parent / "logs" / "watchdog_latest.json"
    if not watchdog_path.exists():
        return {"error": "No watchdog data yet", "status": "unknown"}
    try:
        return json.loads(watchdog_path.read_text())
    except Exception as e:
        return {"error": str(e), "status": "unknown"}


@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics():
    """Prometheus-compatible metrics endpoint (text exposition format).

    No auth required — standard for /metrics scraping.
    """
    lines = []

    def g(name, value, help_text="", labels=None):
        """Emit a gauge metric."""
        if help_text:
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} gauge")
        if labels:
            lbl = ",".join(f'{k}="{v}"' for k, v in labels.items())
            lines.append(f"{name}{{{lbl}}} {value}")
        else:
            lines.append(f"{name} {value}")

    # ── Bot status ──
    g("trading_bot_up", 1, "Whether the trading bot is running")

    # ── Paper portfolio balances ──
    try:
        for fund_name, fund_obj in (_state.get("funds") or {}).items():
            if hasattr(fund_obj, "paper") and fund_obj.paper:
                g("trading_bot_balance_usd", round(fund_obj.paper.virtual_balance, 2),
                  "Current paper portfolio balance in USD",
                  {"fund": fund_name})
    except Exception:
        pass

    # ── Open positions ──
    try:
        for fund_name, fund_obj in (_state.get("funds") or {}).items():
            if hasattr(fund_obj, "pm"):
                open_count = len(fund_obj.pm.get_open_positions())
                g("trading_bot_open_positions", open_count,
                  "Number of open positions", {"fund": fund_name})
    except Exception:
        pass

    # ── P&L from position history ──
    try:
        for fund_name, fund_obj in (_state.get("funds") or {}).items():
            if hasattr(fund_obj, "pm"):
                closed = fund_obj.pm.get_closed_positions()
                total_pnl = sum(p.get("pnl_usd", 0) for p in closed)
                wins = sum(1 for p in closed if p.get("pnl_usd", 0) > 0)
                losses = sum(1 for p in closed if p.get("pnl_usd", 0) < 0)
                g("trading_bot_total_pnl_usd", round(total_pnl, 2),
                  "Total realized P&L in USD", {"fund": fund_name})
                g("trading_bot_trades_won", wins,
                  "Number of winning trades", {"fund": fund_name})
                g("trading_bot_trades_lost", losses,
                  "Number of losing trades", {"fund": fund_name})
    except Exception:
        pass

    # ── Live learner stats ──
    try:
        from engine.live_learner import get_learner_stats
        ls = get_learner_stats()
        g("trading_bot_learner_adjustments_active", ls.get("adjustments_active", 0),
          "Number of active confidence adjustments")
        g("trading_bot_learner_kill_switches", ls.get("kill_switches_active", 0),
          "Number of active kill switches")
        g("trading_bot_learner_big_losses", ls.get("big_losses_reported", 0),
          "Number of big loss events reported")
        g("trading_bot_learner_lessons_applied", ls.get("lessons_applied", 0),
          "Number of lessons applied from memory")
        last_refresh = ls.get("last_refresh")
        if last_refresh:
            g("trading_bot_learner_last_refresh_timestamp", last_refresh,
              "Unix timestamp of last learner refresh")
    except Exception:
        pass

    # ── Signal re-evaluation exits ──
    try:
        lt = _state.get("funds", {}).get("longterm")
        if lt and hasattr(lt, "reeval_exits"):
            g("trading_bot_reeval_exits_total", lt.reeval_exits,
              "Total signal re-evaluation exits (longterm fund)")
    except Exception:
        pass

    # ── Price source distribution ──
    try:
        from funds.base_fund import get_price_source_stats
        for source, count in get_price_source_stats().items():
            g("trading_bot_price_source_fetches", count,
              "Price fetch count by source", {"source": source})
    except Exception:
        pass

    # ── Cell division metrics ──
    for fund_key in ("scalper", "longterm"):
        mgr = _state.get(f"{fund_key}_cell_mgr")
        if mgr:
            g("trading_bot_cells_total", len(mgr.cells),
              "Total cells per fund", {"fund": fund_key})
            g("trading_bot_cell_paper_balance_usd", round(mgr.total_paper_balance, 2),
              "Total paper balance across cells", {"fund": fund_key})
            for cell in mgr.cells:
                labels = {"fund": fund_key, "cell_id": str(cell.cell_id)}
                if cell.paper:
                    g("trading_bot_cell_balance_usd", round(cell.paper.virtual_balance, 2),
                      "Per-cell paper balance", labels)
                if cell.executor:
                    g("trading_bot_cell_active_positions", cell.executor.active_count(),
                      "Per-cell active positions", labels)

    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
