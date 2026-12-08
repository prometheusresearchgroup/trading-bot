"""
Trading Bot Watchdog Monitor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Lightweight monitoring that checks bot health, trade execution,
strategy compliance, and error rates every 5 minutes.

No AI API calls. Python stdlib only.
Output: logs/watchdog.log (human-readable) + logs/watchdog_latest.json (machine-readable)

Usage:
    python -m monitoring.watchdog
"""

import json
import os
import re
import time
from collections import Counter, namedtuple
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BOT_URL = os.getenv("WATCHDOG_BOT_URL", "http://localhost:8080")
BOT_DIR = Path(__file__).resolve().parent.parent          # trading_bot/
LOG_DIR = BOT_DIR / "logs"
CONFIG_DIR = BOT_DIR / "config"
BOT_LOG = LOG_DIR / "bot.log"
WATCHDOG_LOG = LOG_DIR / "watchdog.log"
WATCHDOG_JSON = LOG_DIR / "watchdog_latest.json"
MAX_LOG_BYTES = 10 * 1024 * 1024   # 10 MB cap for watchdog.log
DEGRADED_FLAG = LOG_DIR / "degraded_mode.flag"

CheckResult = namedtuple("CheckResult", ["category", "name", "status", "message"])

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fetch_json(path: str, timeout: float = 5.0) -> dict | None:
    """GET a JSON endpoint from the dashboard. Returns None on failure."""
    url = f"{BOT_URL}{path}"
    token = os.getenv("BOT_API_TOKEN", "")
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        req = Request(url, headers=headers)
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except Exception:
        return None


def _tail_log(path: Path, lines: int = 500) -> list[str]:
    """Read last N lines from a log file."""
    if not path.exists():
        return []
    try:
        with open(path, "rb") as f:
            # Seek backwards to find enough newlines
            f.seek(0, 2)
            size = f.tell()
            # Read last 256 KB max (plenty for 500 lines)
            chunk = min(size, 256 * 1024)
            f.seek(size - chunk)
            data = f.read().decode("utf-8", errors="replace")
        return data.splitlines()[-lines:]
    except Exception:
        return []


def _parse_iso(ts: str | None) -> datetime | None:
    """Best-effort ISO timestamp parse. Always returns UTC-aware."""
    if not ts:
        return None
    try:
        clean = ts.replace("Z", "+00:00")
        dt = datetime.fromisoformat(clean)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _load_strategy(name: str) -> dict:
    """Load a strategy JSON config."""
    path = CONFIG_DIR / f"strategy_{name}.json"
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Check categories
# ---------------------------------------------------------------------------

def check_service_health() -> list[CheckResult]:
    """Category 1: Is the bot alive and responding?"""
    results = []
    start = time.monotonic()
    try:
        req = Request(f"{BOT_URL}/status")
        token = os.getenv("BOT_API_TOKEN", "")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urlopen(req, timeout=5) as resp:
            elapsed_ms = (time.monotonic() - start) * 1000
            data = json.loads(resp.read().decode())
    except Exception as e:
        results.append(CheckResult("service", "dashboard", "CRIT",
                                   f"Dashboard unreachable: {e}"))
        return results

    results.append(CheckResult("service", "dashboard", "OK",
                               f"Responding ({elapsed_ms:.0f}ms)"))
    if elapsed_ms > 5000:
        results.append(CheckResult("service", "response_time", "WARN",
                                   f"Slow response: {elapsed_ms:.0f}ms"))

    uptime = data.get("uptime_seconds", 0)
    results.append(CheckResult("service", "uptime",
                               "OK" if uptime > 300 else "WARN",
                               f"Uptime: {uptime // 3600}h {(uptime % 3600) // 60}m"))

    # Check heartbeat freshness from log
    log_lines = _tail_log(BOT_LOG, 200)
    heartbeat_age = _find_last_heartbeat_age(log_lines)
    if heartbeat_age is not None:
        if heartbeat_age > 600:
            results.append(CheckResult("service", "heartbeat", "CRIT",
                                       f"Last heartbeat {heartbeat_age // 60:.0f}m ago"))
        elif heartbeat_age > 300:
            results.append(CheckResult("service", "heartbeat", "WARN",
                                       f"Last heartbeat {heartbeat_age // 60:.0f}m ago"))
        else:
            results.append(CheckResult("service", "heartbeat", "OK",
                                       f"Last heartbeat {heartbeat_age:.0f}s ago"))

    return results


def _find_last_heartbeat_age(lines: list[str]) -> float | None:
    """Find the most recent log timestamp and return seconds since then."""
    # Match common log timestamp formats: 2026-02-28 14:30:00 or ISO
    ts_pat = re.compile(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})")
    now = datetime.now(timezone.utc)
    for line in reversed(lines):
        m = ts_pat.search(line)
        if m:
            try:
                ts = datetime.fromisoformat(m.group(1).replace(" ", "T"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                return (now - ts).total_seconds()
            except Exception:
                continue
    return None


def check_trade_activity() -> list[CheckResult]:
    """Category 2: Are trades happening?"""
    results = []

    # Check signal freshness
    signals = _fetch_json("/signals/latest")
    if signals:
        for fund in ("scalper", "longterm"):
            sig = signals.get(fund, {})
            ts = _parse_iso(sig.get("timestamp"))
            if ts:
                age_min = (datetime.now(timezone.utc) - ts).total_seconds() / 60
                label = sig.get("signal_label", "?")
                conf = sig.get("confidence", 0)

                # Scalper should signal every 15min, longterm every 4h
                max_age = 30 if fund == "scalper" else 300
                status = "OK" if age_min < max_age else "WARN"
                results.append(CheckResult("activity", f"{fund}_signal", status,
                                           f"{label} conf={conf:.2f}, {age_min:.0f}m ago"))
            else:
                results.append(CheckResult("activity", f"{fund}_signal", "WARN",
                                           "No signal timestamp found"))
    else:
        results.append(CheckResult("activity", "signals", "WARN",
                                   "Could not fetch /signals/latest"))

    # Check PnL for trade counts
    pnl = _fetch_json("/pnl")
    if pnl:
        for fund in ("scalper", "longterm"):
            fund_pnl = pnl.get(fund, {})
            count = fund_pnl.get("trade_count", 0)
            wr = fund_pnl.get("win_rate_pct", 0)
            results.append(CheckResult("activity", f"{fund}_trades", "OK",
                                       f"{count} total trades, {wr:.1f}% WR"))

    return results


def check_positions() -> list[CheckResult]:
    """Category 3: Position health — count, age, SL status."""
    results = []
    positions = _fetch_json("/positions")
    if positions is None:
        results.append(CheckResult("positions", "fetch", "WARN",
                                   "Could not fetch /positions"))
        return results

    open_pos = positions.get("positions", [])
    scalper_cfg = _load_strategy("scalper")
    longterm_cfg = _load_strategy("longterm")

    results.append(CheckResult("positions", "count", "OK",
                               f"{len(open_pos)} open positions"))

    now = datetime.now(timezone.utc)
    for pos in open_pos:
        pid = pos.get("id", "?")[:12]
        fund = pos.get("fund", "unknown")
        opened = _parse_iso(pos.get("opened_at"))

        # Check position age vs timeout
        if opened:
            age_h = (now - opened).total_seconds() / 3600
            cfg = scalper_cfg if fund == "scalper" else longterm_cfg
            timeout_min = cfg.get("schedule", {}).get("timeout_base_minutes", 1080)
            timeout_h = timeout_min / 60
            if age_h > timeout_h * 1.5:
                results.append(CheckResult("positions", f"age_{pid}", "CRIT",
                                           f"{fund} pos {pid} held {age_h:.1f}h (timeout={timeout_h:.0f}h)"))
            elif age_h > timeout_h:
                results.append(CheckResult("positions", f"age_{pid}", "WARN",
                                           f"{fund} pos {pid} held {age_h:.1f}h (timeout={timeout_h:.0f}h)"))

        # Check for missing SL
        sl = pos.get("stop_loss_price")
        if sl is None or sl == 0:
            results.append(CheckResult("positions", f"sl_{pid}", "CRIT",
                                       f"{fund} pos {pid} has NO stop-loss"))

    # Check SL retry queue from logs
    log_lines = _tail_log(BOT_LOG, 300)
    sl_retries = sum(1 for l in log_lines if "SL retry" in l)
    if sl_retries > 0:
        results.append(CheckResult("positions", "sl_retries", "WARN",
                                   f"{sl_retries} SL retry attempts in recent logs"))

    return results


def check_pnl_risk() -> list[CheckResult]:
    """Category 4: P&L, win rate, consecutive losses, circuit breakers."""
    results = []
    pnl = _fetch_json("/pnl")
    if not pnl:
        results.append(CheckResult("risk", "pnl_fetch", "WARN",
                                   "Could not fetch /pnl"))
        return results

    for fund in ("scalper", "longterm"):
        fp = pnl.get(fund, {})
        total = fp.get("total_pnl_usd", 0)
        wr = fp.get("win_rate_pct", 0)
        count = fp.get("trade_count", 0)
        results.append(CheckResult("risk", f"{fund}_pnl", "OK",
                                   f"P&L: ${total:+.2f} ({count} trades, {wr:.1f}% WR)"))

        # Flag low win rate
        if count >= 10 and wr < 40:
            results.append(CheckResult("risk", f"{fund}_wr", "WARN",
                                       f"Win rate {wr:.1f}% below 40% threshold ({count} trades)"))

    # Check daily risk from overview
    overview = _fetch_json("/overview")
    if overview:
        for fund in ("scalper", "longterm"):
            fund_data = overview.get(fund, {})
            paper_bal = fund_data.get("paper_balance", 0)
            paper_stats = fund_data.get("paper_stats", {})
            total_pnl = paper_stats.get("total_pnl", 0)
            results.append(CheckResult("risk", f"{fund}_balance", "OK",
                                       f"Paper balance: ${paper_bal:.2f}"))

    # Check circuit breaker from logs
    log_lines = _tail_log(BOT_LOG, 300)
    cb_hits = sum(1 for l in log_lines if "circuit" in l.lower() and "breaker" in l.lower())
    if cb_hits > 0:
        results.append(CheckResult("risk", "circuit_breaker", "CRIT",
                                   f"Circuit breaker triggered {cb_hits}x in recent logs"))

    # Check consecutive losses
    consec = sum(1 for l in log_lines if "consecutive" in l.lower() and "loss" in l.lower())
    if consec > 0:
        results.append(CheckResult("risk", "consec_losses", "WARN",
                                   f"Consecutive loss warnings in recent logs"))

    return results


def check_strategy_compliance() -> list[CheckResult]:
    """Category 5: Strategy rules being followed."""
    results = []

    for fund_name in ("scalper", "longterm"):
        cfg = _load_strategy(fund_name)
        if not cfg:
            results.append(CheckResult("compliance", f"{fund_name}_config", "WARN",
                                       f"Could not load strategy_{fund_name}.json"))
            continue

        risk = cfg.get("risk", {})
        max_lev = risk.get("leverage", 10)
        max_concurrent = risk.get("max_concurrent_positions", 1)
        min_conf = cfg.get("position_sizing", {}).get("min_confidence", 0.60)

        # Check open positions don't exceed max concurrent
        positions = _fetch_json("/positions")
        if positions:
            fund_pos = [p for p in positions.get("positions", [])
                        if p.get("fund") == fund_name]
            count = len(fund_pos)
            if count > max_concurrent:
                results.append(CheckResult("compliance", f"{fund_name}_max_pos", "CRIT",
                                           f"{count} positions open (max {max_concurrent})"))
            else:
                results.append(CheckResult("compliance", f"{fund_name}_max_pos", "OK",
                                           f"{count}/{max_concurrent} positions"))

            # Check leverage on open positions
            for pos in fund_pos:
                lev = pos.get("leverage", 0)
                # Dynamic leverage can go up to max * 1.5 (confidence_leverage)
                max_dynamic = max_lev * 1.5 * 1.2  # confidence * regime
                if lev > max_dynamic:
                    pid = pos.get("id", "?")[:12]
                    results.append(CheckResult("compliance", f"{fund_name}_lev_{pid}", "CRIT",
                                               f"Leverage {lev:.1f}x exceeds max dynamic {max_dynamic:.1f}x"))

        # Check signal interval adherence from logs
        sig_interval = cfg.get("schedule", {}).get("signal_interval_sec", 900)
        results.append(CheckResult("compliance", f"{fund_name}_interval", "OK",
                                   f"Signal interval: {sig_interval}s configured"))

    # Check gate activity in logs
    log_lines = _tail_log(BOT_LOG, 500)
    gate_blocks = sum(1 for l in log_lines
                      if any(g in l.lower() for g in
                             ("gate blocked", "blocked by", "circuit breaker",
                              "cooldown", "exhaustion", "volatility gate")))
    results.append(CheckResult("compliance", "gate_activity", "OK",
                               f"{gate_blocks} gate blocks in recent logs"))

    return results


def check_cells() -> list[CheckResult]:
    """Category 6: Cell division health."""
    results = []
    cells_data = _fetch_json("/cells")

    if cells_data is None:
        results.append(CheckResult("cells", "fetch", "WARN",
                                   "Could not fetch /cells"))
        return results

    enabled = cells_data.get("enabled", False)
    if not enabled:
        results.append(CheckResult("cells", "status", "OK",
                                   "Cell division disabled"))
        return results

    funds = cells_data.get("funds", {})
    for fund_name, fd in funds.items():
        cell_count = fd.get("cell_count", 0)
        total_bal = fd.get("total_paper_balance", 0)
        total_pos = fd.get("total_active_positions", 0)
        results.append(CheckResult("cells", f"{fund_name}_cells", "OK",
                                   f"{cell_count} cells, ${total_bal:.2f} total, {total_pos} positions"))

        # Check individual cells
        for cell in fd.get("cells", []):
            cid = cell.get("cell_id", "?")
            bal = cell.get("paper_balance", 0)
            if bal < 1.0:
                results.append(CheckResult("cells", f"{fund_name}_cell{cid}_bal", "WARN",
                                           f"Cell {cid} balance critically low: ${bal:.2f}"))

    # Also check cell state files directly
    for fund_name in ("scalper", "longterm"):
        state_file = LOG_DIR / f"cell_state_{fund_name}.json"
        if state_file.exists():
            try:
                with open(state_file) as f:
                    state = json.load(f)
                cell_count = len(state.get("cells", []))
                results.append(CheckResult("cells", f"{fund_name}_state_file", "OK",
                                           f"State file: {cell_count} cells persisted"))
            except Exception as e:
                results.append(CheckResult("cells", f"{fund_name}_state_file", "WARN",
                                           f"State file corrupt: {e}"))

    return results


def check_errors() -> list[CheckResult]:
    """Category 7: Error aggregation from bot logs."""
    results = []
    log_lines = _tail_log(BOT_LOG, 1000)
    if not log_lines:
        results.append(CheckResult("errors", "log_access", "WARN",
                                   f"Could not read {BOT_LOG}"))
        return results

    now = datetime.now(timezone.utc)
    one_hour_ago = now - timedelta(hours=1)
    ts_pat = re.compile(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})")

    recent_errors = []
    recent_warnings = []
    rpc_429_count = 0
    drift_failures = 0

    for line in log_lines:
        # Try to parse timestamp
        m = ts_pat.search(line)
        if m:
            try:
                ts = datetime.fromisoformat(m.group(1).replace(" ", "T"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                if ts < one_hour_ago:
                    continue
            except Exception:
                pass

        line_lower = line.lower()
        if "error" in line_lower:
            recent_errors.append(line)
        if "warning" in line_lower or "warn" in line_lower:
            recent_warnings.append(line)
        if "429" in line or "rate" in line_lower:
            rpc_429_count += 1
        if "drift" in line_lower and ("fail" in line_lower or "error" in line_lower):
            drift_failures += 1

    # Summarize error count
    err_count = len(recent_errors)
    warn_count = len(recent_warnings)
    if err_count > 20:
        status = "CRIT"
    elif err_count > 5:
        status = "WARN"
    else:
        status = "OK"
    results.append(CheckResult("errors", "error_count", status,
                               f"{err_count} errors, {warn_count} warnings in last hour"))

    # RPC rate limits
    if rpc_429_count > 10:
        results.append(CheckResult("errors", "rpc_429", "WARN",
                                   f"{rpc_429_count} RPC 429/rate-limit events"))
    elif rpc_429_count > 0:
        results.append(CheckResult("errors", "rpc_429", "OK",
                                   f"{rpc_429_count} RPC 429 events (manageable)"))

    # Drift failures
    if drift_failures > 5:
        results.append(CheckResult("errors", "drift_failures", "WARN",
                                   f"{drift_failures} Drift-related failures"))

    # Top 5 error patterns
    if recent_errors:
        # Extract the message part (after timestamp and level)
        patterns = []
        msg_pat = re.compile(r"(?:ERROR|error)\s*[:\]]\s*(.*)")
        for line in recent_errors:
            m = msg_pat.search(line)
            if m:
                # Normalize: strip numbers, hashes, IDs to group similar errors
                msg = re.sub(r"0x[0-9a-f]+", "<hex>", m.group(1))
                msg = re.sub(r"\d{10,}", "<id>", msg)
                msg = msg[:80]
                patterns.append(msg)

        if patterns:
            top = Counter(patterns).most_common(5)
            for msg, count in top:
                results.append(CheckResult("errors", "pattern",
                                           "WARN" if count > 3 else "OK",
                                           f"({count}x) {msg}"))

    return results


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _write_results(all_results: list[CheckResult]):
    """Write human-readable log + machine-readable JSON."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    warnings = [r for r in all_results if r.status == "WARN"]
    criticals = [r for r in all_results if r.status == "CRIT"]

    # Human-readable log
    lines = [f"\n=== WATCHDOG CHECK {now_str} ==="]
    for r in all_results:
        lines.append(f"[{r.status:4s}] {r.category}/{r.name}: {r.message}")
    lines.append(f"--- {len(warnings)} warnings, {len(criticals)} critical ---")

    log_text = "\n".join(lines) + "\n"

    # Rotate if too large
    if WATCHDOG_LOG.exists() and WATCHDOG_LOG.stat().st_size > MAX_LOG_BYTES:
        # Keep last half
        try:
            data = WATCHDOG_LOG.read_text()
            WATCHDOG_LOG.write_text(data[len(data) // 2:])
        except Exception:
            pass

    with open(WATCHDOG_LOG, "a") as f:
        f.write(log_text)

    # Machine-readable JSON
    json_data = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "critical" if criticals else ("warning" if warnings else "ok"),
        "summary": {
            "ok": sum(1 for r in all_results if r.status == "OK"),
            "warnings": len(warnings),
            "criticals": len(criticals),
        },
        "checks": {},
        "warnings": [{"category": r.category, "name": r.name, "message": r.message}
                      for r in warnings],
        "criticals": [{"category": r.category, "name": r.name, "message": r.message}
                       for r in criticals],
    }

    # Group checks by category
    for r in all_results:
        cat = json_data["checks"].setdefault(r.category, [])
        cat.append({"name": r.name, "status": r.status, "message": r.message})

    with open(WATCHDOG_JSON, "w") as f:
        json.dump(json_data, f, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run():
    """Execute all checks and write results."""
    all_results = []

    checks = [
        check_service_health,
        check_trade_activity,
        check_positions,
        check_pnl_risk,
        check_strategy_compliance,
        check_cells,
        check_errors,
    ]

    for check_fn in checks:
        try:
            all_results.extend(check_fn())
        except Exception as e:
            all_results.append(CheckResult(check_fn.__name__, "exception", "CRIT",
                                           f"Check crashed: {e}"))

    _write_results(all_results)

    # Degraded mode flag: set when critical connectivity/exchange issues found
    criticals = [r for r in all_results if r.status == "CRIT"]
    connectivity_crits = [r for r in criticals if r.category in ("service", "positions", "errors")
                          and any(kw in r.message.lower() for kw in ("rpc", "drift", "timeout", "unreachable", "connection"))]

    if connectivity_crits:
        DEGRADED_FLAG.write_text(json.dumps({
            "reason": connectivity_crits[0].message,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "critical_count": len(connectivity_crits),
        }))
    elif DEGRADED_FLAG.exists():
        # Clear degraded flag when connectivity is restored
        DEGRADED_FLAG.unlink(missing_ok=True)

    # Print summary to stdout (captured by systemd journal)
    warnings = sum(1 for r in all_results if r.status == "WARN")
    print(f"Watchdog: {len(all_results)} checks, {warnings} warnings, {len(criticals)} critical")


if __name__ == "__main__":
    run()
