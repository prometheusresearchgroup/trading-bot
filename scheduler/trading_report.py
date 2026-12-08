"""
Trading Activity Report — automated 2-hour cron job.

Pulls live state from the trading bot dashboard, memory cortex, and health monitor.
Publishes a structured summary to Memory Cortex and logs to disk.
Alerts (exit code 1 + stderr) if the bot or critical services are down.

Run:
  python3 -m scheduler.trading_report          # normal cron run
  python3 -m scheduler.trading_report --print   # print report to stdout
"""

import json
import sys
import os
import urllib.request
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

BOT_URL     = "http://localhost:8080"
CORTEX_URL  = "http://localhost:8101"
REPORT_DIR  = Path(os.path.dirname(__file__)) / "../logs/reports"
TIMEOUT     = 10


def _ts():
    return datetime.now(timezone.utc).isoformat()


def _get(url, timeout=TIMEOUT):
    """HTTP GET, return parsed JSON or None."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


def _post(url, data=None, timeout=TIMEOUT):
    """HTTP POST with optional JSON body."""
    try:
        body = json.dumps(data).encode() if data else None
        req = urllib.request.Request(url, data=body, method="POST")
        if body:
            req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


def collect_report():
    """Gather all trading activity data."""
    report = {
        "timestamp": _ts(),
        "bot_healthy": False,
        "cortex_healthy": False,
        "alerts": [],
    }

    # ── Bot status ───────────────────────────────────────────────────────
    status = _get(f"{BOT_URL}/status")
    if status:
        report["bot_healthy"] = True
        report["bot_mode"] = status.get("mode", "unknown")
        report["uptime_seconds"] = status.get("uptime_seconds", 0)
    else:
        report["alerts"].append("CRITICAL: Trading bot not responding on port 8080")

    # ── Overview (dual-bot stats) ────────────────────────────────────────
    overview = _get(f"{BOT_URL}/overview")
    if overview:
        report["overview"] = {
            "scalper": {
                "paper_balance": overview.get("scalper", {}).get("paper_balance", 0),
                "paper_positions": overview.get("scalper", {}).get("paper_positions", 0),
                "last_signal": overview.get("scalper", {}).get("last_signal"),
            },
            "longterm": {
                "paper_balance": overview.get("longterm", {}).get("paper_balance", 0),
                "paper_positions": overview.get("longterm", {}).get("paper_positions", 0),
                "last_signal": overview.get("longterm", {}).get("last_signal"),
            },
            "total_open_positions": overview.get("total_open_positions", 0),
        }
        # Include live stats if present
        for fund in ("scalper", "longterm"):
            if f"live_balance" in overview.get(fund, {}):
                report["overview"][fund]["live_balance"] = overview[fund]["live_balance"]
                report["overview"][fund]["live_positions"] = overview[fund].get("live_positions", 0)
    else:
        if report["bot_healthy"]:
            report["alerts"].append("WARNING: /overview endpoint failed")

    # ── Open positions ───────────────────────────────────────────────────
    positions = _get(f"{BOT_URL}/positions")
    if positions:
        report["open_positions"] = positions.get("positions", [])
        report["position_count"] = len(report["open_positions"])
    else:
        report["open_positions"] = []
        report["position_count"] = 0

    # ── Recent P&L ───────────────────────────────────────────────────────
    pnl = _get(f"{BOT_URL}/pnl")
    if pnl:
        report["pnl_summary"] = pnl

    # ── Profit cycle ─────────────────────────────────────────────────────
    profit_cycle = _get(f"{BOT_URL}/profit-cycle")
    if profit_cycle and "error" not in profit_cycle:
        report["profit_cycle"] = profit_cycle

    # ── Latest signals ───────────────────────────────────────────────────
    signals = _get(f"{BOT_URL}/signals/latest")
    if signals:
        report["latest_signals"] = signals

    # ── Memory Cortex status ─────────────────────────────────────────────
    cortex = _get(f"{CORTEX_URL}/status")
    if cortex:
        report["cortex_healthy"] = True
        report["cortex_stats"] = cortex.get("stats", {})
    else:
        report["alerts"].append("WARNING: Memory Cortex not responding on port 8101")

    # ── Learning report ──────────────────────────────────────────────────
    learning = _get(f"{CORTEX_URL}/report")
    if learning:
        report["learning"] = {
            "total_chunks": learning.get("totals", {}).get("chunks", 0),
            "total_outcomes": learning.get("totals", {}).get("outcomes", 0),
            "total_lessons": learning.get("totals", {}).get("lessons", 0),
        }

    # ── Health summary (from health monitor) ─────────────────────────────
    health_path = Path("/var/log/ww-health-summary.json")
    if health_path.exists():
        try:
            health = json.loads(health_path.read_text())
            down = [s["name"] for s in health.get("services", []) if s["status"] != "up"]
            report["services_down"] = down
            if down:
                report["alerts"].append(f"SERVICES DOWN: {', '.join(down)}")
        except Exception:
            pass

    return report


def format_report(report):
    """Human-readable text summary."""
    lines = []
    lines.append(f"═══ TRADING BOT ACTIVITY REPORT ═══")
    lines.append(f"Time: {report['timestamp']}")
    lines.append(f"Bot: {'UP' if report['bot_healthy'] else 'DOWN'}  |  "
                 f"Cortex: {'UP' if report['cortex_healthy'] else 'DOWN'}")

    if report.get("overview"):
        ov = report["overview"]
        lines.append(f"Open positions: {ov.get('total_open_positions', 0)}")
        for fund in ("scalper", "longterm"):
            f = ov.get(fund, {})
            paper = f"paper ${f.get('paper_balance', 0):.2f} ({f.get('paper_positions', 0)} pos)"
            live = ""
            if "live_balance" in f:
                live = f" | live ${f['live_balance']:.2f} ({f.get('live_positions', 0)} pos)"
            sig = f.get("last_signal", "—")
            lines.append(f"  {fund}: {paper}{live} | signal: {sig}")

    if report.get("pnl_summary"):
        pnl = report["pnl_summary"]
        for fund_name, fund_data in pnl.items():
            if isinstance(fund_data, dict) and "total_pnl" in fund_data:
                lines.append(f"  P&L {fund_name}: ${fund_data['total_pnl']:.2f} "
                             f"({fund_data.get('total_trades', 0)} trades)")

    if report.get("learning"):
        lr = report["learning"]
        lines.append(f"Memory: {lr['total_chunks']} chunks, "
                     f"{lr['total_outcomes']} outcomes, {lr['total_lessons']} lessons")

    if report.get("alerts"):
        lines.append("─── ALERTS ───")
        for a in report["alerts"]:
            lines.append(f"  ⚠ {a}")

    return "\n".join(lines)


def publish_to_cortex(report):
    """Publish the activity summary to Memory Cortex for cross-service learning."""
    try:
        # Add to Productivity Tools path for MemoryClient
        pt_path = "/root/rhetroiluso/Wiggle Worm Media/Productivity Tools"
        if pt_path not in sys.path:
            sys.path.insert(0, pt_path)

        from memory.client import MemoryClient
        mc = MemoryClient("trading_report")

        # Build concise insight text
        parts = [f"Trading Report {report['timestamp'][:16]}"]
        if report.get("overview"):
            ov = report["overview"]
            parts.append(f"Positions: {ov.get('total_open_positions', 0)}")
            for fund in ("scalper", "longterm"):
                f = ov.get(fund, {})
                parts.append(f"{fund}: ${f.get('paper_balance', 0):.0f} "
                             f"sig={f.get('last_signal', '—')}")

        if report.get("alerts"):
            parts.append(f"ALERTS: {'; '.join(report['alerts'])}")

        text = " | ".join(parts)
        tags = ["trading_report", "automated"]
        if report.get("alerts"):
            tags.append("alert")

        mc.publish_insight(
            text,
            context={
                "position_count": report.get("position_count", 0),
                "bot_healthy": report["bot_healthy"],
                "cortex_healthy": report["cortex_healthy"],
                "alerts": report.get("alerts", []),
            },
            tier="DEPARTMENT",
            tier_name="market_app_trading",
            entity="market_app",
            tags=tags,
        )
    except Exception as e:
        print(f"[trading_report] Cortex publish failed: {e}", file=sys.stderr)


def save_report(report):
    """Save report to disk."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    path = REPORT_DIR / f"report_{ts}.json"
    path.write_text(json.dumps(report, indent=2, default=str))

    # Also write the latest as a symlink/overwrite for easy access
    latest = REPORT_DIR / "latest.json"
    latest.write_text(json.dumps(report, indent=2, default=str))


def main():
    report = collect_report()
    save_report(report)
    publish_to_cortex(report)

    if "--print" in sys.argv:
        print(format_report(report))

    # Alert on critical issues
    has_critical = any("CRITICAL" in a for a in report.get("alerts", []))
    if has_critical:
        print(format_report(report), file=sys.stderr)
        sys.exit(1)

    # Print brief summary for cron log
    pos_count = report.get("position_count", 0)
    alert_count = len(report.get("alerts", []))
    bot = "UP" if report["bot_healthy"] else "DOWN"
    print(f"[{_ts()}] Bot={bot} positions={pos_count} alerts={alert_count}")

    if alert_count > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
