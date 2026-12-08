#!/bin/bash
# Auto-monitor: checks every 15 min, logs status, alerts on errors
LOG="/root/rhetroiluso/Market App/trading_bot/logs/bot.log"
MONITOR_LOG="/root/rhetroiluso/Market App/trading_bot/logs/auto_monitor.log"

while true; do
    TS=$(date -u '+%Y-%m-%d %H:%M UTC')
    STATUS=$(systemctl is-active ww-trading-bot 2>/dev/null)
    
    # Dashboard check
    OVERVIEW=$(curl -s --max-time 5 localhost:8080/overview 2>/dev/null)
    if [ -n "$OVERVIEW" ]; then
        SUMMARY=$(echo "$OVERVIEW" | python3 -c "
import sys,json
d=json.load(sys.stdin)
s=d['scalper']; l=d['longterm']
print(f\"scalper p:{s['paper_positions']}pos/\${s['paper_balance']:.0f} l:{s.get('live_positions','?')}pos/\${s.get('live_balance',0):.0f} | longterm p:{l['paper_positions']}pos/\${l['paper_balance']:.0f} l:{l.get('live_positions','?')}pos/\${l.get('live_balance',0):.0f} | open:{d['total_open_positions']}\"
)" 2>/dev/null
    else
        SUMMARY="DASHBOARD DOWN"
    fi
    
    # Error count in last 15 min
    ERRORS=$(grep "\[ERROR\]" "$LOG" 2>/dev/null | grep "$(date -u '+%Y-%m-%d %H')" | wc -l)
    
    # Log entry
    echo "$TS | svc=$STATUS | $SUMMARY | errors=$ERRORS" >> "$MONITOR_LOG"
    
    # Alert if service down or dashboard down
    if [ "$STATUS" != "active" ] || [ "$SUMMARY" = "DASHBOARD DOWN" ]; then
        echo "⚠ $TS | ALERT: svc=$STATUS dash=$SUMMARY" >> "$MONITOR_LOG"
        # Auto-restart if service died
        if [ "$STATUS" != "active" ]; then
            systemctl restart ww-trading-bot
            echo "⚠ $TS | Auto-restarted ww-trading-bot" >> "$MONITOR_LOG"
        fi
    fi
    
    sleep 900
done
