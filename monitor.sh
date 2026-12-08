#!/bin/bash
# Active monitor — runs every 15 min for 4 hours (16 checks)
LOG="/root/rhetroiluso/Market App/trading_bot/logs/bot.log"
MONITOR_LOG="/root/rhetroiluso/Market App/trading_bot/logs/monitor.log"

for i in $(seq 1 16); do
    echo "===== MONITOR CHECK #$i — $(date -u '+%Y-%m-%d %H:%M:%S UTC') =====" >> "$MONITOR_LOG"
    
    # 1. Service status
    STATUS=$(systemctl is-active ww-trading-bot)
    echo "Service: $STATUS" >> "$MONITOR_LOG"
    
    # 2. Dashboard overview
    OVERVIEW=$(curl -s localhost:8080/overview 2>/dev/null)
    if [ -n "$OVERVIEW" ]; then
        echo "$OVERVIEW" | python3 -c "
import sys,json
d=json.load(sys.stdin)
print(f'Mode: {d[\"mode\"]}')
print(f'Scalper paper: {d[\"scalper\"][\"paper_positions\"]}pos \${d[\"scalper\"][\"paper_balance\"]:.2f} | live: {d[\"scalper\"].get(\"live_positions\",\"N/A\")}pos \${d[\"scalper\"].get(\"live_balance\",\"N/A\")}')
print(f'Longterm paper: {d[\"longterm\"][\"paper_positions\"]}pos \${d[\"longterm\"][\"paper_balance\"]:.2f} | live: {d[\"longterm\"].get(\"live_positions\",\"N/A\")}pos \${d[\"longterm\"].get(\"live_balance\",\"N/A\")}')
print(f'Signal: {d[\"scalper\"].get(\"last_signal\",\"none\")}')
print(f'Profit cycle: day {d[\"profit_cycle\"][\"days_elapsed\"]}/{30} pnl=\${d[\"profit_cycle\"][\"accumulated_pnl\"]:.2f}')
" >> "$MONITOR_LOG" 2>&1
    else
        echo "Dashboard: NOT RESPONDING" >> "$MONITOR_LOG"
    fi
    
    # 3. Recent errors (last 15 min)
    ERRORS=$(grep -c "\[ERROR\]" <(tail -500 "$LOG") 2>/dev/null)
    echo "Errors in recent log: $ERRORS" >> "$MONITOR_LOG"
    
    # 4. Recent signals/trades
    grep -E "(BULL|BEAR|HOLD|Opened|closed_|ML gate)" "$LOG" 2>/dev/null | tail -5 >> "$MONITOR_LOG"
    
    # 5. 429 count
    RATE_LIMITS=$(grep -c "429" <(tail -500 "$LOG") 2>/dev/null)
    echo "Rate limit (429) in recent log: $RATE_LIMITS" >> "$MONITOR_LOG"
    
    echo "" >> "$MONITOR_LOG"
    
    if [ "$i" -lt 16 ]; then
        sleep 900  # 15 min
    fi
done
echo "===== MONITORING COMPLETE =====" >> "$MONITOR_LOG"
