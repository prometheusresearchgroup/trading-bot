#!/bin/bash
# Wiggleworm Trading Bot — VPS startup script
# Usage: ./start.sh [paper|live]
#
# Runs from the trading_bot directory.
# Logs to logs/bot.log
# Dashboard API on port 8080

set -e

BOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$BOT_DIR"

MODE="${1:-paper}"

echo "========================================"
echo "  Wiggleworm Trading Bot"
echo "  Mode: $MODE"
echo "  $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "========================================"

# Verify .env exists
if [ ! -f config/.env ]; then
  echo "ERROR: config/.env not found. Create it before starting."
  exit 1
fi

# Override BOT_MODE if passed as argument
export BOT_MODE="$MODE"

# Activate virtual environment if present
if [ -d "venv/bin" ]; then
  source venv/bin/activate
  echo "Activated venv"
fi

# Start the bot
exec python -m scheduler.main
