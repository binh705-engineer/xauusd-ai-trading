#!/usr/bin/env bash
# Every hour at minute 3: update data (incl. today's hours from tick files) and refresh reports/signals.md + move_now.md.
# Start:  nohup scripts/signal_loop.sh > logs/signal_loop.log 2>&1 &
cd "$(dirname "$0")/.."
export PYTHONPATH=src
while true; do
  echo "=== $(date -u +%FT%TZ)"
  .venv/bin/python -m xau.live update > logs/live_update.log 2>&1 && \
  .venv/bin/python -m xau.live score > /dev/null && \
  .venv/bin/python -m xau.signals | grep -E "^NEW|^\| H|^\| D" || echo "update failed (will retry next hour)"
  now=$(date -u +%s); next=$(( (now / 3600 + 1) * 3600 + 180 )); sleep $(( next - now ))
done
