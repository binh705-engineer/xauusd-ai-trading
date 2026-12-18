#!/usr/bin/env bash
# One update + signal run (for cron: 3 * * * *). Skips quietly if the drive is not mounted or a run is still going.
cd "$(dirname "$0")/.." || exit 0
exec 9>logs/signal_once.lock
flock -n 9 || exit 0
export PYTHONPATH=src
{
  echo "=== $(date -u +%FT%TZ)"
  .venv/bin/python -m xau.live update > logs/live_update.log 2>&1 && \
  .venv/bin/python -m xau.live score > /dev/null && \
  .venv/bin/python -m xau.signals | grep -E "^NEW|^\| H|^\| D" || echo "update failed (will retry next hour)"
} >> logs/signal_loop.log 2>&1
