#!/usr/bin/env bash
# One update + signal run (for cron: 3 * * * * and @reboot). Skips quietly if the drive is not mounted or a run is still going.
cd "$(dirname "$0")/.." || exit 0
exec 9>logs/signal_once.lock
flock -n 9 || exit 0
export PYTHONPATH=src
PY=.venv/bin/python
# the venv's python is a symlink, which breaks when the NTFS drive is mounted with another driver: use system Python then
if ! "$PY" -c "" 2>/dev/null; then
  PY=/usr/bin/python3.10
  export PYTHONPATH="src:.venv/lib/python3.10/site-packages"
fi
{
  echo "=== $(date -u +%FT%TZ)"
  "$PY" -m xau.live update > logs/live_update.log 2>&1 && \
  "$PY" -m xau.live score > /dev/null && \
  "$PY" -m xau.signals | grep -E "^NEW|^\| H|^\| D" || echo "update failed (will retry next hour)"
} >> logs/signal_loop.log 2>&1
