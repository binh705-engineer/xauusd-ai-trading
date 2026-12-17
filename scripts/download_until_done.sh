#!/usr/bin/env bash
# Keeps downloading until every day is cached. Survives network drops:
# each pass skips cached days, and failed days are retried on the next pass.
cd "$(dirname "$0")/.."
START=${1:-2012-01-01}
END=${2:-$(date -u -d yesterday +%F)}
for pass in $(seq 1 200); do
  echo "=== pass $pass $(date -u +%FT%TZ)"
  until curl -s -m 20 -o /dev/null https://datafeed.dukascopy.com/; do
    echo "network down, waiting 60s"; sleep 60
  done
  out=$(PYTHONPATH=src .venv/bin/python -m xau.dukascopy --start "$START" --end "$END" --workers 2 2>&1 | tee /dev/stderr)
  echo "$out" | grep -q "^done; 0 days failed" && { echo "ALL DONE"; exit 0; }
  sleep 120
done
