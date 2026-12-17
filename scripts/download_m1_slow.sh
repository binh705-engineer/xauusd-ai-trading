#!/usr/bin/env bash
# Minute data, very slowly (1 request every ~3 s) so Dukascopy does not block us.
# Resumable: cached days are skipped; loops until no day fails.
cd "$(dirname "$0")/.."
START=${1:-2016-01-01}
END=${2:-$(date -u -d yesterday +%F)}
for pass in $(seq 1 100); do
  echo "=== pass $pass $(date -u +%FT%TZ)"
  until curl -s -m 20 -o /dev/null https://datafeed.dukascopy.com/datafeed/XAUUSD/2024/00/BID_candles_hour_1.bi5; do
    echo "unreachable, waiting 5 min"; sleep 300
  done
  out=$(PYTHONPATH=src .venv/bin/python -m xau.dukascopy --tf M1 --start "$START" --end "$END" --workers 1 --pause 3 2>&1)
  echo "$out" | tail -3
  echo "$out" | grep -qE "^done; 0 days failed" && { echo "ALL DONE"; exit 0; }
  sleep 600
done
