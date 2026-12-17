#!/usr/bin/env bash
# GDELT rate-limits hard; rerun the resumable fetch until gdelt.parquet exists.
cd "$(dirname "$0")/.."
for pass in $(seq 1 50); do
  echo "=== pass $pass $(date -u +%FT%TZ)"
  PYTHONPATH=src .venv/bin/python -m xau.macro gdelt 2>&1 | tail -2
  [ -f data/macro/gdelt.parquet ] && { echo "ALL DONE"; exit 0; }
  sleep 900
done
