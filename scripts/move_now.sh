#!/usr/bin/env bash
# Update to the latest Dukascopy data and score the strong-move model on every timeframe.
# Result: reports/move_now.md
cd "$(dirname "$0")/.."
export PYTHONPATH=src
.venv/bin/python -m xau.live update > logs/live_update.log 2>&1 || { tail -5 logs/live_update.log; exit 1; }
.venv/bin/python -m xau.live score
