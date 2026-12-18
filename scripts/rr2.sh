#!/usr/bin/env bash
# 1:2 R:R models, one training at a time; resumable via logs/rr2.done
cd "$(dirname "$0")/.."
export PYTHONPATH=src
M=logs/rr2.done; touch $M
for TF in D1 H4 H2 H1 M15; do for ST in atr struct; do
  grep -qx "$TF-$ST" $M && { echo "skip $TF-$ST"; continue; }
  echo "=== $TF $ST $(date -u +%FT%TZ)"
  .venv/bin/python -m xau.train_rr --tf $TF --stop $ST && echo "$TF-$ST" >> $M
done; done
echo "RR2 DONE $(date -u +%FT%TZ)"
