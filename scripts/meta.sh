#!/usr/bin/env bash
cd "$(dirname "$0")/.."
export PYTHONPATH=src
M=logs/meta.done; touch $M
for TF in H4 D1 H2 H1 M15; do for ST in struct atr; do
  grep -qx "$TF-$ST" $M && continue
  echo "=== $TF $ST $(date -u +%FT%TZ)"
  .venv/bin/python -m xau.train_meta --tf $TF --stop $ST --target R 2>&1 | grep -v Warning && echo "$TF-$ST" >> $M
done; done
echo "META DONE"
