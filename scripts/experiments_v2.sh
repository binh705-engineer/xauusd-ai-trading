#!/usr/bin/env bash
# Rebuild datasets with the v2 features, then run experiments one at a time.
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
$PY -m xau.dataset --tf H2 H4 D1 || exit 1
for tf in H2 H4 D1; do
  $PY -m xau.train --tf $tf --tag v2_multi --drop-regime --reg
  $PY -m xau.train --tf $tf --tag v2_binary --drop-regime --reg --binary
done
echo EXPERIMENTS DONE
