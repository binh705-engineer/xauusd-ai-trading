#!/usr/bin/env bash
# v3: fixed rounds + 5-seed ensembles (no noisy early stopping), barrier vs trend label.
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
for tf in D1 H4 H2; do
  $PY -m xau.train --tf $tf --tag v3_bin_barrier --drop-regime --reg --binary --fixed-rounds 300 --seeds 5
  $PY -m xau.train --tf $tf --tag v3_bin_trend --drop-regime --reg --binary --fixed-rounds 300 --seeds 5 --label trend
done
echo EXPERIMENTS DONE
