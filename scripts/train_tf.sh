#!/usr/bin/env bash
# Build one timeframe's dataset and train its models, one after another.
# Usage: scripts/train_tf.sh H1 [tag]
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
TF=$1; TAG=${2:-v5}
C="--drop-regime --reg --binary --fixed-rounds 300 --seeds 5"
$PY -m xau.dataset --tf $TF || exit 1
$PY -m xau.train --tf $TF --tag ${TAG}_bin_barrier $C
$PY -m xau.train --tf $TF --tag ${TAG}_bin_trend $C --label trend
$PY -m xau.train_move --tf $TF
echo "TRAIN $TF DONE"
