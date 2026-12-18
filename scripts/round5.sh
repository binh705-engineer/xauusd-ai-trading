#!/usr/bin/env bash
# Round 5: full M1 -> M15 features + M15 model, then retrain H1/H2/H4/D1 with M15 confirmation + GDELT.
# One training at a time. Each finished step writes a marker so a rerun resumes where it stopped.
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
M=logs/round5.done; touch $M
if ! grep -qx m15feat $M; then
  rm -f data/processed/XAUUSD_M15.parquet data/processed/dataset_M15.parquet data/processed/m15_features.parquet
  echo "=== m15feat $(date -u +%FT%TZ)"
  $PY -c "from xau import ltf; print(ltf.m15_features().shape)" && echo m15feat >> $M || exit 1
fi
for TF in M15 H1 H2 H4 D1; do
  grep -qx "train_$TF" $M && { echo "skip $TF"; continue; }
  echo "=== train $TF $(date -u +%FT%TZ)"
  scripts/train_tf.sh $TF v5 && echo "train_$TF" >> $M
done
echo "ROUND5 DONE $(date -u +%FT%TZ)"
