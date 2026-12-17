#!/usr/bin/env bash
# Pilot M15 on the minute data downloaded so far; files are removed afterwards so the
# full run rebuilds them from the complete data.
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
C="--drop-regime --reg --binary --fixed-rounds 300 --seeds 3"
rm -f data/processed/XAUUSD_M15.parquet data/processed/dataset_M15.parquet
$PY -m xau.dataset --tf M15 || exit 1
$PY -m xau.train --tf M15 --tag pilot_bin_barrier --first-test-year 2017 $C
$PY -c "
import sys; sys.path.insert(0,'src')
from xau import train_move
s = train_move.run('M15', 2.5, first_test_year=2017)
print({k: v for k, v in s.items() if k != 'folds'})"
rm -f data/processed/XAUUSD_M15.parquet data/processed/dataset_M15.parquet
echo "PILOT DONE"
