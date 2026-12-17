#!/usr/bin/env bash
# v4: cleaner MSNR levels (visible close-line peaks, used up after 3 touches, strong OCL),
# then direction only at higher-timeframe POIs and plain next-bar direction.
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.venv/bin/python
$PY -m xau.dataset --tf H2 H4 D1 --rebuild-bars || exit 1
$PY -m xau.rules > logs/rules_v4.log 2>&1
C="--drop-regime --reg --binary --fixed-rounds 300 --seeds 5"
$PY -m xau.train --tf D1 --tag v4_bin_barrier $C
$PY -m xau.train --tf H4 --tag v4_bin_barrier $C
$PY -m xau.train --tf H2 --tag v4_bin_barrier $C
$PY -m xau.train --tf H4 --tag v4_poi_barrier $C --events-only poi
$PY -m xau.train --tf H2 --tag v4_poi_barrier $C --events-only poi
$PY -m xau.train --tf D1 --tag v4_next1 $C --label next1
$PY -m xau.train --tf D1 --tag v4_next5 $C --label next5
$PY -m xau.train_move --tf D1 H4 H2
echo EXPERIMENTS DONE
