#!/bin/bash
# S7: bond needles without crossings, a = 6 at M = 8192 (40 samples, 2 workers), after the S1 pre-run (pid 363931) ends.
set -u
cd "$(dirname "$0")"; PY=~/.venvs/edlmc/bin/python; export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
while kill -0 363931 2>/dev/null; do sleep 30; done
nice -n 10 $PY ctrl.py kpno 6 8192 40 2 ../data/prod/S4/kpno_a6_M8192.csv
echo S7 finished
