#!/bin/bash
# S8 (referee round 1, R1): bond needles without crossings, a = 6 at M = 8192 extended from 40 to 200 samples (6 workers).
set -u
cd "$(dirname "$0")"; PY=~/.venvs/edlmc/bin/python; export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
nice -n 10 $PY ctrl.py kpno 6 8192 200 6 ../data/prod/S4/kpno_a6_M8192.csv
echo S8 finished
