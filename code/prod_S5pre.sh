#!/bin/bash
# Pre-run of the S5 L = 2048 points (same files/seeds as prod_S5.sh part B; s5.py resumes per sample), 3 workers.
set -u
cd "$(dirname "$0")"; PY=~/.venvs/edlmc/bin/python; export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
O5=../data/prod/S5
for a in 0.80 0.81 0.79 0.82 0.78; do nice -n 10 $PY s5.py 5 $a 2048 300 3 $O5/kagome_k5_M2048_a${a}.csv; echo "pre S5 a=$a M=2048 done"; done
echo S5pre finished
