#!/bin/bash
# Pre-runs the square/triangular/checkerboard part of S1 (same files, same seeds as prod_S4.sh step 7) with 2 workers,
# so that S4 finds them complete. run.py resumes per sample index.
set -u
cd "$(dirname "$0")"; PY=~/.venvs/edlmc/bin/python; export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
O1=../data/prod/S1; mkdir -p $O1; W=2
for lat in square triangular checkerboard; do
  for k in 20 24 32; do nice -n 10 $PY run.py $lat $k $k 0 512 100 $W $O1/${lat}_k${k}_M512.csv --nocf; done
  for k in 48 64; do nice -n 10 $PY run.py $lat $k $k 0 1024 40 $W $O1/${lat}_k${k}_M1024.csv --nocf; done
  for k in 96 128; do nice -n 10 $PY run.py $lat $k $k 0 2048 20 $W $O1/${lat}_k${k}_M2048.csv --nocf; done
  echo "S1pre $lat done"
done
echo S1pre finished
