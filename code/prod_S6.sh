#!/bin/bash
# S6: reference lattices (triangular, square) at small k for the coverage-ratio test; 2 workers, nice 10.
# Run after the counterfactual runs have finished (no automatic wait).
set -u
cd "$(dirname "$0")"; PY=~/.venvs/edlmc/bin/python; export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
O=../data/prod/S6; mkdir -p $O; sha256sum kmer_rsa.py run.py > $O/code_hashes.txt
for lat in triangular square; do for k in 2 3 4 5 6 7 8 10 12 16; do
  nice -n 10 $PY run.py $lat $k $k 0 512 50 2 $O/${lat}_k${k}_M512.csv --nocf; echo "$lat k=$k done"; done; done
echo S6 finished
