#!/bin/bash
# S5 anisotropy scan at k = 5 (kagome) and the k = 6, L = 8192 extension. Part A (M <= 1024, 3 workers) runs at once;
# part B waits for the S2 script (PID given as $1) to exit, then uses 6 workers. nice 10 (pool).
set -u
cd "$(dirname "$0")"; PY=~/.venvs/edlmc/bin/python; export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
S2PID=$1
O2=../data/prod/S2; O5=../data/prod/S5; mkdir -p $O2 $O5
sha256sum kmer_rsa.py s5.py run.py > $O5/code_hashes.txt
for M in 256 512 1024; do for a in 0.74 0.76 0.78 0.79 0.80 0.81 0.82 0.84 0.86; do
  nice -n 10 $PY s5.py 5 $a $M 600 3 $O5/kagome_k5_M${M}_a${a}.csv; echo "S5 a=$a M=$M done"; done; done
while kill -0 $S2PID 2>/dev/null; do sleep 60; done
echo "S2 finished at $(date)"
# (original run) copied the S2 outputs from the scratch copy into $O2:  cp <scratch>/prod/S2/*.csv $O2/ 2>/dev/null
nice -n 10 $PY run.py kagome 6 6 0 8192 100 4 $O2/kagome_k6_M8192.csv --nocf; echo "k6 M8192 extension done"
for a in 0.78 0.79 0.80 0.81 0.82; do nice -n 10 $PY s5.py 5 $a 2048 300 6 $O5/kagome_k5_M2048_a${a}.csv; echo "S5 a=$a M=2048 done"; done
for a in 0.79 0.80 0.81; do nice -n 10 $PY s5.py 5 $a 4096 150 6 $O5/kagome_k5_M4096_a${a}.csv; echo "S5 a=$a M=4096 done"; done
echo S5 finished
