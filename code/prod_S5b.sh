#!/bin/bash
# S5 final: (1) anisotropy at L = 4096 (a = 0.79, 0.80, 0.81; 150 samples) with 3 workers, started at once;
# (2) after the S2 script (PID $1) exits, the kagome k = 6, L = 8192 extension to 100 samples with 6 workers.
set -u
cd "$(dirname "$0")"; PY=~/.venvs/edlmc/bin/python; export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
S2PID=$1; O2=../data/prod/S2; O5=../data/prod/S5
( for a in 0.80 0.79 0.81; do nice -n 10 $PY s5.py 5 $a 4096 150 3 $O5/kagome_k5_M4096_a${a}.csv; echo "S5 a=$a M=4096 done"; done ) &
A=$!
while kill -0 $S2PID 2>/dev/null; do sleep 60; done
echo "S2 finished at $(date)"
# (original run) copied the S2 outputs from the scratch copy into $O2:  cp <scratch>/prod/S2/*.csv $O2/ 2>/dev/null
# (original run) copied the S2 outputs from the scratch copy into $O2:  cp <scratch>/prod/S2.log <scratch>/prod/S2_code_hash.txt $O2/ 2>/dev/null
nice -n 10 $PY run.py kagome 6 6 0 8192 100 6 $O2/kagome_k6_M8192.csv --nocf; echo "k6 M8192 extension done"
wait $A
echo S5 finished
