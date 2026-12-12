#!/bin/bash
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
P=~/.venvs/edlmc/bin/python
cd /tmp/claude-1000/s/226904635542/scratchpad/deepplan/code
nice -n 10 $P run.py kagome 6 6 0 2048 200 6 data7/kagome_k6_M2048.csv --nocf
nice -n 10 $P run.py kagome 6 6 0 4096 200 6 data7/kagome_k6_M4096.csv --nocf
nice -n 10 $P run.py kagome 6 6 0 8192 60 4 data7/kagome_k6_M8192.csv --nocf
$P summ.py data7/*.csv
