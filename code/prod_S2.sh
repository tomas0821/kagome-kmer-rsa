#!/bin/bash
# S2: jammed-state percolation FSS. <= 6 workers, nice 10; counterfactuals only up to M=1024 (memory).
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
P=~/.venvs/edlmc/bin/python
# Originally run from a scratch copy of this folder; its outputs were then copied to data/prod/S2 (prod_S5*.sh).
cd "$(dirname "$0")"; mkdir -p prod/S2
for k in 6 5 7 4 3 2 8 9 10 12 16; do
  for M in 128 256 512 1024; do nice -n 10 $P run.py kagome $k $k 0 $M 400 6 prod/S2/kagome_k${k}_M${M}.csv; done
  nice -n 10 $P run.py kagome $k $k 0 2048 400 6 prod/S2/kagome_k${k}_M2048.csv --nocf
  nice -n 10 $P run.py kagome $k $k 0 4096 200 6 prod/S2/kagome_k${k}_M4096.csv --nocf
done
for k in 2 3 4 5 6 7 8; do
  for M in 128 256 512 1024; do nice -n 10 $P run.py lieb $k $k 0 $M 400 6 prod/S2/lieb_k${k}_M${M}.csv; done
  nice -n 10 $P run.py lieb $k $k 0 2048 200 6 prod/S2/lieb_k${k}_M2048.csv --nocf
done
for k in 2 4 6 8 12 16 32; do
  for M in 256 1024; do nice -n 10 $P run.py checkerboard $k $k 0 $M 100 6 prod/S2/checker_k${k}_M${M}.csv --nocf; done
done
echo S2 finished
