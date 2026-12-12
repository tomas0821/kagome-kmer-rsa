#!/bin/bash
# S2b (2026-12-12): Lieb k = 9-19, the gap between the S2 lengths (2-8) and the S1 lengths (20-128), raised by the
# cross-model review (cross_model_review_2026-12-12.md, major 1). Same protocol and frozen code as S2's Lieb runs.
# <= 6 workers, nice 10; counterfactuals only up to M = 1024.
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
P=~/.venvs/edlmc/bin/python
cd "$(dirname "$0")"; O=../data/prod/S2
sha256sum kmer_rsa.py run.py > $O/S2b_code_hash.txt
for k in 9 11 13 15 17 19 10 12 14 16 18; do
  for M in 128 256 512 1024; do nice -n 10 $P run.py lieb $k $k 0 $M 400 6 $O/lieb_k${k}_M${M}.csv; done
  nice -n 10 $P run.py lieb $k $k 0 2048 200 6 $O/lieb_k${k}_M2048.csv --nocf
done
echo S2b finished
