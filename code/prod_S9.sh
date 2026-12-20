#!/bin/bash
# S9 (2026-12-19, recommendations after the Deep Reviews): tests of the kagome k = 6 result that do not rely on wrapping,
# a larger torus, and the contact degree of bond needles.
#   needles  contact statistics of jammed bond needles at M = 512, 20 samples (kp_contacts.py; for figure 5(a), (b))
#   clust    cluster statistics of the S2 kagome k = 6 samples (same seeds, so the same jammed states) at
#            M = 1024 to 8192 (kclust.py: chi, log2 cluster-size histogram, second-moment correlation length)
#   big      kagome k = 6 at M = 16384, 100 samples, with the same statistics (6.0 GB peak per worker; WSL has 15.6 GB, so 2 workers)
# usage: bash prod_S9.sh [needles] [clust] [big]   (no argument: all three, in this order)
set -u
cd "$(dirname "$0")"; PY=~/.venvs/edlmc/bin/python; export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
OUT=../data/prod/S9; mkdir -p $OUT/clust
sha256sum kmer_rsa.py kclust.py kp.py kp_contacts.py contacts.py > $OUT/code_hashes.txt
parts=${*:-needles clust big}
for p in $parts; do
  case $p in
    needles) nice -n 10 $PY kp_contacts.py 512 20 2,3,4,5,6,7,8,10,12,16 2,4,6,8,16,32 > $OUT/contacts_kp_M512.txt ;;
    clust)   for MN in 1024:100 2048:100 4096:200 8192:100; do
               nice -n 10 $PY kclust.py kagome 6 ${MN%:*} ${MN#*:} 4 $OUT/clust/kagome_k6_M${MN%:*}.csv
             done ;;
    big)     nice -n 10 $PY kclust.py kagome 6 16384 100 2 $OUT/kagome_k6_M16384.csv ;;
  esac
done
echo S9 finished: $parts
