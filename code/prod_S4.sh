#!/bin/bash
# S4 controls + Lieb site threshold + contacts + S1 large-k coverages. 3 workers, nice 10 (pool) on top of S2's 6.
set -u
cd "$(dirname "$0")"; PY=~/.venvs/edlmc/bin/python; export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
O=../data/prod/S4; O1=../data/prod/S1; mkdir -p $O $O1
sha256sum kmer_rsa.py cf2.py honey.py dil.py kp.py ctrl.py run.py site_pc.py contacts.py > $O/code_hashes.txt
W=3
# (1) bond needles, crossings forbidden (Kondrat & Pekalski 2001): FSS
for a in 2 3 4 5 6 7 8 10 12 16; do
  for M in 256 512 1024 2048; do
    case $M in 256|512) n=400;; 1024) n=200;; 2048) n=100;; esac
    nice -n 10 $PY ctrl.py kpno $a $M $n $W $O/kpno_a${a}_M${M}.csv
  done
done
for a in 5 6 7; do nice -n 10 $PY ctrl.py kpno $a 4096 100 $W $O/kpno_a${a}_M4096.csv; done
# (2) bond needles, crossings allowed (Ramirez et al. 2018)
for a in 2 4 6 8 16 32; do for M in 256 1024; do nice -n 10 $PY ctrl.py kpcross $a $M 100 $W $O/kpcross_a${a}_M${M}.csv; done; done
# (3) honeycomb zigzag (Iglesias Panuska et al. 2020)
for k in 1 2 3 4 5 6 8 10 12 16; do nice -n 10 $PY ctrl.py honey $k 512 100 $W $O/honey_k${k}_M512.csv; done
for k in 24 32 48 64; do nice -n 10 $PY ctrl.py honey $k 1024 40 $W $O/honey_k${k}_M1024.csv; done
for k in 64 96 128; do nice -n 10 $PY ctrl.py honey $k 2048 20 $W $O/honey_k${k}_M2048.csv; done
# (4) random 25% dilution of the triangular lattice vs the ordered quarter (= kagome)
for k in 2 3 4 5 6 7 8; do for M in 512 1024; do nice -n 10 $PY ctrl.py dilrand $k $M 100 $W $O/dilrand_k${k}_M${M}.csv --param 0.25; done; done
for k in 2 4 6; do nice -n 10 $PY ctrl.py dilord $k 512 50 $W $O/dilord_k${k}_M512.csv; done
# (5) Lieb site threshold by random occupation (and kagome as a check against the exact value)
nice -n 10 $PY site_pc.py lieb 256 400 0.725,0.730,0.735,0.740,0.745,0.750 $O/site_pc.csv &
nice -n 10 $PY site_pc.py lieb 512 200 0.730,0.735,0.738,0.740,0.742,0.745 $O/site_pc.csv &
nice -n 10 $PY site_pc.py kagome 512 200 0.645,0.650,0.6527,0.655,0.660 $O/site_pc.csv &
wait
nice -n 10 $PY site_pc.py lieb 1024 100 0.735,0.738,0.740,0.742 $O/site_pc.csv
# (6) contact network, M = 512, 20 samples
for lat in kagome lieb square triangular checkerboard; do
  nice -n 10 $PY contacts.py $lat 512 20 2,3,4,5,6,7,8,10,12,16,24,32 >> $O/contacts_M512.txt
done
# (7) S1: large-k jamming coverages (and wrap/Pmax) at M >= 16k
for lat in kagome lieb checkerboard triangular square; do
  for k in 20 24 32; do nice -n 10 $PY run.py $lat $k $k 0 512 100 $W $O1/${lat}_k${k}_M512.csv --nocf; done
  for k in 48 64; do nice -n 10 $PY run.py $lat $k $k 0 1024 40 $W $O1/${lat}_k${k}_M1024.csv --nocf; done
  for k in 96 128; do nice -n 10 $PY run.py $lat $k $k 0 2048 20 $W $O1/${lat}_k${k}_M2048.csv --nocf; done
done
echo S4+S1 finished
