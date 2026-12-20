"""Independent check (production code) of the theory agent's exact jammed non-percolating constructions:
jammed = no straight k-mer fits anywhere in any lattice direction; non-percolating = no wrapping cluster."""
import sys, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'theory'))
import constructions as C
import kmer_rsa as K

def to_occ(lat, lab):
    M = lat.L; occ = -np.ones(M * M, np.int32)
    for (x, y), i in lat.idx.items():
        occ[y * M + x] = lab[i]
    return occ

def check(name, latname, triple, k):
    lat, lab, km = triple
    M = lat.L; L = K.LATS[latname]; occ = to_occ(lat, lab)
    fitsany = 0
    for s in range(M * M):
        for d in range(K.ndirs(L)):
            if K.fits(occ, M, L, s, d, k): fitsany += 1
    cs, h = K.cluster_stats(occ, M, L)
    nsite = sum(1 for s in range(M*M) if K.is_site(L, s % M, s // M))
    cov = (occ >= 0).sum() / nsite
    print(f'{name:28s} M={M:3d} k={k:2d} coverage={cov:.4f} free_positions={fitsany} jammed={fitsany==0} wraps={int(cs[0])} Pmax={cs[4]:.4f}')

for M in (24, 48): check('kagome rings', 'kagome', C.kagome_rings(M), 2)
for M in (36, 72): check('kagome pinwheels', 'kagome', C.kagome_pinwheels(M), 3)
for k in (4, 5, 6, 7, 8, 9, 10):
    M = 2 * (k + 1) * 4 if (2 * (k + 1) * 4) % 2 == 0 else 0
    check('kagome bricks', 'kagome', C.kagome_bricks(M, k), k)
for M in (16, 32): check('lieb rings', 'lieb', C.lieb_rings(M), 2)
for k in (3, 5, 7, 9):
    M = 4 * (k + 1); check('lieb odd', 'lieb', C.lieb_odd(M, k), k)
for k in (4, 6, 8):
    M = 4 * (k + 1); check('lieb even', 'lieb', C.lieb_even(M, k), k)
