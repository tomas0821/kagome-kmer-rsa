import numpy as np, kmer_rsa as K, cf2
from validate import bfs_wrap
# 1) with no extra bonds, wrap_e must equal the production value (and BFS)
bad = 0
for lat in (0, 2, 3, 4):
    for k in (2, 3, 6, 8):
        for sd in range(5):
            out, occ, c = K.sample_full(lat, 40, k, k, 0.0, -1.0, 300 + sd + 7 * k, 3.0, False)
            r = cf2.connectivity(occ, 40, lat, False, False, False, 1.0, 1)
            if r[0] != out[3] or abs(r[2] - out[7]) > 1e-12 or r[0] != bfs_wrap(occ, lat, 40): bad += 1
print('cf2 baseline mismatches:', bad)
# 2) symmetric: a straight full line along each kagome direction wraps (e) but not cross
M = 24
for d in range(3):
    occ = -np.ones(M * M, np.int32)
    u, v = (0, 1) if d == 0 else ((1, 0) if d == 1 else (0, 1))
    for j in range(M):
        occ[((v + j * K.DV[d]) % M) * M + (u + j * K.DU[d]) % M] = 0
    r = cf2.connectivity(occ, M, 2, False, False, False, 1.0, 1)
    print('kagome full line dir', d, 'wrap_e', r[0], 'cross', r[1])
