import numpy as np, time
from validate import bfs_wrap
import kmer_rsa as K
bad = 0; tot = 0; t0 = time.time()
for lat, name in ((2, 'kagome'), (0, 'square'), (3, 'lieb'), (1, 'triangular'), (4, 'checkerboard')):
    for k in (1, 2, 3, 6, 7, 10):
        for M in (12, 24, 40):
            if k*2 > M: continue
            for sd in range(6):
                # partially filled states via k1=1 monomers at x: use jammed states and also first-wrap behaviour
                out, occ, cond = K.sample_full(lat, M, k, k, 0.0, -1.0, 1000*k+sd+M, 3.0, True)
                w_uf = int(out[3]); w_bfs = int(bfs_wrap(occ, lat, M))
                c_uf = int(out[8]); c_bfs = int(bfs_wrap(occ, lat, M, cond))
                tot += 1
                if w_uf != w_bfs or c_uf != c_bfs:
                    bad += 1; print('MISMATCH', name, k, M, sd, w_uf, w_bfs, c_uf, c_bfs)
print('checked', tot, 'configs; mismatches', bad, 'time', round(time.time()-t0,1))
# also random site configurations at p ~ p_c via monomers truncated: emulate by random occupancy
