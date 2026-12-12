"""Site-percolation wrapping probability R_e(p) on a lattice by uniform random occupation (production union-find,
kmer_rsa.cluster_stats). usage: site_pc.py LAT M NSAMP P1,P2,... OUT"""
import sys, os, zlib
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import numpy as np, kmer_rsa as K
lat = sys.argv[1]; M = int(sys.argv[2]); ns = int(sys.argv[3]); ps = [float(x) for x in sys.argv[4].split(',')]; outp = sys.argv[5]
L = K.LATS[lat]; u = np.arange(M*M) % M; v = np.arange(M*M) // M
site = np.array([K.is_site(L, a, b) for a, b in zip(u, v)])
with open(outp, 'a') as f:
    for p in ps:
        rng = np.random.default_rng(zlib.crc32(f'{lat}-{M}-{p:.5f}'.encode()))
        w = []
        for i in range(ns):
            occ = -np.ones(M*M, np.int32); occ[site & (rng.random(M*M) < p)] = 1
            w.append(K.cluster_stats(occ, M, L)[0][0])
        f.write(f'{lat},{M},{p:.5f},{ns},{np.mean(w):.5f},{np.std(w)/np.sqrt(ns):.5f}\n'); f.flush()
        print(lat, M, p, np.mean(w), flush=True)
