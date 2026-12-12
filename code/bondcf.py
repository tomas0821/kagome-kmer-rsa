import numpy as np, sys, kmer_rsa as K
lat = sys.argv[1]; ns = int(sys.argv[3])
for M in [int(x) for x in sys.argv[2].split(',')]:
    for k in [int(x) for x in sys.argv[4].split(',')]:
        r = np.zeros((3, 2)); th = 0.0
        for i in range(ns):
            out, occ, cond = K.sample_full(K.LATS[lat], M, k, k, 0.0, -1.0, 4242 + 17*i + 1000*k + M, 3.0, False)
            th += out[0]
            for mode in range(3):
                w, p = K.extra_bond_wrap(occ, M, K.LATS[lat], mode); r[mode] += (w, p)
        r /= ns
        print(f'{lat:9s} M={M:5d} k={k:3d} thJ={th/ns:.4f}  J1: P={r[0,0]:.2f} Pmax={r[0,1]:.3f} | +J2(lateral): P={r[1,0]:.2f} Pmax={r[1,1]:.3f} | +J3coll: P={r[2,0]:.2f} Pmax={r[2,1]:.3f}', flush=True)
