import numpy as np, sys, kmer_rsa as K
lat = sys.argv[1]; ns = int(sys.argv[3])
for M in [int(x) for x in sys.argv[2].split(',')]:
    for k in [int(x) for x in sys.argv[4].split(',')]:
        r = np.zeros((2, 3)); base = np.zeros(2)
        for i in range(ns):
            out, occ, cond = K.sample_full(K.LATS[lat], M, k, k, 0.0, -1.0, 5151 + 17*i + 1000*k + M, 3.0, False)
            base += K.extra_bond_wrap(occ, M, K.LATS[lat], 0)
            for j, mode in enumerate((3, 4)):
                r[j] += K.directed_bond_wrap(occ, M, K.LATS[lat], mode)
        r /= ns; base /= ns
        print(f'{lat:6s} M={M:5d} k={k:3d} J1: P={base[0]:.2f} Pmax={base[1]:.3f} | +lateral(across bridge): P={r[0,0]:.2f} Pmax={r[0,1]:.3f} bonds/site={r[0,2]:.3f} | +longitudinal(across gap): P={r[1,0]:.2f} Pmax={r[1,1]:.3f} bonds/site={r[1,2]:.3f}', flush=True)
