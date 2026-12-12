import numpy as np, sys, kmer_rsa as K
for lat, M, ks in (('kagome', 2048, (48, 64, 96, 128)), ('triangular', 1024, (48, 64, 96, 128))):
    for k in ks:
        th = [K.sample(K.LATS[lat], M, k, k, 0.0, -1.0, 7000 + i + k, 3.0, False)[0] for i in range(4)]
        print(f'{lat:10s} M={M} k={k:4d} thetaJ={np.mean(th):.4f} +- {np.std(th)/2:.4f}', flush=True)
