import numpy as np, sys, kmer_rsa as K, cf2
# positive control for cross-wrapping: two crossing full lines
M = 24; occ = -np.ones(M*M, np.int32)
for j in range(M): occ[1*M + j] = 0          # horizontal line v=1
for j in range(M): occ[j*M + 1] = 1          # vertical line u=1 (shares site (1,1))
occ[1*M+1] = 0
print('two crossing lines: wrap_e/cross =', cf2.connectivity(occ, M, 2, False, False, False, 1.0, 1)[:2])
lat = sys.argv[1]; M = int(sys.argv[2]); ns = int(sys.argv[3]); ks = [int(x) for x in sys.argv[4].split(',')]
for k in ks:
    occs = [K.sample_full(K.LATS[lat], M, k, k, 0.0, -1.0, 8181 + 19*i + 100*k, 3.0, False)[1] for i in range(ns)]
    def go(ul, ug, um, keep=1.0):
        r = np.array([cf2.connectivity(o, M, K.LATS[lat], ul, ug, um, keep, 5 + j) for j, o in enumerate(occs)]); return r.mean(0)
    b = go(False, False, False); L_ = go(True, False, False); G = go(False, True, False); X = go(False, False, True)
    print(f'{lat} M={M} k={k:3d} avail/site lat={b[3]:.4f} lon={b[4]:.4f} mix={b[5]:.4f} | J1 P={b[0]:.2f} Pmax={b[2]:.3f} | '
          f'+lat P={L_[0]:.2f} Pmax={L_[2]:.3f} | +lon P={G[0]:.2f} Pmax={G[2]:.3f} | +mix P={X[0]:.2f} Pmax={X[2]:.3f}', flush=True)
    # matched-count scan: keep fraction so that added bonds/site = target
    line = '      matched added bonds/site -> P (lat | lon | mix):'
    for tgt in (0.005, 0.01, 0.02, 0.03):
        rr = []
        for avail, flags in ((b[3], (True, False, False)), (b[4], (False, True, False)), (b[5], (False, False, True))):
            if avail < tgt: rr.append('  n/a'); continue
            rr.append(f'{go(*flags, keep=tgt/avail)[0]:.2f}')
        line += f'  {tgt}: ' + ' | '.join(rr)
    print(line, flush=True)
