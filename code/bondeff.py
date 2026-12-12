import numpy as np, sys, kmer_rsa as K
M = int(sys.argv[1]); ns = int(sys.argv[2])
for k in (8, 12, 16, 32):
    occs = [K.sample_full(2, M, k, k, 0.0, -1.0, 6161 + 13*i + 100*k, 3.0, False)[1] for i in range(ns)]
    lon = np.mean([K.directed_bond_wrap(o, M, 2, 4)[2] for o in occs])
    line = f'kagome M={M} k={k:3d} longitudinal(all) bonds/site={lon:.4f} P=' + f"{np.mean([K.directed_bond_wrap(o, M, 2, 4)[0] for o in occs]):.2f}" + ' | lateral kept fraction -> P (bonds/site):'
    for keep in (0.01, 0.02, 0.05, 0.1, 0.2):
        res = [K.directed_bond_wrap(o, M, 2, 3, keep, 99 + j) for j, o in enumerate(occs)]
        line += f'  {keep}:{np.mean([r[0] for r in res]):.2f}({np.mean([r[2] for r in res]):.4f})'
    print(line, flush=True)
