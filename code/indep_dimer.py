# Independent check: dimer RSA on a periodic kagome built from Cartesian coordinates
import numpy as np, sys
def kagome(L):
    a1 = np.array([2.0, 0.0]); a2 = np.array([1.0, np.sqrt(3)])
    basis = [np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([0.5, np.sqrt(3)/2])]
    pos = []; idx = {}
    for i in range(L):
        for j in range(L):
            for b in range(3):
                idx[(i, j, b)] = len(pos); pos.append(i*a1 + j*a2 + basis[b])
    pos = np.array(pos); N = len(pos)
    # bonds: for each site, check candidate neighbours in neighbouring cells with minimum-image distance 1
    bonds = set()
    for (i, j, b), s in idx.items():
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for bb in range(3):
                    t = idx[((i+di) % L, (j+dj) % L, bb)]
                    if t == s: continue
                    d = (i+di)*a1 + (j+dj)*a2 + basis[bb] - (i*a1 + j*a2 + basis[b])
                    if abs(np.hypot(*d) - 1.0) < 1e-9:
                        bonds.add((min(s, t), max(s, t)))
    return N, np.array(sorted(bonds))
L = int(sys.argv[1]); ns = int(sys.argv[2])
N, B = kagome(L)
deg = np.bincount(B.ravel(), minlength=N)
print('N', N, 'bonds', len(B), 'degree set', set(deg.tolist()))
rng = np.random.default_rng(7); th = []
for s in range(ns):
    occ = np.zeros(N, bool); c = 0
    for b in rng.permutation(len(B)):
        x, y = B[b]
        if not occ[x] and not occ[y]:
            occ[x] = occ[y] = True; c += 2
    th.append(c / N)
th = np.array(th); print(f'kagome dimer RSA theta_J = {th.mean():.5f} +- {th.std()/np.sqrt(ns):.5f}   (8/9 = {8/9:.5f})')
