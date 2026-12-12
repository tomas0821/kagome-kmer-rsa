"""Control: straight needles on the BONDS of the square lattice (Kondrat & Pekalski PRE 64, 056118 (2001), crossings
forbidden; Ramirez et al. PRE 97, 042113 (2018), crossings allowed), written as site RSA on the checkerboard lattice
(= line graph of the square lattice) restricted to the two line families of collinear bonds: d = 3 (1,1) on u+v even
and d = 4 (1,-1) on u+v odd. A needle of a bonds = a straight a-mer. Two needles touch when their bonds share a vertex
= adjacency on the checkerboard lattice. 'Crossing' = an original vertex interior to two needles, i.e. both diagonals of
one crossed plaquette are held by single needles; forbidden when nocross is True."""
import numpy as np, numba as nb
import kmer_rsa as K

@nb.njit(cache=True)
def fitskp(occ, M, s, d, k, nocross):
    u = s % M; v = s // M
    if not K.on_line(4, d, u, v): return False
    for j in range(k):
        t = ((v + j * K.DV[d]) % M) * M + (u + j * K.DU[d]) % M
        if occ[t] >= 0: return False
    if nocross:
        for j in range(k - 1):
            uu = (u + j * K.DU[d]) % M; vv = (v + j * K.DV[d]) % M
            if d == 3:   # step (u,v)->(u+1,v+1); other diagonal (u,v+1)-(u+1,v)
                p = ((vv + 1) % M) * M + uu; q = vv * M + (uu + 1) % M
            else:        # step (u,v)->(u+1,v-1); other diagonal (u,v-1)-(u+1,v)
                p = ((vv - 1) % M) * M + uu; q = vv * M + (uu + 1) % M
            if occ[p] >= 0 and occ[p] == occ[q]: return False
    return True

@nb.njit(cache=True)
def sample(M, k, nocross, seed):
    np.random.seed(seed)
    n = M * M; occ = -np.ones(n, np.int32); m = 0
    for it in range(3 * n):
        s = np.random.randint(n); d = 3 + np.random.randint(2)
        if fitskp(occ, M, s, d, k, nocross):
            K.place(occ, M, s, d, k, m); m += 1
    cnt = 0
    for s in range(n):
        for d in (3, 4):
            if fitskp(occ, M, s, d, k, nocross): cnt += 1
    cs = np.empty(cnt, np.int64); c = 0
    for s in range(n):
        for d in (3, 4):
            if fitskp(occ, M, s, d, k, nocross): cs[c] = s * 5 + d; c += 1
    np.random.shuffle(cs)
    for j in range(cnt):
        s = cs[j] // 5; d = cs[j] % 5
        if fitskp(occ, M, s, d, k, nocross):
            K.place(occ, M, s, d, k, m); m += 1
    cs2, h = K.cluster_stats(occ, M, 4)
    cov = (occ >= 0).sum() / n
    out = np.empty(3, np.float64); out[0] = cov; out[1] = cs2[0]; out[2] = cs2[4]
    return out
