"""F2 benchmark: RSA of straight k-mers on a triangular lattice with a fraction rho of vacant (blocked) sites.
mode 'random': vacancies placed uniformly at random; mode 'kagome': the ordered (even, even) quarter (= kagome lattice).
Blocked sites can hold no k-mer and conduct nothing. Isotropic deposition; periodic M x M (M even); wrapping union-find."""
import numpy as np, numba as nb
import kmer_rsa as K

@nb.njit(cache=True)
def fitsb(occ, blk, M, s, d, k):
    u = s % M; v = s // M
    for j in range(k):
        t = ((v + j * K.DV[d]) % M) * M + (u + j * K.DU[d]) % M
        if occ[t] >= 0 or blk[t]: return False
    return True

@nb.njit(cache=True)
def sample(M, k, rho, ordered, seed):
    np.random.seed(seed)
    n = M * M; blk = np.zeros(n, np.bool_)
    if ordered:
        for s in range(n):
            if (s % M) % 2 == 0 and (s // M) % 2 == 0: blk[s] = True
    else:
        for s in range(n):
            if np.random.random() < rho: blk[s] = True
    nsite = 0
    for s in range(n):
        if not blk[s]: nsite += 1
    occ = -np.ones(n, np.int32); m = 0
    for it in range(3 * n):
        s = np.random.randint(n); d = np.random.randint(3)
        if fitsb(occ, blk, M, s, d, k):
            K.place(occ, M, s, d, k, m); m += 1
    cnt = 0
    for s in range(n):
        for d in range(3):
            if fitsb(occ, blk, M, s, d, k): cnt += 1
    cs = np.empty(cnt, np.int64); c = 0
    for s in range(n):
        for d in range(3):
            if fitsb(occ, blk, M, s, d, k): cs[c] = s * 3 + d; c += 1
    np.random.shuffle(cs)
    for j in range(cnt):
        s = cs[j] // 3; d = cs[j] % 3
        if fitsb(occ, blk, M, s, d, k):
            K.place(occ, M, s, d, k, m); m += 1
    parent = np.arange(n).astype(np.int32); size = np.ones(n, np.int32); flag = np.zeros(n, np.uint8)
    ou = np.zeros(n, np.int32); ov = np.zeros(n, np.int32); stack = np.empty(256, np.int64)
    for s in range(n):
        if occ[s] < 0: continue
        u = s % M; v = s // M
        for d in range(3):
            q = ((v + K.DV[d]) % M) * M + (u + K.DU[d]) % M
            if occ[q] >= 0:
                K.union(parent, size, flag, ou, ov, s, q, K.DU[d], K.DV[d], stack)
    big = 0; we = 0; cov = 0
    for i in range(n):
        if occ[i] >= 0:
            cov += 1
            if parent[i] == i:
                if size[i] > big: big = size[i]
                if flag[i] != 0: we = 1
    out = np.empty(3, np.float64); out[0] = cov / nsite; out[1] = we; out[2] = big / nsite
    return out
