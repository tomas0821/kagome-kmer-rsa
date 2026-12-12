"""Control lattice: RSA of zigzag k-mers on the honeycomb lattice (brick-wall embedding, periodic M x M, M even),
the model of Iglesias Panuska, Centres & Ramirez-Pastor, PRE 102, 032123 (2020). Sites (u,v) all present; bonds:
horizontal (u,v)-(u+1,v); vertical (u,v)-(u,v+1) iff u+v even ('A' sites). Zigzag chains: d=0 rows; d=1 up-right
staircase (A: up, B: right); d=2 up-left staircase (A: up, B: left). Every site lies on three chains."""
import numpy as np, numba as nb
import kmer_rsa as K

@nb.njit(cache=True, inline='always')
def step(d, u, v):
    if d == 0: return 1, 0
    A = (u + v) % 2 == 0
    if A: return 0, 1
    return (1, 0) if d == 1 else (-1, 0)

@nb.njit(cache=True)
def fits(occ, M, s, d, k):
    u = s % M; v = s // M
    for j in range(k):
        if occ[v * M + u] >= 0: return False
        du, dv = step(d, u, v); u = (u + du) % M; v = (v + dv) % M
    return True

@nb.njit(cache=True)
def place(occ, M, s, d, k, m):
    u = s % M; v = s // M
    for j in range(k):
        occ[v * M + u] = m
        du, dv = step(d, u, v); u = (u + du) % M; v = (v + dv) % M

@nb.njit(cache=True)
def neighbours(u, v, M, nbu, nbv):
    nbu[0] = 1; nbv[0] = 0; nbu[1] = -1; nbv[1] = 0
    if (u + v) % 2 == 0: nbu[2] = 0; nbv[2] = 1
    else: nbu[2] = 0; nbv[2] = -1

@nb.njit(cache=True)
def sample(M, k, seed, n1factor):
    np.random.seed(seed)
    n = M * M; occ = -np.ones(n, np.int32); st = np.empty(n // k + 1, np.int64); dr = np.empty(n // k + 1, np.int8); m = 0
    for it in range(int(n1factor * n)):
        s = np.random.randint(n); d = np.random.randint(3)
        if fits(occ, M, s, d, k):
            place(occ, M, s, d, k, m); st[m] = s; dr[m] = d; m += 1
    cnt = 0
    for s in range(n):
        if occ[s] >= 0: continue
        for d in range(3):
            if fits(occ, M, s, d, k): cnt += 1
    cs = np.empty(cnt, np.int64); c = 0
    for s in range(n):
        if occ[s] >= 0: continue
        for d in range(3):
            if fits(occ, M, s, d, k): cs[c] = s * 3 + d; c += 1
    np.random.shuffle(cs)
    for j in range(cnt):
        s = cs[j] // 3; d = cs[j] % 3
        if fits(occ, M, s, d, k):
            place(occ, M, s, d, k, m); st[m] = s; dr[m] = d; m += 1
    # deposition-order percolation
    parent = np.arange(n).astype(np.int32); size = np.ones(n, np.int32); flag = np.zeros(n, np.uint8)
    ou = np.zeros(n, np.int32); ov = np.zeros(n, np.int32); stack = np.empty(256, np.int64)
    nbu = np.empty(3, np.int64); nbv = np.empty(3, np.int64)
    covered = 0; first = -1.0; anyw = False
    for mm in range(m):
        u = st[mm] % M; v = st[mm] // M
        for j in range(k):
            t = v * M + u
            neighbours(u, v, M, nbu, nbv)
            for q in range(3):
                uu = (u + nbu[q]) % M; vv = (v + nbv[q]) % M; t2 = vv * M + uu
                if occ[t2] >= 0 and occ[t2] <= mm:
                    if K.union(parent, size, flag, ou, ov, t, t2, nbu[q], nbv[q], stack) > 0: anyw = True
            du, dv = step(dr[mm], u, v); u = (u + du) % M; v = (v + dv) % M
        covered += k
        if first < 0 and anyw: first = covered / n
    big = 0; we = 0
    for i in range(n):
        if occ[i] >= 0 and parent[i] == i:
            if size[i] > big: big = size[i]
            if flag[i] != 0: we = 1
    out = np.empty(4, np.float64); out[0] = covered / n; out[1] = first; out[2] = we; out[3] = big / n
    return out, occ
