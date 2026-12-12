"""Contact network of k-mers in jammed states: contacts per k-mer by type (collinear / lateral / crossing)."""
import numpy as np, numba as nb, sys
import kmer_rsa as K

@nb.njit(cache=True)
def kmer_dirs(occ, M, lat, nk):
    D = K.ndirs(lat); dirk = -np.ones(nk, np.int64)
    for s in range(M*M):
        m = occ[s]
        if m < 0 or dirk[m] >= 0: continue
        u = s % M; v = s // M
        for d in range(D):
            if not K.on_line(lat, d, u, v): continue
            q = ((v + K.DV[d]) % M) * M + (u + K.DU[d]) % M
            q2 = ((v - K.DV[d]) % M) * M + (u - K.DU[d]) % M
            if occ[q] == m or occ[q2] == m:
                dirk[m] = d
    return dirk

@nb.njit(cache=True)
def contacts(occ, M, lat, nk):
    dirk = kmer_dirs(occ, M, lat, nk)
    D = K.ndirs(lat)
    keys = np.empty(4 * M * M, np.int64); typ = np.empty(4 * M * M, np.int8); c = 0
    for s in range(M*M):
        m1 = occ[s]
        if m1 < 0: continue
        u = s % M; v = s // M
        for e in range(D):
            if not K.on_line(lat, e, u, v): continue
            q = ((v + K.DV[e]) % M) * M + (u + K.DU[e]) % M
            m2 = occ[q]
            if m2 < 0 or m2 == m1: continue
            a = min(m1, m2); b = max(m1, m2)
            keys[c] = a * nk + b
            d1 = dirk[m1]; d2 = dirk[m2]
            if d1 == d2 and d1 == e: typ[c] = 0
            elif d1 == d2: typ[c] = 1
            else: typ[c] = 2
            c += 1
    o = np.argsort(keys[:c]); cnt = np.zeros(3, np.int64); deg = np.zeros(nk, np.int64)
    last = -1
    for j in range(c):
        kk = keys[o[j]]
        if kk != last:
            t = typ[o[j]]
            # a pair can touch in several ways; classify by first seen, prefer lateral > crossing > collinear
            cnt[t] += 1; deg[kk // nk] += 1; deg[kk % nk] += 1; last = kk
    iso = 0; z1 = 0.0; z2 = 0.0
    for m in range(nk):
        if deg[m] == 0: iso += 1
        z1 += deg[m]; z2 += deg[m] * deg[m]
    return cnt, iso, z2 / z1

if __name__ == '__main__':
    lat = sys.argv[1]; M = int(sys.argv[2]); ns = int(sys.argv[3])
    for k in [int(x) for x in sys.argv[4].split(',')]:
        acc = np.zeros(3); iso = 0.0; kk = 0.0
        for i in range(ns):
            out, occ, cond = K.sample_full(K.LATS[lat], M, k, k, 0.0, -1.0, 777 + 31*i + k, 3.0, False)
            nk = int(out[12])
            cnt, isol, kap = contacts(occ, M, K.LATS[lat], nk); kk += kap
            acc += 2.0 * cnt / nk; iso += isol / nk
        acc /= ns; iso /= ns; kk /= ns
        print(f'{lat:10s} k={k:3d} contacts/kmer: collinear {acc[0]:.3f}  lateral {acc[1]:.3f}  crossing {acc[2]:.3f}  total {acc.sum():.3f}  isolated {iso:.4f}  <z2>/<z> {kk:.3f}', flush=True)
