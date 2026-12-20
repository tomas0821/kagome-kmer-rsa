"""Contact statistics of jammed bond needles (KP2001 model without crossings, Ramirez et al. 2018 with them), in the
format of contacts.py, for figure 5(a) and (b).

The deposition is that of kp.sample (written again here because kp.sample returns only summary numbers; kp.py keeps its
stage-S4 hash): random attempts for 3 M^2 steps, then every still-available placement in random order. Two needles
are in contact when their bonds share a vertex of the square lattice, i.e. adjacent sites of the checkerboard grid.
usage: kp_contacts.py M NSAMP A_LIST_NOCROSS A_LIST_CROSS  (lists comma separated; '-' for none)"""
import sys
import numpy as np, numba as nb
import kmer_rsa as K
import kp
from contacts import contacts


@nb.njit(cache=True)
def sample_occ(M, k, nocross, seed):
    np.random.seed(seed)
    n = M * M; occ = -np.ones(n, np.int32); m = 0
    for it in range(3 * n):
        s = np.random.randint(n); d = 3 + np.random.randint(2)
        if kp.fitskp(occ, M, s, d, k, nocross):
            K.place(occ, M, s, d, k, m); m += 1
    cnt = 0
    for s in range(n):
        for d in (3, 4):
            if kp.fitskp(occ, M, s, d, k, nocross): cnt += 1
    cs = np.empty(cnt, np.int64); c = 0
    for s in range(n):
        for d in (3, 4):
            if kp.fitskp(occ, M, s, d, k, nocross): cs[c] = s * 5 + d; c += 1
    np.random.shuffle(cs)
    for j in range(cnt):
        s = cs[j] // 5; d = cs[j] % 5
        if kp.fitskp(occ, M, s, d, k, nocross):
            K.place(occ, M, s, d, k, m); m += 1
    return occ, m


def main():
    M = int(sys.argv[1]); ns = int(sys.argv[2])
    for model, nocross, arg in (('kpno', True, sys.argv[3]), ('kpcross', False, sys.argv[4])):
        if arg == '-': continue
        for a in [int(x) for x in arg.split(',')]:
            acc = np.zeros(3); iso = 0.0; kk = 0.0; cov = 0.0
            for i in range(ns):
                occ, nk = sample_occ(M, a, nocross, 777 + 31 * i + a + (0 if nocross else 500000))
                cnt, isol, kap = contacts(occ, M, 4, nk)
                acc += 2.0 * cnt / nk; iso += isol / nk; kk += kap; cov += (occ >= 0).sum() / (M * M)
            acc /= ns; iso /= ns; kk /= ns; cov /= ns
            # same columns as contacts.py; 'lateral' (parallel needles side by side) is zero by construction
            print(f'{model:10s} k={a:3d} contacts/kmer: collinear {acc[0]:.3f}  lateral {acc[1]:.3f}  crossing {acc[2]:.3f}  '
                  f'total {acc.sum():.3f}  isolated {iso:.4f}  <z2>/<z> {kk:.3f}  coverage {cov:.4f}', flush=True)


if __name__ == '__main__':
    main()
