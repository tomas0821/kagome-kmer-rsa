import numpy as np, time, sys
from collections import deque
import kmer_rsa as K

def bfs_wrap(occ, lat, M, conducting=None):
    # independent wrap test: BFS with unwrapped coordinates
    n = M*M; seen = np.zeros(n, bool); pos = {}
    D = K.ndirs(lat)
    wrap = False
    cond = conducting if conducting is not None else np.zeros(n, bool)
    good = (occ >= 0) | cond
    for s0 in range(n):
        if not good[s0] or seen[s0]: continue
        seen[s0] = True; pos = {s0: (0, 0)}; dq = deque([s0])
        while dq:
            t = dq.popleft(); u, v = t % M, t // M; pu, pv = pos[t]
            for d in range(D):
                if not K.on_line(lat, d, u, v): continue
                for sg in (1, -1):
                    uu = (u + sg*K.DU[d]) % M; vv = (v + sg*K.DV[d]) % M; q = vv*M + uu
                    if not good[q]: continue
                    np_ = (pu + sg*K.DU[d], pv + sg*K.DV[d])
                    if q in pos:
                        if pos[q] != np_: wrap = True
                    else:
                        pos[q] = np_; seen[q] = True; dq.append(q)
    return wrap

# rebuild occ for checking: rerun a sample and also capture occ via a python re-implementation is heavy;
# instead, check consistency statistically: wrap_e from union-find vs BFS on the same configuration.
# We add a helper that returns occ by replaying placements.
import numba as nb
@nb.njit(cache=True)
def sample_occ(lat, M, k1, k2, x, seed, n1factor):
    np.random.seed(seed)
    n = M*M; D = K.ndirs(lat); occ = -np.ones(n, np.int32)
    nsite = 0
    for s in range(n):
        if K.is_site(lat, s % M, s // M): nsite += 1
    m = 0; n1 = int(n1factor*nsite)
    for it in range(n1):
        s = np.random.randint(n); d = np.random.randint(D)
        k = k2 if np.random.random() < x else k1
        if K.fits(occ, M, lat, s, d, k):
            K.place(occ, M, s, d, k, m); m += 1
    return occ


def main():
    t0 = time.time()
    r = K.sample(0, 64, 2, 2, 0.0, -1.0, 1, 3.0, True); print('compiled', round(time.time()-t0, 1), 's')
    # 1) square dimers theta_J
    th = [K.sample(0, 256, 2, 2, 0.0, -1.0, 100+i, 3.0, False)[0] for i in range(20)]
    print('square k=2 theta_J = %.5f +- %.5f  (lit 0.906820)' % (np.mean(th), np.std(th)/np.sqrt(len(th))))
    th = [K.sample(0, 256, 3, 3, 0.0, -1.0, 200+i, 3.0, False)[0] for i in range(20)]
    print('square k=3 theta_J = %.5f +- %.5f  (lit ~0.8465)' % (np.mean(th), np.std(th)/np.sqrt(len(th))))
    th = [K.sample(1, 256, 2, 2, 0.0, -1.0, 300+i, 3.0, False)[0] for i in range(20)]
    print('triangular k=2 theta_J = %.5f +- %.5f  (lit ~0.9142)' % (np.mean(th), np.std(th)/np.sqrt(len(th))))
    # 2) kagome monomers: coverage at first wrap
    for M in (64, 128, 256):
        fw = [K.sample(2, M, 1, 1, 0.0, -1.0, 400+i, 3.0, False)[1] for i in range(200)]
        print('kagome k=1 M=%d <theta_wrap_e> = %.4f +- %.4f (p_c = 0.652704)' % (M, np.mean(fw), np.std(fw)/np.sqrt(len(fw))))
    for M in (64, 128, 256):
        fw = [K.sample(0, M, 1, 1, 0.0, -1.0, 500+i, 3.0, False)[1] for i in range(200)]
        print('square k=1 M=%d <theta_wrap_e> = %.4f +- %.4f (p_c = 0.592746)' % (M, np.mean(fw), np.std(fw)/np.sqrt(len(fw))))
    print('elapsed', round(time.time()-t0, 1))


if __name__ == '__main__':
    main()
