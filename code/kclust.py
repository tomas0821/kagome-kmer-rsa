"""S9 driver: cluster statistics of isotropic jammed states, a test of percolation that does not use wrapping.

Each sample is the jammed state of run.py with the same seed formula (tag LAT-K-K-0.000000-M), so for the sizes of
stage S2 it reproduces those samples exactly (theta_J, wrap_e and Pmax match S2 row by row; kmer_rsa.py unchanged).
Per sample it writes the run.py columns (counterfactuals off), then
  chi    mean size of the finite clusters, sum over clusters other than the largest of s^2 / (number of sites)
         (kmer_rsa.cluster_stats), and hist, its log2-binned cluster-size histogram (largest excluded);
  m2, r2 sums over non-wrapping clusters of s^2 and of s^2 * R_s^2 (R_s = radius of gyration, lattice spacings),
         and m2x, r2x the same without the largest cluster; nwrapc, the number of wrapping clusters.
The second-moment correlation length is xi^2 = sum_r r^2 g(r) / (2d sum_r g(r)) = sum r2 / (d sum m2) with d = 2 (pairs: 2 s^2 R_s^2)
for the connectivity g(r), the convention for which xi equals the exponential decay length when g has the
Ornstein-Zernike form.
usage: kclust.py LAT K M NSAMP WORKERS OUT"""
import sys, os, zlib, time, csv
os.environ.setdefault('NUMBA_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, numba as nb, multiprocessing as mp
import kmer_rsa as K


@nb.njit(cache=True)
def xy(lat, u, v):
    """Cartesian position in lattice spacings: kagome and triangular on the 60-degree grid, others square."""
    if lat == 1 or lat == 2:
        return u + 0.5 * v, 0.8660254037844386 * v
    return 1.0 * u, 1.0 * v


@nb.njit(cache=True)
def gyration(occ, M, lat):
    """Breadth-first search over occupied sites joined by lattice bonds, with unwrapped coordinates. A cluster that
    reaches one of its sites with a different unwrapped position wraps. Returns (m2, r2, m2x, r2x, nwrap, smax, nclus)
    over non-wrapping clusters; the x sums leave out the largest cluster (largest of all, wrapping or not)."""
    n = M * M; D = K.ndirs(lat)
    seen = np.zeros(n, np.uint8); U = np.zeros(n, np.int32); V = np.zeros(n, np.int32)
    queue = np.empty(n, np.int32)
    m2 = 0.0; r2 = 0.0; nwrap = 0; nclus = 0
    smax = 0; smax_m2 = 0.0; smax_r2 = 0.0; smax_wrap = False
    for s0 in range(n):
        if occ[s0] < 0 or seen[s0]: continue
        seen[s0] = 1; U[s0] = s0 % M; V[s0] = s0 // M
        head = 0; tail = 0; queue[tail] = s0; tail += 1
        wraps = False; sx = 0.0; sy = 0.0; sxx = 0.0
        while head < tail:
            s = queue[head]; head += 1
            uu = U[s]; vv = V[s]; u = s % M; v = s // M
            x, y = xy(lat, uu, vv); sx += x; sy += y; sxx += x * x + y * y
            for d in range(D):
                if not K.on_line(lat, d, u, v): continue
                for sg in (1, -1):
                    du = sg * K.DU[d]; dv = sg * K.DV[d]
                    q = ((v + dv) % M) * M + (u + du) % M
                    if occ[q] < 0: continue
                    if seen[q]:
                        if U[q] != uu + du or V[q] != vv + dv: wraps = True
                    else:
                        seen[q] = 1; U[q] = uu + du; V[q] = vv + dv; queue[tail] = q; tail += 1
        sz = tail; nclus += 1
        rg2 = sxx / sz - (sx / sz) ** 2 - (sy / sz) ** 2
        if wraps:
            nwrap += 1
        else:
            m2 += 1.0 * sz * sz; r2 += 1.0 * sz * sz * rg2
        if sz > smax:
            smax = sz; smax_wrap = wraps; smax_m2 = 1.0 * sz * sz; smax_r2 = 1.0 * sz * sz * rg2
    m2x = m2; r2x = r2
    if not smax_wrap:
        m2x -= smax_m2; r2x -= smax_r2
    return m2, r2, m2x, r2x, nwrap, smax, nclus


def job(a):
    lat, k, M, i, base = a
    seed = (base * 1000003 + i) % (2**31 - 1)
    t = time.time()
    out, occ, cond = K.sample_full(lat, M, k, k, 0.0, -1.0, seed, 3.0, False)
    del cond
    cs, hist = K.cluster_stats(occ, M, lat)
    g = gyration(occ, M, lat)
    return i, seed, time.time() - t, out, cs[5], hist, g


def main():
    name = sys.argv[1]; lat = K.LATS[name]; k = int(sys.argv[2]); M = int(sys.argv[3])
    ns = int(sys.argv[4]); W = int(sys.argv[5]); outp = sys.argv[6]
    base = zlib.crc32(f'{name}-{k}-{k}-{0.0:.6f}-{M}'.encode())          # the run.py tag
    done = set()
    if os.path.exists(outp):
        with open(outp) as f:
            for r in csv.DictReader(f): done.add(int(r['i']))
    todo = [i for i in range(ns) if i not in done]
    if not todo:
        print(name, k, M, 'complete'); return
    occ0 = -np.ones(256, np.int32)
    K.sample_full(lat, 16, 3, 3, 0.0, -1.0, 1, 3.0, False); K.cluster_stats(occ0, 16, lat); gyration(occ0, 16, lat)
    new = not os.path.exists(outp); f = open(outp, 'a')
    if new:
        f.write('i,seed,sec,' + ','.join(K.COLS) + ',chi,m2,r2,m2x,r2x,nwrapc,smax,nclus,hist\n'); f.flush()
    t0 = time.time()
    with mp.get_context('fork').Pool(W, initializer=os.nice, initargs=(10,)) as pool:
        for i, seed, sec, out, chi, h, g in pool.imap_unordered(job, [(lat, k, M, i, base) for i in todo]):
            f.write(f'{i},{seed},{sec:.2f},' + ','.join(f'{v:.7g}' for v in out) + f',{chi:.7g},'
                    + ','.join(f'{v:.10g}' for v in g[:4]) + f',{g[4]},{g[5]},{g[6]},' + ';'.join(str(x) for x in h) + '\n')
            f.flush()
    f.close()
    print(name, k, M, 'done', len(todo), 'samples in', round(time.time() - t0, 1), 's')


if __name__ == '__main__':
    main()
