#!/usr/bin/env python3
"""Validation of the first-wrap (deposition-order) union-find estimator that gives p_c(k).

For k = 1, RSA is uniform random site occupation, so the coverage at which a wrapping cluster first appears must
extrapolate to the site-percolation threshold: 1 - 2 sin(pi/18) = 0.652704 on the kagome lattice (exact) and 0.5927460
on the square lattice (numerical, Newman and Ziff 2001).  The sample mean of theta_w is fitted to p_c + b L^(-3/4) over
the production sizes L = 256 to 2048, as for k >= 2 (pc_fit.py), and again for L >= 512.

Usage: firstwrap_check.py OUT.json [WORKERS]     (run from code/; about 15 min with 4 workers)
"""
import sys, os, json
import numpy as np
from multiprocessing import Pool
from scipy.optimize import curve_fit
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

CASES = {'kagome': (2, 0.652704), 'square': (0, 0.5927460)}
SIZES = ((256, 400), (512, 400), (1024, 400), (2048, 200))


def one(args):
    import kmer_rsa as K
    lat, M, i = args
    return K.sample(lat, M, 1, 1, 0.0, -1.0, 7000 + 1000 * lat + 10 * M + i, 3.0, False)[1]


def fit(pts, lmin):
    P = [p for p in pts if p[0] >= lmin]
    L = np.array([p[0] for p in P], float); y = np.array([p[1] for p in P]); e = np.array([p[2] for p in P])
    po, pc = curve_fit(lambda L, p, b: p + b * L ** -0.75, L, y, sigma=e, absolute_sigma=True)
    chi = float(np.sum(((y - po[0] - po[1] * L ** -0.75) / e) ** 2))
    return dict(p_c=float(po[0]), p_c_err=float(np.sqrt(pc[0, 0])), chi2=chi, dof=len(L) - 2, Ls=[int(x) for x in L])


def main(out, workers):
    res = {}
    with Pool(workers) as pool:
        for name, (lat, ref) in CASES.items():
            pts = []
            for M, ns in SIZES:
                fw = np.array(pool.map(one, [(lat, M, i) for i in range(ns)], chunksize=4))
                pts.append((M, float(fw.mean()), float(fw.std(ddof=1) / np.sqrt(ns)), ns))
                print(name, M, ns, '%.6f +- %.6f' % pts[-1][1:3], flush=True)
            f256, f512 = fit(pts, 256), fit(pts, 512)
            res[name] = dict(points=pts, fit=f256, fit_Lmin512=f512, reference=ref)
            for lab, f in (('L>=256', f256), ('L>=512', f512)):
                print('%s k=1 %s: %.5f(%d), reference %.6f, %+.1f sigma, chi2 %.2f/%d' % (
                    name, lab, f['p_c'], round(1e5 * f['p_c_err']), ref, (f['p_c'] - ref) / f['p_c_err'], f['chi2'], f['dof']),
                    flush=True)
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4)
