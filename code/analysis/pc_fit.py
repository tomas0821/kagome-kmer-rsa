"""S3: percolation threshold of RSA from the coverage at which a wrapping cluster first appears during deposition.
For each lattice and k with every sample wrapping before jamming at the sizes used, fit
    theta_w(L) = p_c + a L^(-1/nu),  nu = 4/3 fixed, L >= LMIN,
and report the width exponent (std of theta_w ~ L^(-1/nu)) as a universality check. A systematic error is the largest
shift of p_c over the variants: L >= 512 instead of 256, 1/nu free, and an added L^(-7/4) correction term.
usage: pc_fit.py DATA_PROD_DIR OUT.json [LMIN]"""
import csv, glob, json, os, re, sys
import numpy as np
from scipy.optimize import curve_fit

def load(D, lat, k):
    pts = []
    pref = {'checkerboard': 'checker'}.get(lat, lat)
    files = glob.glob(os.path.join(D, 'S2', f'{pref}_k{k}_M*.csv'))
    for p in sorted(files, key=lambda s: int(re.search(r'_M(\d+)', s).group(1))):
        M = int(re.search(r'_M(\d+)', p).group(1)); d = list(csv.DictReader(open(p)))
        if not d: continue
        tw = np.array([float(r['theta_wrap_e']) for r in d]); w = tw[tw > 0]
        pts.append(dict(L=M, n=len(d), nw=int(len(w)), thw=float(w.mean()) if len(w) else None,
                        err=float(w.std(ddof=1) / np.sqrt(len(w))) if len(w) > 1 else None,
                        width=float(w.std(ddof=1)) if len(w) > 1 else None))
    return pts

def variant(pts, lmin, form):
    P = [p for p in pts if p['L'] >= lmin and p['nw'] == p['n'] and p['err']]
    L = np.array([p['L'] for p in P], float); y = np.array([p['thw'] for p in P]); e = np.array([p['err'] for p in P])
    try:
        if form == 'free' and len(L) >= 4:
            po, _ = curve_fit(lambda L, pc, a, x: pc + a * L ** (-x), L, y, p0=(y[-1], 1.0, 0.75), sigma=e, absolute_sigma=True, maxfev=20000)
        elif form == 'corr' and len(L) >= 4:
            po, _ = curve_fit(lambda L, pc, a, b: pc + a * L ** (-0.75) + b * L ** (-1.75), L, y, sigma=e, absolute_sigma=True)
        elif form == 'base' and len(L) >= 3:
            po, _ = curve_fit(lambda L, pc, a: pc + a * L ** (-0.75), L, y, sigma=e, absolute_sigma=True)
        else:
            return None
    except RuntimeError:
        return None
    return float(po[0])

def fit(pts, lmin):
    P = [p for p in pts if p['L'] >= lmin and p['nw'] == p['n'] and p['err']]
    if len(P) < 3: return None
    L = np.array([p['L'] for p in P], float); y = np.array([p['thw'] for p in P]); e = np.array([p['err'] for p in P])
    f = lambda L, pc, a: pc + a * L ** (-0.75)
    po, pcov = curve_fit(f, L, y, sigma=e, absolute_sigma=True)
    chi = float(np.sum(((y - f(L, *po)) / e) ** 2)); dof = len(L) - 2
    Lw = np.array([p['L'] for p in P], float); ws = np.array([p['width'] for p in P])
    sl, _ = np.polyfit(np.log(Lw), np.log(ws), 1)
    # error of the slope: the sample SD of n values has relative error 1/sqrt(2(n-1)), i.e. that error in log(width)
    nn = np.array([p['n'] for p in P], float); sw = 1 / np.sqrt(2 * (nn - 1))
    X = np.vstack([np.log(Lw), np.ones_like(Lw)]).T; W = np.diag(1 / sw ** 2)
    sl_err = float(np.sqrt(np.linalg.inv(X.T @ W @ X)[0, 0]))
    alt = {'Lmin512': variant(pts, 512, 'base'), 'free_nu': variant(pts, lmin, 'free'), 'corr': variant(pts, lmin, 'corr')}
    sysd = max([abs(v - po[0]) for v in alt.values() if v is not None] or [0.0])
    return dict(p_c=float(po[0]), p_c_err=float(np.sqrt(pcov[0, 0])), p_c_sys=float(sysd), variants=alt, a=float(po[1]),
                chi2_dof=chi / dof if dof else None, Ls=[int(x) for x in L], width_exponent=float(sl),
                width_exponent_err=sl_err)

def main():
    D = sys.argv[1]; lmin = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    out = {}
    for lat, ks in (('kagome', range(2, 17)), ('lieb', range(2, 9)), ('checkerboard', (2, 4, 6, 8, 12, 16, 32))):
        for k in ks:
            pts = load(D, lat, k)
            if not pts: continue
            r = fit(pts, lmin)
            out[f'{lat}:{k}'] = dict(points=pts, fit=r)
            line = ' '.join(f"L{p['L']}:{p['nw']}/{p['n']}" + (f"={p['thw']:.5f}" if p['thw'] else '') for p in pts)
            print(f'{lat:12s} k={k:2d} ' + (f"p_c={r['p_c']:.5f}({round(r['p_c_err']*1e5)}) sys={r['p_c_sys']:.5f} chi2/dof={r['chi2_dof']:.2f} "
                                             f"width exp={r['width_exponent']:.3f}" if r else 'no fit') + '   ' + line)
    json.dump(out, open(sys.argv[2], 'w'), indent=1)

if __name__ == '__main__':
    main()
