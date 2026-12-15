"""Large-k limit of the jamming-coverage ratios kagome/triangular and Lieb/square (manuscript section 6).
Fits ratio(k) = r_inf + b/k (linear) and r_inf + b/k + c/k^2 (quadratic) over k >= KMIN, weighted by the propagated
standard errors of theta_J at the largest L of each k, and reports how r_inf moves with KMIN.
Two comparisons: at equal k, theta_num(k)/theta_den(k), and with the parent lattice at half the length,
theta_num(k)/theta_den(k/2) (even k). Parallel lines of one family are twice as far apart on the kagome and Lieb
lattices as on the triangular and square lattices, so a k-mer crosses k/2 lines of each other family, as a k/2-mer
does on the parent lattice.
usage: ratio_fit.py SUMMARY.json OUT.json"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figs'))
from fig_data import runs, largest_L

def ratios(R, num, den, half=False):
    a = largest_L(runs(R, num)); b = largest_L(runs(R, den))
    m = (lambda k: k // 2 if k % 2 == 0 else None) if half else (lambda k: k)
    ks = sorted(k for k in a if k >= 2 and m(k) in b and a[k].get('thJ') and b[m(k)].get('thJ'))
    r = np.array([a[k]['thJ'] / b[m(k)]['thJ'] for k in ks])
    e = np.array([r[i] * np.hypot(a[k].get('thJ_err', 0) / a[k]['thJ'], b[m(k)].get('thJ_err', 0) / b[m(k)]['thJ'])
                  for i, k in enumerate(ks)])
    return np.array(ks, float), r, e

def fit(k, r, e, kmin, deg):
    m = k >= kmin
    if m.sum() < deg + 2: return None
    X = np.vander(1 / k[m], deg + 1, increasing=True); w = 1 / np.maximum(e[m], 1e-7)
    A = X * w[:, None]; y = r[m] * w
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    cov = np.linalg.inv(A.T @ A); chi2 = float(np.sum((A @ coef - y) ** 2)); dof = int(m.sum() - deg - 1)
    s = np.sqrt(cov[0, 0] * max(chi2 / dof, 1.0)) if dof > 0 else float('nan')
    return dict(kmin=kmin, deg=deg, r_inf=float(coef[0]), err=float(s), chi2=chi2, dof=dof, ks=[int(x) for x in k[m]])

def main():
    R = json.load(open(sys.argv[1])); out = {}
    for half in (False, True):
        for num, den in (('kagome', 'triangular'), ('lieb', 'square')):
            k, r, e = ratios(R, num, den, half)
            name = f'{num}/{den}' + (' (k/2)' if half else '')
            res = dict(k=[int(x) for x in k], ratio=r.tolist(), err=e.tolist(), fits=[], half=half)
            print(f'{name}: ratio at k = {int(k[-1])}: {r[-1]:.4f}({e[-1]*1e4:.0f})')
            for kmin in (8, 12, 16, 20, 24, 32):
                for deg in (1, 2):
                    f = fit(k, r, e, kmin, deg)
                    if f:
                        res['fits'].append(f)
                        print(f"  k >= {kmin:3d} deg {deg}: r_inf = {f['r_inf']:.4f}({f['err']*1e4:.0f})  "
                              f"chi2/dof = {f['chi2']:.1f}/{f['dof']}  n = {len(f['ks'])}")
            out[name] = res
    json.dump(out, open(sys.argv[2], 'w'), indent=1)

if __name__ == '__main__':
    main()
