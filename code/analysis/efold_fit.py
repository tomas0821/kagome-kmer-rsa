#!/usr/bin/env python3
"""Decay lengths of the wrapping probability where the jammed state stops percolating.

Two quantities quoted in the manuscript:
  * kagome k = 6: e-fold length of R_e(L) between consecutive sizes, xi = (L2 - L1) / ln(R1 / R2),
    and a joint maximum-likelihood fit R_e = A exp(-L / xi) over L >= LMIN_KAG;
  * bond needles a = 6 with crossings forbidden (kpno): the same ML fit over L >= LMIN_KP, in grid
    units and in square-lattice spacings (grid unit = spacing / sqrt 2 on the 45-degree embedding).
Each fit is repeated with a power-law prefactor, R_e = A L^c exp(-L / xi), for c = 0, 1/2 and 1.  On a
torus a wrapping path must return to its own periodic image, so a non-percolating state is expected to
give c = 1/2 (Ornstein-Zernike factor L^{-1/2} times ~L starting points); c = 1 belongs to crossing an
open box.  The goodness of fit is the binomial deviance against the saturated model.
Wrap counts are binomial: w = round(n R_e).  The 95 % interval is the profile likelihood
(likelihood-ratio 3.84 against the best fit, A re-optimised at every xi).

Usage: efold_fit.py SUMMARY.json OUT.json
"""
import sys, json, math
import numpy as np
from scipy.optimize import minimize_scalar

LMIN_KAG, LMIN_KP = 512, 1024


def counts_kagome(R, k=6):
    best = {}
    for key, v in R['run'].items():
        parts = key.split(':')
        if len(parts) != 4 or parts[1] != 'kagome' or int(parts[2]) != k:
            continue
        L = int(parts[3])
        if L not in best or v['n'] > best[L]['n']:
            best[L] = v
    return {L: (int(round(v['n'] * v['Re'])), v['n']) for L, v in sorted(best.items())}


def counts_ctrl(R, model, a):
    out = {}
    for key, v in R['ctrl'].items():
        m, k, M = key.split(':')
        if m == model and int(k) == a:
            out[int(M)] = (int(round(v['n'] * v['Re'])), v['n'])
    return dict(sorted(out.items()))


def nll(A, xi, data, c=0.0):
    s = 0.0
    for L, (w, n) in data.items():
        p = min(max(A * L ** c * math.exp(-L / xi), 1e-300), 1 - 1e-12)
        s -= w * math.log(p) + (n - w) * math.log(1 - p)
    return s


def prof(xi, data, c=0.0):
    Amax = min(math.exp(L / xi) / L ** c for L in data) * (1 - 1e-9)
    r = minimize_scalar(lambda A: nll(A, xi, data, c), bounds=(Amax * 1e-9, Amax), method='bounded')
    return r.fun, r.x


def deviance(xi, A, data, c):
    d = 0.0
    for L, (w, n) in data.items():
        p = A * L ** c * math.exp(-L / xi)
        for o, q in ((w, p), (n - w, 1 - p)):
            if o > 0:
                d += 2 * o * math.log(o / (n * q))
    return d


def ml_fit(data, c=0.0):
    from scipy.stats import chi2
    grid = np.exp(np.linspace(math.log(100), math.log(20000), 1500))
    vals = np.array([prof(x, data, c)[0] for x in grid])
    i = int(np.argmin(vals))
    r = minimize_scalar(lambda x: prof(x, data, c)[0], bounds=(grid[max(i - 2, 0)], grid[min(i + 2, len(grid) - 1)]),
                        method='bounded')
    xi, f0 = r.x, r.fun
    A = prof(xi, data, c)[1]
    ok = grid[vals - f0 <= 3.84 / 2]
    dev = deviance(xi, A, data, c)
    dof = len(data) - 2
    return {'c': c, 'xi': xi, 'A': A, 'ci95': [float(ok.min()), float(ok.max())],
            'deviance': dev, 'dof': dof, 'p_value': float(chi2.sf(dev, dof)) if dof > 0 else None,
            'sizes': {str(L): list(cn) for L, cn in data.items()}}


def free_c(data):
    """Profile likelihood of the prefactor exponent c (xi and A re-optimised)."""
    cs = np.linspace(-1.5, 2.0, 71)
    vals = []
    for c in cs:
        g = np.exp(np.linspace(math.log(100), math.log(20000), 300))
        vals.append(min(prof(x, data, c)[0] for x in g))
    vals = np.array(vals)
    ok = cs[vals - vals.min() <= 3.84 / 2]
    return {'c_best': float(cs[int(np.argmin(vals))]), 'ci95': [float(ok.min()), float(ok.max())]}


def main(summary, out):
    R = json.load(open(summary))
    kag = counts_kagome(R)
    pairs = []
    Ls = [L for L in kag if L >= LMIN_KAG and kag[L][0] > 0]
    for L1, L2 in zip(Ls, Ls[1:]):
        r1 = kag[L1][0] / kag[L1][1]
        r2 = kag[L2][0] / kag[L2][1]
        pairs.append({'L1': L1, 'L2': L2, 'xi': (L2 - L1) / math.log(r1 / r2)})
    kd = {L: c for L, c in kag.items() if L >= LMIN_KAG}
    kp = counts_ctrl(R, 'kpno', 6)
    nd = {L: c for L, c in kp.items() if L >= LMIN_KP}
    kfits, nfits = {}, {}
    for c in (0.0, 0.5, 1.0):
        kfits['c=%g' % c] = ml_fit(kd, c)
        f = ml_fit(nd, c)
        f['xi_spacings'] = f['xi'] / math.sqrt(2)
        f['ci95_spacings'] = [x / math.sqrt(2) for x in f['ci95']]
        nfits['c=%g' % c] = f
    res = {'kagome_k6': {'counts': {str(L): list(c) for L, c in kag.items()}, 'pairs': pairs,
                         'Lmin': LMIN_KAG, 'fits': kfits, 'free_c': free_c(kd)},
           'kpno_a6': {'counts': {str(L): list(c) for L, c in kp.items()}, 'Lmin': LMIN_KP, 'fits': nfits,
                       'free_c': free_c(nd)}}
    json.dump(res, open(out, 'w'), indent=1)
    print('kagome k=6 pairwise e-folds:', ', '.join('%d/%d: %.0f' % (p['L1'], p['L2'], p['xi']) for p in pairs))
    for c, f in kfits.items():
        print('kagome k=6 %s: xi = %.0f (95%% %.0f-%.0f), deviance %.2f/%d, p = %.3g' % (
            c, f['xi'], *f['ci95'], f['deviance'], f['dof'], f['p_value']))
    print('kagome free c:', res['kagome_k6']['free_c'])
    for c, f in nfits.items():
        print('kpno a=6 %s: xi = %.0f grid (95%% %.0f-%.0f) = %.0f spacings (%.0f-%.0f), deviance %.2f/%d, p = %.3g' % (
            c, f['xi'], *f['ci95'], f['xi_spacings'], *f['ci95_spacings'], f['deviance'], f['dof'], f['p_value']))
    print('kpno free c:', res['kpno_a6']['free_c'])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
