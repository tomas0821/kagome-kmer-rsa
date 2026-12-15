#!/usr/bin/env python3
"""Sensitivity of the decay-length fits of efold_fit.py (supplementary material, section S6).

Repeats the maximum-likelihood fits R_e = A L^c exp(-L / xi), c = 0, 1/2, 1, with the smallest size dropped
(kagome k = 6 from L = 1024, needles a = 6 from L = 2048), and with the saturating form
R_e = 1 - exp(-A L^c exp(-L / xi)) at both minimum sizes.  Needle lengths in square-lattice spacings.

Usage: efold_sens.py SUMMARY.json OUT.json
"""
import sys, os, json, math
from scipy.optimize import minimize_scalar
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import efold_fit as ef


def p_sat(A, L, c, xi):
    return 1 - math.exp(-A * L ** c * math.exp(-L / xi))


def nll_sat(A, xi, data, c=0.0):
    s = 0.0
    for L, (w, n) in data.items():
        p = min(max(p_sat(A, L, c, xi), 1e-300), 1 - 1e-12)
        s -= w * math.log(p) + (n - w) * math.log(1 - p)
    return s


def dev_sat(xi, A, data, c):
    d = 0.0
    for L, (w, n) in data.items():
        p = p_sat(A, L, c, xi)
        for o, q in ((w, p), (n - w, 1 - p)):
            if o > 0:
                d += 2 * o * math.log(o / (n * q))
    return d


def prof_sat(xi, data, c=0.0):
    r = minimize_scalar(lambda la: nll_sat(math.exp(la), xi, data, c), bounds=(-30, 30), method='bounded')
    return r.fun, math.exp(r.x)


def main(summary, outp):
    R = json.load(open(summary))
    kag = ef.counts_kagome(R); kp = ef.counts_ctrl(R, 'kpno', 6)
    out = {}
    for label, form in (('unbounded', 'u'), ('bounded 1-exp(-lambda)', 'b')):
        if form == 'b':
            ef.nll, ef.deviance, ef.prof = nll_sat, dev_sat, prof_sat
        for name, data, lmins, conv in (('kagome k=6', kag, (512, 1024), 1.0),
                                        ('needles a=6 (spacings)', kp, (1024, 2048), 1 / math.sqrt(2))):
            for lmin in lmins:
                d = {L: cn for L, cn in data.items() if L >= lmin}
                for c in (0.0, 0.5, 1.0):
                    f = ef.ml_fit(d, c)
                    key = f'{label} | {name} | Lmin {lmin} | c={c}'
                    out[key] = {'xi': f['xi'] * conv, 'ci95': [x * conv for x in f['ci95']], 'p': f['p_value'], 'dof': f['dof']}
                    print(f"{key}: xi = {f['xi'] * conv:.0f} ({f['ci95'][0] * conv:.0f}-{f['ci95'][1] * conv:.0f}), "
                          f"p = {f['p_value'] if f['p_value'] is None else round(f['p_value'], 4)} (dof {f['dof']})")
                fc = ef.free_c(d); out[f'{label} | {name} | Lmin {lmin} | free c'] = fc
                print(f'{label} | {name} | Lmin {lmin} | free c = {fc}')
    json.dump(out, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
