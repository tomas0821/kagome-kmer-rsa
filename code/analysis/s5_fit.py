"""S5: anisotropic deposition at k = 5 on the kagome lattice. Direction (1,0) has probability a.
Estimates a_c from the crossings of R_e(a; L) for successive L, and from P_max L^{5/48} crossings, and fits a scaling
collapse R_e = F((a - a_c) L^{1/nu}) with F a polynomial (a_c, 1/nu free).  Statistical errors come from a parametric
resampling of the point values (Gaussian with their binomial errors; crossings: binomial resampling of the wrap counts);
the systematic spread of the collapse is the range over windows in a, polynomial orders 2-4 and L_min = 256, 512.
Writes the figure.
usage: s5_fit.py DATA_PROD_DIR OUT.json FIGDIR"""
import csv, glob, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figs'))
import style as S
S.apply()

def load(D):
    out = {}
    for f in glob.glob(os.path.join(D, 'S5', 'kagome_k5_M*_a*.csv')):
        M, a = re.search(r'M(\d+)_a([\d.]+)\.csv', f).groups()
        d = list(csv.DictReader(open(f)))
        if len(d) < 20: continue
        w = np.array([float(r['wrap_e']) for r in d]); p = np.array([float(r['Pmax']) for r in d])
        th = np.array([float(r['theta_J']) for r in d]); n = len(d)
        out[(float(a), int(M))] = dict(n=n, Re=w.mean(), Re_err=np.sqrt(max(w.mean() * (1 - w.mean()), 1 / n) / n),
                                     P=p.mean(), P_err=p.std(ddof=1) / np.sqrt(n), th=th.mean())
    return out

def crossing(x, y1, y2):
    """First sign change of y1 - y2 on the common grid x, linear interpolation."""
    d = np.asarray(y1) - np.asarray(y2)
    for i in range(len(x) - 1):
        if d[i] == 0: return x[i]
        if d[i] * d[i + 1] < 0: return x[i] + (x[i + 1] - x[i]) * d[i] / (d[i] - d[i + 1])
    return None

def collapse(R, Lmin=256, amin=0.76, amax=0.86, order=3, rng=None, nboot=300):
    from scipy.optimize import least_squares
    pts = [(a, M, v['Re'], v['Re_err']) for (a, M), v in R.items() if M >= Lmin and amin <= a <= amax]
    a = np.array([p[0] for p in pts]); L = np.array([p[1] for p in pts], float)
    y = np.array([p[2] for p in pts]); e = np.array([p[3] for p in pts])
    def res(t, y=y):
        x = (a - t[0]) * L ** t[1]
        return (y - sum(t[2 + j] * x ** j for j in range(order + 1))) / e
    t0 = np.array([0.805, 0.75, 0.7, -2.0] + [0.0] * (order - 1))
    sol = least_squares(res, t0)
    chi2 = float(np.sum(sol.fun ** 2)); dof = len(y) - len(t0)
    rng = rng or np.random.default_rng(1)
    boot = []
    for _ in range(nboot):
        yb = y + e * rng.standard_normal(len(y))
        boot.append(least_squares(lambda t: res(t, yb), sol.x).x[:2])
    boot = np.array(boot) if boot else np.zeros((1, 2))
    return dict(a_c=float(sol.x[0]), a_c_err=float(boot[:, 0].std()), inv_nu=float(sol.x[1]), inv_nu_err=float(boot[:, 1].std()),
                chi2=chi2, dof=dof, n_points=len(y), n_points_total=len(R), Lmin=Lmin, a_range=[amin, amax], order=order)

def crossing_errors(R, L1, L2, nrep=2000, seed=2):
    """Binomial resampling of the wrap counts at both sizes: SD of the R_e crossing and the fraction of replicas
    in which the two curves do not cross on the common grid."""
    rng = np.random.default_rng(seed)
    aa = sorted(a for a, M in R if M == L1 and (a, L2) in R)
    out = []
    for _ in range(nrep):
        y1 = [rng.binomial(R[(a, L1)]['n'], R[(a, L1)]['Re']) / R[(a, L1)]['n'] for a in aa]
        y2 = [rng.binomial(R[(a, L2)]['n'], R[(a, L2)]['Re']) / R[(a, L2)]['n'] for a in aa]
        out.append(crossing(aa, y1, y2))
    ok = [c for c in out if c is not None]
    return dict(sd=float(np.std(ok)) if ok else None, frac_no_crossing=1 - len(ok) / nrep)

def systematics(R):
    rows = []
    for Lmin in (256, 512):
        for (amin, amax) in ((0.76, 0.86), (0.78, 0.84), (0.74, 0.86)):
            for order in (2, 3, 4):
                c = collapse(R, Lmin, amin, amax, order, nboot=0)
                rows.append(dict(Lmin=Lmin, a_range=[amin, amax], order=order, a_c=c['a_c'], inv_nu=c['inv_nu'],
                                 chi2=c['chi2'], dof=c['dof']))
    ac = [r['a_c'] for r in rows]; nu = [r['inv_nu'] for r in rows]
    return dict(variants=rows, a_c_range=[min(ac), max(ac)], inv_nu_range=[min(nu), max(nu)])

def main():
    D, outp, figdir = sys.argv[1], sys.argv[2], sys.argv[3]
    R = load(D); Ls = sorted({M for _, M in R}); res = {'crossings_Re': [], 'crossings_P': []}
    for L1, L2 in zip(Ls, Ls[1:]):
        aa = sorted(a for a, M in R if M == L1 and (a, L2) in R)
        if len(aa) < 3: continue
        c = crossing(aa, [R[(a, L1)]['Re'] for a in aa], [R[(a, L2)]['Re'] for a in aa])
        cp = crossing(aa, [R[(a, L1)]['P'] * L1 ** (5 / 48) for a in aa], [R[(a, L2)]['P'] * L2 ** (5 / 48) for a in aa])
        ce = crossing_errors(R, L1, L2)
        res['crossings_Re'].append((L1, L2, c)); res['crossings_P'].append((L1, L2, cp))
        res.setdefault('crossings_Re_err', []).append((L1, L2, ce['sd'], ce['frac_no_crossing']))
        print(f'L = {L1}/{L2}: R_e crossing a = {c} (sd {ce["sd"]}, no crossing in {ce["frac_no_crossing"]:.3f}),'
              f' P_max L^(5/48) crossing a = {cp}')
    res['collapse'] = collapse(R)
    res['collapse_Lmin512'] = collapse(R, Lmin=512)
    res['collapse_systematics'] = sy = systematics(R)
    print('collapse systematics: a_c in [%.4f, %.4f], 1/nu in [%.3f, %.3f]' % (*sy['a_c_range'], *sy['inv_nu_range']))
    for key in ('collapse', 'collapse_Lmin512'):
        c = res[key]
        print(f"{key}: a_c = {c['a_c']:.4f}({c['a_c_err']:.4f}), 1/nu = {c['inv_nu']:.3f}({c['inv_nu_err']:.3f}), "
              f"chi2/dof = {c['chi2']:.1f}/{c['dof']}")
    res['points'] = {f'{a}:{M}': v for (a, M), v in R.items()}
    json.dump(res, open(outp, 'w'), indent=1)
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.5))
    rc = S.ramp(len(Ls))
    for i, L in enumerate(Ls):
        aa = sorted(a for a, M in R if M == L)
        c = rc[i]
        axs[0].errorbar(aa, [R[(a, L)]['Re'] for a in aa], yerr=[R[(a, L)]['Re_err'] for a in aa], marker=S.MARK[i % 8],
                        color=c, lw=1.1, ms=3.5, capsize=0, label=f'L = {L}')
        axs[1].errorbar(aa, [R[(a, L)]['P'] * L ** (5 / 48) for a in aa], yerr=[R[(a, L)]['P_err'] * L ** (5 / 48) for a in aa],
                        marker=S.MARK[i % 8], color=c, lw=1.1, ms=3.5, capsize=0, label=f'L = {L}')
    axs[0].set_xlabel('probability $q$ of direction (1,0)'); axs[0].set_ylabel('$R_e$'); axs[0].legend(fontsize=7)
    axs[0].set_title('(a)', loc='left')
    axs[1].set_xlabel('probability $q$ of direction (1,0)'); axs[1].set_ylabel('$P_{\\max} L^{5/48}$')
    axs[1].set_title('(b)', loc='left')
    fig.tight_layout()
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(figdir, f'fig7_anisotropy.{ext}'))

if __name__ == '__main__':
    main()
