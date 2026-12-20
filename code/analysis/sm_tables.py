"""Supplementary-material tables from the derived JSON files.
 tab_sm_pc.tex       RSA percolation threshold p_c(k): base fit and the variants that set the systematic error
 tab_sm_ratio.tex    large-k limit of the coverage ratios kagome/triangular and Lieb/square, at equal k and at k/2
 tab_sm_needles.tex  bond needles without crossing: jamming coverage per a; wrapping counts per L for a = 6
 tab_sm_aniso.tex    anisotropic deposition, k = 5 kagome: crossings and scaling collapse
 tab_sm_xi.tex       decay lengths of R_e (kagome k = 6, needles a = 6) for three prefactors (from efold_fit.json)
 tab_sm_clust.tex    cluster statistics of the kagome k = 6 jammed state, stage S9 (from clust_fit.json)
usage: sm_tables.py DATA_PROD_DIR OUTDIR"""
import csv, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figs'))
from fig_data import ctrl, largest_L

RATIO_LABEL = {'kagome/triangular': 'kagome / triangular', 'lieb/square': 'Lieb / square',
               'kagome/triangular (k/2)': 'kagome($k$) / triangular($k/2$)', 'lieb/square (k/2)': 'Lieb($k$) / square($k/2$)'}

def e(x, err, d=4):
    return f'{x:.{d}f}({round(err * 10 ** d)})'

def main():
    D, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    P = json.load(open(os.path.join(D, 'pc_fit.json')))
    with open(os.path.join(out, 'tab_sm_pc.tex'), 'w') as f:
        f.write('\\begin{tabular}{llllllll}\n\\toprule\n')
        f.write('lattice & $k$ & sizes & $p_{\\mathrm c}$ (base fit) & $L \\ge 512$ & $1/\\nu$ free & $+L^{-7/4}$ & $\\chi^2$/dof \\\\\n\\midrule\n')
        for key in ('kagome:2', 'kagome:3', 'kagome:4', 'kagome:5', 'lieb:3'):
            r = P[key]['fit']; v = r['variants']; lat, k = key.split(':')
            g = lambda x: '--' if x is None else f'{x:.4f}'
            f.write(f"{lat.replace('lieb', 'Lieb')} & {k} & {min(r['Ls'])}--{max(r['Ls'])} & {e(r['p_c'], (r['p_c_err']**2 + r['p_c_sys']**2) ** 0.5)} & {g(v['Lmin512'])} & "
                    f"{g(v['free_nu'])} & {g(v['corr'])} & {r['chi2_dof']:.2f} \\\\\n")
        f.write('\\bottomrule\n\\end{tabular}\n')
    Q = json.load(open(os.path.join(D, 'ratio_fit.json')))
    with open(os.path.join(out, 'tab_sm_ratio.tex'), 'w') as f:
        f.write('\\begin{tabular}{lllll}\n\\toprule\n ratio & $k_{\\min}$ & linear in $1/k$ & quadratic & $\\chi^2$/dof (lin., quad.) \\\\\n\\midrule\n')
        for name, res in Q.items():
            fits = res['fits']; first = True
            for kmin in sorted({x['kmin'] for x in fits}):
                l = next(x for x in fits if x['kmin'] == kmin and x['deg'] == 1); q = next(x for x in fits if x['kmin'] == kmin and x['deg'] == 2)
                f.write(f"{RATIO_LABEL[name] if first else ''} & {kmin} & {e(l['r_inf'], l['err'])} & {e(q['r_inf'], q['err'])} & "
                        f"{l['chi2']:.1f}/{l['dof']}, {q['chi2']:.1f}/{q['dof']} \\\\\n"); first = False
            f.write('\\midrule\n' if name != list(Q)[-1] else '')
        f.write('\\bottomrule\n\\end{tabular}\n')
    R = json.load(open(os.path.join(D, 'summary.json')))
    kp = ctrl(R, 'kpno'); big = largest_L(kp)
    with open(os.path.join(out, 'tab_sm_needles.tex'), 'w') as f:
        f.write('\\begin{tabular}{lll}\n\\toprule\n$a$ & $\\theta_{\\mathrm J}$ & wrapping at the largest $L$ \\\\\n\\midrule\n')
        for a in sorted(big):
            L = max(LL for aa, LL in kp if aa == a); v = big[a]
            f.write(f"{a} & {v['thJ']:.4f} & {int(round(v['Re'] * v['n']))}/{v['n']} ($L = {L}$) \\\\\n")
        f.write('\\bottomrule\n\\end{tabular}\n')
        f.write('\\qquad\n\\begin{tabular}{lll}\n\\toprule\n$L$ & wrapping, $a = 6$ & $P_{\\max}$ \\\\\n\\midrule\n')
        for L in sorted(LL for aa, LL in kp if aa == 6):
            d = list(csv.DictReader(open(os.path.join(D, 'S4', f'kpno_a6_M{L}.csv')))); n = len(d)
            w = int(sum(float(r['wrap_e']) for r in d)); pm = sum(float(r['Pmax']) for r in d) / n
            f.write(f'{L} & {w}/{n} & {pm:.4f} \\\\\n')
        f.write('\\bottomrule\n\\end{tabular}\n')
    S = json.load(open(os.path.join(D, 's5_fit.json')))
    with open(os.path.join(out, 'tab_sm_aniso.tex'), 'w') as f:
        f.write('\\begin{tabular}{lll}\n\\toprule\nsizes & $R_{\\mathrm e}$ crossing & $P_{\\max} L^{5/48}$ crossing \\\\\n\\midrule\n')
        errs = {(l1, l2): (sd, fr) for l1, l2, sd, fr in S.get('crossings_Re_err', [])}
        for (l1, l2, aR), (_, _, aP) in zip(S['crossings_Re'], S['crossings_P']):
            sd, fr = errs.get((l1, l2), (None, 0))
            ce = f"{aR:.3f}({round(sd * 1000):d})" if sd else f"{aR:.3f}"
            if fr >= 0.005: ce += f"$^{{a}}$"
            f.write(f"{l1}/{l2} & {ce} & {aP:.3f} \\\\\n")
        f.write('\\midrule\n')
        for key, lab in (('collapse', 'collapse, $L \\ge 256$'), ('collapse_Lmin512', 'collapse, $L \\ge 512$')):
            c = S[key]
            f.write(f"{lab} & \\multicolumn{{2}}{{l}}{{$q_{{\\mathrm c}} = {e(c['a_c'], c['a_c_err'])}$, $1/\\nu = {e(c['inv_nu'], c['inv_nu_err'], 2)}$, "
                    f"$\\chi^2 = {c['chi2']:.1f}$ for {c['dof']} dof}} \\\\\n")
        sy = S['collapse_systematics']
        f.write(f"range over variants$^{{b}}$ & \\multicolumn{{2}}{{l}}{{$q_{{\\mathrm c}} = {sy['a_c_range'][0]:.4f}$--${sy['a_c_range'][1]:.4f}$, "
                f"$1/\\nu = {sy['inv_nu_range'][0]:.2f}$--${sy['inv_nu_range'][1]:.2f}$}} \\\\\n")
        f.write('\\bottomrule\n\\end{tabular}\n')
    X = json.load(open(os.path.join(D, 'efold_fit.json')))
    with open(os.path.join(out, 'tab_sm_xi.tex'), 'w') as f:
        f.write('\\begin{tabular}{llll}\n\\toprule\nprefactor & kagome $k = 6$: $\\xi$ & needles $a = 6$: $\\xi$ (grid units) & '
                '(spacings) \\\\\n\\midrule\n')
        for c, lab in (('c=0', '$1$'), ('c=0.5', '$L^{1/2}$'), ('c=1', '$L$')):
            kf, nf = X['kagome_k6']['fits'][c], X['kpno_a6']['fits'][c]
            pf = lambda q: f'{q:.3f}' if q >= 0.95 else f'{q:.2g}'        # 0.9965 would print as 1 with .2g
            f.write(f"{lab} & {kf['xi']:.0f} ({kf['ci95'][0]:.0f}--{kf['ci95'][1]:.0f}), $p = {pf(kf['p_value'])}$ & "
                    f"{nf['xi']:.0f} ({nf['ci95'][0]:.0f}--{nf['ci95'][1]:.0f}), $p = {pf(nf['p_value'])}$ & "
                    f"{nf['xi_spacings']:.0f} \\\\\n")
        f.write('\\bottomrule\n\\end{tabular}\n')
    cp = os.path.join(D, 'clust_fit.json')
    if os.path.exists(cp):
        C = json.load(open(cp))
        ee = lambda x, err, d: e(x, err, d) if err == err else f'{x:.{d}f}'      # no error with a single sample
        with open(os.path.join(out, 'tab_sm_clust.tex'), 'w') as f:
            f.write('\\begin{tabular}{rrrlllll}\n\\toprule\n$L$ & $n$ & wrap & $P_{\\max}$ & $s_{\\max}$ ($10^5$ sites) & '
                    "$\\chi'$ ($10^3$ sites) & $\\xi_2$ & $\\xi_2$, largest excluded \\\\\n\\midrule\n")
            for L in sorted(C['sizes'], key=int):
                c = C['sizes'][L]
                f.write(f"{L} & {c['n']} & {c['wraps']} & {ee(c['Pmax'], c['Pmax_err'], 4)} & "
                        f"{ee(c['smax'] / 1e5, c['smax_err'] / 1e5, 2)} & {ee(c['chi'] / 1e3, c['chi_err'] / 1e3, 1)} & "
                        f"{c['xi2']:.0f}({c['xi2_err']:.0f}) & {c['xi2_nolargest']:.0f}({c['xi2_nolargest_err']:.0f}) \\\\\n")
            f.write('\\bottomrule\n\\end{tabular}\n')
    print('ok')

if __name__ == '__main__':
    main()
