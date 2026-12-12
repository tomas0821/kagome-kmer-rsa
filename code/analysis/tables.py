"""LaTeX tables from data/prod/summary.json.
 tab_main.tex           kagome and Lieb, per k: theta_J, theta_J/p_c^site, wrapping samples / n and P_max at the largest L
 tab_sm_controls.tex    the same for the checkerboard and honeycomb (zigzag) controls (supplementary material)
 tab_discriminator.tex  models: endpoint property, outcome (percolates for which lengths)
usage: tables.py SUMMARY.json OUTDIR"""
import sys, os, json, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figs'))
from fig_data import runs, ctrl, largest_L, lieb_pc, PCSITE

KSHOW = {2, 3, 4, 5, 6, 7, 8, 12, 16, 32, 64, 128}
LIEB_ODD = {9, 11}   # odd Lieb lengths above 8 (S2b, cross-model review 2026-12-12): the odd branch percolates most easily

def fmt(x, e=None, d=4):
    if x is None: return '--'
    if e is None or e == 0: return f'{x:.{d}f}'
    # parenthesised error in the last digit(s)
    dig = max(d, -int(math.floor(math.log10(e))) if e > 0 else d)
    dig = min(dig, 6)
    val = f'{x:.{dig}f}'; err = int(round(e * 10 ** dig))
    return f'{val}({err})'

def sig2(x):
    """Two significant figures; powers of ten below 0.01."""
    if x == 0: return '0'
    if x >= 0.01: return f'{x:.2g}' if x < 0.1 else f'{x:.2f}'
    m, ex = f'{x:.1e}'.split('e')
    return f'${m}\\times10^{{{int(ex)}}}$'

def main():
    R = json.load(open(sys.argv[1])); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
    pcl = PCSITE['lieb']   # literature value (Oliveira et al. 2021); lieb_pc(R) agrees, SM S1
    rows = []
    for lat, name in (('kagome', 'kagome'), ('lieb', 'Lieb'), ('checkerboard', 'checkerboard')):
        d = runs(R, lat); big = largest_L(d)
        for k in sorted(big):
            if k not in KSHOW and not (lat == 'lieb' and k in LIEB_ODD): continue
            v = big[k]; L = max(LL for kk, LL in d if kk == k)
            rows.append((name, k, L, v['n'], v['thJ'], v['thJ_err'], v['thJ'] / PCSITE[lat], v['Re'], v['Re_err'], v['Pmax']))
    hz = largest_L(ctrl(R, 'honey')); dh = ctrl(R, 'honey')
    for k in sorted(hz):
        if k not in KSHOW | {96}: continue   # k = 96 is quoted in the text (coverage ratio below kagome k = 6)
        v = hz[k]; L = max(LL for kk, LL in dh if kk == k)
        rows.append(('honeycomb (zigzag)', k, L, v['n'], v['thJ'], v['thJ_err'], v['thJ'] / PCSITE['honeycomb'], v['Re'], v['Re_err'], v['Pmax']))
    def write(fname, keep):
        with open(os.path.join(out, fname), 'w') as f:
            f.write('\\begin{tabular}{lrrllrl}\n\\toprule\n')
            f.write('lattice & $k$ & $L$ & $\\theta_{\\mathrm J}$ & $\\theta_{\\mathrm J}/p_{\\mathrm c}^{\\mathrm{site}}$ & wrapping & $P_{\\max}$ \\\\\n\\midrule\n')
            last = None
            for (name, k, L, n, th, the, ratio, Re, Ree, Pm) in rows:
                if name not in keep: continue
                if last is not None and name != last: f.write('\\midrule\n')
                f.write(f'{name if name != last else ""} & {k} & {L} & {fmt(th, the, 4)} & {ratio:.3f} & {int(round(Re * n))}/{n} & {sig2(Pm)} \\\\\n')
                last = name
            f.write('\\bottomrule\n\\end{tabular}\n')
    write('tab_main.tex', ('kagome', 'Lieb'))
    write('tab_sm_controls.tex', ('checkerboard', 'honeycomb (zigzag)'))
    print('tab_main.tex:', len(rows), 'rows; Lieb site threshold used:', round(pcl, 4))

if __name__ == '__main__':
    main()
