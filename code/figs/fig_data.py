"""Figures 3, 5 and 6 from data/prod/summary.json (analysis/collect.py); the file names follow the compiled order.
 F3  finite-size scaling of the jammed state: (a) kagome R_e(L); (b) kagome P_max(L); (c), (d) kagome k = 6 cluster
     statistics from clust_fit.json next to SUMMARY.json (clust_panels.py); (e) Lieb and checkerboard P_max(L);
     (f) straight needles on square-lattice bonds, crossings forbidden (crossings allowed: R_e = 1 for every length).
 F6  (a) jamming coverage theta_J(k) on six lattices; (b) kagome theta_J(k) and the RSA percolation threshold p_c(k)
     (first-wrap coverage at the largest L); (c) theta_J ratios kagome/triangular and Lieb/square against 1/k.
 F5  (a) contacts per k-mer against k; (b) fraction of isolated k-mers; (c) theta_J / p_c^site with percolating (filled)
     and non-percolating (open) jammed states.
usage: python fig_data.py SUMMARY.json OUTDIR"""
import sys, os, json, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import style as S
S.apply()
import clust_panels as CP

PCSITE = {'kagome': 1 - 2 * math.sin(math.pi / 18), 'square': 0.592746, 'triangular': 0.5, 'checkerboard': 0.5,
          'honeycomb': 0.697040, 'lieb': 0.7396}   # Lieb: Oliveira et al. 2021; our own lieb_pc() estimate agrees (SM S1)
LATS = ['kagome', 'lieb', 'checkerboard', 'honeycomb', 'triangular', 'square']
LABEL = {'kagome': 'kagome', 'lieb': 'Lieb', 'checkerboard': 'checkerboard', 'honeycomb': 'honeycomb (zigzag)',
         'triangular': 'triangular', 'square': 'square', 'kpno': 'bond needles, no crossing'}
COL = {'kagome': S.SLOT[0], 'lieb': S.SLOT[1], 'checkerboard': S.SLOT[2], 'honeycomb': S.SLOT[3],
       'triangular': S.SLOT[6], 'square': S.SLOT[5], 'kpno': S.SLOT[7]}
MK = {'kagome': 'o', 'lieb': 's', 'checkerboard': '^', 'honeycomb': 'D', 'triangular': 'v', 'square': 'P', 'kpno': 'X'}

SHORT = {'honeycomb': 'honeycomb', 'kpno': 'bond needles'}   # short legend labels; captions say zigzag / no crossing

def runs(R, lat, stage=None):
    """{(k, L): entry} from run.py data (S1 and S2) for a lattice."""
    out = {}
    for key, v in R['run'].items():
        st, l, k, M = key.split(':')[:4]
        if l == lat and (stage is None or st == stage) and len(key.split(':')) == 4:
            kL = (int(k), int(M))
            if kL not in out or v['n'] > out[kL]['n']: out[kL] = v
    return out

def ctrl(R, model):
    out = {}
    for key, v in R['ctrl'].items():
        m, k, M = key.split(':')
        if m == model: out[(int(k), int(M))] = v
    return out

def largest_L(d):
    best = {}
    for (k, L), v in d.items():
        if k not in best or L > best[k][0]: best[k] = (L, v)
    return {k: v for k, (L, v) in best.items()}

RE_C = 0.6904737

def lieb_pc(R):
    pts = [r for r in R['site_pc'] if r['lat'] == 'lieb']
    if not pts: return 0.739
    est = []
    for M in sorted({r['M'] for r in pts}):
        rr = sorted([r for r in pts if r['M'] == M], key=lambda r: r['p'])
        for a, b in zip(rr, rr[1:]):
            # R_e at criticality on a square torus is 0.6905 (Newman & Ziff 2001); interpolate to it at each size
            if a['Re'] <= RE_C <= b['Re'] and b['Re'] > a['Re']:
                est.append((M, a['p'] + (RE_C - a['Re']) * (b['p'] - a['p']) / (b['Re'] - a['Re'])))
    return est[-1][1] if est else 0.739

def fig4(R, outdir, C):
    fig, axs = plt.subplots(3, 2, figsize=(5.9, 7.2))
    kag = runs(R, 'kagome')
    ks = sorted({k for k, _ in kag})
    ax = axs[0, 0]; ramp = S.BLUE_RAMP
    allk = [k for k in (2, 3, 4, 5, 6, 7, 8, 10, 12, 16) if k in ks]; rc = S.ramp(len(allk))
    # one colour and marker per k, the same in panels (a) and (b); k = 6 in red
    KC = {k: (rc[i] if k != 6 else S.SLOT[7]) for i, k in enumerate(allk)}
    KM = {k: S.MARK[i % 8] for i, k in enumerate(allk)}
    show = [k for k in (2, 3, 4, 5, 6, 7, 8, 10) if k in ks]
    for k in show:
        Ls = sorted(L for kk, L in kag if kk == k)
        y = [kag[(k, L)]['Re'] for L in Ls]; e = [kag[(k, L)]['Re_err'] for L in Ls]
        ax.errorbar(Ls, y, yerr=e, marker=KM[k], color=KC[k], lw=1.2, ms=4, capsize=0, label=f'k = {k}')
    ax.set_xscale('log', base=2); ax.set_xlabel('linear size L'); ax.set_ylabel('wrapping probability $R_e$')
    ax.set_ylim(-0.03, 1.05); ax.legend(ncol=4, loc='upper right', bbox_to_anchor=(1.0, 0.92), fontsize=7.2, handlelength=1.2,
              columnspacing=0.5, handletextpad=0.3); ax.set_title('(a) kagome', loc='left')
    ax = axs[0, 1]
    showb = [k for k in (4, 5, 6, 7, 8, 10, 12, 16) if k in ks]
    for k in showb:
        Ls = sorted(L for kk, L in kag if kk == k)
        y = [kag[(k, L)]['Pmax'] for L in Ls]
        ax.plot(Ls, y, marker=KM[k], color=KC[k], lw=1.2, ms=4, label=f'k = {k}')
    # guide lines: L^-1, the fastest decay a spanning critical cluster allows (d_f >= 1), through the k = 6 point
    # at L = 4096; and the ordinary critical decay L^(-5/48)
    p4 = kag[(6, 4096)]['Pmax'] if (6, 4096) in kag else 0.078; xg = np.array([1024.0, 16384.0])
    ax.plot(xg, p4 * (xg / 4096) ** -1, color=S.INK2, lw=0.8, ls='--')
    ax.text(16384 * 1.1, p4 / 4, '$L^{-1}$', fontsize=7.2, color=S.INK2, va='center')
    k6 = kag[(6, 128)]['Pmax'] if (6, 128) in kag else 0.38; xc = np.array([128.0, 8192.0])
    ax.plot(xc, k6 * (xc / 128) ** (-5 / 48), color=S.SLOT[7], lw=0.8, ls=':')
    ax.text(8192 * 1.15, k6 * 64 ** (-5 / 48), '$L^{-5/48}$', fontsize=7.2, color=S.SLOT[7], va='center')
    ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xlabel('linear size L')
    ax.set_ylabel('largest cluster $P_{\\max}$'); ax.set_ylim(1e-6, 3.0); ax.set_xlim(90, 3.2e4)
    ax.legend(ncol=4, fontsize=7.2, loc='lower left', handlelength=1.2, columnspacing=0.5, handletextpad=0.3)
    ax.set_title('(b) kagome', loc='left')
    ax = axs[1, 0]; CP.draw_ns(ax, C); ax.set_title('(c) kagome, k = 6: cluster sizes', loc='left')
    ax = axs[1, 1]; CP.draw_growth(ax, C); ax.set_title("(d) kagome, k = 6: $\\chi'$ and $\\xi_2$", loc='left')
    ax = axs[2, 0]
    lieb = {kL: v for kL, v in runs(R, 'lieb', 'S2').items() if kL[0] <= 8}   # k = 9-19 (S2b) are in table 1
    chk = runs(R, 'checkerboard')
    kl = sorted({k for k, _ in lieb}); rc = S.ramp(len(kl) - 1); j = 0
    for i, k in enumerate(kl):
        Ls = sorted(L for kk, L in lieb if kk == k)
        if k == 3: c = S.SLOT[1]
        else: c = rc[j]; j += 1
        ax.plot(Ls, [lieb[(k, L)]['Pmax'] for L in Ls], marker=S.MARK[i % 8], color=c, lw=1.2, ms=4, label=f'Lieb k = {k}')
    for j2, kc in enumerate((2, 8, 32)):
        Ls = sorted(L for kk, L in chk if kk == kc)
        if Ls:
            ax.plot(Ls, [chk[(kc, L)]['Pmax'] for L in Ls], marker='^v<'[j2], color=S.SLOT[2], lw=1.0, ls='--', ms=4,
                    label=f'checkerb. k = {kc}')
    ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_ylim(3e-8, 3.0); ax.set_xlabel('linear size L')
    ax.set_ylabel('largest cluster $P_{\\max}$')
    ax.legend(ncol=3, fontsize=6.6, loc='lower left', handlelength=1.0, columnspacing=0.3, handletextpad=0.25,
              borderaxespad=0.3)
    ax.set_title('(e) Lieb and checkerboard', loc='left')
    ax = axs[2, 1]
    kp = ctrl(R, 'kpno')
    for i, a in enumerate([a for a in (4, 5, 6, 7, 8) if any(k == a for k, _ in kp)]):
        Ls = sorted(L for k, L in kp if k == a)
        ax.errorbar(Ls, [kp[(a, L)]['Re'] for L in Ls], yerr=[kp[(a, L)]['Re_err'] for L in Ls], marker=S.MARK[i],
                    color=S.SLOT[7] if a == 6 else S.ramp(5)[i], lw=1.2, ms=4, capsize=0, label=f'a = {a}')
    ax.set_xscale('log', base=2); ax.set_ylim(-0.03, 1.05); ax.set_xlabel('linear size L (checkerboard grid)')
    ax.set_ylabel('$R_e$'); ax.legend(fontsize=7.2, loc='center right')
    ax.set_title('(f) bond needles, no crossing', loc='left')
    fig.tight_layout()
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(outdir, f'fig3_fss.{ext}'))
    plt.close(fig)

def theta_by_k(R, lat):
    if lat == 'honeycomb':
        d = largest_L(ctrl(R, 'honey'))
    else:
        d = largest_L(runs(R, lat))
    return {k: v for k, v in d.items() if v.get('thJ') is not None}

def fig5(R, outdir):
    fig, axs = plt.subplots(1, 3, figsize=(5.85, 2.5), gridspec_kw=dict(width_ratios=(1.45, 1, 1)))
    ax = axs[0]
    for lat in LATS:
        d = theta_by_k(R, lat); ks = sorted(k for k in d if k >= 2)
        if not ks: continue
        ax.plot(ks, [d[k]['thJ'] for k in ks], marker=MK[lat], color=COL[lat], lw=1.0, ms=3.2, label=SHORT.get(lat, LABEL[lat]))
    ax.set_xscale('log', base=2); ax.set_xlabel('k'); ax.set_ylabel('jamming coverage $\\theta_J$'); ax.set_ylim(0.38, 1.2); ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.legend(fontsize=7.2, loc='upper right', ncol=2, handlelength=0.9, columnspacing=0.6, labelspacing=0.25, handletextpad=0.3,
              borderaxespad=0.3); ax.set_title('(a)', loc='left')
    ax = axs[1]
    d = largest_L(runs(R, 'kagome', 'S2'))
    ks = sorted(k for k in d if k <= 8)
    ax.plot(ks, [d[k]['thJ'] for k in ks], marker='o', color=S.SLOT[0], lw=1.2, label='$\\theta_J(k)$')
    pcf = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), 'pc_fit.json')
    if os.path.exists(pcf):
        P = json.load(open(pcf)); kw = sorted(int(key.split(':')[1]) for key, v in P.items() if key.startswith('kagome:') and v['fit'])
        ax.errorbar(kw, [P[f'kagome:{k}']['fit']['p_c'] for k in kw],
                    yerr=[np.hypot(P[f'kagome:{k}']['fit']['p_c_err'], P[f'kagome:{k}']['fit'].get('p_c_sys', 0)) for k in kw],
                    marker='s', color=S.SLOT[1], lw=1.2, capsize=0, label='$p_c(k)$ of RSA')
    ax.axhline(PCSITE['kagome'], color=S.INK2, lw=0.8, ls=':')
    ax.text(ks[-1], PCSITE['kagome'] + 0.006, 'site $p_c$', ha='right', fontsize=7.5, color=S.INK2)
    ax.set_xticks(range(2, 9)); ax.set_xlabel('k'); ax.set_ylabel('coverage'); ax.legend(fontsize=7.2); ax.set_title('(b) kagome', loc='left')
    ax = axs[2]
    for num, den, c, m in (('kagome', 'triangular', S.SLOT[0], 'o'), ('lieb', 'square', S.SLOT[1], 's')):
        a = theta_by_k(R, num); b = theta_by_k(R, den)
        ks = sorted(k for k in a if k in b and k >= 2)
        if ks:
            ax.plot([1 / k for k in ks], [a[k]['thJ'] / b[k]['thJ'] for k in ks], marker=m, color=c, lw=1.0, ms=3.5,
                    label=f'{LABEL[num]} / {LABEL[den]}')
        # parent lattice at k/2: parallel lines are twice as far apart on the kagome and Lieb lattices
        kh = sorted(k for k in a if k >= 4 and k % 2 == 0 and k // 2 in b)
        if kh:
            ax.plot([1 / k for k in kh], [a[k]['thJ'] / b[k // 2]['thJ'] for k in kh], marker=m, color=c, lw=0.8, ls='--',
                    ms=3.5, mfc='white')
    ax.axhline(2 / 3, color=S.INK2, lw=0.8, ls=':'); ax.text(0.40, 2 / 3 + 0.006, '2/3', fontsize=7.5, color=S.INK2)
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([], [], color=S.INK2, marker='o', mfc='white', ms=3.5, lw=0.8, ls='--')); l.append('parent at $k/2$')
    ax.set_xlabel('1/k'); ax.set_ylabel('ratio of $\\theta_J$'); ax.set_ylim(0.645, 1.045); ax.legend(h, l, fontsize=7.2, loc='upper left'); ax.set_title('(c)', loc='left')
    fig.tight_layout()
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(outdir, f'fig6_coverage.{ext}'))
    plt.close(fig)

def fig6(R, outdir):
    fig, axs = plt.subplots(1, 3, figsize=(5.85, 2.4), gridspec_kw=dict(width_ratios=(1.3, 1, 1)))
    C = R['contacts']
    for j, (field, ylab) in enumerate((('total', 'k-mers in contact'), ('isolated', 'fraction isolated'))):
        ax = axs[j]
        for lat in ['kagome', 'lieb', 'checkerboard', 'triangular', 'square', 'kpno']:     # kpno: x = needle length a
            rows = sorted([r for r in C if r['lat'] == lat], key=lambda r: r['k'])
            if rows:
                ax.plot([r['k'] for r in rows], [r[field] for r in rows], marker=MK[lat], color=COL[lat], lw=1.0,
                        ms=3.6 if lat == 'kpno' else 3.2, label=SHORT.get(lat, LABEL[lat]) if lat == 'kpno' else LABEL[lat])
        ax.set_xscale('log', base=2); ax.set_xlabel('k (or a)'); ax.set_ylabel(ylab)
        ax.set_title(f'({"ab"[j]})', loc='left')
        if j == 0:
            ax.axhline(2, color=S.INK2, lw=0.7, ls=':'); ax.set_ylim(0, 11)
            ax.legend(fontsize=7.2, loc='upper left', ncol=2, labelspacing=0.25, handlelength=0.9, columnspacing=0.6, handletextpad=0.3,
                      borderaxespad=0.3)
    ax = axs[2]
    # PCSITE['lieb'] is the literature value; lieb_pc(R) is the cross-check reported in SM S1
    series = [('kagome', theta_by_k(R, 'kagome'), runs(R, 'kagome')), ('lieb', theta_by_k(R, 'lieb'), runs(R, 'lieb')),
              ('honeycomb', theta_by_k(R, 'honeycomb'), ctrl(R, 'honey'))]
    kp = largest_L(ctrl(R, 'kpno')); series.append(('kpno', kp, ctrl(R, 'kpno')))   # drawn last, on top of kagome
    for z, (lat, d, alld) in enumerate(series):
        pc = PCSITE['checkerboard'] if lat == 'kpno' else PCSITE[lat]
        ks = sorted(k for k in d if k >= 2)
        if not ks: continue
        x = [k * (1.12 if lat == 'kpno' else 1.0) for k in ks]; y = [d[k]['thJ'] / pc for k in ks]   # needles offset
        perc = [d[k]['Re'] > 0.5 and d[k]['Pmax'] > 0.5 * d[k]['thJ'] for k in ks]
        ax.plot(x, y, color=COL[lat], lw=0.8)
        ms = 22 if lat == 'kpno' else 16
        ax.scatter([a for a, p in zip(x, perc) if p], [b for b, p in zip(y, perc) if p], marker=MK[lat], color=COL[lat], s=ms, zorder=3 + z,
                   label=SHORT.get(lat, LABEL[lat]))
        ax.scatter([a for a, p in zip(x, perc) if not p], [b for b, p in zip(y, perc) if not p], marker=MK[lat], facecolors='white',
                   edgecolors=COL[lat], s=ms, zorder=3 + z, linewidths=0.9)
    ax.axhline(1, color=S.INK2, lw=0.7, ls=':')
    ax.set_xscale('log', base=2); ax.set_xlabel('k (or needle length a)'); ax.set_ylabel('$\\theta_J / p_c^{\\rm site}$')
    ax.set_ylim(0.55, 1.8)
    ax.legend(fontsize=7.2, loc='upper right', ncol=1, labelspacing=0.2, handlelength=0.8, handletextpad=0.3, borderaxespad=0.3)
    ax.set_title('(c) filled: percolates; open: not', loc='left', fontsize=7.4)
    fig.tight_layout()
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(outdir, f'fig5_mechanism.{ext}'))
    plt.close(fig)

if __name__ == '__main__':
    R = json.load(open(sys.argv[1])); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
    C = json.load(open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), 'clust_fit.json')))
    fig4(R, out, C); fig5(R, out); fig6(R, out); print('ok')
