"""Supplementary figure S1 from data/prod/clust_fit.json (analysis/clust_fit.py, stage S9): cluster statistics of the
kagome k = 6 jammed state, a test of the absence of percolation that does not use wrapping.
 (a) cluster-size distribution n_s s^tau (largest cluster of each sample excluded), tau = 187/91; at criticality the
     curves are flat up to a cutoff that grows with L, in a non-percolating state they fall off at an L-independent size.
 (b) mean size of the finite clusters chi' and second-moment correlation length xi_2 against L, with the critical
     slopes 43/24 and 1.
usage: python fig_sm.py CLUST_FIT.json OUTDIR"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import style as S
S.apply()


def main():
    C = json.load(open(sys.argv[1])); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
    tau = C['tau']; Ls = sorted(int(L) for L in C['sizes'])
    cols = [S.SLOT[i] for i in (0, 1, 2, 3, 5, 6)]
    fig, axs = plt.subplots(1, 2, figsize=(5.85, 2.45), gridspec_kw=dict(width_ratios=(1.25, 1)))
    ax = axs[0]
    for L, c in zip(Ls, cols):
        e = C['sizes'][str(L)]
        ns = np.array(e['ns']); cnt = np.array(e['ns_counts']); s = np.array(e['ns_s'])   # s: sizes allowed in the bin
        m = (cnt >= 5) & (s > 0)                         # bins with at least five clusters over all samples
        ax.plot(s[m], ns[m] * s[m] ** tau, marker='o', ms=2.6, lw=0.9, color=c, label=f'L = {L} ({e["n"]})')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('cluster size s (sites)'); ax.set_ylabel(r'$n_s\, s^{\tau}$')
    ax.set_title('(a)', loc='left')
    ax.legend(fontsize=6.6, loc='upper left', labelspacing=0.2, handlelength=1.0, borderaxespad=0.3)
    ax = axs[1]
    L = np.array(Ls, float)
    chi = np.array([C['sizes'][str(l)]['chi'] for l in Ls]); chie = np.array([C['sizes'][str(l)]['chi_err'] for l in Ls])
    xi = np.array([C['sizes'][str(l)]['xi2'] for l in Ls]); xie = np.array([C['sizes'][str(l)]['xi2_err'] for l in Ls])
    ax.errorbar(L, chi / chi[0], yerr=chie / chi[0], marker='o', ms=3, lw=0.9, color=S.SLOT[0], capsize=1.5,
                label=r"$\chi'$")
    ax.errorbar(L, xi / xi[0], yerr=xie / xi[0], marker='s', ms=3, lw=0.9, color=S.SLOT[1], capsize=1.5,
                label=r'$\xi_2$')
    ax.plot(L, (L / L[0]) ** (43 / 24), color=S.SLOT[0], lw=0.7, ls='--', label=r'$L^{43/24}$')
    ax.plot(L, (L / L[0]), color=S.SLOT[1], lw=0.7, ls=':', label=r'$L$')
    ax.set_xscale('log', base=2); ax.set_yscale('log')
    ax.set_xlabel('L'); ax.set_ylabel(f'relative to L = {Ls[0]}')
    ax.set_title('(b)', loc='left')
    ax.legend(fontsize=6.8, loc='upper left', labelspacing=0.2, handlelength=1.4, borderaxespad=0.3)
    fig.tight_layout()
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(out, f'figS1_clusters.{ext}'))
    plt.close(fig)
    print('ok')


if __name__ == '__main__':
    main()
