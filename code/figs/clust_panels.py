"""Cluster-statistics panels of Figure 3(c) and (d), from data/prod/clust_fit.json (analysis/clust_fit.py, stage S9):
the kagome k = 6 jammed state, a test of the absence of percolation that does not use wrapping. Drawn by fig_data.py;
until 2026-12-19 these were supplementary figure S1 (fig_sm.py).
 (c) cluster-size distribution n_s s^tau (largest cluster of each sample excluded), tau = 187/91; at criticality the
     curves are flat up to a cutoff that grows with L, in a non-percolating state they fall off at an L-independent size.
 (d) mean size of the finite clusters chi' and second-moment correlation length xi_2 against L, relative to L = 1024,
     with the critical growth L^(43/24) and L."""
import numpy as np
import style as S

COLS = [S.SLOT[i] for i in (0, 1, 2, 3, 5, 6)]


def draw_ns(ax, C, fs=7.2):
    tau = C['tau']; Ls = sorted(int(L) for L in C['sizes'])
    for L, c in zip(Ls, COLS):
        e = C['sizes'][str(L)]
        ns = np.array(e['ns']); cnt = np.array(e['ns_counts']); s = np.array(e['ns_s'])   # s: sizes allowed in the bin
        m = (cnt >= 5) & (s > 0)                         # bins with at least five clusters over all samples
        ax.plot(s[m], ns[m] * s[m] ** tau, marker='o', ms=2.6, lw=0.9, color=c, label=f'L = {L} ({e["n"]})')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('cluster size s (sites)'); ax.set_ylabel(r'$n_s\, s^{\tau}$')
    ax.set_ylim(0.012, 2.0)                              # room below the plateau for the legend
    ax.legend(fontsize=fs, loc='lower left', ncol=2, labelspacing=0.2, handlelength=1.0, columnspacing=0.8,
              borderaxespad=0.3)


def draw_growth(ax, C, fs=7.2):
    Ls = sorted(int(L) for L in C['sizes']); L = np.array(Ls, float)
    get = lambda key: np.array([C['sizes'][str(l)][key] for l in Ls])
    chi, chie, xi, xie = get('chi'), get('chi_err'), get('xi2'), get('xi2_err')
    ax.errorbar(L, chi / chi[0], yerr=chie / chi[0], marker='o', ms=3, lw=0.9, color=S.SLOT[0], capsize=1.5,
                label=r"$\chi'$")
    ax.errorbar(L, xi / xi[0], yerr=xie / xi[0], marker='s', ms=3, lw=0.9, color=S.SLOT[1], capsize=1.5,
                label=r'$\xi_2$')
    ax.plot(L, (L / L[0]) ** (43 / 24), color=S.SLOT[0], lw=0.7, ls='--', label=r'$L^{43/24}$')
    ax.plot(L, (L / L[0]), color=S.SLOT[1], lw=0.7, ls=':', label=r'$L$')
    ax.set_xscale('log', base=2); ax.set_yscale('log')
    ax.set_xlabel('linear size L'); ax.set_ylabel(f'relative to L = {Ls[0]}')
    ax.legend(fontsize=fs, loc='upper left', labelspacing=0.2, handlelength=1.4, borderaxespad=0.3)
