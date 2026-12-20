"""Cluster statistics of the kagome k = 6 jammed state (stage S9, kclust.py): a test of percolation without wrapping.

For each L: the mean size of the finite clusters chi (largest excluded), the second-moment correlation length
xi_2 = sqrt(sum r2 / (2 sum m2)) (sum_r r^2 g / (2d sum_r g), d = 2) over non-wrapping clusters (and without the largest), the cluster-size distribution
n_s (clusters of exactly s sites, per site) averaged over the allowed sizes s = jk in log2 bins, the largest cluster in sites and the local exponent of P_max. Errors: bootstrap over samples.
Reads S9/clust/kagome_k6_M*.csv (the S2 samples, same seeds) and S9/kagome_k6_M*.csv.
usage: clust_fit.py DATA_PROD_DIR OUT.json"""
import csv, glob, json, math, os, re, sys
import numpy as np

TAU = 187 / 91          # Fisher exponent of two-dimensional percolation


def load(D, k=6):
    out = {}
    for p in glob.glob(os.path.join(D, 'S9', 'clust', f'kagome_k{k}_M*.csv')) + glob.glob(os.path.join(D, 'S9', f'kagome_k{k}_M*.csv')):
        L = int(re.search(r'_M(\d+)\.csv', p).group(1))
        rows = list(csv.DictReader(open(p)))
        if rows and (L not in out or len(rows) > len(out[L])): out[L] = rows
    return dict(sorted(out.items()))


def allowed_sizes(b, K):
    """Number of cluster sizes s = jK in [2^b, 2^(b+1)) and their geometric mean, in closed form (no arrays)."""
    j0, j1 = -(-2 ** b // K), (2 ** (b + 1) - 1) // K
    n = j1 - j0 + 1
    if n <= 0: return 0, 0.0
    return n, float(K * math.exp((math.lgamma(j1 + 1) - math.lgamma(j0)) / n))


def boot(f, n, nb=2000, seed=7):
    rng = np.random.default_rng(seed)
    return np.array([f(rng.integers(0, n, n)) for _ in range(nb)])


def main():
    D, outp = sys.argv[1], sys.argv[2]
    K = 6; data = load(D, K); res = {'tau': TAU, 'k': K, 'sizes': {}}
    prev = None
    for L, rows in data.items():
        n = len(rows); nsite = 3 * L * L // 4
        g = {c: np.array([float(r[c]) for r in rows]) for c in ('chi', 'm2', 'r2', 'm2x', 'r2x', 'smax', 'Pmax', 'wrap_e', 'nwrapc')}
        H = np.array([[int(x) for x in r['hist'].split(';')] for r in rows], float)
        allowed = [allowed_sizes(b, K) for b in range(H.shape[1])]
        # xi_2^2 = sum_r r^2 g(r) / (2d sum_r g(r)), d = 2; over the ordered site pairs of a cluster sum |r_i - r_j|^2 =
        # 2 s^2 R_s^2 and sum 1 = s^2, so xi_2^2 = 2 sum r2 / (4 sum m2) = sum r2 / (2 sum m2)
        xi = lambda idx, a='r2', b='m2': float(np.sqrt(g[a][idx].sum() / (2 * g[b][idx].sum())))
        all_i = np.arange(n)
        e = {
            'n': n, 'wraps': int(g['wrap_e'].sum()),
            'chi': float(g['chi'].mean()), 'chi_err': float(g['chi'].std(ddof=1) / np.sqrt(n)),
            'xi2': xi(all_i), 'xi2_err': float(boot(lambda i: xi(i), n).std()),
            'xi2_nolargest': xi(all_i, 'r2x', 'm2x'), 'xi2_nolargest_err': float(boot(lambda i: xi(i, 'r2x', 'm2x'), n).std()),
            'smax': float(g['smax'].mean()), 'smax_err': float(g['smax'].std(ddof=1) / np.sqrt(n)),
            'Pmax': float(g['Pmax'].mean()), 'Pmax_err': float(g['Pmax'].std(ddof=1) / np.sqrt(n)),
            # bin b holds sizes 2^b <= s < 2^(b+1) sites; a cluster of j k-mers has s = jk sites, so n_s (clusters per
            # site of exactly s sites) is averaged over the allowed sizes in the bin, at their geometric mean ns_s
            'ns_bins': [[2.0 ** b, 2.0 ** (b + 1)] for b in range(H.shape[1])],
            'ns': [float(H[:, b].mean() / nsite / na) if na else 0.0 for b, (na, _) in enumerate(allowed)],
            'ns_s': [gm for _, gm in allowed],
            'ns_counts': H.sum(0).tolist(),
        }
        if prev is not None:
            L0, P0, s0 = prev
            e['Pmax_local_exponent'] = float(-np.log(e['Pmax'] / P0) / np.log(L / L0))
            e['smax_ratio'] = float(e['smax'] / s0)
        prev = (L, e['Pmax'], e['smax'])
        res['sizes'][str(L)] = e
        print(f"L={L:6d} n={n:3d} wraps={e['wraps']:3d}  chi={e['chi']:.4g}({e['chi_err']:.2g})  xi2={e['xi2']:.0f}({e['xi2_err']:.0f})  "
              f"xi2 w/o largest={e['xi2_nolargest']:.0f}({e['xi2_nolargest_err']:.0f})  smax={e['smax']:.3g}  Pmax={e['Pmax']:.4g}"
              + (f"  local exp={e['Pmax_local_exponent']:.2f}  smax ratio={e['smax_ratio']:.2f}" if 'smax_ratio' in e else ''))
    json.dump(res, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main()
