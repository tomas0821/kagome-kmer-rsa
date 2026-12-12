"""Counterfactual connectivity on a jammed configuration, v2 (fixes from the feasibility kill panel, 2026-12-11):
- extra bonds join occupied sites s and t = s + 2e along a lattice line e THROUGH AN EMPTY middle site s + e;
- each unordered pair is considered once (from the endpoint with the + orientation), both orientations covered;
- pair class by the two k-mers' directions relative to e:
    lateral      : neither k-mer lies along e (side-by-side k-mers on parallel lines, joined across a bridge site)
    longitudinal : both k-mers lie along e (collinear k-mers across a one-site gap)
    mixed        : exactly one lies along e (a k-mer end facing a crossing k-mer across one empty site)
- cross-wrapping: a cluster wraps in two independent directions (winding vectors not parallel) -> R_cross.
"""
import numpy as np, numba as nb
import kmer_rsa as K

@nb.njit(cache=True)
def find2(parent, ou, ov, i, stack):
    return K.find(parent, ou, ov, i, stack)

@nb.njit(cache=True)
def union_w(parent, size, has, wu1, wv1, cross, ou, ov, a, b, du, dv, stack):
    ra = K.find(parent, ou, ov, a, stack); oau = ou[a] if a != ra else 0; oav = ov[a] if a != ra else 0
    rb = K.find(parent, ou, ov, b, stack); obu = ou[b] if b != rb else 0; obv = ov[b] if b != rb else 0
    if ra != rb:
        if size[ra] < size[rb]:
            ra, rb = rb, ra; oau, obu = obu, oau; oav, obv = obv, oav; du = -du; dv = -dv
        parent[rb] = ra; ou[rb] = oau - du - obu; ov[rb] = oav - dv - obv; size[ra] += size[rb]
        # merge winding info
        if has[rb]:
            if not has[ra]:
                has[ra] = True; wu1[ra] = wu1[rb]; wv1[ra] = wv1[rb]
            elif wu1[ra] * wv1[rb] - wv1[ra] * wu1[rb] != 0:
                cross[ra] = True
        if cross[rb]: cross[ra] = True
        return
    wu = oau - du - obu; wv = oav - dv - obv
    if wu != 0 or wv != 0:
        if not has[ra]:
            has[ra] = True; wu1[ra] = wu; wv1[ra] = wv
        elif wu1[ra] * wv - wv1[ra] * wu != 0:
            cross[ra] = True

@nb.njit(cache=True)
def connectivity(occ, M, lat, use_lat, use_lon, use_mix, keep, seed):
    """Union-find over occupied sites with lattice bonds plus the selected classes of extra bonds (each kept with
    probability `keep`). Returns out[0..6] = wrap_e, wrap_cross, Pmax, n_lateral/nsite, n_longit/nsite, n_mixed/nsite,
    n_added/nsite (pairs available per class are counted whether or not used)."""
    np.random.seed(seed)
    n = M * M
    dirs = K.kmer_dir_of_site(occ, M, lat)
    parent = np.arange(n).astype(np.int32); size = np.ones(n, np.int32)
    has = np.zeros(n, np.bool_); cross = np.zeros(n, np.bool_)
    wu1 = np.zeros(n, np.int32); wv1 = np.zeros(n, np.int32)
    ou = np.zeros(n, np.int32); ov = np.zeros(n, np.int32); stack = np.empty(256, np.int64)
    D = K.ndirs(lat); nsite = 0; nl = 0; ng = 0; nm = 0; nadd = 0
    for s in range(n):
        u = s % M; v = s // M
        if not K.is_site(lat, u, v): continue
        nsite += 1
        if occ[s] < 0: continue
        for d in range(D):
            if not K.on_line(lat, d, u, v): continue
            q = ((v + K.DV[d]) % M) * M + (u + K.DU[d]) % M
            if occ[q] >= 0:
                union_w(parent, size, has, wu1, wv1, cross, ou, ov, s, q, K.DU[d], K.DV[d], stack)
            else:
                t = ((v + 2 * K.DV[d]) % M) * M + (u + 2 * K.DU[d]) % M
                if occ[t] >= 0 and occ[t] != occ[s]:
                    a1 = dirs[s] == d; a2 = dirs[t] == d
                    if (not a1) and (not a2):
                        cls = 0; nl += 1
                    elif a1 and a2:
                        cls = 1; ng += 1
                    else:
                        cls = 2; nm += 1
                    use = (cls == 0 and use_lat) or (cls == 1 and use_lon) or (cls == 2 and use_mix)
                    if use and keep < 1.0:
                        use = np.random.random() < keep
                    if use:
                        union_w(parent, size, has, wu1, wv1, cross, ou, ov, s, t, 2 * K.DU[d], 2 * K.DV[d], stack)
                        nadd += 1
    big = 0; we = 0; wc = 0
    for i in range(n):
        if occ[i] >= 0 and parent[i] == i:
            if size[i] > big: big = size[i]
            if has[i]: we = 1
            if cross[i]: wc = 1
    out = np.empty(7, np.float64)
    out[0] = we; out[1] = wc; out[2] = big / nsite; out[3] = nl / nsite; out[4] = ng / nsite; out[5] = nm / nsite
    out[6] = nadd / nsite
    return out
