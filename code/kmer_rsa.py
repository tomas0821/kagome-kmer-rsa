"""Random sequential adsorption (RSA) of straight rigid k-mers on periodic 2D lattices, with
wrapping-percolation analysis (Newman-Ziff displacement union-find).

Lattices are embedded in an M x M periodic grid (u, v) with integer line directions:
  square      : all sites;            dirs (1,0),(0,1)
  triangular  : all sites;            dirs (1,0),(0,1),(-1,1)
  kagome      : drop u,v both even;   dirs (1,0) on v odd, (0,1) on u odd, (-1,1) on u+v odd
  lieb        : drop u,v both odd;    dirs (1,0) on v even, (0,1) on u even
A straight k-mer occupies k consecutive sites of one lattice line. Every line used is dense
(all its grid points are sites), so a k-mer never crosses a missing site.

Deposition: attempts at uniform random (site, direction, length) with length k2 chosen with
probability x (else k1).  Phase 1: n1factor * Nsite random attempts.  Phase 2: every still-
available (position, length) pair gets an exponential clock of rate w_len (1-x or x) and pairs
are tried in clock order; a pair placed when tried is exactly the continuous-time RSA, because
availability only decreases (first-firing argument).  The run ends at jamming.

Percolation (in deposition order): coverage at the first wrapping cluster (either direction),
and at jamming: wrap flags, largest cluster.  Counterfactual: on the same jammed state, each
empty site whose lattice neighbours are all occupied (a trapped vacancy, unfillable by any
k-mer with k >= 2) is declared conducting, and wrapping is re-tested.
"""
import numpy as np, numba as nb

LATS = {'square': 0, 'triangular': 1, 'kagome': 2, 'lieb': 3, 'checkerboard': 4}
DU = np.array([1, 0, -1, 1, 1], np.int64)
DV = np.array([0, 1, 1, 1, -1], np.int64)

@nb.njit(cache=True, inline='always')
def ndirs(lat):
    if lat == 4: return 5
    return 3 if (lat == 1 or lat == 2) else 2

@nb.njit(cache=True, inline='always')
def is_site(lat, u, v):
    if lat == 2:
        return not ((u % 2 == 0) and (v % 2 == 0))
    if lat == 3:
        return not ((u % 2 == 1) and (v % 2 == 1))
    return True

@nb.njit(cache=True, inline='always')
def on_line(lat, d, u, v):
    if lat == 0 or lat == 1:
        return True
    if lat == 2:
        if d == 0: return v % 2 == 1
        if d == 1: return u % 2 == 1
        return (u + v) % 2 == 1
    if lat == 4:  # checkerboard: rows, columns, (1,1) on u+v even, (1,-1) on u+v odd
        if d == 0 or d == 1: return True
        if d == 2: return False
        if d == 3: return (u + v) % 2 == 0
        return (u + v) % 2 == 1
    # lieb
    if d == 0: return v % 2 == 0
    return u % 2 == 0

@nb.njit(cache=True)
def fits(occ, M, lat, s, d, k):
    u = s % M; v = s // M
    if not is_site(lat, u, v) or not on_line(lat, d, u, v):
        return False
    for j in range(k):
        uu = (u + j * DU[d]) % M; vv = (v + j * DV[d]) % M
        if occ[vv * M + uu] >= 0:
            return False
    return True

@nb.njit(cache=True)
def place(occ, M, s, d, k, m):
    u = s % M; v = s // M
    for j in range(k):
        uu = (u + j * DU[d]) % M; vv = (v + j * DV[d]) % M
        occ[vv * M + uu] = m

@nb.njit(cache=True)
def find(parent, ou, ov, i, stack):
    # returns root; afterwards ou[i], ov[i] = pos(root) - pos(i); full path compression
    n = 0; r = i
    while parent[r] != r:
        stack[n] = r; n += 1; r = parent[r]
    # stack[0..n-1] = i ... child of root; accumulate from the top
    au = 0; av = 0
    for j in range(n - 1, -1, -1):
        x = stack[j]
        au += ou[x]; av += ov[x]
        ou[x] = au; ov[x] = av; parent[x] = r
    return r

@nb.njit(cache=True)
def union(parent, size, flag, ou, ov, a, b, du, dv, stack):
    # b = a + (du, dv) in unwrapped coordinates; returns 1 if a new wrap appeared
    ra = find(parent, ou, ov, a, stack); oau = ou[a] if a != ra else 0; oav = ov[a] if a != ra else 0
    rb = find(parent, ou, ov, b, stack); obu = ou[b] if b != rb else 0; obv = ov[b] if b != rb else 0
    if ra != rb:
        if size[ra] < size[rb]:
            parent[ra] = rb; ou[ra] = obu + du - oau; ov[ra] = obv + dv - oav
            size[rb] += size[ra]; old = flag[rb]; flag[rb] |= flag[ra]
            return 1 if (flag[rb] != old and old == 0) else 0
        else:
            parent[rb] = ra; ou[rb] = oau - du - obu; ov[rb] = oav - dv - obv
            size[ra] += size[rb]; old = flag[ra]; flag[ra] |= flag[rb]
            return 1 if (flag[ra] != old and old == 0) else 0
    wu = oau - du - obu; wv = oav - dv - obv
    if wu != 0 or wv != 0:
        old = flag[ra]
        if wu != 0: flag[ra] |= 1
        if wv != 0: flag[ra] |= 2
        return 1 if old == 0 else 0
    return 0

@nb.njit(cache=True)
def link_site(occ, parent, size, flag, ou, ov, M, lat, t, limit, stack, conducting):
    # union site t with all its lattice neighbours that are occupied by k-mer index <= limit
    # (or conducting); returns number of new wraps
    u = t % M; v = t // M; new = 0
    for d in range(ndirs(lat)):
        if not on_line(lat, d, u, v):
            continue
        for sg in (1, -1):
            uu = (u + sg * DU[d]) % M; vv = (v + sg * DV[d]) % M
            q = vv * M + uu
            ok = (occ[q] >= 0 and occ[q] <= limit) or conducting[q]
            if ok:
                new += union(parent, size, flag, ou, ov, t, q, sg * DU[d], sg * DV[d], stack)
    return new

@nb.njit(cache=True)
def sample_full(lat, M, k1, k2, x, a, seed, n1factor, do_cf):
    # a = probability that an attempt uses direction 0 (a < 0 -> isotropic)
    np.random.seed(seed)
    n = M * M; D = ndirs(lat)
    occ = -np.ones(n, np.int32)
    nsite = 0
    for s in range(n):
        if is_site(lat, s % M, s // M): nsite += 1
    kmin = min(k1, k2)
    maxm = nsite // kmin + 1
    st = np.empty(maxm, np.int64); dr = np.empty(maxm, np.int8); ln = np.empty(maxm, np.int16)
    m = 0
    wd = np.empty(D, np.float64)
    if a < 0.0:
        for d in range(D): wd[d] = 1.0 / D
    else:
        wd[0] = a
        for d in range(1, D): wd[d] = (1.0 - a) / (D - 1)
    n1 = int(n1factor * nsite)
    for it in range(n1):
        s = np.random.randint(n)
        r = np.random.random(); d = 0; acc = wd[0]
        while r >= acc and d < D - 1:
            d += 1; acc += wd[d]
        k = k2 if np.random.random() < x else k1
        if fits(occ, M, lat, s, d, k):
            place(occ, M, s, d, k, m); st[m] = s; dr[m] = d; ln[m] = k; m += 1
    # phase 2: candidates (pos, dir, length) with exponential clocks
    w1 = 1.0 - x; w2 = x
    nl = 1 if (k1 == k2 or x <= 0.0 or x >= 1.0) else 2
    cnt = 0
    for s in range(n):
        if occ[s] >= 0: continue
        for d in range(D):
            for li in range(nl):
                k = k1 if (nl == 2 and li == 0) else (k2 if x >= 1.0 else (k1 if nl == 1 else k2))
                if fits(occ, M, lat, s, d, k): cnt += 1
    cs = np.empty(cnt, np.int64); key = np.empty(cnt, np.float64); c = 0
    for s in range(n):
        if occ[s] >= 0: continue
        for d in range(D):
            for li in range(nl):
                k = k1 if (nl == 2 and li == 0) else (k2 if x >= 1.0 else (k1 if nl == 1 else k2))
                if fits(occ, M, lat, s, d, k):
                    cs[c] = (s * D + d) * 2 + (0 if k == k1 else 1)
                    w = ((w1 if k == k1 else w2) if nl == 2 else 1.0) * wd[d]
                    key[c] = -np.log(1.0 - np.random.random()) / w if w > 0 else np.inf
                    c += 1
    order = np.argsort(key)
    for j in range(cnt):
        if key[order[j]] == np.inf:
            break
        cc = cs[order[j]]; li = cc % 2; sd = cc // 2; s = sd // D; d = sd % D
        k = k1 if li == 0 else k2
        if fits(occ, M, lat, s, d, k):
            place(occ, M, s, d, k, m); st[m] = s; dr[m] = d; ln[m] = k; m += 1
    # percolation in deposition order
    parent = np.arange(n).astype(np.int32); size = np.ones(n, np.int32)
    flag = np.zeros(n, np.uint8); ou = np.zeros(n, np.int32); ov = np.zeros(n, np.int32)
    stack = np.empty(256, np.int64)
    conducting = np.zeros(n, np.bool_)
    covered = 0; first_e = -1.0; first_b = -1.0; anywrap = False
    nk2 = 0
    for mm in range(m):
        s = st[mm]; d = dr[mm]; k = ln[mm]
        if k == k2 and k1 != k2: nk2 += 1
        u = s % M; v = s // M
        for j in range(k):
            uu = (u + j * DU[d]) % M; vv = (v + j * DV[d]) % M
            t = vv * M + uu
            if link_site(occ, parent, size, flag, ou, ov, M, lat, t, mm, stack, conducting) > 0:
                anywrap = True
        covered += k
        if first_e < 0 and anywrap:
            first_e = covered / nsite
        if first_b < 0 and anywrap:
            r = find(parent, ou, ov, s, stack)
            if flag[r] == 3:
                first_b = covered / nsite
    theta = covered / nsite
    # jammed state statistics
    big = 0; wrap_e = 0; wrap_b = 0; wrap_u = 0; wrap_v = 0
    for i in range(n):
        if occ[i] >= 0 and parent[i] == i:
            if size[i] > big: big = size[i]
            f = flag[i]
            if f != 0: wrap_e = 1
            if f == 3: wrap_b = 1
            if f & 1: wrap_u = 1
            if f & 2: wrap_v = 1
    # counterfactuals on the jammed state (density-neutral efficiency test):
    # connectors are added one at a time in random order until a wrapping cluster appears.
    #  A: trapped vacancies (empty sites whose lattice neighbours are all occupied)
    #  B: uniformly random empty sites
    # q = added connectors / nsite at the first wrap (or -1 if no wrap even with all of them).
    cf_e = -1; cf_b = -1; cf_big = -1; ntrap = 0; qA = -1.0; qB = -1.0; cr_e = -1; cr_big = -1
    if do_cf:
        pa = parent.copy(); sz = size.copy(); fl = flag.copy(); u0 = ou.copy(); v0 = ov.copy()
        trap = np.empty(n, np.int64); empt = np.empty(n, np.int64); ne = 0
        for i in range(n):
            if occ[i] >= 0: continue
            u = i % M; v = i // M
            if not is_site(lat, u, v): continue
            empt[ne] = i; ne += 1
            allocc = True
            for d in range(D):
                if not on_line(lat, d, u, v): continue
                for sg in (1, -1):
                    q = ((v + sg * DV[d]) % M) * M + (u + sg * DU[d]) % M
                    if occ[q] < 0: allocc = False
            if allocc:
                trap[ntrap] = i; ntrap += 1
        tr = trap[:ntrap].copy(); np.random.shuffle(tr)
        em = empt[:ne].copy(); np.random.shuffle(em)
        wrapped = wrap_e == 1
        # A
        if wrapped:
            qA = 0.0
        else:
            for j in range(ntrap):
                conducting[tr[j]] = True
                if link_site(occ, parent, size, flag, ou, ov, M, lat, tr[j], m, stack, conducting) > 0:
                    qA = (j + 1) / nsite
                    break
        # finish A: all trapped vacancies conduct -> full-counterfactual statistics
        for j in range(ntrap):
            if not conducting[tr[j]]:
                conducting[tr[j]] = True
                link_site(occ, parent, size, flag, ou, ov, M, lat, tr[j], m, stack, conducting)
        cf_e = 0; cf_b = 0; cf_big = 0
        for i in range(n):
            if (occ[i] >= 0 or conducting[i]) and parent[i] == i:
                if size[i] > cf_big: cf_big = size[i]
                if flag[i] != 0: cf_e = 1
                if flag[i] == 3: cf_b = 1
        # B: restore jammed-state union-find, random empty sites
        for i in range(n):
            parent[i] = pa[i]; size[i] = sz[i]; flag[i] = fl[i]; ou[i] = u0[i]; ov[i] = v0[i]
            conducting[i] = False
        if wrapped:
            qB = 0.0
        else:
            for j in range(ne):
                conducting[em[j]] = True
                if link_site(occ, parent, size, flag, ou, ov, M, lat, em[j], m, stack, conducting) > 0:
                    qB = (j + 1) / nsite
                    break
        # density-matched full random control: exactly ntrap random empty sites
        for i in range(n):
            parent[i] = pa[i]; size[i] = sz[i]; flag[i] = fl[i]; ou[i] = u0[i]; ov[i] = v0[i]
            conducting[i] = False
        for j in range(ntrap):
            conducting[em[j]] = True
            link_site(occ, parent, size, flag, ou, ov, M, lat, em[j], m, stack, conducting)
        cr_e = 0; cr_big = 0
        for i in range(n):
            if (occ[i] >= 0 or conducting[i]) and parent[i] == i:
                if size[i] > cr_big: cr_big = size[i]
                if flag[i] != 0: cr_e = 1
    # orientation counts
    nd0 = 0; nd1 = 0; nd2 = 0
    for mm in range(m):
        if dr[mm] == 0: nd0 += 1
        elif dr[mm] == 1: nd1 += 1
        else: nd2 += 1
    out = np.empty(21, np.float64)
    out[0] = theta; out[1] = first_e; out[2] = first_b; out[3] = wrap_e; out[4] = wrap_b
    out[5] = wrap_u; out[6] = wrap_v; out[7] = big / nsite; out[8] = cf_e; out[9] = cf_b
    out[10] = cf_big / nsite if cf_big >= 0 else -1.0; out[11] = ntrap / nsite; out[12] = m
    out[13] = nk2 / m if m > 0 else 0.0; out[14] = nd0 / m; out[15] = nd1 / m; out[16] = nd2 / m
    out[17] = cr_e; out[18] = cr_big / nsite if cr_big >= 0 else -1.0
    out[19] = qA; out[20] = qB
    return out, occ, conducting

@nb.njit(cache=True)
def sample(lat, M, k1, k2, x, a, seed, n1factor, do_cf):
    out, occ, cond = sample_full(lat, M, k1, k2, x, a, seed, n1factor, do_cf)
    return out

COLS = ['theta_J', 'theta_wrap_e', 'theta_wrap_b', 'wrap_e', 'wrap_b', 'wrap_u', 'wrap_v', 'Pmax',
        'cf_wrap_e', 'cf_wrap_b', 'cf_Pmax', 'trap_frac', 'n_kmers', 'frac_k2', 'f_d0', 'f_d1', 'f_d2', 'rnd_wrap_e', 'rnd_Pmax', 'qA_trap', 'qB_rand']

# ---- density-neutral bond counterfactuals on a jammed configuration (no sites added) ----
@nb.njit(cache=True)
def extra_bond_wrap(occ, M, lat, mode):
    """Union-find over occupied sites with lattice (J1) bonds plus extra bonds.
    mode 0: J1 only; mode 1: + J2 'projection partners' (kagome second neighbours, distance sqrt3);
    mode 2: + J3-collinear (distance 2 along each line through the site, i.e. across one site).
    Returns (wrap_e, Pmax_fraction_of_sites)."""
    n = M * M
    parent = np.arange(n).astype(np.int32); size = np.ones(n, np.int32); flag = np.zeros(n, np.uint8)
    ou = np.zeros(n, np.int32); ov = np.zeros(n, np.int32); stack = np.empty(256, np.int64)
    D = ndirs(lat); nsite = 0
    J2u = np.array([-1, 1, 2, -2, 1, -1], np.int64); J2v = np.array([2, -2, -1, 1, 1, -1], np.int64)
    for s in range(n):
        u = s % M; v = s // M
        if not is_site(lat, u, v): continue
        nsite += 1
        if occ[s] < 0: continue
        for d in range(D):
            if not on_line(lat, d, u, v): continue
            q = ((v + DV[d]) % M) * M + (u + DU[d]) % M
            if occ[q] >= 0:
                union(parent, size, flag, ou, ov, s, q, DU[d], DV[d], stack)
            if mode == 2:
                q2 = ((v + 2 * DV[d]) % M) * M + (u + 2 * DU[d]) % M
                if occ[q2] >= 0:
                    union(parent, size, flag, ou, ov, s, q2, 2 * DU[d], 2 * DV[d], stack)
        if mode == 1:
            for j in range(6):
                uu = (u + J2u[j]) % M; vv = (v + J2v[j]) % M
                if not is_site(lat, uu, vv): continue
                q = vv * M + uu
                if occ[q] >= 0:
                    union(parent, size, flag, ou, ov, s, q, J2u[j], J2v[j], stack)
    big = 0; we = 0
    for i in range(n):
        if occ[i] >= 0 and parent[i] == i:
            if size[i] > big: big = size[i]
            if flag[i] != 0: we = 1
    return we, big / nsite

@nb.njit(cache=True)
def kmer_dir_of_site(occ, M, lat):
    """direction index of the k-mer occupying each site (-1 empty or monomer)."""
    n = M * M; D = ndirs(lat); out = -np.ones(n, np.int8)
    for s in range(n):
        m = occ[s]
        if m < 0: continue
        u = s % M; v = s // M
        for d in range(D):
            if not on_line(lat, d, u, v): continue
            q = ((v + DV[d]) % M) * M + (u + DU[d]) % M
            q2 = ((v - DV[d]) % M) * M + (u - DU[d]) % M
            if occ[q] == m or occ[q2] == m:
                out[s] = d
    return out

@nb.njit(cache=True)
def directed_bond_wrap(occ, M, lat, mode, keep=1.0, seed=0):
    """mode 3: lateral   - J1 + bonds s <-> s +- 2e along every line e through s that is NOT the k-mer's own line
                           (across the bridge site into the adjacent parallel line);
       mode 4: longitudinal - J1 + bonds s <-> s +- 2d along the k-mer's own line d (across a one-site gap).
       Each mode offers at most 2 extra bonds per occupied site. Returns (wrap_e, Pmax, extra_bonds_per_site)."""
    n = M * M
    np.random.seed(seed)
    dirs = kmer_dir_of_site(occ, M, lat)
    parent = np.arange(n).astype(np.int32); size = np.ones(n, np.int32); flag = np.zeros(n, np.uint8)
    ou = np.zeros(n, np.int32); ov = np.zeros(n, np.int32); stack = np.empty(256, np.int64)
    D = ndirs(lat); nsite = 0; nextra = 0
    for s in range(n):
        u = s % M; v = s // M
        if not is_site(lat, u, v): continue
        nsite += 1
        if occ[s] < 0: continue
        for d in range(D):
            if not on_line(lat, d, u, v): continue
            q = ((v + DV[d]) % M) * M + (u + DU[d]) % M
            if occ[q] >= 0:
                union(parent, size, flag, ou, ov, s, q, DU[d], DV[d], stack)
            use = (mode == 3 and d != dirs[s]) or (mode == 4 and d == dirs[s])
            if use and keep < 1.0:
                use = np.random.random() < keep
            if use:
                q2 = ((v + 2 * DV[d]) % M) * M + (u + 2 * DU[d]) % M
                if occ[q2] >= 0 and occ[q2] != occ[s]:
                    union(parent, size, flag, ou, ov, s, q2, 2 * DU[d], 2 * DV[d], stack); nextra += 1
    big = 0; we = 0
    for i in range(n):
        if occ[i] >= 0 and parent[i] == i:
            if size[i] > big: big = size[i]
            if flag[i] != 0: we = 1
    return we, big / nsite, nextra / nsite

@nb.njit(cache=True)
def cluster_stats(occ, M, lat):
    """Cluster sizes (in sites) of the occupied sites with lattice bonds. Returns (wrap flags of the largest-wrapping info:
    wrap_e, wrap_b, wrap_u, wrap_v), Pmax, chi' = sum_{s != largest} s^2 / nsite, and log2-binned histogram (32 bins) of
    cluster sizes (number of clusters per bin, largest excluded)."""
    n = M * M
    parent = np.arange(n).astype(np.int32); size = np.ones(n, np.int32); flag = np.zeros(n, np.uint8)
    ou = np.zeros(n, np.int32); ov = np.zeros(n, np.int32); stack = np.empty(256, np.int64)
    D = ndirs(lat); nsite = 0
    for s in range(n):
        u = s % M; v = s // M
        if not is_site(lat, u, v): continue
        nsite += 1
        if occ[s] < 0: continue
        for d in range(D):
            if not on_line(lat, d, u, v): continue
            q = ((v + DV[d]) % M) * M + (u + DU[d]) % M
            if occ[q] >= 0:
                union(parent, size, flag, ou, ov, s, q, DU[d], DV[d], stack)
    big = 0; ibig = -1; we = 0; wb = 0; wu = 0; wv = 0
    for i in range(n):
        if occ[i] >= 0 and parent[i] == i:
            if size[i] > big: big = size[i]; ibig = i
            f = flag[i]
            if f != 0: we = 1
            if f == 3: wb = 1
            if f & 1: wu = 1
            if f & 2: wv = 1
    hist = np.zeros(32, np.int64); chi = 0.0
    for i in range(n):
        if occ[i] >= 0 and parent[i] == i and i != ibig:
            s = size[i]; chi += s * s
            b = 0
            while (1 << (b + 1)) <= s: b += 1
            hist[b] += 1
    out = np.empty(6, np.float64)
    out[0] = we; out[1] = wb; out[2] = wu; out[3] = wv; out[4] = big / nsite; out[5] = chi / nsite
    return out, hist
