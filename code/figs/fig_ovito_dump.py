"""OVITO figures, step 1 (project venv, needs numba): rebuild the geometry of Figures 1, 2 and 4 exactly as
fig_schematic.py draws them (fig1, fig3 -> fig2_snapshots, fig2 -> fig4_constructions) and save it as JSON for
fig_ovito_render.py. Same lattices, cases, seeds, median-sample rule, windows and end trims; fig_schematic.py itself is
imported read-only and not changed. Axis limits are those matplotlib's autoscale gives the vector figures.
usage: python fig_ovito_dump.py OUT.json        (normally run through fig_ovito.sh)"""
import sys, os, csv, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fig_schematic as F          # brings K (kmer_rsa, read-only), xy, bonds, present, is_bond, kmer_clusters
S, K, xy, R3 = F.S, F.K, F.xy, F.R3

def lims(xs, ys, m=0.05):          # matplotlib's default autoscale margins
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    return [x0 - m * (x1 - x0), x1 + m * (x1 - x0), y0 - m * (y1 - y0), y1 + m * (y1 - y0)]

out = {'fig1': [], 'fig2': [], 'fig4': []}

# ---------------- Figure 1: the six lattices (cases as in F.fig1)
def line(u0, v0, du, dv, k): return [(u0 + j * du, v0 + j * dv) for j in range(k)]
def zig(u0, v0, k): return [(u0 + j, v0) for j in range(k)]
cases = [('square', 'square', 8, line(2, 3, 1, 0, 4), line(2, 4, 1, 0, 4)),
         ('triangular', 'triangular', 8, line(2, 3, 1, 0, 4), line(1, 4, 1, 0, 4)),
         ('checkerboard (diagonal family)', 'checkerboard', 8, line(2, 2, 1, 1, 4), line(4, 2, 1, 1, 4)),
         ('honeycomb, zigzag k-mers', 'honeycomb', 9, zig(2, 3, 4), zig(2, 4, 4)),
         ('kagome', 'kagome', 9, line(2, 3, 1, 0, 4), line(1, 5, 1, 0, 4)),
         ('Lieb', 'lieb', 9, line(2, 2, 1, 0, 4), line(2, 4, 1, 0, 4))]
for (title, lat, n, A, B), lab in zip(cases, 'abcdef'):
    bl = F.bonds(lat, n)
    segs = [[xy(lat, *a), xy(lat, *b)] for a, b in bl]
    pts = [xy(lat, u, v) for u in range(n) for v in range(n) if F.present(lat, u, v)]
    contacts = [[xy(lat, *a), xy(lat, *b)] for a in A for b in B if F.is_bond(lat, a, b, bl)]
    rods = [([xy(lat, *s) for s in A], S.SLOT[0]), ([xy(lat, *s) for s in B], S.SLOT[0])]
    notes = [f'bonds between the two k-mers: {len(contacts)}']
    if lat == 'checkerboard':
        C = line(2, 5, 1, -1, 4)
        assert all(K.on_line(K.LATS[lat], 3, u, v) for u, v in A + B) and all(K.on_line(K.LATS[lat], 4, u, v) for u, v in C)
        rods.insert(0, ([xy(lat, *q) for q in C], S.SLOT[1]))
        notes.append('a crossing rod (orange) touches both')
    allx = [p[0] for p in pts] + [p[0] for r, _ in rods for p in r] + [q[0] for sg in segs for q in sg]
    ally = [p[1] for p in pts] + [p[1] for r, _ in rods for p in r] + [q[1] for sg in segs for q in sg]
    out['fig1'].append(dict(title=f'({lab}) {title}', segs=segs, sites=pts, contacts=contacts,
                            rods=[[r, c] for r, c in rods], empties=[], notes=notes, lims=lims(allx, ally)))

# ---------------- Figure 1(g): what wrapping means (added 2026-12-19; OVITO version only). A hand-built, sparse (not
# jammed) set of trimers on a kagome torus with L = 12, drawn as the cell and its periodic images to either side. The
# blue cluster joins its own image one period along u, so it wraps; the grey one touches both sides of the cell but is
# finite. Both statements are checked below with a breadth-first search in unwrapped coordinates.
from collections import deque
LW = 12
def wsite(u, v): return not (u % 2 == 0 and v % 2 == 0)
def wonline(u, v, d): return {(1, 0): v % 2 == 1, (0, 1): u % 2 == 1, (1, -1): (u + v) % 2 == 1}[d]
def wrod(u, v, d, k=3):
    r = [(u + j * d[0], v + j * d[1]) for j in range(k)]
    assert all(wsite(a % LW, b % LW) for a, b in r) and wonline(u % LW, v % LW, d)
    return r
def wbond(u, v, du, dv):
    d = (du, dv) if (du, dv) in ((1, 0), (0, 1), (1, -1)) else (-du, -dv)
    a = (u, v) if (du, dv) == d else (u + du, v + dv)
    return wsite(u % LW, v % LW) and wsite((u + du) % LW, (v + dv) % LW) and wonline(a[0] % LW, a[1] % LW, d)
WBLUE = [wrod(0, 5, (1, 0)), wrod(3, 4, (1, -1)), wrod(5, 3, (0, 1)), wrod(6, 5, (1, 0)), wrod(9, 4, (1, -1)),
         wrod(11, 3, (0, 1))]
WGREY = [wrod(10, 11, (1, 0)), wrod(13, 10, (1, -1)), wrod(15, 9, (1, 0))]
wocc = {}
for i, r in enumerate(WBLUE + WGREY):
    for a, b in r:
        assert (a % LW, b % LW) not in wocc; wocc[(a % LW, b % LW)] = i
WNB = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]
wseen, wcl = set(), []
for s0 in wocc:
    if s0 in wseen: continue
    pos = {s0: s0}; q = deque([s0]); wseen.add(s0); wr = False; mem = set()
    while q:
        s = q.popleft(); mem.add(wocc[s]); P = pos[s]
        for du, dv in WNB:
            t = ((s[0] + du) % LW, (s[1] + dv) % LW)
            if t not in wocc or not wbond(P[0], P[1], du, dv): continue
            Pt = (P[0] + du, P[1] + dv)
            if t not in pos: pos[t] = Pt; wseen.add(t); q.append(t)
            elif pos[t] != Pt: wr = True
    wcl.append((sorted(mem), wr))
assert sorted(wcl) == [(list(range(6)), True), ([6, 7, 8], False)], wcl
R3h = R3 / 2
wl = [-5.0, 22.5, -0.5 * R3h - 0.35, (LW - 0.5) * R3h + 0.35]          # half a period of image on either side
wsegs, wpts = [], []
for u in range(-LW - 2, 2 * LW + 2):
    for v in range(-1, LW + 1):
        if not wsite(u, v): continue
        wpts.append(xy('kagome', u, v))
        for du, dv in ((1, 0), (0, 1), (1, -1)):
            if wbond(u, v, du, dv): wsegs.append([xy('kagome', u, v), xy('kagome', u + du, v + dv)])
inwin = lambda p: wl[0] - 1 <= p[0] <= wl[1] + 1 and wl[2] - 1 <= p[1] <= wl[3] + 1
wsegs = [sg for sg in wsegs if inwin(sg[0]) and inwin(sg[1])]; wpts = [p for p in wpts if inwin(p)]
wrods = [[[xy('kagome', a + sh, b) for a, b in r], col] for sh in (-LW, 0, LW)
         for rs, col in ((WBLUE, S.SLOT[0]), (WGREY, S.INK2)) for r in rs]
cell = [xy('kagome', u, v) for u, v in ((-0.5, -0.5), (LW - 0.5, -0.5), (LW - 0.5, LW - 0.5), (-0.5, LW - 0.5), (-0.5, -0.5))]
out['fig1'].append(dict(title='(g) wrapping on a kagome torus, L = 12: the cell (dashed) and its images',
                        segs=wsegs, sites=wpts, contacts=[], rods=wrods, empties=[], lims=wl, outline=cell,
                        fade=True, notes=['blue: joins its own image, so it wraps;   grey: touches both sides of the cell, '
                                          'but does not wrap']))

# ---------------- Figure 2: jammed snapshots (cases, seed scan and median rule as in F.fig3)
# Row 1 (kagome) as in F.fig3. Row 2 (Lieb k = 3, 4, 5; added 2026-12-19, OVITO version only) uses the same rule on the
# S2 Lieb samples at L = 256, in a 56 x 32 window, the width and aspect of the kagome panels.
prod = os.path.join(HERE, '..', '..', 'data', 'prod', 'S2')
fig2cases = [('kagome', 3, 128, 3101, 36, 36), ('kagome', 6, 256, 3106, 60, 60), ('kagome', 16, 512, 3116, 128, 128),
             ('lieb', 3, 256, 3203, 56, 32), ('lieb', 4, 256, 3204, 56, 32), ('lieb', 5, 256, 3205, 56, 32)]
for (lat, k, M, seed, Wu, Wv), lab in zip(fig2cases, 'abcdef'):
    L = K.LATS[lat]
    med = float(np.median([float(r['Pmax']) for r in csv.DictReader(open(os.path.join(prod, f'{lat}_k{k}_M{M}.csv')))]))
    best = None
    for sd in range(seed, seed + 30):
        o = K.sample_full(L, M, k, k, 0.0, -1.0, sd, 3.0, False)
        if best is None or abs(o[0][7] - med) < abs(best[0][7] - med): best = o
    res, occ, _ = best
    nk = int(res[12])
    roots = F.kmer_clusters(occ, M, L, nk)
    rid, cnt = np.unique(roots, return_counts=True)
    big = rid[np.argmax(cnt)]; csize = dict(zip(rid, cnt))
    sites = {}
    for s in range(M * M):
        m = occ[s]
        if m >= 0: sites.setdefault(m, []).append((s % M, s // M))
    rods = {0: [], 1: [], 2: []}                      # largest cluster / isolated / other clusters
    for m, c in sites.items():
        us = [a for a, _ in c]; vs = [b for _, b in c]
        if max(us) - min(us) > k or max(vs) - min(vs) > k: continue      # wraps around the torus
        if min(us) >= Wu or min(vs) >= Wv or max(us) >= Wu or max(vs) >= Wv: continue
        p = [xy(lat, a, b) for a, b in c]
        a0 = np.array(min(p, key=lambda q: (q[0], q[1]))); a1 = np.array(max(p, key=lambda q: (q[0], q[1])))
        e = (a1 - a0) / max(np.linalg.norm(a1 - a0), 1e-9) * 0.22
        cls = 0 if roots[m] == big else (1 if csize[roots[m]] == 1 else 2)
        rods[cls].append([list(a0 + e), list(a1 - e)])
    lm = [-1, Wu + Wu / 2 + 1, -1, Wu * R3 / 2 + 1] if lat == 'kagome' else [-1, Wu, -1, Wv]
    name = 'kagome' if lat == 'kagome' else 'Lieb'
    out['fig2'].append(dict(title=f'({lab}) {name}, k = {k}, L = {M}\nlargest cluster {res[7]:.2g}; wraps: {"yes" if res[3] else "no"}',
                            k=k, rods={str(c): v for c, v in rods.items()}, lims=lm))
    print(f'fig2 {lat} k={k} L={M}: {sum(len(v) for v in rods.values())} rods in window, largest cluster {res[7]:.3g}', flush=True)

# ---------------- Figure 4: periodic constructions (cases as in F.fig2, drawn by F.draw_construction)
import constructions as C
cases = [('kagome, k = 2: hexagon rings', 'kagome', C.kagome_rings(24), 2, 13),
         ('kagome, k = 3: pinwheels', 'kagome', C.kagome_pinwheels(18), 3, 13),
         ('kagome, k = 4: staggered rows', 'kagome', C.kagome_bricks(20, 4), 4, 15),
         ('Lieb, k = 3: rows with single gaps', 'lieb', C.lieb_odd(16, 3), 3, 11)]
for (t, latname, triple, k, window), lab in zip(cases, 'abcd'):
    lat, labv, kmers = triple
    geo = 'kagome' if latname == 'kagome' else 'lieb'
    segs = []
    for i, (x, y) in enumerate(lat.sites):
        if x >= window or y >= window: continue
        for j, dx, dy in lat.nb[i]:
            if dx < 0 or (dx == 0 and dy < 0): continue
            x2, y2 = lat.sites[j]
            if x2 != x + dx or y2 != y + dy or x2 >= window or y2 >= window: continue
            segs.append([xy(geo, x, y), xy(geo, x2, y2)])
    emp = [xy(geo, x, y) for i, (x, y) in enumerate(lat.sites) if labv[i] < 0 and x < window and y < window]
    dirs = sorted({tuple(d) for d, _ in kmers})
    rods = []
    for d, sites in kmers:
        c = [lat.sites[s] for s in sites]
        if any(abs(c[j + 1][0] - c[j][0]) > 1 or abs(c[j + 1][1] - c[j][1]) > 1 for j in range(len(c) - 1)): continue
        if any(x >= window or y >= window for x, y in c): continue
        rods.append([[xy(geo, x, y) for x, y in c], S.SLOT[dirs.index(tuple(d))]])
    # add_collection(autolim=True) puts the bonds in the data limits too, as do the scatter/plot artists
    allx = [p[0] for p in emp] + [p[0] for r, _ in rods for p in r] + [q[0] for sg in segs for q in sg]
    ally = [p[1] for p in emp] + [p[1] for r, _ in rods for p in r] + [q[1] for sg in segs for q in sg]
    out['fig4'].append(dict(title=f'({lab}) {t}', segs=segs, sites=[], contacts=[], rods=rods, empties=emp,
                            notes=[], lims=lims(allx, ally)))

os.makedirs(os.path.dirname(os.path.abspath(sys.argv[1])), exist_ok=True)
json.dump(out, open(sys.argv[1], 'w'))
print('geometry written to', sys.argv[1])
