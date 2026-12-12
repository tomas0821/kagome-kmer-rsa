"""Figures 1, 2 and 4 (no production data needed); the file names follow the compiled order:
 F1  the six lattices with one line family and a pair of parallel k-mers on adjacent lines; lattice bonds joining the
     pair (lateral contacts) highlighted and counted.
 F4  exact jammed configurations without a percolating cluster (kagome k = 2, 3, 4; Lieb k = 3).
 F2  jammed RSA states on kagome (k = 3, 6, 16), k-mers coloured by cluster: largest cluster / isolated k-mers / rest.
usage: python fig_schematic.py OUTDIR"""
import sys, os, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', 'theory'))
import style as S
import kmer_rsa as K
S.apply()
R3 = math.sqrt(3.0)

# ---------------------------------------------------------------- geometry
def xy(lat, u, v):
    if lat in ('kagome', 'triangular'): return u + 0.5 * v, 0.5 * R3 * v
    if lat == 'honeycomb': return u * 0.5 * R3, 1.5 * v + (0.25 if (u + v) % 2 == 0 else -0.25)
    return float(u), float(v)

def present(lat, u, v):
    if lat in K.LATS: return K.is_site(K.LATS[lat], u, v)
    return True

def bonds(lat, n):
    out = []
    for u in range(n):
        for v in range(n):
            if not present(lat, u, v): continue
            if lat == 'honeycomb':
                nb = [(1, 0)] + ([(0, 1)] if (u + v) % 2 == 0 else [])
            else:
                L = K.LATS[lat]; nb = [(int(K.DU[d]), int(K.DV[d])) for d in range(K.ndirs(L)) if K.on_line(L, d, u, v)]
            for du, dv in nb:
                uu, vv = u + du, v + dv
                if 0 <= uu < n and 0 <= vv < n and present(lat, uu, vv):
                    out.append(((u, v), (uu, vv)))
    return out

def is_bond(lat, a, b, blist):
    return (a, b) in blist or (b, a) in blist

# ---------------------------------------------------------------- F1
def fig1(outdir):
    # name, lattice, patch size, family direction step, kmer A sites, kmer B sites
    def line(u0, v0, du, dv, k): return [(u0 + j * du, v0 + j * dv) for j in range(k)]
    def zig(u0, v0, k): return [(u0 + j, v0) for j in range(k)]
    cases = [
        ('square', 'square', 8, line(2, 3, 1, 0, 4), line(2, 4, 1, 0, 4)),
        ('triangular', 'triangular', 8, line(2, 3, 1, 0, 4), line(1, 4, 1, 0, 4)),
        ('checkerboard (diagonal family)', 'checkerboard', 8, line(2, 2, 1, 1, 4), line(4, 2, 1, 1, 4)),
        ('honeycomb, zigzag k-mers', 'honeycomb', 9, zig(2, 3, 4), zig(2, 4, 4)),
        ('kagome', 'kagome', 9, line(2, 3, 1, 0, 4), line(1, 5, 1, 0, 4)),
        ('Lieb', 'lieb', 9, line(2, 2, 1, 0, 4), line(2, 4, 1, 0, 4)),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(6.6, 4.6))
    for ax, (title, lat, n, A, B), lab in zip(axs.flat, cases, 'abcdef'):
        bl = bonds(lat, n)
        segs = [(xy(lat, *a), xy(lat, *b)) for a, b in bl]
        ax.add_collection(LineCollection(segs, colors=S.LIGHT, linewidths=0.8, zorder=1))
        pts = np.array([xy(lat, u, v) for u in range(n) for v in range(n) if present(lat, u, v)])
        ax.scatter(pts[:, 0], pts[:, 1], s=4, c=S.GRAY, zorder=2, linewidths=0)
        nlat = 0
        for a in A:
            for b in B:
                if is_bond(lat, a, b, bl):
                    nlat += 1
                    (x1, y1), (x2, y2) = xy(lat, *a), xy(lat, *b)
                    ax.plot([x1, x2], [y1, y2], color=S.SLOT[7], lw=2.2, zorder=3, solid_capstyle='round')
        if lat == 'checkerboard':
            # (1,1) lines run through u+v even; a rod of the (1,-1) family (u+v odd) crosses both rods at interior points
            C = line(2, 5, 1, -1, 4)
            assert all(K.on_line(K.LATS[lat], 3, u, v) for u, v in A + B) and all(K.on_line(K.LATS[lat], 4, u, v) for u, v in C)
            c = np.array([xy(lat, *q) for q in C])
            ax.plot(c[:, 0], c[:, 1], color=S.SLOT[1], lw=3.2, zorder=4, solid_capstyle='round')
            ax.scatter(c[:, 0], c[:, 1], s=16, c=S.SLOT[1], zorder=5, edgecolors='white', linewidths=0.6)
            ax.text(0.5, -0.115, 'a crossing rod (orange) touches both', transform=ax.transAxes, ha='center', va='top',
                    fontsize=7.2, color=S.INK2)
        for km, col in ((A, S.SLOT[0]), (B, S.SLOT[0])):
            c = np.array([xy(lat, *s) for s in km])
            ax.plot(c[:, 0], c[:, 1], color=col, lw=3.2, zorder=4, solid_capstyle='round', solid_joinstyle='round')
            ax.scatter(c[:, 0], c[:, 1], s=16, c=col, zorder=5, edgecolors='white', linewidths=0.6)
        ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(f'({lab}) {title}', fontsize=8, color=S.INK, loc='left')
        ax.text(0.5, -0.04, f'bonds between the two k-mers: {nlat}', transform=ax.transAxes, ha='center',
                va='top', fontsize=7.2, color=S.INK2)
    fig.subplots_adjust(wspace=0.08, hspace=0.32)
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(outdir, f'fig1_lattices.{ext}'))
    plt.close(fig)

# ---------------------------------------------------------------- F2
def draw_construction(ax, latname, triple, k, window):
    lat, lab, kmers = triple
    L = lat.L; geo = 'kagome' if latname == 'kagome' else 'lieb'
    # lattice bonds (in window, no wrap)
    segs = []
    for i, (x, y) in enumerate(lat.sites):
        if x >= window or y >= window: continue
        for j, dx, dy in lat.nb[i]:
            if dx < 0 or (dx == 0 and dy < 0): continue
            x2, y2 = lat.sites[j]
            if x2 != x + dx or y2 != y + dy or x2 >= window or y2 >= window: continue
            segs.append((xy(geo, x, y), xy(geo, x2, y2)))
    ax.add_collection(LineCollection(segs, colors=S.LIGHT, linewidths=0.7, zorder=1))
    emp = np.array([xy(geo, x, y) for i, (x, y) in enumerate(lat.sites) if lab[i] < 0 and x < window and y < window])
    if len(emp): ax.scatter(emp[:, 0], emp[:, 1], s=9, facecolors='white', edgecolors=S.INK2, linewidths=0.6, zorder=3)
    dirs = sorted({tuple(d) for d, _ in kmers})
    for d, sites in kmers:
        c = [lat.sites[s] for s in sites]
        if any(abs(c[j + 1][0] - c[j][0]) > 1 or abs(c[j + 1][1] - c[j][1]) > 1 for j in range(len(c) - 1)): continue
        if any(x >= window or y >= window for x, y in c): continue
        p = np.array([xy(geo, x, y) for x, y in c])
        col = S.SLOT[dirs.index(tuple(d))]
        ax.plot(p[:, 0], p[:, 1], color=col, lw=3.0, solid_capstyle='round', zorder=4)
        ax.scatter(p[:, 0], p[:, 1], s=7, c=col, zorder=5, linewidths=0)
    ax.set_aspect('equal'); ax.axis('off')

def fig2(outdir):
    import constructions as C
    cases = [('kagome, k = 2: hexagon rings', 'kagome', C.kagome_rings(24), 2, 13),
             ('kagome, k = 3: pinwheels', 'kagome', C.kagome_pinwheels(18), 3, 13),
             ('kagome, k = 4: staggered rows', 'kagome', C.kagome_bricks(20, 4), 4, 15),
             ('Lieb, k = 3: rows with single gaps', 'lieb', C.lieb_odd(16, 3), 3, 11)]
    fig, axs = plt.subplots(2, 2, figsize=(6.0, 5.0))
    for ax, (t, latname, tr, k, w), lab in zip(axs.flat, cases, 'abcd'):
        draw_construction(ax, latname, tr, k, w)
        ax.set_title(f'({lab}) {t}', fontsize=7.6, loc='left')
    fig.subplots_adjust(wspace=0.08, hspace=0.18)
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(outdir, f'fig4_constructions.{ext}'))
    plt.close(fig)

# ---------------------------------------------------------------- F3
def kmer_clusters(occ, M, L, nk):
    parent = list(range(nk))
    def f(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for s in range(M * M):
        m = occ[s]
        if m < 0: continue
        u, v = s % M, s // M
        for d in range(K.ndirs(L)):
            if not K.on_line(L, d, u, v): continue
            q = ((v + K.DV[d]) % M) * M + (u + K.DU[d]) % M
            if occ[q] >= 0 and occ[q] != m:
                a, b = f(m), f(occ[q])
                if a != b: parent[a] = b
    roots = np.array([f(i) for i in range(nk)])
    return roots

def fig3(outdir):
    L = K.LATS['kagome']
    cases = [(3, 128, 3101, 36), (6, 256, 3106, 60), (16, 512, 3116, 128)]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.55))
    import csv
    prod = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'prod', 'S2')
    for ax, (k, M, seed, W), lab in zip(axs, cases, 'abc'):
        # a typical sample: of 30 seeds, the one whose largest cluster is closest to the median of the production runs
        med = float(np.median([float(r['Pmax']) for r in csv.DictReader(open(os.path.join(prod, f'kagome_k{k}_M{M}.csv')))]))
        best = None
        for sd in range(seed, seed + 30):
            o = K.sample_full(L, M, k, k, 0.0, -1.0, sd, 3.0, False)
            if best is None or abs(o[0][7] - med) < abs(best[0][7] - med): best = o
        out, occ, _ = best
        nk = int(out[12])
        roots = kmer_clusters(occ, M, L, nk)
        rid, cnt = np.unique(roots, return_counts=True)
        big = rid[np.argmax(cnt)]; csize = dict(zip(rid, cnt))
        sites = {}
        for s in range(M * M):
            m = occ[s]
            if m >= 0: sites.setdefault(m, []).append((s % M, s // M))
        segs = {0: [], 1: [], 2: []}
        for m, c in sites.items():
            us = [a for a, _ in c]; vs = [b for _, b in c]
            if max(us) - min(us) > k or max(vs) - min(vs) > k: continue  # wraps around the torus
            if min(us) >= W or min(vs) >= W: continue
            if max(us) >= W or max(vs) >= W: continue
            c.sort(key=lambda t: (t[0] - t[1] * 0.001, t[1]))
            p = [xy('kagome', a, b) for a, b in c]
            a0 = np.array(min(p, key=lambda q: (q[0], q[1]))); a1 = np.array(max(p, key=lambda q: (q[0], q[1])))
            e = (a1 - a0) / max(np.linalg.norm(a1 - a0), 1e-9) * 0.22
            ends = (tuple(a0 - e + 2 * e), tuple(a1 + e - 2 * e))
            cls = 0 if roots[m] == big else (1 if csize[roots[m]] == 1 else 2)
            segs[cls].append(ends)
        lw = {3: 1.5, 6: 1.1, 16: 0.7}[k]
        ax.add_collection(LineCollection(segs[1], colors=S.GRAY, linewidths=lw, capstyle='butt', zorder=2))
        ax.add_collection(LineCollection(segs[2], colors=S.INK2, linewidths=lw, capstyle='butt', zorder=2))
        ax.add_collection(LineCollection(segs[0], colors=S.SLOT[0], linewidths=lw, capstyle='butt', zorder=3))
        ax.set_xlim(-1, W + W / 2 + 1); ax.set_ylim(-1, W * R3 / 2 + 1)
        ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(f'({lab}) k = {k}, L = {M}\nlargest cluster {out[7]:.2g}; wraps: {"yes" if out[3] else "no"}', fontsize=7.4, loc='left')
    from matplotlib.lines import Line2D
    h = [Line2D([0], [0], color=S.SLOT[0], lw=2), Line2D([0], [0], color=S.INK2, lw=2), Line2D([0], [0], color=S.GRAY, lw=2)]
    fig.legend(h, ['largest cluster', 'other clusters', 'isolated k-mers'], loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(wspace=0.05, bottom=0.12)
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(outdir, f'fig2_snapshots.{ext}'))
    plt.close(fig)

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', '..', 'figures')
    os.makedirs(out, exist_ok=True)
    fig1(out); fig2(out); fig3(out)
    print('figures written to', out)
