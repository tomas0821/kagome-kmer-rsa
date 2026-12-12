"""Explicit jammed, non-percolating configurations of straight k-mers (kagome, Lieb); verify on periodic tori.
Kagome coords: triangular grid (x,y), dirs (1,0),(0,1),(-1,1), sites with x,y both even removed.
Lieb coords: square grid, sites with x,y both odd removed.
"""
import sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from lat import Lat, is_jammed, clusters

def put(lat, lab, kmers, start, d, k):
    L = lat.L; x, y = start; sites = []
    for t in range(k):
        s = lat.idx[((x + t * d[0]) % L, (y + t * d[1]) % L)]
        sites.append(s)
    # straightness + bonds: consecutive sites must be lattice neighbours along d
    for a, b in zip(sites, sites[1:]):
        assert any(j == b and (dx, dy) == d for j, dx, dy in lat.nb[a]), ('not a bond', start, d)
    for s in sites:
        assert lab[s] < 0, ('overlap', start, d)
        lab[s] = len(kmers)
    kmers.append((d, sites))

def report(name, lat, lab, kmers, k):
    jam = is_jammed(lat, lab, k)
    mx, wr, sizes = clusters(lat, lab)
    cov = sum(1 for v in lab if v >= 0) / len(lat.sites)
    print(f"{name:34s} L={lat.L:3d} k={k:2d} N={len(lat.sites):5d} kmers={len(kmers):4d} cov={cov:.4f} "
          f"jammed={jam} wraps={wr} maxcluster={mx} distinct_sizes={sorted(set(sizes))}")
    return jam, wr

def kagome_rings(L):            # k = 2
    lat = Lat('kagome', L); lab = [-1] * len(lat.sites); km = []
    ring = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]
    for i in range(L // 2):
        for j in range(L // 2):
            if (i - j) % 3: continue
            r = [(2 * i + a, 2 * j + b) for a, b in ring]
            for p in [(0, 1), (2, 3), (4, 5)]:
                a, b = r[p[0]], r[p[1]]
                put(lat, lab, km, a, (b[0] - a[0], b[1] - a[1]), 2)
    return lat, lab, km

def kagome_bricks(L, k, shift=1):   # k >= 4: dense rows y odd, k-mers + single gaps, gap offset advances by `shift` per dense row
    lat = Lat('kagome', L); lab = [-1] * len(lat.sites); km = []
    P = k + 1
    for r, y in enumerate(range(1, L, 2)):
        g = (shift * r) % P
        for st in range(g + 1, g + 1 + L, P):
            put(lat, lab, km, (st % L, y), (1, 0), k)
    return lat, lab, km

def kagome_pinwheels(L):        # k = 3: 6-periodic; per 6x6 cell an 'up' pinwheel around hexagon (0,4) and a 'down'
    assert L % 6 == 0           # pinwheel around hexagon (2,6); each = hexagon ring + 3 alternate tips = 3 trimers
    lat = Lat('kagome', L); lab = [-1] * len(lat.sites); km = []
    for a in range(0, L, 6):
        for b in range(0, L, 6):
            hx, hy = a + 0, b + 4                                   # up pinwheel
            put(lat, lab, km, (hx, hy - 1), (1, 0), 3)               # U: (hx..hx+2, hy-1)
            put(lat, lab, km, (hx - 1, hy - 1), (0, 1), 3)           # V: (hx-1, hy-1..hy+1)
            put(lat, lab, km, (hx + 1, hy), (-1, 1), 3)              # D: (hx+1,hy),(hx,hy+1),(hx-1,hy+2)
            hx, hy = a + 2, b + 6                                   # down pinwheel
            put(lat, lab, km, (hx - 2, hy + 1), (1, 0), 3)           # U: (hx-2..hx, hy+1)
            put(lat, lab, km, (hx + 1, hy - 1), (0, 1), 3)           # V: (hx+1, hy-1..hy+1)
            put(lat, lab, km, (hx + 1, hy - 2), (-1, 1), 3)          # D: (hx+1,hy-2),(hx,hy-1),(hx-1,hy)
    return lat, lab, km

def lieb_rings(L):              # k = 2: 8-site rings around plaquettes (2i,2j), i,j even
    lat = Lat('lieb', L); lab = [-1] * len(lat.sites); km = []
    for i in range(0, L // 2, 2):
        for j in range(0, L // 2, 2):
            x, y = 2 * i, 2 * j
            put(lat, lab, km, (x, y), (1, 0), 2)
            put(lat, lab, km, (x + 2, y), (0, 1), 2)
            # top edge: (x+1,y+2),(x+2,y+2) as a +x dimer starting at x+1
            put(lat, lab, km, (x + 1, y + 2), (1, 0), 2)
            # left edge: (x,y+1),(x,y+2) as a +y dimer starting at y+1
            put(lat, lab, km, (x, y + 1), (0, 1), 2)
    return lat, lab, km

def lieb_odd(L, k):             # odd k: rows y even, C...C k-mers separated by one empty edge-centre (x odd)
    lat = Lat('lieb', L); lab = [-1] * len(lat.sites); km = []
    for y in range(0, L, 2):
        for st in range(2, 2 + L, k + 1):
            put(lat, lab, km, (st % L, y), (1, 0), k)
    return lat, lab, km

def lieb_even(L, k):            # even k >= 4: rows alternate E-gap / C-gap, rows shifted by 2
    lat = Lat('lieb', L); lab = [-1] * len(lat.sites); km = []
    P = 2 * (k + 1)
    for r, y in enumerate(range(0, L, 2)):
        o = 2 * r
        for base in range(o, o + L, P):
            put(lat, lab, km, ((base + 2) % L, y), (1, 0), k)          # gap at base+1 (E), k-mer base+2..base+k+1
            put(lat, lab, km, ((base + k + 3) % L, y), (1, 0), k)      # gap at base+k+2 (C), k-mer ..base+2k+2
    return lat, lab, km

if __name__ == '__main__':
    print("== kagome ==")
    for L in (12, 24):
        report('kagome k=2 hexagon rings', *kagome_rings(L), 2)
    for L in (6, 12, 36):
        report('kagome k=3 pinwheels (hand-built)', *kagome_pinwheels(L), 3)
    for k in range(3, 11):
        L = 2 * (k + 1) * (2 if k < 6 else 1)
        report(f'kagome k={k} staggered bricks', *kagome_bricks(L, k), k)
    print("== Lieb ==")
    for L in (8, 16):
        report('lieb k=2 plaquette rings', *lieb_rings(L), 2)
    for k in (3, 5, 7, 9):
        report(f'lieb k={k} C..C bricks, E gaps', *lieb_odd(4 * (k + 1), k), k)
    for k in (4, 6, 8):
        report(f'lieb k={k} alternating E/C gaps', *lieb_even(2 * (k + 1) * 2, k), k)
    # control: same Lieb odd-k bricks used with even k are invalid; same kagome bricks at k=3 are not jammed (shown above)
