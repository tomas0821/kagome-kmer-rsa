"""Tiny generic toolkit for straight k-mers on periodic 2D lattices embedded in Z^2 (stdlib only).
A lattice = (present(x,y), dirs, bond(x,y,d)). Torus L x L. Lines are straight runs along d with consecutive bonds.
Used by the theory agent (round 1) to verify constructions and measure contact statistics. Single thread, seconds.
"""
import random
from collections import deque

def make(name):
    if name == 'kagome':      # triangular grid minus (even, even); dense lines are fully bonded
        pres = lambda x, y: not (x % 2 == 0 and y % 2 == 0)
        dirs = [(1, 0), (0, 1), (-1, 1)]
        bond = lambda x, y, d, L: pres(x, y) and pres((x + d[0]) % L, (y + d[1]) % L)
    elif name == 'triangular':
        pres = lambda x, y: True
        dirs = [(1, 0), (0, 1), (-1, 1)]
        bond = lambda x, y, d, L: True
    elif name == 'square':
        pres = lambda x, y: True
        dirs = [(1, 0), (0, 1)]
        bond = lambda x, y, d, L: True
    elif name == 'lieb':      # square grid minus (odd, odd)
        pres = lambda x, y: not (x % 2 == 1 and y % 2 == 1)
        dirs = [(1, 0), (0, 1)]
        bond = lambda x, y, d, L: pres(x, y) and pres((x + d[0]) % L, (y + d[1]) % L)
    elif name == 'checkerboard':  # square grid + both diagonals in plaquettes with x+y even (lower-left corner)
        pres = lambda x, y: True
        dirs = [(1, 0), (0, 1), (1, 1), (1, -1)]
        def bond(x, y, d, L):
            if d == (1, 1):  return (x + y) % 2 == 0
            if d == (1, -1): return (x + y) % 2 == 1     # plaquette (x, y-1) has parity x+y-1
            return True
    else:
        raise ValueError(name)
    return pres, dirs, bond

class Lat:
    def __init__(self, name, L, extra_bonds=None):
        self.name, self.L = name, L
        pres, dirs, bond = make(name)
        self.sites = [(x, y) for x in range(L) for y in range(L) if pres(x, y)]
        self.idx = {s: i for i, s in enumerate(self.sites)}
        self.dirs = dirs
        N = len(self.sites)
        self.nb = [[] for _ in range(N)]          # (j, dx, dy) unwrapped displacement
        self.lines = []                           # list of (dir index, cyclic list of site idx), fully bonded cycles
        for di, d in enumerate(dirs):
            for i, (x, y) in enumerate(self.sites):
                if bond(x, y, d, L):
                    j = self.idx[((x + d[0]) % L, (y + d[1]) % L)]
                    self.nb[i].append((j, d[0], d[1])); self.nb[j].append((i, -d[0], -d[1]))
            seen = set()
            for i, (x, y) in enumerate(self.sites):
                if i in seen or not bond(x, y, d, L): continue
                line, cx, cy = [], x, y
                while True:
                    line.append(self.idx[(cx, cy)]); seen.add(self.idx[(cx, cy)])
                    if not bond(cx, cy, d, L): line = None; break
                    cx, cy = (cx + d[0]) % L, (cy + d[1]) % L
                    if (cx, cy) == (x, y): break
                if line: self.lines.append((di, line))
        if extra_bonds:   # list of (i, j, dx, dy): virtual contacts for connectivity only
            self.vnb = [[] for _ in range(N)]
            for i, j, dx, dy in extra_bonds:
                self.vnb[i].append((j, dx, dy)); self.vnb[j].append((i, -dx, -dy))
        else:
            self.vnb = None

    def placements(self, k):
        P = []
        for di, line in self.lines:
            n = len(line)
            assert n > k
            for a in range(n):
                P.append((di, tuple(line[(a + t) % n] for t in range(k))))
        return P

def rsa(lat, k, rng, P=None):
    """RSA to jamming: one pass over all placements in uniform random order (exactly RSA's jammed-state law)."""
    P = P if P is not None else lat.placements(k)
    order = list(range(len(P))); rng.shuffle(order)
    lab = [-1] * len(lat.sites); kmers = []
    for o in order:
        di, p = P[o]
        if all(lab[s] < 0 for s in p):
            for s in p: lab[s] = len(kmers)
            kmers.append((di, p))
    return lab, kmers

def is_jammed(lat, lab, k):
    for di, line in lat.lines:
        n = len(line); emp = [lab[s] < 0 for s in line]
        if all(emp): return False
        st = emp.index(False); run = 0
        for t in range(1, n + 1):
            if emp[(st + t) % n]:
                run += 1
                if run >= k: return False
            else: run = 0
    return True

def clusters(lat, lab, virtual=False):
    """Return (max cluster size, wraps?, list of cluster sizes). BFS with unwrapped coordinates."""
    N = len(lat.sites); pos = [None] * N; wraps = False; sizes = []
    for s0 in range(N):
        if lab[s0] < 0 or pos[s0] is not None: continue
        pos[s0] = (0, 0); q = deque([s0]); sz = 0
        while q:
            i = q.popleft(); sz += 1; X, Y = pos[i]
            nbl = lat.nb[i] + (lat.vnb[i] if (virtual and lat.vnb) else [])
            for j, dx, dy in nbl:
                if lab[j] < 0: continue
                P = (X + dx, Y + dy)
                if pos[j] is None: pos[j] = P; q.append(j)
                elif pos[j] != P: wraps = True
        sizes.append(sz)
    return (max(sizes) if sizes else 0), wraps, sizes

def contact_graph(lat, lab, kmers):
    """Edges between distinct k-mers sharing a lattice bond. Returns set of (a,b) a<b and per-edge contact sites."""
    E = {}
    for i in range(len(lat.sites)):
        a = lab[i]
        if a < 0: continue
        for j, dx, dy in lat.nb[i]:
            b = lab[j]
            if b < 0 or b == a: continue
            key = (min(a, b), max(a, b))
            E.setdefault(key, set()).add((i, j) if a < b else (j, i))
    return E
