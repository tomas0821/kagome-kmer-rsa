import numpy as np, honey as H
from collections import deque
def bfs_wrap(occ, M):
    good = occ >= 0; pos = {}; seen = np.zeros(M*M, bool); wrap = False
    for s0 in range(M*M):
        if not good[s0] or seen[s0]: continue
        seen[s0] = True; pos = {s0: (0, 0)}; dq = deque([s0])
        while dq:
            t = dq.popleft(); u, v = t % M, t // M; pu, pv = pos[t]
            nb = [(1, 0), (-1, 0), (0, 1) if (u + v) % 2 == 0 else (0, -1)]
            for du, dv in nb:
                q = ((v + dv) % M) * M + (u + du) % M
                if not good[q]: continue
                p = (pu + du, pv + dv)
                if q in pos:
                    if pos[q] != p: wrap = True
                else: pos[q] = p; seen[q] = True; dq.append(q)
    return wrap
bad = 0
for k in (1, 2, 3, 5, 8):
    for sd in range(8):
        out, occ = H.sample(24, k, 50 + sd + 10 * k, 3.0)
        if int(out[2]) != int(bfs_wrap(occ, 24)): bad += 1
print('honeycomb union-find vs BFS mismatches:', bad, '/ 40')
th = [H.sample(256, 2, 70 + i, 3.0)[0][0] for i in range(20)]; print('honeycomb dimers theta_J = %.4f (Evans 0.8789)' % np.mean(th))
for M in (128, 256, 512):
    fw = [H.sample(M, 1, 90 + i + M, 3.0)[0][1] for i in range(200)]
    print('honeycomb k=1 M=%d <theta_wrap_e> = %.4f +- %.4f (p_c 0.69704)' % (M, np.mean(fw), np.std(fw)/np.sqrt(200)))
for k, M in ((16, 512), (64, 1024)):
    r = np.array([H.sample(M, k, 200 + i, 3.0)[0] for i in range(6)])
    print('honeycomb zigzag k=%d M=%d thetaJ=%.4f wrap=%.2f Pmax=%.4f' % (k, M, r[:, 0].mean(), r[:, 2].mean(), r[:, 3].mean()))
