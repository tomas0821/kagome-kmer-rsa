"""Summarise S2 production data: per lattice, k, M -> theta_J, P_wrap (e,b), Pmax, <theta_wrap> (first-wrap coverage)."""
import csv, glob, os, re, sys, json
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else '/tmp/claude-1000/s/226904635542/scratchpad/deepplan/code/prod/S2'
rows = []
for p in glob.glob(os.path.join(D, '*.csv')):
    m = re.match(r'(\w+)_k(\d+)_M(\d+)\.csv', os.path.basename(p))
    if not m: continue
    lat, k, M = m.group(1), int(m.group(2)), int(m.group(3))
    d = list(csv.DictReader(open(p)))
    if len(d) < 2: continue
    a = {c: np.array([float(r[c]) for r in d]) for c in d[0]}
    n = len(d)
    pe = a['wrap_e'].mean(); pb = a['wrap_b'].mean()
    fw = a['theta_wrap_e'][a['theta_wrap_e'] > 0]
    rows.append(dict(lat=lat, k=k, M=M, n=n, thJ=a['theta_J'].mean(), thJ_err=a['theta_J'].std(ddof=1)/np.sqrt(n),
                     Pe=pe, Pe_err=np.sqrt(max(pe*(1-pe), 1.0/n)/n), Pb=pb, Pmax=a['Pmax'].mean(), Pmax_err=a['Pmax'].std(ddof=1)/np.sqrt(n),
                     thw=fw.mean() if len(fw) else np.nan, thw_err=fw.std(ddof=1)/np.sqrt(len(fw)) if len(fw) > 1 else np.nan,
                     nwrap=len(fw), sec=a['sec'].mean()))
rows.sort(key=lambda r: (r['lat'], r['k'], r['M']))
for r in rows:
    print(f"{r['lat']:8s} k={r['k']:3d} M={r['M']:5d} n={r['n']:4d} thJ={r['thJ']:.5f}({r['thJ_err']*1e5:.0f}) Pe={r['Pe']:.3f}±{r['Pe_err']:.3f} Pb={r['Pb']:.3f} "
          f"Pmax={r['Pmax']:.4f}±{r['Pmax_err']:.4f} thw={r['thw']:.4f}±{r['thw_err']:.4f} sec={r['sec']:.2f}")
json.dump(rows, open(os.path.join(D, '..', 'S2_summary.json'), 'w'), indent=1, default=float)
