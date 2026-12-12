import sys, csv, numpy as np, os
for p in sorted(sys.argv[1:]):
    d = list(csv.DictReader(open(p)))
    if not d: continue
    a = {k: np.array([float(r[k]) for r in d]) for k in d[0]}
    n = len(d)
    def ms(v): return f'{v.mean():.4f}±{(v.std(ddof=1)/np.sqrt(n)) if n > 1 else 0:.4f}'
    fe = a['theta_wrap_e'][a['theta_wrap_e'] > 0]
    s = (f"{os.path.basename(p):34s} n={n:5d} thJ={ms(a['theta_J'])} Pw_e={a['wrap_e'].mean():.3f} Pw_b={a['wrap_b'].mean():.3f} "
         f"Pmax={a['Pmax'].mean():.4f} cf_e={a['cf_wrap_e'].mean():.3f} cfPmax={a['cf_Pmax'].mean():.3f} trap={a['trap_frac'].mean():.4f} ")
    if 'rnd_wrap_e' in a:
        s += f"rnd_e={a['rnd_wrap_e'].mean():.3f} rndPmax={a['rnd_Pmax'].mean():.3f} "
    if 'qA_trap' in a:
        A = a['qA_trap']; B = a['qB_rand']
        s += f"qA={A[A>0].mean() if (A>0).any() else 0:.4f} qB={B[B>0].mean() if (B>0).any() else 0:.4f} (nA>0={int((A>0).sum())},nB>0={int((B>0).sum())},Bfail={int((B<0).sum())}) "
    if 'frac_k2' in a and a['frac_k2'].max() > 0:
        s += f"fk2={a['frac_k2'].mean():.3f} "
    s += f"thw|w={fe.mean() if len(fe) else float('nan'):.4f} sec={a['sec'].mean():.2f}"
    print(s)
