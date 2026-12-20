"""Collect every production CSV into one summary JSON (means and standard errors per lattice/model, k, L).
usage: collect.py DATA_PROD_DIR OUT.json
Reads S1/, S2/, S5/, S6/ and S9/ (run.py format: theta_J, theta_wrap_e, wrap_e, Pmax, ...; S9 is kclust.py, which
adds cluster statistics; its reproductions of S2 samples in S9/clust/ are not read here), S4/ (ctrl.py format: honey,
dilrand, dilord, kpno, kpcross), S4/site_pc.csv, S4/contacts_M512.txt and S9/contacts_kp_M512.txt (bond needles)."""
import csv, glob, json, os, re, sys
import numpy as np

def stats(x):
    x = np.asarray(x, float); n = len(x)
    if n == 0: return None, None
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else None

def binom(p, n):
    return float(np.sqrt(max(p * (1 - p), 1.0 / n) / n))

def read_run(path):
    d = list(csv.DictReader(open(path)))
    if not d: return None
    a = {c: np.array([float(r[c]) for r in d]) for c in d[0] if c != 'hist'}
    n = len(d); out = {'n': n}
    out['thJ'], out['thJ_err'] = stats(a['theta_J'])
    out['Re'] = float(a['wrap_e'].mean()); out['Re_err'] = binom(out['Re'], n)
    out['Pmax'], out['Pmax_err'] = stats(a['Pmax'])
    fw = a['theta_wrap_e'][a['theta_wrap_e'] > 0]
    out['thw'], out['thw_err'] = stats(fw) if len(fw) else (None, None)
    out['n_wrapped_during'] = int(len(fw)); out['sec'] = float(a['sec'].mean())
    return out

def read_ctrl(path):
    d = list(csv.DictReader(open(path)))
    if not d: return None
    a = {c: np.array([float(r[c]) for r in d]) for c in d[0]}
    n = len(d); out = {'n': n}
    cov = a['theta_J'] if 'theta_J' in a else a['coverage']
    out['thJ'], out['thJ_err'] = stats(cov)
    out['Re'] = float(a['wrap_e'].mean()); out['Re_err'] = binom(out['Re'], n)
    out['Pmax'], out['Pmax_err'] = stats(a['Pmax'])
    if 'first_wrap' in a:
        fw = a['first_wrap'][a['first_wrap'] > 0]
        out['thw'], out['thw_err'] = stats(fw) if len(fw) else (None, None)
    out['sec'] = float(a['sec'].mean())
    return out

def main():
    D = sys.argv[1]; res = {'run': {}, 'ctrl': {}, 'site_pc': [], 'contacts': []}
    for stage in ('S1', 'S2', 'S5', 'S6', 'S9'):
        for p in sorted(glob.glob(os.path.join(D, stage, '*.csv'))):
            m = re.match(r'(\w+?)_k(\d+)_M(\d+)(?:_a([\d.]+))?\.csv', os.path.basename(p))
            if not m: continue
            r = read_run(p)
            lat = {'checker': 'checkerboard'}.get(m.group(1), m.group(1))
            if r: res['run'][f'{stage}:{lat}:{m.group(2)}:{m.group(3)}' + (f':a{m.group(4)}' if m.group(4) else '')] = r
    for p in sorted(glob.glob(os.path.join(D, 'S4', '*.csv'))):
        m = re.match(r'(honey|dilrand|dilord|kpno|kpcross)_(?:k|a)(\d+)_M(\d+)\.csv', os.path.basename(p))
        if not m: continue
        r = read_ctrl(p)
        if r: res['ctrl'][f'{m.group(1)}:{m.group(2)}:{m.group(3)}'] = r
    sp = os.path.join(D, 'S4', 'site_pc.csv')
    if os.path.exists(sp):
        for line in open(sp):
            lat, M, p, ns, R, e = line.strip().split(',')
            res['site_pc'].append(dict(lat=lat, M=int(M), p=float(p), n=int(ns), Re=float(R), err=float(e)))
    pat = None
    for cp in (os.path.join(D, 'S4', 'contacts_M512.txt'), os.path.join(D, 'S9', 'contacts_kp_M512.txt')):
        if not os.path.exists(cp): continue
        pat = re.compile(r'(\w+)\s+k=\s*(\d+) contacts/kmer: collinear ([\d.]+)\s+lateral ([\d.]+)\s+crossing ([\d.]+)\s+total ([\d.]+)\s+isolated ([\d.]+)\s+<z2>/<z> ([\d.]+)')
        for line in open(cp):
            m = pat.search(line)
            if m:
                res['contacts'].append(dict(lat=m.group(1), k=int(m.group(2)), collinear=float(m.group(3)),
                    lateral=float(m.group(4)), crossing=float(m.group(5)), total=float(m.group(6)),
                    isolated=float(m.group(7)), kappa=float(m.group(8))))
    json.dump(res, open(sys.argv[2], 'w'), indent=1)
    print(len(res['run']), 'run entries,', len(res['ctrl']), 'control entries,', len(res['site_pc']), 'site-pc rows,',
          len(res['contacts']), 'contact rows')

if __name__ == '__main__':
    main()
