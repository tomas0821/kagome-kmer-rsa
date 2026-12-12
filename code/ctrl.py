"""Resumable parallel driver for the control models (one CSV row per sample; deterministic seeds as in run.py).
usage: ctrl.py MODEL K M NSAMP WORKERS OUT [--param P]
  MODEL = honey   (zigzag k-mers on honeycomb; cols theta_J, first_wrap, wrap_e, Pmax)
        = dilrand (triangular lattice with random vacancies, --param rho; cols theta_J, wrap_e, Pmax)
        = dilord  (triangular minus the ordered (even, even) quarter = kagome; cols theta_J, wrap_e, Pmax)
        = kpno    (straight needles on square-lattice bonds, crossings forbidden; cols coverage, wrap_e, Pmax)
        = kpcross (same, crossings allowed)"""
import sys, os, zlib, time, csv
os.environ.setdefault('NUMBA_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, multiprocessing as mp
import honey as H, dil, kp

COLS = {'honey': ['theta_J', 'first_wrap', 'wrap_e', 'Pmax'], 'dilrand': ['theta_J', 'wrap_e', 'Pmax'],
        'dilord': ['theta_J', 'wrap_e', 'Pmax'], 'kpno': ['coverage', 'wrap_e', 'Pmax'], 'kpcross': ['coverage', 'wrap_e', 'Pmax']}

def run_one(model, k, M, seed, p):
    if model == 'honey': return H.sample(M, k, seed, 3.0)[0]
    if model == 'dilrand': return dil.sample(M, k, p, False, seed)
    if model == 'dilord': return dil.sample(M, k, 0.25, True, seed)
    if model == 'kpno': return kp.sample(M, k, True, seed)
    if model == 'kpcross': return kp.sample(M, k, False, seed)
    raise ValueError(model)

def job(a):
    model, k, M, i, base, p = a
    seed = (base * 1000003 + i) % (2**31 - 1); t = time.time()
    out = run_one(model, k, M, seed, p)
    return i, seed, None, out, time.time() - t

def main():
    model = sys.argv[1]; k = int(sys.argv[2]); M = int(sys.argv[3]); ns = int(sys.argv[4]); W = int(sys.argv[5]); outp = sys.argv[6]
    p = float(sys.argv[sys.argv.index('--param') + 1]) if '--param' in sys.argv else 0.25
    tag = f'{model}-{k}-{M}-{p:.6f}'; base = zlib.crc32(tag.encode())
    done = set()
    if os.path.exists(outp):
        with open(outp) as f:
            for r in csv.DictReader(f): done.add(int(r['i']))
    todo = [i for i in range(ns) if i not in done]
    if not todo: print(tag, 'complete'); return
    run_one(model, min(k, 3), 16, 1, p)  # compile in parent
    new = not os.path.exists(outp); f = open(outp, 'a')
    if new: f.write('i,seed,sec,' + ','.join(COLS[model]) + '\n'); f.flush()
    t0 = time.time()
    with mp.get_context('fork').Pool(W, initializer=os.nice, initargs=(10,)) as pool:
        for i, seed, _, out, sec in pool.imap_unordered(job, [(model, k, M, i, base, p) for i in todo]):
            f.write(f'{i},{seed},{sec:.2f},' + ','.join(f'{v:.7g}' for v in out) + '\n'); f.flush()
    f.close(); print(tag, 'done', len(todo), 'samples in', round(time.time() - t0, 1), 's', flush=True)

if __name__ == '__main__':
    main()
