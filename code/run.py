"""Resumable parallel driver. Appends one CSV row per sample to <out>; skips sample indices already present.
usage: run.py LAT K1 K2 X M NSAMP WORKERS OUT [--nocf] [--n1 3.0]"""
import sys, os, zlib, time, csv
os.environ.setdefault('NUMBA_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import multiprocessing as mp
import kmer_rsa as K

def job(a):
    lat, k1, k2, x, aa, M, i, base, n1, cf = a
    seed = (base * 1000003 + i) % (2**31 - 1)
    t = time.time()
    out = K.sample(lat, M, k1, k2, x, aa, seed, n1, cf)
    return i, seed, time.time() - t, out

def main():
    lat = K.LATS[sys.argv[1]]; k1 = int(sys.argv[2]); k2 = int(sys.argv[3]); x = float(sys.argv[4])
    M = int(sys.argv[5]); ns = int(sys.argv[6]); W = int(sys.argv[7]); outp = sys.argv[8]
    cf = '--nocf' not in sys.argv
    n1 = float(sys.argv[sys.argv.index('--n1') + 1]) if '--n1' in sys.argv else 3.0
    aa = float(sys.argv[sys.argv.index('--a') + 1]) if '--a' in sys.argv else -1.0
    tag = f'{sys.argv[1]}-{k1}-{k2}-{x:.6f}-{M}' + (f'-a{aa:.6f}' if aa >= 0 else '')
    base = zlib.crc32(tag.encode())
    done = set()
    if os.path.exists(outp):
        with open(outp) as f:
            for r in csv.DictReader(f): done.add(int(r['i']))
    todo = [i for i in range(ns) if i not in done]
    if not todo:
        print(tag, 'complete'); return
    K.sample(lat, 16 if lat in (2, 3) else 8, min(k1, 3), min(k2, 3), x, aa, 1, n1, cf)  # compile in parent
    new = not os.path.exists(outp)
    f = open(outp, 'a')
    if new:
        f.write('i,seed,sec,' + ','.join(K.COLS) + '\n'); f.flush()
    ctx = mp.get_context('fork')
    t0 = time.time()
    with ctx.Pool(W, initializer=os.nice, initargs=(10,)) as pool:
        for i, seed, sec, out in pool.imap_unordered(job, [(lat, k1, k2, x, aa, M, i, base, n1, cf) for i in todo]):
            f.write(f'{i},{seed},{sec:.2f},' + ','.join(f'{v:.7g}' for v in out) + '\n'); f.flush()
    f.close()
    print(tag, 'done', len(todo), 'samples in', round(time.time() - t0, 1), 's')

if __name__ == '__main__':
    main()
