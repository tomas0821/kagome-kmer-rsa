"""S5 driver: anisotropic RSA (k, a) on kagome; per-sample wrap flags, Pmax, chi', log2 cluster-size histogram.
usage: s5.py K A M NSAMP WORKERS OUT"""
import sys, os, zlib, time, csv
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import numpy as np, multiprocessing as mp
import kmer_rsa as K

def job(a):
    k, aa, M, i, base = a
    seed = (base * 1000003 + i) % (2**31 - 1)
    t = time.time()
    out, occ, cond = K.sample_full(2, M, k, k, 0.0, aa, seed, 3.0, False)
    cs, hist = K.cluster_stats(occ, M, 2)
    return i, seed, time.time() - t, out[0], out[1], cs, hist

def main():
    k = int(sys.argv[1]); aa = float(sys.argv[2]); M = int(sys.argv[3]); ns = int(sys.argv[4]); W = int(sys.argv[5]); outp = sys.argv[6]
    base = zlib.crc32(f's5-kagome-{k}-{aa:.6f}-{M}'.encode())
    done = set()
    if os.path.exists(outp):
        with open(outp) as f:
            for r in csv.DictReader(f): done.add(int(r['i']))
    todo = [i for i in range(ns) if i not in done]
    if not todo: return
    K.sample_full(2, 16, 3, 3, 0.0, aa, 1, 3.0, False); K.cluster_stats(-np.ones(256, np.int32), 16, 2)
    new = not os.path.exists(outp); f = open(outp, 'a')
    if new: f.write('i,seed,sec,theta_J,theta_wrap_e,wrap_e,wrap_b,wrap_u,wrap_v,Pmax,chi,hist\n'); f.flush()
    with mp.get_context('fork').Pool(W, initializer=os.nice, initargs=(10,)) as pool:
        for i, seed, sec, th, thw, cs, h in pool.imap_unordered(job, [(k, aa, M, i, base) for i in todo]):
            f.write(f'{i},{seed},{sec:.2f},{th:.7g},{thw:.7g},' + ','.join(f'{v:.7g}' for v in cs) + ',' + ';'.join(str(x) for x in h) + '\n'); f.flush()
    f.close()

if __name__ == '__main__':
    main()
