"""Incremental dynamic analysis of a ported archetype frame: each record is scaled on Sa(T1, 5%) in steps until the frame
collapses, then the bracket is halved once. Resumable: finished records are kept in the output file.
usage: python ida.py <model module> <out.json> <nproc> <step g> <max g> <file1.AT2> [<file2.AT2> ...]"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, os, json, time, importlib, math
sys.path.insert(0, HERE)
import numpy as np

def sa_exact(acc, dt, T, xi=0.05):
    """Pseudo-spectral acceleration by the exact solution for piecewise-linear excitation (Nigam-Jennings). acc and result in g."""
    w = 2 * math.pi / T; q = math.sqrt(1 - xi * xi); wd = w * q
    e = math.exp(-xi * w * dt); s = math.sin(wd * dt); c = math.cos(wd * dt)
    A = e * (xi / q * s + c); B = e * s / wd
    C = (2 * xi / (w * dt) + e * (((1 - 2 * xi * xi) / (wd * dt) - xi / q) * s - (1 + 2 * xi / (w * dt)) * c)) / w ** 2
    D = (1 - 2 * xi / (w * dt) + e * ((2 * xi * xi - 1) / (wd * dt) * s + 2 * xi / (w * dt) * c)) / w ** 2
    A1 = -e * (w / q) * s; B1 = e * (c - xi / q * s)
    C1 = (-1 / dt + e * ((w / q + xi / (dt * q)) * s + c / dt)) / w ** 2
    D1 = (1 - e * (xi / q * s + c)) / (w ** 2 * dt)
    u = v = 0.0; um = 0.0; p = -np.asarray(acc, float)
    for i in range(len(p) - 1):
        u, v = A * u + B * v + C * p[i] + D * p[i + 1], A1 * u + B1 * v + C1 * p[i] + D1 * p[i + 1]
        if abs(u) > um: um = abs(u)
    return w * w * um

def one_record(job):
    name, path, step, smax, t_free = job
    import openseespy.opensees as ops
    import smf_procs as P, smf_run as R, gmio
    M = importlib.import_module(name)
    acc, dt, flag = gmio.read_at2(path)
    f = R.prepare(M); T1 = f.T[0]
    sa1 = sa_exact(acc, dt, T1)
    runs = []; t0 = time.time()
    def run(level):
        g = R.prepare(M); r = g.dynamic(acc, dt, scale=level / sa1, t_free=t_free)
        runs.append(dict(sa=level, status=r['status'], psdr=r['psdr'], psdr_max=r['psdr_max'], pfa_max=r['pfa_max'], VE=r['VE'], resid=r['resid'],
                         fallbacks=r['fallbacks'], wall=r['wall'], t=r['t'])); return r['status']
    lo, hi, level = 0.0, None, step
    while level <= smax + 1e-9:
        st = run(level)
        if st != 'ok': hi = level; break
        lo = level; level = round(level + step, 6)
    if hi is not None:
        mid = round(0.5 * (lo + hi), 6); st = run(mid)
        if st == 'ok': lo = mid
        else: hi = mid
    return dict(file=os.path.basename(path), dir=os.path.basename(os.path.dirname(path)), T1=T1, sa1=sa1, dt=dt, npts=len(acc), lo=lo, hi=hi,
                n_runs=len(runs), wall=time.time() - t0, runs=sorted(runs, key=lambda r: r['sa']))

if __name__ == '__main__':
    name, out, nproc, step, smax = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    files = sys.argv[6:]
    done = json.load(open(out)) if os.path.exists(out) else {}
    jobs = [(name, p, step, smax, 5.0) for p in files if os.path.basename(p) not in done]
    import multiprocessing as mp
    with mp.Pool(nproc) as pool:
        for r in pool.imap_unordered(one_record, jobs):
            done[r['file']] = r
            json.dump(done, open(out, 'w'))
            print('%-24s Sa(T1) as recorded %.3f g; collapse between %.2f and %s g; %d runs, %.0f s; statuses %s' % (
                r['file'], r['sa1'], r['lo'], '%.2f' % r['hi'] if r['hi'] else '> max', r['n_runs'], r['wall'],
                ' '.join('%s' % x['status'][0] for x in r['runs'])), flush=True)
