"""Collapse capacity of a ported archetype frame by incremental dynamic analysis. Each record is scaled on Sa(T1, 5%): the
level is raised or lowered by a factor of 1.5 until one stable and one collapsed run bracket the capacity, and the bracket
is then halved in logarithmic scale until hi/lo <= 1 + tol. Resumable; records run in parallel. A json file from ida.py
(coarser brackets) can seed the search.
usage: python ida_capacity.py <model module> <out.json> <nproc> <tol> <list of .AT2 files, one per line> [<seed.json>]"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, json, time, importlib, math
sys.path.insert(0, HERE)
import numpy as np
from ida import sa_exact

START, FACTOR, SMAX, SMIN, T_FREE = 0.6, 1.5, 8.0, 0.02, 5.0

def one_record(job):
    name, path, tol, seed = job
    import smf_run as R, gmio
    M = importlib.import_module(name)
    acc, dt, flag = gmio.read_at2(path)
    f = R.prepare(M); T1 = f.T[0]
    sa1 = sa_exact(acc, dt, T1)
    runs = list(seed['runs']) if seed else []; t0 = time.time()
    def run(level):
        g = R.prepare(M); r = g.dynamic(acc, dt, scale=level / sa1, t_free=T_FREE)
        runs.append(dict(sa=level, status=r['status'], psdr=r['psdr'], psdr_max=r['psdr_max'], psdr_egf_max=r['psdr_egf_max'], pfa=r['pfa'], pfa_max=r['pfa_max'],
                         VE=r['VE'], resid=r['resid'], fallbacks=r['fallbacks'], wall=r['wall'], t=r['t'])); return r['status'] == 'ok'
    lo = hi = None
    if seed and seed.get('hi'): lo, hi = seed['lo'], seed['hi']
    else:
        level = START
        if run(level):
            lo = level
            while hi is None and level * FACTOR <= SMAX:
                level *= FACTOR
                if run(level): lo = level
                else: hi = level
        else:
            hi = level
            while (lo is None) and level / FACTOR >= SMIN:
                level /= FACTOR
                if run(level): lo = level
                else: hi = level
    while lo and hi and hi / lo > 1.0 + tol:
        mid = math.sqrt(lo * hi)
        if run(mid): lo = mid
        else: hi = mid
    return dict(file=os.path.basename(path), dir=os.path.basename(os.path.dirname(path)), T1=T1, sa1=sa1, dt=dt, npts=len(acc), lo=lo, hi=hi,
                n_runs=len(runs), wall=time.time() - t0, seeded=bool(seed), runs=sorted(runs, key=lambda r: r['sa']))

if __name__ == '__main__':
    name, out, nproc, tol, lst = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    seed = json.load(open(sys.argv[6])) if len(sys.argv) > 6 else {}
    files = [l.strip() for l in open(lst) if l.strip()]
    done = json.load(open(out)) if os.path.exists(out) else {}
    jobs = [(name, p, tol, seed.get(os.path.basename(p))) for p in files if os.path.basename(p) not in done]
    jobs.sort(key=lambda j: j[3] is not None)                     # unseeded records first
    import multiprocessing as mp
    with mp.Pool(nproc) as pool:
        for r in pool.imap_unordered(one_record, jobs, chunksize=1):
            done[r['file']] = r
            json.dump(done, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
            print('%-24s Sa(T1) recorded %.3f g; collapse between %.3f and %s g; %d runs, %.0f s; %s' % (
                r['file'], r['sa1'], r['lo'] or 0, '%.3f' % r['hi'] if r['hi'] else 'none', r['n_runs'], r['wall'],
                ' '.join(x['status'][0] for x in r['runs'])), flush=True)
