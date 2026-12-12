"""Collapse intensity of the frame with the gravity sequence of the distributed file (gravity loads applied twice), for the 44
far-field components, each searched from its known result with the loads applied once (results/ida_p695_smf4b.json of the
paper). Same model, record scaling, analysis settings and collapse rule as the paper's incremental dynamic analysis; the level
is multiplied or divided by 1.25 from 0.75 times the known collapse intensity until bracketed, and the bracket is halved in
logarithmic scale to 6% (the paper's analysis: 3%). The first two records of a fresh run also repeat, as a control, the two runs
that bracket the stored result with the loads applied once. The output file is updated after every record and a rerun resumes.
Run for 12 of the components first and then for the other 32 (27 November 2026).
usage: python3 ida_gravity_twice.py <results folder of the paper> <folder that holds NGA####/*.AT2> <out.json> <nproc> [<n components, default 44>]"""
import os, sys, json, math, time, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
RESDIR, RECDIR = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else (None, None)
T_FREE, TOL, FACTOR = 5.0, 0.06, 1.25

def prepare(seq):
    import openseespy.opensees as ops
    import smf4b_model as M
    from smf_run import Frame
    ops.wipe()
    f = Frame(M).build(); f.eigen(4)
    if seq == 'twice':                                   # the static step of the file, which leaves the pseudo-time at 1.0
        ops.constraints('Plain'); ops.algorithm('Newton'); ops.integrator('LoadControl', 1); ops.analysis('Static')
        assert ops.analyze(1) == 0
    assert f.gravity() == 0
    return f

def one(job):
    file, rsn, lo1, hi1, control = job
    import gmio
    from ida import sa_exact
    p = glob.glob(os.path.join(RECDIR, 'NGA%04d' % rsn, file)); assert len(p) == 1, file
    acc, dt, flag = gmio.read_at2(p[0])
    f = prepare('once'); T1 = f.T[0]; rv1 = float(sum(f.Rv)); f = prepare('twice'); rv2 = float(sum(f.Rv))
    sa1 = sa_exact(acc, dt, T1)
    runs = []; t0 = time.time()
    def run(level, seq='twice'):
        g = prepare(seq); r = g.dynamic(acc, dt, scale=level / sa1, t_free=T_FREE)
        runs.append(dict(seq=seq, sa=level, status=r['status'], psdr_max=r['psdr_max'], fallbacks=r['fallbacks'], wall=r['wall'], t=r['t']))
        return r['status'] == 'ok'
    ctrl = dict(lo_ok=run(lo1, 'once'), hi_ok=run(hi1, 'once')) if control else None
    c1 = math.sqrt(lo1 * hi1); lo = hi = None; level = 0.75 * c1
    if run(level):
        lo = level
        while hi is None and level < 2.0 * hi1:
            level *= FACTOR
            if run(level): lo = level
            else: hi = level
    else:
        hi = level
        while lo is None and level > 0.02:
            level /= FACTOR
            if run(level): lo = level
            else: hi = level
    while lo and hi and hi / lo > 1.0 + TOL:
        mid = math.sqrt(lo * hi)
        if run(mid): lo = mid
        else: hi = mid
    return dict(file=file, rsn=rsn, T1=T1, sa1=sa1, lo1=lo1, hi1=hi1, c1=c1, lo2=lo, hi2=hi, c2=(math.sqrt(lo * hi) if lo and hi else None),
                reactions_once=rv1, reactions_twice=rv2, control=ctrl, runs=runs, wall=time.time() - t0)

if __name__ == '__main__':
    out, nproc = sys.argv[3], int(sys.argv[4]); nsamp = int(sys.argv[5]) if len(sys.argv) > 5 else 44; off = 0.5
    ida = json.load(open(os.path.join(RESDIR, 'ida_p695_smf4b.json')))
    rsn = {q['file']: q['rsn'] for q in json.load(open(os.path.join(RESDIR, 'results_smf.json')))['collapse']['records']}
    order = sorted(ida, key=lambda f: ida[f]['lo'] * ida[f]['hi']); n = len(order)
    ranks = sorted(set(int((i + off) * n / nsamp) for i in range(nsamp)))
    done = json.load(open(out)) if os.path.exists(out) else {}
    pick = [order[k] for k in ranks if order[k] not in done]
    print('sample ranks (0 = lowest collapse intensity of %d): %s' % (n, ranks), flush=True)
    jobs = [(f, rsn[f], ida[f]['lo'], ida[f]['hi'], (j in (0, 1)) and not done) for j, f in enumerate(pick)]
    import multiprocessing as mp
    with mp.Pool(nproc) as pool:
        for r in pool.imap_unordered(one, jobs, chunksize=1):
            done[r['file']] = r
            json.dump(done, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
            print('%-22s once %.3f g; twice between %s and %s g; ratio %s; %d runs, %.0f s; %s%s' % (
                r['file'], r['c1'], '%.3f' % r['lo2'] if r['lo2'] else 'none', '%.3f' % r['hi2'] if r['hi2'] else 'none', '%.3f' % (r['c2'] / r['c1']) if r['c2'] else 'n/a',
                len(r['runs']), r['wall'], ' '.join(x['seq'][0] + x['status'][0] for x in r['runs']), '; control %s' % r['control'] if r['control'] else ''), flush=True)
    print('done', flush=True)
