"""Sensitivity of the shear-building demands to the stiffness used in the Rayleigh damping.

The simulated motions are not stored. The batches of make_catalog_os.py are regenerated from the seeds, and a random sample
of the motions is analyzed twice: with the damping of the paper (stiffness-proportional part on the initial stiffness), which
must reproduce the catalog, and with that part on the tangent stiffness of the last converged step ('committed').

Usage: python damping_check.py catalog_os.npz out.npz [nsample=2000] [nproc=2]"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import gm_sim as gs
import make_catalog_os as mc
from osmodel import MDOFLU

SEED_SUB = 2026120507

def work(args):
    bid, idx, P, keep = args
    b = MDOFLU(mc.HTYPE, mc.NSTORY); Tl = mc.periods()
    rng = np.random.default_rng([mc.SEED, bid])
    acc = gs.simulate_batch(P['M'], P['R'], P['dsig'], P['kappa'], P['e1'], P['e2'], rng, dfac=P['dfac'], gk=P['gk'])
    teta = 2 * gs.durations(P['M'], P['R'], P['dsig'], P['dfac'])
    nsv, pga, pgv, cav, ia, d595, sa = mc.applied_ims(acc, teta, Tl)
    loc = np.where(keep)[0]; n = len(loc); out = dict(idx=idx[loc], pga=pga[loc], sa1=sa[loc, 10])
    for d in ('initial', 'committed'):
        for k in ('psdr', 'pfa', 'EI', 'mu'): out[k + '_' + d] = np.zeros(n)
        out['ok_' + d] = np.zeros(n, int)
    for q, i in enumerate(loc):
        ns = int(nsv[i])
        for d in ('initial', 'committed'):
            o = b.run(acc[i, :ns] * 0.01, gs.DT, tag='%s_%d_%d' % (d[0], bid, i), damp=d)
            out['psdr_' + d][q], out['pfa_' + d][q], out['EI_' + d][q], out['mu_' + d][q], out['ok_' + d][q] = o['psdr'], o['pfa_max'], o['EI'], o['mu'], o['ok']
    return out

if __name__ == '__main__':
    CAT, OUT = sys.argv[1], sys.argv[2]; NS = int(sys.argv[3]) if len(sys.argv) > 3 else 2000; NP = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    c = np.load(CAT); N = len(c['M']); P = mc.draw(N); jobs = mc.batches(P, N)
    assert np.array_equal(P['M'], c['M']) and np.array_equal(P['R'], c['R'])             # the scenarios of the catalog
    sub = np.zeros(N, bool); sub[np.random.default_rng(SEED_SUB).choice(N, NS, replace=False)] = True
    sel = [(bid, idx, Pb, sub[idx]) for bid, idx, Pb in jobs if sub[idx].any()]; res = []; t0 = time.time(); done = 0
    print('batches %d of %d, records %d' % (len(sel), len(jobs), int(sub.sum())), flush=True)
    with Pool(NP) as pool:
        for o in pool.imap_unordered(work, sel[::-1]):
            res.append(o); done += len(o['idx']); print('done %d  %.0fs' % (done, time.time() - t0), flush=True)
    keys = [k for k in res[0] if k != 'idx']; idx = np.concatenate([o['idx'] for o in res]); order = np.argsort(idx)
    D = {k: np.concatenate([o[k] for o in res])[order] for k in keys}; idx = idx[order]
    # the run with the damping of the paper must reproduce the catalog
    dev = {k: float(np.max(np.abs(D[k + '_initial'] / c[k][idx] - 1))) for k in ('psdr', 'pfa', 'EI', 'mu')}
    dev['pga'] = float(np.max(np.abs(D['pga'] / c['pga'][idx] - 1)))
    print('largest relative difference from the catalog:', {k: '%.1e' % v for k, v in dev.items()})
    np.savez(OUT, idx=idx, seed=SEED_SUB, **D, **{'dev_' + k: v for k, v in dev.items()})
    print('saved %s  %.0fs  non-converged: initial %d, committed %d' % (OUT, time.time() - t0, int(D['ok_initial'].sum()), int(D['ok_committed'].sum())))
