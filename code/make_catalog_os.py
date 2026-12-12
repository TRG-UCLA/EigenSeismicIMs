"""Synthetic ground-motion suite -> IMs and OpenSees (MDOF-LU C1H, 8-story) demands. Parallel over batches.
The IMs are those of the motion as applied to the structure: the first 1.3 t_eta + 5 s of each simulated series
(CAV, Arias intensity and duration of the whole series would include its unused end, which holds a wrapped-around precursor)."""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import gm_sim as gs
from osmodel import MDOFLU

SEED = 20261122
S_DSIG, S_E1, S_E2, S_KAP, S_DUR, S_GP, L_GP = 0.45, 0.15, 0.15, 0.30, 0.40, 0.50, 1.4   # see calib.py
HTYPE, NSTORY = 'C1H', 8

def draw(N):
    rng = np.random.default_rng(SEED)
    def trunc(shape, lim=2.5):
        z = rng.standard_normal(shape); bad = np.abs(z) > lim
        while bad.any():
            z[bad] = rng.standard_normal(bad.sum()); bad = np.abs(z) > lim
        return z
    P = dict(M=rng.uniform(5.5, 8.0, N), R=rng.uniform(1.0, 80.0, N))
    P['dsig'] = 80.0 * np.exp(S_DSIG * trunc(N)); P['kappa'] = 0.04 * np.exp(S_KAP * trunc(N))
    P['e1'] = S_E1 * trunc(N); P['e2'] = S_E2 * trunc(N); P['dfac'] = np.exp(S_DUR * trunc(N))
    P['gk'] = trunc((N, len(gs.KNOT_F))) @ gs.gp_cholesky(S_GP, L_GP).T
    return P

def periods():
    b = MDOFLU(HTYPE, NSTORY); T = b.periods(3)
    return np.concatenate([T[0] * np.geomspace(0.2, 2.0, 10), [T[0], T[1], T[2], 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0]])

PAD_S = 3.2                                    # free vibration after the applied part when spectral ordinates are computed (s)

def applied_ims(acc, teta, Tl):
    """IMs of the motion as applied: each series is cut at min(length, 1.3 t_eta + 5 s). Returns the number of samples applied and the IMs."""
    ns = np.minimum(acc.shape[1], np.ceil((1.3 * teta + 5.0) / gs.DT).astype(int))
    app = acc * (np.arange(acc.shape[1])[None, :] < ns[:, None])
    pga, pgv, cav, ia, d595 = gs.basic_ims(app)
    sa = gs.response_spectrum(np.concatenate([app, np.zeros((len(app), int(round(PAD_S / gs.DT))))], axis=1), Tl)
    return ns, pga, pgv, cav, ia, d595, sa

def batches(P, N):
    """Batches of records of similar duration (longest series of a batch sets its length)."""
    order = np.argsort(gs.durations(P['M'], P['R'], P['dsig'], P['dfac'])); jobs = []; i0 = 0; bid = 0
    while i0 < N:
        j = order[min(i0 + 400, N) - 1]
        nt = (1.3 * 2 * gs.durations(P['M'][j], P['R'][j], P['dsig'][j], P['dfac'][j]) + 6) / gs.DT
        nrec = int(min(400, max(60, 5e6 / nt))); idx = order[i0:i0 + nrec]
        jobs.append((bid, idx, {k: v[idx] for k, v in P.items()})); i0 += len(idx); bid += 1
    return jobs

def work(args):
    bid, idx, P = args
    b = MDOFLU(HTYPE, NSTORY); Tl = periods()
    rng = np.random.default_rng([SEED, bid])
    acc = gs.simulate_batch(P['M'], P['R'], P['dsig'], P['kappa'], P['e1'], P['e2'], rng, dfac=P['dfac'], gk=P['gk'])
    teta = 2 * gs.durations(P['M'], P['R'], P['dsig'], P['dfac'])
    nsv, pga, pgv, cav, ia, d595, sa = applied_ims(acc, teta, Tl)
    n = len(idx); out = dict(idx=idx, pga=pga, pgv=pgv, cav=cav, ia=ia, d595=d595, sa=sa,
                             psdr=np.zeros(n), pfa=np.zeros(n), EI=np.zeros(n), mu=np.zeros(n), resid=np.zeros(n), ok=np.zeros(n, int),
                             drift=np.zeros((n, NSTORY)), pfaf=np.zeros((n, NSTORY)))
    for i in range(n):
        ns = int(nsv[i])
        o = b.run(acc[i, :ns] * 0.01, gs.DT, tag='%d_%d' % (bid, i))
        out['psdr'][i], out['pfa'][i], out['EI'][i], out['mu'][i], out['resid'][i], out['ok'][i] = o['psdr'], o['pfa_max'], o['EI'], o['mu'], o['resid'], o['ok']
        out['drift'][i] = o['drift']; out['pfaf'][i] = o['pfa']
    return out

if __name__ == '__main__':
    N = int(sys.argv[1]); OUT = sys.argv[2]; NP = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    P = draw(N); jobs = batches(P, N)
    Tl = periods(); res = {k: np.zeros(N) for k in ['pga', 'pgv', 'cav', 'ia', 'd595', 'psdr', 'pfa', 'EI', 'mu', 'resid']}
    res['ok'] = np.zeros(N, int); sa = np.zeros((N, len(Tl))); drift = np.zeros((N, NSTORY)); pfaf = np.zeros((N, NSTORY))
    t0 = time.time(); done = 0
    with Pool(NP) as pool:
        for o in pool.imap_unordered(work, jobs[::-1]):           # longest batches first
            idx = o['idx']
            for k in res: res[k][idx] = o[k]
            sa[idx] = o['sa']; drift[idx] = o['drift']; pfaf[idx] = o['pfaf']; done += len(idx)
            print("done %d/%d  %.0fs" % (done, N, time.time() - t0), flush=True)
    b = MDOFLU(HTYPE, NSTORY)
    np.savez(OUT, Tlist=Tl, sa=sa, drift=drift, pfaf=pfaf, bldT=b.periods(3), dy=b.dy, Sy=b.Sy, K0=b.K0, h=b.h,
             **{k: P[k] for k in ['M', 'R', 'dsig', 'kappa', 'e1', 'e2', 'dfac']}, **res)
    print("saved %s  total %.0fs  non-converged: %d" % (OUT, time.time() - t0, int(res['ok'].sum())))
