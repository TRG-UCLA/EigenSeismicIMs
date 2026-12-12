"""Recorded ground motions (PEER NGA database, 2005 record set) -> IMs and demands of the 4-story steel moment frame
(OpenSeesPy port of the Elkady-Lignos SMF4B model, folder smf4_collapse_frame). Same IM definitions and record filters as
make_catalog_rec.py, with the first period of the frame in the usable-frequency rule. One horizontal component per recording,
chosen at random; the recordings are taken in a random order, so the first N are a random sample of all that qualify.
Resumable: results are saved as they arrive and finished runs are skipped on restart.
usage: python make_catalog_smf.py <dir with NGA####/ folders> <NGA_W1_meta_data.mat> <out.npz> <N> [nproc] [step: rec|half]"""
import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'smf4_collapse_frame'))
import numpy as np
from multiprocessing import Pool
from scipy.io import loadmat
import gm_sim as gs
from make_catalog_rec import read_at2, read_header, spectrum, M_MIN, RJB_MAX, DT_MAX

MODEL = 'smf4b_model'
SEED = 20261124
T_FREE = 5.0                       # free vibration after the record (s)
DRIFT_Y = 0.01                     # nominal yield story drift (pushover), used only to report the share of inelastic runs
STATUS = {'ok': 0, 'collapse': 1, 'not converged': 2, 'time limit': 3}

def frame():
    import importlib, smf_run as R
    return R, importlib.import_module(MODEL)

def frame_periods():
    R, M = frame(); f = R.Frame(M).build(); T = f.eigen(4); import openseespy.opensees as ops; ops.wipe()
    return np.array(T[:3]), np.array(f.h), float(f.mass)

def period_list(T):                # same layout as make_catalog_os.periods(): columns 0-9 span 0.2 T1 to 2 T1, column 10 is T1
    return np.concatenate([T[0] * np.geomspace(0.2, 2.0, 10), [T[0], T[1], T[2], 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0]])

def select(meta, root, T1):
    """One randomly chosen horizontal component of every recording that passes the filters, in random order."""
    M, Rjb, fl = [np.asarray(meta[k], float) for k in ('magnitude', 'Rjb', 'lowest_usable_freq')]
    F = [np.array([str(x) for x in meta[k]]) for k in ('Filename_1', 'Filename_2')]
    ok = (M >= M_MIN) & (Rjb >= 0) & (Rjb <= RJB_MAX) & (fl > 0) & (fl <= 1.0 / (2.0 * T1))
    rng = np.random.default_rng(SEED); jobs = []; n_comp = 0
    for i in np.where(ok)[0]:
        d = os.path.join(root, 'NGA%04d' % (i + 1))
        if not os.path.isdir(d): continue
        up = {f.upper(): f for f in os.listdir(d)}
        have = [(c + 1, up[F[c][i].replace('/', '_').replace('\\', '_').upper()]) for c in (0, 1) if F[c][i].replace('/', '_').replace('\\', '_').upper() in up]
        if not have: continue
        n_comp += len(have); c, f = have[int(rng.integers(len(have)))]
        jobs.append((int(i + 1), int(c), os.path.join(d, f)))
    order = rng.permutation(len(jobs))
    return [jobs[k] for k in order], n_comp

_TL = None; _STEP = 'rec'
def work(job):
    global _TL
    rsn, comp, path = job
    try:
        R, Mod = frame()
        a0, dt0, flag = read_at2(path)
        f = R.prepare(Mod)
        if _TL is None: _TL = period_list(np.array(f.T[:3]))
        sub = int(np.ceil(dt0 / DT_MAX - 1e-9)); dt = dt0 / sub
        a = np.interp(np.arange((len(a0) - 1) * sub + 1) * dt, np.arange(len(a0)) * dt0, a0) if sub > 1 else a0
        acc = a * gs.G                                                   # cm/s^2, as in the other catalogs
        pga, pgv, cav, ia, d595 = [float(x[0]) for x in gs.basic_ims(acc[None, :], dt)]
        sa = spectrum(acc, dt, _TL)
        dta = min(dt0, DT_MAX) if _STEP == 'rec' else 0.5 * dt0
        t0 = time.time(); r = f.dynamic(a0, dt0, scale=1.0, t_free=T_FREE, dt_analysis=dta, max_wall=1800.0)
        return dict(rsn=rsn, comp=comp, err='', dt0=dt0, dt=dt, npts=len(a), flag=flag, pga=pga, pgv=pgv, cav=cav, ia=ia, d595=d595, sa=sa,
                    psdr=r['psdr_max'], pfa=r['pfa_max'], EI=r['EI'] / f.mass, mu=r['psdr_max'] / DRIFT_Y, resid=float(np.nanmax(r['resid'])) if r['status'] == 'ok' else np.nan,
                    ok=STATUS[r['status']], drift=np.array(r['psdr']), pfaf=np.array(r['pfa']), roof=r['roof'], fallbacks=r['fallbacks'], wall=time.time() - t0, dta=dta, tend=r['t'])
    except Exception as e:
        return dict(rsn=rsn, comp=comp, err='%s: %s' % (type(e).__name__, e))

if __name__ == '__main__':
    root, matp, OUT, NRUN = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    NP = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    _STEP = sys.argv[6] if len(sys.argv) > 6 else 'rec'
    meta = loadmat(matp, squeeze_me=True, struct_as_record=False)
    T, h, mass = frame_periods(); Tl = period_list(T); NS = len(h)
    jobs_all, n_comp = select(meta, root, T[0]); NA = len(jobs_all); NRUN = min(NRUN, NA)
    keys = ['dt0', 'dt', 'pga', 'pgv', 'cav', 'ia', 'd595', 'psdr', 'pfa', 'EI', 'mu', 'resid', 'roof', 'wall', 'dta', 'tend']
    res = {k: np.full(NA, np.nan) for k in keys}; res['ok'] = np.full(NA, -1); res['npts'] = np.zeros(NA, int); res['flag'] = np.zeros(NA, int); res['fallbacks'] = np.zeros(NA, int)
    sa = np.full((NA, len(Tl)), np.nan); drift = np.full((NA, NS), np.nan); pfaf = np.full((NA, NS), np.nan); errs = []
    if os.path.exists(OUT):                                              # resume
        z = np.load(OUT, allow_pickle=True)
        assert len(z['rsn']) == NA and np.array_equal(z['rsn'], np.array([j[0] for j in jobs_all])) and str(z['step']) == _STEP, 'existing catalog does not match this selection'
        for k in keys + ['ok', 'npts', 'flag', 'fallbacks']: res[k] = z[k].copy()
        sa, drift, pfaf = z['sa'].copy(), z['drift'].copy(), z['pfaf'].copy()
    pos = {(j[0], j[1]): n for n, j in enumerate(jobs_all)}
    todo = [j for n, j in enumerate(jobs_all[:NRUN]) if res['ok'][n] < 0]
    dur = np.array([(lambda n, d, hh: n * d)(*read_header(j[2])) for j in todo]); todo = [todo[i] for i in np.argsort(-dur)]      # longest first
    print('recordings that qualify: %d (%d horizontal components); in this sample: %d; to run now: %d; step: %s' % (NA, n_comp, NRUN, len(todo), _STEP), flush=True)
    rsn = np.array([j[0] for j in jobs_all]); comp = np.array([j[1] for j in jobs_all]); i = rsn - 1
    f1 = np.array([str(x) for x in meta['Filename_1']]); Mag = np.asarray(meta['magnitude'], float)
    Rr = np.asarray(meta['closest_D'], float)[i]; Rr = np.where(Rr > 0, Rr, np.nan)       # zero codes a missing value
    def save():
        np.savez(OUT + '.tmp.npz', Tlist=Tl, sa=sa, drift=drift, pfaf=pfaf, bldT=T, h=h, mass=mass, model=MODEL, step=_STEP, n_sample=NRUN, n_components_qualifying=n_comp,
                 in_sample=np.arange(NA) < NRUN, rsn=rsn, comp=comp, event=np.array([f1[k].split('/')[0].upper() for k in i]),
                 fname=np.array([os.path.basename(j[2]) for j in jobs_all]), eqid=np.array(['%s_M%.2f' % (f1[k].split('/')[0].upper(), Mag[k]) for k in i]),
                 M=Mag[i], R=np.asarray(meta['Rjb'], float)[i], Rrup=Rr, Vs30=np.asarray(meta['soil_Vs30'], float)[i],
                 flow=np.asarray(meta['lowest_usable_freq'], float)[i], mech=np.asarray(meta['mechanism'], float)[i], **res)
        os.replace(OUT + '.tmp.npz', OUT)
    t0 = time.time(); done = 0
    with Pool(NP) as pool:
        for o in pool.imap_unordered(work, todo, chunksize=1):
            n = pos[(o['rsn'], o['comp'])]; done += 1
            if o['err']: errs.append((o['rsn'], o['comp'], o['err'])); res['ok'][n] = 9
            else:
                for k in keys + ['ok', 'npts', 'flag', 'fallbacks']: res[k][n] = o[k]
                sa[n] = o['sa']; drift[n] = o['drift']; pfaf[n] = o['pfaf']
            if done % 20 == 0 or done == len(todo):
                save(); print('done %d/%d  %.0f s  (collapse %d, not converged %d, errors %d)' % (done, len(todo), time.time() - t0,
                              int((res['ok'] == 1).sum()), int((res['ok'] == 2).sum()), len(errs)), flush=True)
    save()
    print('saved %s  total %.0f s  errors: %d' % (OUT, time.time() - t0, len(errs)))
    for e in errs[:20]: print('  ERR', e)
