"""Recorded ground motions (PEER NGA database, 2005 record set) -> IMs and OpenSees (MDOF-LU C1H, 8-story) demands.
Same IM and demand definitions as make_catalog_os.py. Each horizontal component is treated as one ground motion, as recorded.
usage: python make_catalog_rec.py <dir with NGA####/ folders> <NGA_W1_meta_data.mat> <out.npz> [nproc] [limit]"""
import sys, os, re, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
from scipy.io import loadmat
from scipy.signal import lfilter
import gm_sim as gs
from osmodel import MDOFLU
from make_catalog_os import periods, HTYPE, NSTORY

DT_MAX = 0.005                     # analysis and IM time step never coarser than the synthetic suite's
M_MIN, RJB_MAX = 5.5, 80.0         # same magnitude and distance range as the synthetic suite
_NUM = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?')

def read_header(path):
    with open(path, 'r', errors='replace') as f:
        h = [f.readline() for _ in range(4)]
    mm = re.search(r'NPTS\s*=\s*(\d+)\s*,\s*DT\s*=\s*([0-9.Ee+-]+)', h[3], re.I)
    if mm: return int(mm.group(1)), float(mm.group(2)), h
    tok = h[3].replace(',', ' ').split(); return int(tok[0]), float(tok[1]), h

def read_at2(path):
    """Returns acceleration (g), dt (s), flag (0 ok, 1 = number of values differs from NPTS)."""
    npts, dt, h = read_header(path)
    if 'UNITS OF G' not in h[2].upper(): raise ValueError('unexpected units line: ' + h[2].strip())
    with open(path, 'r', errors='replace') as f:
        for _ in range(4): f.readline()
        body = f.read()
    try: a = np.array(body.split(), float)
    except ValueError: a = np.array([x.replace('D', 'E').replace('d', 'e') for x in _NUM.findall(body)], float)
    flag = int(len(a) != npts)
    if len(a) < 0.98 * npts: raise ValueError('only %d of %d values' % (len(a), npts))
    return a[:npts], dt, flag

def spectrum(acc, dt, Tl, xi=0.05):
    """Pseudo-spectral acceleration by the same exact piecewise-linear recursion as gs.response_spectrum, written as an IIR filter."""
    A, B, C, D, Ap, Bp, Cp, Dp, k = gs.sdof_coeffs(np.asarray(Tl, float), xi, dt)
    p = -np.asarray(acc, float); out = np.empty(len(k))
    for j in range(len(k)):
        b = [D[j], C[j] - Bp[j] * D[j] + B[j] * Dp[j], B[j] * Cp[j] - Bp[j] * C[j]]
        a = [1.0, -(A[j] + Bp[j]), A[j] * Bp[j] - B[j] * Ap[j]]
        out[j] = np.abs(lfilter(b, a, p)).max() * k[j]
    return out

def select(meta, root):
    M, Rjb, fl = [np.asarray(meta[k], float) for k in ('magnitude', 'Rjb', 'lowest_usable_freq')]
    F = [np.array([str(x) for x in meta[k]]) for k in ('Filename_1', 'Filename_2')]
    T1 = MDOFLU(HTYPE, NSTORY).periods(1)[0]
    ok = (M >= M_MIN) & (Rjb >= 0) & (Rjb <= RJB_MAX) & (fl > 0) & (fl <= 1.0 / (2.0 * T1))
    jobs = []
    for i in np.where(ok)[0]:
        d = os.path.join(root, 'NGA%04d' % (i + 1))
        if not os.path.isdir(d): continue
        up = {f.upper(): f for f in os.listdir(d)}
        for c in (0, 1):
            f = up.get(F[c][i].replace('/', '_').replace('\\', '_').upper())
            if f is not None: jobs.append((i + 1, c + 1, os.path.join(d, f)))
    return jobs

_B = None; _TL = None
def work(job):
    global _B, _TL
    if _B is None: _B = MDOFLU(HTYPE, NSTORY); _TL = periods()
    rsn, comp, path = job
    try:
        a, dt0, flag = read_at2(path)
        sub = int(np.ceil(dt0 / DT_MAX - 1e-9)); dt = dt0 / sub
        if sub > 1: a = np.interp(np.arange((len(a) - 1) * sub + 1) * dt, np.arange(len(a)) * dt0, a)
        acc = a * gs.G                                                   # cm/s^2
        pga, pgv, cav, ia, d595 = [float(x[0]) for x in gs.basic_ims(acc[None, :], dt)]
        sa = spectrum(acc, dt, _TL)
        o = _B.run(acc * 0.01, dt, tag='r%d_%d' % (rsn, comp))
        return dict(rsn=rsn, comp=comp, err='', dt0=dt0, dt=dt, npts=len(a), flag=flag, pga=pga, pgv=pgv, cav=cav, ia=ia, d595=d595, sa=sa,
                    psdr=o['psdr'], pfa=o['pfa_max'], EI=o['EI'], mu=o['mu'], resid=o['resid'], ok=o['ok'], drift=o['drift'], pfaf=o['pfa'])
    except Exception as e:
        return dict(rsn=rsn, comp=comp, err='%s: %s' % (type(e).__name__, e))

if __name__ == '__main__':
    root, matp, OUT = sys.argv[1:4]; NP = int(sys.argv[4]) if len(sys.argv) > 4 else 2; LIM = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    meta = loadmat(matp, squeeze_me=True, struct_as_record=False)
    jobs = select(meta, root)
    dur = np.array([(lambda n, d, h: n * d)(*read_header(j[2])) for j in jobs])
    if LIM: pick = np.random.default_rng(1).choice(len(jobs), LIM, replace=False); jobs = [jobs[i] for i in pick]; dur = dur[pick]
    jobs = [jobs[i] for i in np.argsort(-dur)]                           # longest first
    N = len(jobs); Tl = periods(); print("components to run:", N, " records:", len({j[0] for j in jobs}), flush=True)
    keys = ['dt0', 'dt', 'pga', 'pgv', 'cav', 'ia', 'd595', 'psdr', 'pfa', 'EI', 'mu', 'resid']
    res = {k: np.full(N, np.nan) for k in keys}; res['ok'] = np.full(N, -1); res['npts'] = np.zeros(N, int); res['flag'] = np.zeros(N, int)
    sa = np.full((N, len(Tl)), np.nan); drift = np.full((N, NSTORY), np.nan); pfaf = np.full((N, NSTORY), np.nan)
    pos = {(j[0], j[1]): n for n, j in enumerate(jobs)}; errs = []; t0 = time.time(); done = 0
    with Pool(NP) as pool:
        for o in pool.imap_unordered(work, jobs, chunksize=4):
            n = pos[(o['rsn'], o['comp'])]; done += 1
            if o['err']: errs.append((o['rsn'], o['comp'], o['err']))
            else:
                for k in keys + ['ok', 'npts', 'flag']: res[k][n] = o[k]
                sa[n] = o['sa']; drift[n] = o['drift']; pfaf[n] = o['pfaf']
            if done % 200 == 0 or done == N: print("done %d/%d  %.0fs" % (done, N, time.time() - t0), flush=True)
    rsn = np.array([j[0] for j in jobs]); comp = np.array([j[1] for j in jobs]); i = rsn - 1
    f1 = np.array([str(x) for x in meta['Filename_1']])
    Tm = np.asarray(meta['Periods'], float)
    def meta_sa(key):                                                    # tabulated 5%-damped spectra (g -> cm/s^2) at our periods
        S = np.asarray(meta[key], float)[i]; out = np.full((N, len(Tl)), np.nan)
        for n in range(N):
            if np.all(np.isfinite(S[n])) and np.all(S[n] > 0): out[n] = np.exp(np.interp(np.log(Tl), np.log(Tm), np.log(S[n]))) * gs.G
        return out
    s1, s2 = meta_sa('Sa_1'), meta_sa('Sa_2'); sa_meta = np.where((comp == 1)[:, None], s1, s2)
    Rr = np.asarray(meta['closest_D'], float)[i]; Rr = np.where(Rr > 0, Rr, np.nan)       # zero codes a missing value
    Mag = np.asarray(meta['magnitude'], float)
    b = MDOFLU(HTYPE, NSTORY)
    np.savez(OUT, Tlist=Tl, sa=sa, sa_meta=sa_meta, drift=drift, pfaf=pfaf, bldT=b.periods(3), dy=b.dy, Sy=b.Sy, K0=b.K0, h=b.h,
             rsn=rsn, comp=comp, event=np.array([f1[k].split('/')[0].upper() for k in i]), fname=np.array([os.path.basename(j[2]) for j in jobs]),
             eqid=np.array(['%s_M%.2f' % (f1[k].split('/')[0].upper(), Mag[k]) for k in i]),      # earthquake = event directory and magnitude
             M=Mag[i], R=np.asarray(meta['Rjb'], float)[i], Rrup=Rr,
             Vs30=np.asarray(meta['soil_Vs30'], float)[i], flow=np.asarray(meta['lowest_usable_freq'], float)[i],
             mech=np.asarray(meta['mechanism'], float)[i], **res)
    print("saved %s  total %.0fs  errors: %d  non-converged: %d" % (OUT, time.time() - t0, len(errs), int((res['ok'] > 0).sum())))
    for e in errs[:20]: print("  ERR", e)
