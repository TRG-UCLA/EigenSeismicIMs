"""Two-component measures of the IMs of a recorded suite: RotD50 (Boore 2010) and the geometric mean of the two as-recorded
horizontal components, for the recordings of a catalog made by make_catalog_rec.py or make_catalog_smf.py.

For a rotation angle theta the rotated component is a1 cos(theta) + a2 sin(theta), with a1 and a2 the two as-recorded horizontal
components, taken as orthogonal and simultaneous. An IM is evaluated for theta = 0, 1, ..., 179 degrees with the routines and the
time step of the catalogs; RotD50, RotD00 and RotD100 are the median, the minimum and the maximum over the 180 angles. For the
spectral ordinates the oscillator responses to the two components are combined, which is exact for a linear oscillator. If the two
files differ in length, the common initial part is used.

Check of the pairing: the workspace of the record set tabulates an orientation-independent spectrum for each recording (field
Sa_RotD50). For this record set it is a geometric-mean measure of the GMRotI50 type (Boore et al. 2006), not RotD50: it equals
the geometric mean of the spectra of the two components rotated through one period-independent angle. For each recording the
script finds the angle that best reproduces the tabulated spectrum and stores the largest deviation over the usable periods
(gm_dev); a small value shows that the two files are the orthogonal, simultaneous components of one recording.

usage: python make_catalog_rotd.py <dir with NGA####/ folders> <NGA_W1_meta_data.mat> <catalog.npz> <out.npz> [nproc] [limit] [files.txt]
With files.txt (lines NGA####/<file>, as results/ida_p695_files.txt) the recordings are those of the list; the catalog then
only supplies the periods."""
import sys, os, re, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
from scipy.io import loadmat
from scipy.signal import lfilter
from scipy.spatial import ConvexHull
import gm_sim as gs
from make_catalog_rec import read_at2, DT_MAX

TH = np.deg2rad(np.arange(180.0)); ROT = np.vstack([np.cos(TH), np.sin(TH)])        # 2 x 180
IMS = ('pga', 'pgv', 'cav', 'ia', 'd595')
STAT = ('rd50', 'rd00', 'rd100', 'c1', 'c2', 'f1', 'f2')        # f1, f2: each component over its own full length, as in the catalogs

def rot_peak(x1, x2, brute=False):
    """max over time of |x1 cos(theta) + x2 sin(theta)| for the 180 angles. Only the vertices of the convex hull of the
    trajectory (x1, x2) can be maxima, so the hull is used when it exists; brute=True uses every sample."""
    P = np.column_stack([x1, x2])
    if not brute:
        try: P = P[ConvexHull(P).vertices]
        except Exception: pass                                                    # degenerate trajectory: use every sample
    return np.abs(P @ ROT).max(axis=0)

def summ(v):
    """RotD50, RotD00, RotD100, and the values of the two as-recorded components (theta = 0 and 90 degrees) over the common
    length; the last two entries (each component over its own full length) are filled in by work()."""
    return np.array([np.median(v), v.min(), v.max(), v[0], v[90], v[0], v[90]])

def sdof_filters(Tl, dt):
    A, B, C, D, Ap, Bp, Cp, Dp, k = gs.sdof_coeffs(np.asarray(Tl, float), 0.05, dt)
    return [([D[j], C[j] - Bp[j] * D[j] + B[j] * Dp[j], B[j] * Cp[j] - Bp[j] * C[j]], [1.0, -(A[j] + Bp[j]), A[j] * Bp[j] - B[j] * Ap[j]]) for j in range(len(k))], k

def one_component(a, d0):
    """IMs of one as-recorded component over its full length, exactly as make_catalog_rec.work."""
    sub = int(np.ceil(d0 / DT_MAX - 1e-9)); dt = d0 / sub
    if sub > 1: a = np.interp(np.arange((len(a) - 1) * sub + 1) * dt, np.arange(len(a)) * d0, a)
    acc = a * gs.G; F, k = sdof_filters(_TL, dt)
    return [float(x[0]) for x in gs.basic_ims(acc[None, :], dt)], np.array([np.abs(lfilter(b, a_, -acc)).max() * k[j] for j, (b, a_) in enumerate(F)])

def azimuth(name):
    """Orientation token at the end of a PEER file name: an azimuth in degrees, or a letter code. Returns (token, degrees or None)."""
    s = os.path.splitext(os.path.basename(name))[0].upper()
    m = re.search(r'(\d{3})$', s)
    if m: return m.group(1), float(m.group(1))
    m = re.search(r'[-_]?(NS|EW|N|S|E|W|L|T|LN|TR)$', s)
    if m:
        t = m.group(1); return t, {'N': 0.0, 'S': 180.0, 'E': 90.0, 'W': 270.0, 'NS': 0.0, 'EW': 90.0}.get(t)
    return s[-4:], None

_TL = None
def work(job):
    rsn, p1, p2 = job
    try:
        a1, d1, f1 = read_at2(p1); a2, d2, f2 = read_at2(p2)
        if abs(d1 - d2) > 1e-9 * d1: raise ValueError('time steps differ: %g, %g' % (d1, d2))
        n1, n2 = len(a1), len(a2); n = min(n1, n2); full = [one_component(a1, d1), one_component(a2, d2)] if n1 != n2 else None
        a1 = a1[:n]; a2 = a2[:n]
        sub = int(np.ceil(d1 / DT_MAX - 1e-9)); dt = d1 / sub
        if sub > 1:
            t = np.arange((n - 1) * sub + 1) * dt; t0 = np.arange(n) * d1
            a1 = np.interp(t, t0, a1); a2 = np.interp(t, t0, a2)
        acc = np.vstack([a1, a2]) * gs.G                                             # cm/s^2
        out = dict(rsn=rsn, err='', dt0=d1, dt=dt, n1=n1, n2=n2, npts=acc.shape[1], flag=f1 + f2)
        vel = np.cumsum(acc, axis=1) * dt
        out['pga'] = summ(rot_peak(acc[0], acc[1])); out['pgv'] = summ(rot_peak(vel[0], vel[1]))
        R = acc.T @ ROT                                                              # nt x 180 rotated accelerations
        out['cav'] = summ(np.abs(R).sum(axis=0) * dt)
        e = np.cumsum(R ** 2, axis=0) * dt; del R
        out['ia'] = summ(np.pi / (2 * gs.G) * e[-1])
        en = e / e[-1]; del e
        out['d595'] = summ(((en < 0.95).sum(axis=0) - (en < 0.05).sum(axis=0)) * dt); del en
        F, k = sdof_filters(_TL, dt); sa = np.empty((len(k), len(STAT)))
        for j, (b, a) in enumerate(F):                                               # same filter as make_catalog_rec.spectrum
            u = lfilter(b, a, -acc, axis=1)
            sa[j] = summ(rot_peak(u[0], u[1]) * k[j])
        if full is not None:                                                         # unequal lengths: full-length values of each component
            for q in (0, 1):
                for name, v in zip(IMS, full[q][0]): out[name][5 + q] = v
                sa[:, 5 + q] = full[q][1]
        out['sa'] = sa
        dev, ang, nchk = np.nan, -1, 0
        if rsn in _TAB:                                                              # check against the tabulated GMRotI50-type spectrum
            Tc, tab = _TAB[rsn]
            if len(Tc) >= 5:
                F, k = sdof_filters(Tc, dt); S = np.empty((len(Tc), 180))
                for j, (b, a) in enumerate(F):
                    u = lfilter(b, a, -acc, axis=1); S[j] = rot_peak(u[0], u[1]) * k[j]
                GM = np.sqrt(S[:, :90] * S[:, 90:])                                  # geometric mean of two orthogonal rotated components
                d = np.max(np.abs(np.log(tab[:, None] * gs.G / GM)), axis=0)
                dev, ang, nchk = float(d.min()), int(d.argmin()), len(Tc)
                out['rd50_dev'] = float(np.max(np.abs(np.log(tab * gs.G / np.median(S, axis=1)))))
        out.update(gm_dev=dev, gm_ang=ang, gm_n=nchk)
        return out
    except Exception as ex:
        return dict(rsn=rsn, err='%s: %s' % (type(ex).__name__, ex))

_TAB = {}
def _init(Tl, tab):
    global _TL, _TAB
    _TL = Tl; _TAB = tab

if __name__ == '__main__':
    root, matp, CAT, OUT = sys.argv[1:5]; NP = int(sys.argv[5]) if len(sys.argv) > 5 else 2; LIM = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    LIST = sys.argv[7] if len(sys.argv) > 7 else None
    meta = loadmat(matp, squeeze_me=True, struct_as_record=False)
    c = np.load(CAT, allow_pickle=True); Tl = np.asarray(c['Tlist'], float)
    used = np.isfinite(c['psdr'])                                                    # components that were analyzed
    F = [np.array([str(x) for x in meta[k]]) for k in ('Filename_1', 'Filename_2')]
    jobs = []; nofile = []; names = {}
    rs_all = np.unique(c['rsn'][used]) if LIST is None else np.unique([int(l.split('/')[0][3:]) for l in open(LIST) if l.strip()])
    for r in rs_all:
        d = os.path.join(root, 'NGA%04d' % r)
        up = {f.upper(): f for f in os.listdir(d)} if os.path.isdir(d) else {}
        f = [up.get(F[k][r - 1].replace('/', '_').replace('\\', '_').upper()) for k in (0, 1)]
        if None in f: nofile.append(int(r)); continue
        jobs.append((int(r), os.path.join(d, f[0]), os.path.join(d, f[1]))); names[int(r)] = f
    print('recordings in the %s: %d; with both horizontal files: %d; without: %d' % ('catalog' if LIST is None else 'list', len(rs_all), len(jobs), len(nofile)), flush=True)
    if LIM: jobs = jobs[:: max(1, len(jobs) // LIM)][:LIM]
    N = len(jobs)
    Tm = np.asarray(meta['Periods'], float); Stab = np.asarray(meta['Sa_RotD50'], float); fl = np.asarray(meta['lowest_usable_freq'], float)
    csel = np.where((Tm >= 0.05) & (Tm <= 5.0))[0][::3]; tabs = {}
    for r, _, _ in jobs:                                                             # tabulated spectrum (g) at the usable check periods
        t = Stab[r - 1][csel]; use = np.isfinite(t) & (t > 0) & (Tm[csel] <= (1.0 / fl[r - 1] if fl[r - 1] > 0 else np.inf))
        tabs[r] = (Tm[csel][use], t[use])
    res = {k: np.full((N, len(STAT)), np.nan) for k in IMS}; sa = np.full((N, len(Tl), len(STAT)), np.nan)
    meta_i = {k: np.zeros(N, int) for k in ('n1', 'n2', 'npts', 'flag', 'gm_ang', 'gm_n')}; dt0 = np.full(N, np.nan); dt = np.full(N, np.nan)
    gm_dev = np.full(N, np.nan); rd50_dev = np.full(N, np.nan)
    pos = {j[0]: n for n, j in enumerate(jobs)}; errs = []; t0 = time.time(); done = 0
    with Pool(NP, initializer=_init, initargs=(Tl, tabs)) as pool:
        for o in pool.imap_unordered(work, jobs, chunksize=4):
            n = pos[o['rsn']]; done += 1
            if o['err']: errs.append((o['rsn'], o['err']))
            else:
                for k in IMS: res[k][n] = o[k]
                sa[n] = o['sa']; dt0[n] = o['dt0']; dt[n] = o['dt']; gm_dev[n] = o['gm_dev']; rd50_dev[n] = o.get('rd50_dev', np.nan)
                for k in meta_i: meta_i[k][n] = o[k]
            if done % 200 == 0 or done == N: print('done %d/%d  %.0fs' % (done, N, time.time() - t0), flush=True)
    rsn = np.array([j[0] for j in jobs]); i = rsn - 1
    S = Stab[i]; sa_meta = np.full((N, len(Tl)), np.nan)
    for n in range(N):                                                               # tabulated orientation-independent spectra (g -> cm/s^2) at our periods
        if np.all(np.isfinite(S[n])) and np.all(S[n] > 0): sa_meta[n] = np.exp(np.interp(np.log(Tl), np.log(Tm), np.log(S[n]))) * gs.G
    az = [[azimuth(names[r][k]) for k in (0, 1)] for r in rsn]
    np.savez(OUT, Tlist=Tl, stat=np.array(STAT), rsn=rsn, sa=sa, sa_meta_oi=sa_meta, gm_dev=gm_dev, rd50_dev=rd50_dev, dt0=dt0, dt=dt, nofile=np.array(nofile, int),
             fname1=np.array([names[r][0] for r in rsn]), fname2=np.array([names[r][1] for r in rsn]),
             az1=np.array([a[0][0] for a in az]), az2=np.array([a[1][0] for a in az]),
             azdeg1=np.array([np.nan if a[0][1] is None else a[0][1] for a in az]), azdeg2=np.array([np.nan if a[1][1] is None else a[1][1] for a in az]),
             **res, **meta_i)
    print('saved %s  total %.0fs  errors: %d' % (OUT, time.time() - t0, len(errs)))
    for e in errs[:20]: print('  ERR', e)
