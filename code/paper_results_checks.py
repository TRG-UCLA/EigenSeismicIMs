"""Checks of the record-set design, the response regime, the demand-hazard test, sufficiency, the candidate set, the weights, and damping.

A  Record-set design: the eigen-analysis with the moments of the population of motions at the hypothetical site of the
   demand-hazard test (importance weights), and with those of the strong-motion subset; the form of Section R1.7 of the
   technical report, which combines regression coefficients from one record set with the IM covariance of another.
B  Response regime: the statistics of Table 3 of the paper within the yielding and the elastic records; local dispersion at the demand
   levels of the hazard test; the frame beyond a drift of 1%.
C  Demand-hazard test: effective sample size of the benchmark; the error split into offset and scatter; and estimates in
   which the form of the demand model plays no part (monotone nonparametric regression of the exceedance indicator).
D  Sufficiency: a test of correct size (the scenario variable entered in the regression beside the IM), next to the customary
   one, in the same clouds; further variables (V_S30, duration); the collapse intensity against the scale factor.
E  A larger candidate set for the demands: S_a(T_2) and S_a(2 T_1) added to the four IMs.
F  Weights from the sensitivity of the exceedance rate to the dispersion (closed form of Cornell et al., 2002).
G  Stiffness of the Rayleigh damping of the shear building: statistics of the run of damping_check.py (a random sample of the
   simulated motions analyzed with the stiffness-proportional part on the committed tangent stiffness).

Usage: python paper_results_checks.py catalog_os.npz catalog_rec.npz catalog_smf.npz results_dir [fast]
Reads results.json and results_smf.json in results_dir and writes results_checks.json there. Every block has its own random stream."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.stats import norm, t as tdist, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from cim import *
from suite_stats import *          # LAM, SETS, SINGLES, IDX_NP, rms, load, stats, transfer

CATS, CATR, CATF, OUT = sys.argv[1:5]
FAST = len(sys.argv) > 5 and sys.argv[5] == 'fast'
RES0 = json.load(open(os.path.join(OUT, 'results.json'))); RESF = json.load(open(os.path.join(OUT, 'results_smf.json')))
Ds = load(CATS); Dr = load(CATR); Df = load(CATF)
RES = {}
N = Ds['N']; M = Ds['M']; R = Ds['R']; lnR = np.log(R); Dm = Ds['Dm']; mu = Ds['mu']; X = Ds['X']; lsa = Ds['lsa']
assert N == RES0['suite']['N']
x4 = np.column_stack([X[n] for n in SETS['4']]); x2 = np.column_stack([X[n] for n in SETS['2']])
DN = ['PSDR', 'PFA', 'VE']; RP = [475, 2475]
E1 = np.array([1.0, 0, 0, 0])

# ---------------------------------------------------------------- site of the demand-hazard test (as in block 6 of paper_results.py)
w = 10.0 ** (-(M - 5.5)) * R; w /= w.sum()
pga_g = np.exp(X['PGA']) / 981.0; NU = (1 / 475.0) / float(np.sum(w[pga_g > 0.4]))
def haz_level(v, maf, wt=w):
    o = np.argsort(-v); cw = np.cumsum(wt[o]) * NU; return v[o][np.searchsorted(cw, maf)]
lev = np.array([[haz_level(Dm[:, k], 1 / rp) for rp in RP] for k in range(3)])
true = np.array([[NU * np.sum(w[Dm[:, k] > lev[k, j]]) for j in range(2)] for k in range(3)])
assert np.allclose(np.exp(lev), RES0['risk']['levels'], rtol=1e-10) and np.allclose(true, RES0['risk']['true'], rtol=1e-10) and abs(NU - RES0['risk']['nu']) < 1e-12
STRONG = (M >= 6.5) & (R <= 40)

# ---------------------------------------------------------------- moment forms (population weights, no small-sample factor)
def wmom(Xm, Dmat, wt):
    wt = wt / wt.sum(); Xc = Xm - wt @ Xm; Dc = Dmat - wt @ Dmat
    return (Xc * wt[:, None]).T @ Xc, (Dc * wt[:, None]).T @ Xc, wt @ Dc ** 2          # S, C (rows c_k), s2
def b2_scalar(a, S, C, s2): return s2 - (C @ a) ** 2 / (a @ S @ a)
def b2_vector(V, S, C, s2): return s2 - np.einsum('ki,ij,kj->k', C @ V, np.linalg.inv(V.T @ S @ V), C @ V)
def J_of(a, S, C, s2): return float(np.mean(b2_scalar(a, S, C, s2)))
def wb2(z, Dmat, wt):
    """Squared dispersions of the weighted regression of each demand on the scalar z."""
    wt = wt / wt.sum(); zc = z - wt @ z; Dc = Dmat - wt @ Dmat
    return wt @ Dc ** 2 - (wt @ (Dc * zc[:, None])) ** 2 / (wt @ zc ** 2)
def norm1(a): return (a / a.sum()).tolist()

# =================================================================== A. record-set design
def design(S, C, s2, n):
    """Statistics of one record-set design from its moments. The dispersions are given as standard errors of the regressions (divisors n-2, n-3 and n-5
    for one, two and four regressors), as everywhere in the paper; with importance weights n is the number of records of the suite."""
    A = separate_optima(S, C); nu, V = joint_eigen(S, C, LAM); a = V[:, 0]; G = A @ S @ A.T
    e = np.einsum('ki,ki->k', np.linalg.solve(S, C.T).T, C); fs, fv, fo = n / (n - 2.0), n / (n - 3.0), n / (n - 5.0); bmin2 = fo * (s2 - e)
    bj = fs * b2_scalar(a, S, C, s2); bS = fs * b2_scalar(E1, S, C, s2); bv = fv * b2_vector(V[:, :2], S, C, s2); tot = float(LAM @ s2)
    sd = np.sqrt(np.diag(S)); cor = S / np.outer(sd, sd)
    out = dict(w_joint=norm1(a), w_sep=[norm1(A[k]) for k in range(3)], g=[float(G[0, 1]), float(G[0, 2]), float(G[1, 2])],
               nu=nu[:3].tolist(), share1=float(nu[0] / nu[:3].sum()), s2=s2.tolist(), sd_im=sd.tolist(),
               corr_im_min=float(np.min(cor[np.triu_indices(4, 1)])), corr_im_max=float(np.max(cor[np.triu_indices(4, 1)])),
               beta_Sa=np.sqrt(bS).tolist(), beta_joint=np.sqrt(bj).tolist(), beta_vec2=np.sqrt(bv).tolist(), beta_min=np.sqrt(bmin2).tolist(),
               rms_Sa=rms(np.sqrt(bS)), rms_joint=rms(np.sqrt(bj)), rms_vec2=rms(np.sqrt(bv)), rms_opt=rms(np.sqrt(bmin2)),
               pred_rms=[float(np.sqrt(max(tot - nu[:r].sum(), 0))) for r in (1, 2, 3)],
               inflation=(bj / bmin2).tolist(), phi_Sa=float(np.mean(bS) / np.mean(bj)), phi_vec2=float(np.mean(bv) / np.mean(bj)), phi_opt=float(np.mean(bmin2) / np.mean(bj)))
    out['red_joint'] = 1 - out['rms_joint'] / out['rms_Sa']; out['red_vec2_vs_joint'] = 1 - out['rms_vec2'] / out['rms_joint']
    return out, dict(S=S, C=C, s2=s2, a=a, A=A, V=V)
ones = np.ones(N)
DES = {'uniform': (np.arange(N), ones), 'hazard': (np.arange(N), w), 'strong': (np.where(STRONG)[0], ones[STRONG])}
A_ = {}; OBJ = {}
for nm, (I, wt) in DES.items():
    S, C, s2 = wmom(x4[I], Dm[I], wt); A_[nm], OBJ[nm] = design(S, C, s2, len(I)); A_[nm]['n'] = int(len(I)); fs_ = len(I) / (len(I) - 2.0)
    z_avg = X['Sa_avg'][I]; z_np = lsa[I, 10] + 0.4 * (lsa[I][:, IDX_NP].mean(1) - lsa[I, 10])
    Js = np.mean(b2_scalar(OBJ[nm]['a'], S, C, s2))
    A_[nm]['phi_Sa_avg'] = float(np.mean(wb2(z_avg, Dm[I], wt)) / Js); A_[nm]['phi_INp'] = float(np.mean(wb2(z_np, Dm[I], wt)) / Js)
    A_[nm]['rms_INp'] = rms(np.sqrt(fs_ * wb2(z_np, Dm[I], wt))); A_[nm]['rms_Sa_avg'] = rms(np.sqrt(fs_ * wb2(z_avg, Dm[I], wt))); A_[nm]['frac_yield'] = float(np.sum((wt / wt.sum()) * (mu[I] > 1)))
    A_[nm]['M_mean'] = float(np.sum((wt / wt.sum()) * M[I])); A_[nm]['R_mean'] = float(np.sum((wt / wt.sum()) * R[I]))
# the uniform design must reproduce the paper (moment form, so agreement to the fourth digit)
assert np.allclose(A_['uniform']['w_joint'], RES0['case']['4']['w_joint'], atol=1e-9)
for key_, ref_ in (('rms_joint', RES0['case']['4']['row_joint']['rms']), ('rms_Sa', RES0['singles']['Sa(T1)']['rms']), ('rms_vec2', RES0['case']['4']['row_vec2']['rms']),
                   ('rms_opt', RES0['case']['4']['row_all']['rms']), ('rms_INp', RES0['named']['INp']['rms']), ('rms_Sa_avg', RES0['named']['Sa_avg']['rms'])):
    assert abs(A_['uniform'][key_] - ref_) < 1e-9, (key_, A_['uniform'][key_], ref_)
def cost(a, o): return float(J_of(a, o['S'], o['C'], o['s2']) / J_of(o['a'], o['S'], o['C'], o['s2']) - 1)
A_['cost'] = {'%s_on_%s' % (f, t): cost(OBJ[f]['a'], OBJ[t]) for f in DES for t in DES if f != t}          # exponents of f used in the population t
A_['cost_vec2'] = {'%s_on_%s' % (f, t): float(np.mean(b2_vector(OBJ[f]['V'][:, :2], OBJ[t]['S'], OBJ[t]['C'], OBJ[t]['s2'])) / np.mean(b2_vector(OBJ[t]['V'][:, :2], OBJ[t]['S'], OBJ[t]['C'], OBJ[t]['s2'])) - 1)
                   for f in DES for t in DES if f != t}
A_['cost_sep'] = {'%s_on_%s' % (f, t): [float(b2_scalar(OBJ[f]['A'][k], OBJ[t]['S'], OBJ[t]['C'], OBJ[t]['s2'])[k] / b2_scalar(OBJ[t]['A'][k], OBJ[t]['S'], OBJ[t]['C'], OBJ[t]['s2'])[k] - 1) for k in range(3)]
                  for f in DES for t in DES if f != t}                                                     # per-demand optima of f used in t: increase of each squared dispersion
# the form of Section R1.7 of the technical report: coefficients B of the regressions of the demands on x from one record set, IM covariance from the target
def target_form(B, St):
    Nt = St @ (B.T * LAM) @ B @ St; nu, V = eigh(Nt, St); a = V[:, np.argmax(nu)]; return a * np.sign(a @ (St @ B.sum(0)))
Bu = np.linalg.solve(OBJ['uniform']['S'], OBJ['uniform']['C'].T).T                                         # rows b_k
A_['target_form'] = {}
for t in ('hazard', 'strong'):
    at = target_form(Bu, OBJ[t]['S']); A_['target_form']['uniform_to_' + t] = dict(w=norm1(at), cost=cost(at, OBJ[t]), cost_direct=A_['cost']['uniform_on_' + t])
# across suites: regression coefficients of the simulated suite, IM covariance of the recorded suite, and the reverse
xr4 = np.column_stack([Dr['X'][n] for n in SETS['4']]); Sr, Cr, s2r = wmom(xr4, Dr['Dm'], np.ones(Dr['N'])); dr_, OBJ['recorded'] = design(Sr, Cr, s2r, Dr['N'])
Br = np.linalg.solve(Sr, Cr.T).T
at = target_form(Bu, Sr); A_['target_form']['simulated_to_recorded'] = dict(w=norm1(at), cost=cost(at, OBJ['recorded']), cost_direct=cost(OBJ['uniform']['a'], OBJ['recorded']))
at = target_form(Br, OBJ['uniform']['S']); A_['target_form']['recorded_to_simulated'] = dict(w=norm1(at), cost=cost(at, OBJ['uniform']), cost_direct=cost(OBJ['recorded']['a'], OBJ['uniform']))
A_['recorded'] = dict(w_joint=dr_['w_joint'], rms_joint=dr_['rms_joint'], g=dr_['g'])
RES['design'] = A_

# =================================================================== B. response regime
def slim(o, o_all=None):
    rows = {'Sa(T1)': o['singles']['Sa(T1)'], 'PGA': o['singles']['PGA'], 'PGV': o['singles']['PGV'], 'CAV': o['singles']['CAV'],
            'Cordova': o['named']['Cordova'], 'INp': o['named']['INp'], 'Sa_avg': o['named']['Sa_avg'], 'Fajfar': o['named']['Fajfar'],
            'PCA': o['existing']['PCA'], 'PLS': o['existing']['PLS'], 'CCA': o['existing']['CCA'], 'CCA2': o['existing']['CCA2'],
            'joint2': o['case2']['joint'], 'joint4': o['case4']['joint'], 'vec2': o['case4']['vec2'], 'opt4': o['case4']['opt']}
    return dict(n=o['n'], w_joint=o['case4']['w_joint'], rms={k: v['rms'] for k, v in rows.items()}, phi={k: v['phi'] for k, v in rows.items()},
                beta={k: v['beta'] for k, v in rows.items()}, red_joint4=1 - rows['joint4']['rms'] / rows['Sa(T1)']['rms'],
                inflation=[float((b / bm) ** 2) for b, bm in zip(o['case4']['joint']['beta'], o['case4']['beta_min'])])
o_all, ob_all = stats(Ds); B_ = dict(all=slim(o_all))
assert abs(B_['all']['rms']['joint4'] - RES0['case']['4']['row_joint']['rms']) < 1e-12
for nm, msk in [('yield', mu > 1), ('elastic', mu <= 1), ('mu2', mu > 2)]:
    I = np.where(msk)[0]; o_s, ob_s = stats(Ds, I); B_[nm] = slim(o_s)
    r_ = ob_s['srow'](ob_s['x4'] @ ob_all['4']['a']); B_[nm]['global_exponents'] = dict(rms=r_['rms'], cost=r_['J'] / ob_s['Jstar'] - 1, red=1 - r_['rms'] / B_[nm]['rms']['Sa(T1)'])
    keys = list(B_['all']['rms'].keys()); B_[nm]['spearman_rms'] = float(spearmanr([B_['all']['rms'][k] for k in keys], [B_[nm]['rms'][k] for k in keys])[0])
    B_[nm]['order'] = sorted(keys, key=lambda k: B_[nm]['rms'][k])
B_['all']['order'] = sorted(B_['all']['rms'].keys(), key=lambda k: B_['all']['rms'][k])
# where the demand levels of the hazard test lie relative to yield, and the local dispersion there
c0 = Ds['raw']; dy1 = float(c0['dy'][0] / c0['h'])                      # yield drift ratio of the first story
B_['levels'] = dict(dy1=dy1, drift_over_dy1=(np.exp(lev[0]) / dy1).tolist(),
                    frac_yield_exceed=[[float(np.mean(mu[Dm[:, k] > lev[k, j]] > 1)) for j in range(2)] for k in range(3)],
                    mu_median_at_level=[[float(np.median(mu[np.abs(Dm[:, k] - lev[k, j]) < 0.1])) for j in range(2)] for k in range(3)],
                    frac_yield_strong=float(np.mean(mu[STRONG] > 1)), frac_mu2_strong=float(np.mean(mu[STRONG] > 2)))
B_['local'] = {}
for nm, z in [('Sa(T1)', X['Sa(T1)']), ('joint4', x4 @ OBJ['uniform']['a'])]:
    B_['local'][nm] = []
    for k in range(3):
        al, ka, be, r2 = ols(z, Dm[:, k]); pred = al + ka * z; e = Dm[:, k] - pred; row = dict(pooled=float(be), slope=float(ka), at=[])
        for j in range(2):
            m_ = np.abs(pred - lev[k, j]) < 0.15
            row['at'].append(dict(n=int(m_.sum()), sd=float(e[m_].std(ddof=1)), mean=float(e[m_].mean())))
        row['elastic_sd'] = float(e[mu <= 1].std(ddof=1)); row['mu2_sd'] = float(e[mu > 2].std(ddof=1)); B_['local'][nm].append(row)
# frame: records beyond a peak story drift ratio of 1% (and the complement), with a bootstrap that resamples earthquakes
cf = Df['raw']; okf = Df['ok']; psdr_f = cf['psdr'][okf]; ev_f = np.array([str(e) for e in cf['eqid'][okf]]); rngB = np.random.default_rng(2026120502)
o_fall, ob_fall = stats(Df)
B_['frame'] = {}
for nm, msk in [('gt1', psdr_f > 0.01), ('le1', psdr_f <= 0.01)]:
    I = np.where(msk)[0]; o_s, ob_s = stats(Df, I); s_ = slim(o_s); s_['n_events'] = int(len(np.unique(ev_f[I])))
    r_ = ob_s['srow'](ob_s['x4'] @ ob_fall['4']['a']); s_['global_exponents'] = dict(rms=r_['rms'], cost=r_['J'] / ob_s['Jstar'] - 1, red=1 - r_['rms'] / s_['rms']['Sa(T1)'])
    evs = np.unique(ev_f[I]); idx = {e: I[ev_f[I] == e] for e in evs}; red = []; redg = []
    for _ in range(100 if FAST else 1000):
        Ib = np.concatenate([idx[e] for e in rngB.choice(evs, len(evs), replace=True)])
        xb = ob_fall['x4'][Ib]; db = Df['Dm'][Ib]; Sb, Cb, s2b = moments(xb, db); ab = joint_eigen(Sb, Cb, LAM)[1][:, 0]
        rS = rms(dispersions(Df['X']['Sa(T1)'][Ib], db)); red.append(1 - rms(dispersions(xb @ ab, db)) / rS); redg.append(1 - rms(dispersions(xb @ ob_fall['4']['a'], db)) / rS)
    s_['red_boot'] = [float(np.percentile(red, q)) for q in (5, 50, 95)]; s_['red_global_boot'] = [float(np.percentile(redg, q)) for q in (5, 50, 95)]
    B_['frame'][nm] = s_
o_rall, ob_rall = stats(Dr); B_['recorded'] = dict(all=slim(o_rall)); keys = list(B_['recorded']['all']['rms'].keys())
for nm, msk in [('yield', Dr['mu'] > 1), ('elastic', Dr['mu'] <= 1)]:
    o_s, ob_s = stats(Dr, np.where(msk)[0]); B_['recorded'][nm] = slim(o_s)
    ref_ = json.load(open(os.path.join(OUT, 'results_rec.json')))['subsets'][nm]; assert ref_['n'] == B_['recorded'][nm]['n']
    r_ = ob_s['srow'](ob_s['x4'] @ ob_rall['4']['a']); B_['recorded'][nm]['global_exponents'] = dict(rms=r_['rms'], cost=r_['J'] / ob_s['Jstar'] - 1, red=1 - r_['rms'] / B_['recorded'][nm]['rms']['Sa(T1)'])
    B_['recorded'][nm]['spearman_rms'] = float(spearmanr([B_['recorded']['all']['rms'][k] for k in keys], [B_['recorded'][nm]['rms'][k] for k in keys])[0])
B_['frame']['all'] = slim(o_fall); keys = list(B_['frame']['all']['rms'].keys())
for nm in ('gt1', 'le1'): B_['frame'][nm]['spearman_rms'] = float(spearmanr([B_['frame']['all']['rms'][k] for k in keys], [B_['frame'][nm]['rms'][k] for k in keys])[0])
RES['regime'] = B_

# =================================================================== C. demand-hazard test
C_ = {}
# C1. effective sample size of the benchmark (Kish) for all records and for those that exceed each level
C_['neff'] = dict(all=float(1 / np.sum(w ** 2)), n=int(N),
                  exceed=[[dict(n=int(np.sum(Dm[:, k] > lev[k, j])), neff=float(np.sum(w[Dm[:, k] > lev[k, j]]) ** 2 / np.sum(w[Dm[:, k] > lev[k, j]] ** 2))) for j in range(2)] for k in range(3)],
                  boot_sd=RES0['risk']['boot'])
# C2. error of the estimated rates split into the offset of the mean log ratio and the scatter among clouds (from the stored runs of paper_results.py)
C_['split'] = {}
for run, rr in RES0['risk']['runs'].items():
    C_['split'][run] = {}
    for m, v in rr.items():
        if m.startswith('_'): continue
        sd2 = float(np.mean(np.square(v['sd']))); C_['split'][run][m] = dict(rmse=v['rmse'], scatter=float(np.sqrt(sd2)), offset=float(np.sqrt(max(v['rmse'] ** 2 - sd2, 0))), share_offset=float(1 - sd2 / v['rmse'] ** 2))
# C3. estimates fitted to a whole pool (no sampling error): log-linear homoscedastic model against a monotone nonparametric regression
#     of the exceedance indicator on the scalar IM (isotonic regression; no functional form, no tuning constant).
def rate_loglin(Z, pool, k, j):
    Z = Z if Z.ndim == 2 else Z[:, None]; Xa = np.column_stack([np.ones(N), Z]); b = np.linalg.lstsq(Xa[pool], Dm[pool, k], rcond=None)[0]
    e = Dm[pool, k] - Xa[pool] @ b; beta = np.sqrt(e @ e / (len(pool) - Xa.shape[1])); return float(NU * np.sum(w * norm.sf((lev[k, j] - Xa @ b) / beta)))
def rate_iso(z, pool, k, j):
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds='clip').fit(z[pool], (Dm[pool, k] > lev[k, j]).astype(float))
    return float(NU * np.sum(w * iso.predict(z)))
def cross_fit(make, Z, y, pool, proba, seed=0):
    """Out-of-sample predictions for every record: five-fold within the pool, and a fit to the whole pool for the records outside it."""
    out = np.zeros(N)
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(pool):
        m_ = make().fit(Z[pool[tr]], y[pool[tr]]); out[pool[te]] = m_.predict_proba(Z[pool[te]])[:, 1] if proba else m_.predict(Z[pool[te]])
    rest = np.setdiff1d(np.arange(N), pool)
    if len(rest):
        m_ = make().fit(Z[pool], y[pool]); out[rest] = m_.predict_proba(Z[rest])[:, 1] if proba else m_.predict(Z[rest])
    return out
def rates_index(Z, pool, k):
    """Several IMs, no functional form: a gradient-boosted regression of the log demand on the IMs gives a nonlinear index (cross-fitted, settings of block 8
    of paper_results.py); the exceedance indicator is then regressed on the index by isotonic regression."""
    idx = cross_fit(lambda: HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, random_state=0), Z, Dm[:, k], pool, False)
    return [rate_iso(idx, pool, k, j) / true[k, j] for j in range(2)]
def rates_cls(Z, pool, k):
    """The same with the score of a gradient-boosted classifier of each exceedance indicator as the index (no single-index assumption)."""
    out = []
    for j in range(2):
        sc = cross_fit(lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, min_samples_leaf=40, random_state=0), Z, (Dm[:, k] > lev[k, j]).astype(int), pool, True)
        out.append(rate_iso(sc, pool, k, j) / true[k, j])
    return out
def rates_knn(Z, pool, k, K=60):
    """A second estimate without a functional form, as a check of rates_index: the exceedance frequency among the K records of the pool that are nearest in the
    IMs (whitened with the covariance of the pool; the record itself excluded)."""
    Z = Z if Z.ndim == 2 else Z[:, None]; Lc = np.linalg.cholesky(np.atleast_2d(np.cov(Z[pool].T))); Zs = np.linalg.solve(Lc, (Z - Z[pool].mean(0)).T).T
    nb = NearestNeighbors(n_neighbors=K + 1).fit(Zs[pool]).kneighbors(Zs, return_distance=False); inpool = np.zeros(N, bool); inpool[pool] = True
    assert np.mean(nb[pool, 0] == np.arange(len(pool))) > 0.999                       # a record of the pool is its own nearest neighbour
    out = []
    for j in range(2):
        y = (Dm[pool, k] > lev[k, j]).astype(float); pr = np.where(inpool, y[nb[:, 1:]].mean(1), y[nb[:, :K]].mean(1)); out.append(float(NU * np.sum(w * pr) / true[k, j]))
    return out
S_m2, C_m2, s2_m2 = wmom(x4[mu > 2], Dm[mu > 2], np.ones(int(np.sum(mu > 2)))); A_MU2 = separate_optima(S_m2, C_m2)
aj4 = OBJ['uniform']['a']; Au = OBJ['uniform']['A']; S2u, C2u, s22u = wmom(x2, Dm, ones); aj2 = joint_eigen(S2u, C2u, LAM)[1][:, 0]
SCAL = {'Sa(T1)': X['Sa(T1)'], 'PGA': X['PGA'], 'PGV': X['PGV'], 'CAV': X['CAV'], 'Sa_avg': X['Sa_avg'], 'joint2': x2 @ aj2, 'joint4': x4 @ aj4}
C_['form'] = {}
for lab, pool in [('uniform', np.arange(N)), ('strong', np.where(STRONG)[0])]:
    out = {m: dict(loglin=[[rate_loglin(z, pool, k, j) / true[k, j] for j in range(2)] for k in range(3)],
                   free=[[rate_iso(z, pool, k, j) / true[k, j] for j in range(2)] for k in range(3)]) for m, z in SCAL.items()}
    out['opt4'] = dict(loglin=[[rate_loglin(x4, pool, k, j) / true[k, j] for j in range(2)] for k in range(3)],
                       free_scalar=[[rate_iso(x4 @ Au[k], pool, k, j) / true[k, j] for j in range(2)] for k in range(3)])      # the per-demand composite as a scalar
    out['vec2'] = dict(loglin=[[rate_loglin(x4 @ OBJ['uniform']['V'][:, :2], pool, k, j) / true[k, j] for j in range(2)] for k in range(3)])
    V2u = OBJ['uniform']['V'][:, :2]
    out['opt4']['free'] = [rates_index(x4, pool, k) for k in range(3)]; out['vec2']['free'] = [rates_index(x4 @ V2u, pool, k) for k in range(3)]
    out['opt4']['free_knn'] = [rates_knn(x4, pool, k) for k in range(3)]; out['vec2']['free_knn'] = [rates_knn(x4 @ V2u, pool, k) for k in range(3)]; out['joint4']['free_knn'] = [rates_knn(x4 @ aj4, pool, k) for k in range(3)]
    if not FAST:
        out['opt4']['free_cls'] = [rates_cls(x4, pool, k) for k in range(3)]; out['vec2']['free_cls'] = [rates_cls(x4 @ V2u, pool, k) for k in range(3)]
        out['joint4']['free_cls'] = [rates_cls((x4 @ aj4)[:, None], pool, k) for k in range(3)]                      # check of the estimate for a scalar
    # composites derived from the records of the response regime of the demand levels: per-demand optima of the records with ductility above 2,
    # and of the strong-motion subset; and the joint scalar of the strong-motion subset
    for nm_, A_reg in (('opt4_mu2', A_MU2), ('opt4_strong', OBJ['strong']['A'])):
        out[nm_] = dict(loglin=[[rate_loglin(x4 @ A_reg[k], pool, k, j) / true[k, j] for j in range(2)] for k in range(3)],
                        free=[[rate_iso(x4 @ A_reg[k], pool, k, j) / true[k, j] for j in range(2)] for k in range(3)])
    zs_ = x4 @ OBJ['strong']['a']
    out['joint4_strong'] = dict(loglin=[[rate_loglin(zs_, pool, k, j) / true[k, j] for j in range(2)] for k in range(3)], free=[[rate_iso(zs_, pool, k, j) / true[k, j] for j in range(2)] for k in range(3)])
    for m in out:
        for key in [q for q in out[m] if q in ('loglin', 'free', 'free_scalar', 'free_cls', 'free_knn')]:
            out[m]['rmse_' + key] = float(np.sqrt(np.mean(np.log(np.array(out[m][key])) ** 2)))
    out['_npool'] = int(len(pool)); out['_nexc_pool'] = [[int(np.sum(Dm[pool, k] > lev[k, j])) for j in range(2)] for k in range(3)]
    C_['form'][lab] = out
# C4. clouds of 100 records with a bilinear median (one break, continuous) in the scalar IM, against the log-linear model, same clouds
def fit_bilinear(z, d):
    best = None
    for z0 in np.quantile(z, np.linspace(0.2, 0.8, 13)):
        Xb = np.column_stack([np.ones(len(z)), z, np.maximum(z - z0, 0.0)]); b = np.linalg.lstsq(Xb, d, rcond=None)[0]; e = d - Xb @ b; sse = float(e @ e)
        if best is None or sse < best[0]: best = (sse, z0, b)
    sse, z0, b = best; return z0, b, np.sqrt(sse / (len(z) - 4))
def risk_bilinear(ztr, zall, tr):
    out = np.zeros((3, 2))
    for k in range(3):
        z0, b, beta = fit_bilinear(ztr, Dm[tr, k]); med = b[0] + b[1] * zall + b[2] * np.maximum(zall - z0, 0.0)
        for j in range(2): out[k, j] = NU * np.sum(w * norm.sf((lev[k, j] - med) / beta))
    return out
def risk_lin(ztr, zall, tr):
    out = np.zeros((3, 2)); Xtr = np.column_stack([np.ones(len(tr)), ztr]); Xall = np.column_stack([np.ones(N), zall])
    for k in range(3):
        b = np.linalg.lstsq(Xtr, Dm[tr, k], rcond=None)[0]; e = Dm[tr, k] - Xtr @ b; beta = np.sqrt(e @ e / (len(tr) - 2))
        for j in range(2): out[k, j] = NU * np.sum(w * norm.sf((lev[k, j] - Xall @ b) / beta))
    return out
rngC = np.random.default_rng(2026120503); REPC = 40 if FAST else 300; C_['bilinear'] = {}
for lab, pl in [('uniform', np.arange(N)), ('strong', np.where(STRONG)[0])]:
    est = {(m, f): np.zeros((REPC, 3, 2)) for m in ('Sa(T1)', 'joint4') for f in ('lin', 'bil')}
    for r in range(REPC):
        tr = rngC.choice(pl, 100, replace=False); S_, C__, s2_ = moments(x4[tr], Dm[tr]); a_ = joint_eigen(S_, C__, LAM)[1][:, 0]
        for m, z in (('Sa(T1)', X['Sa(T1)']), ('joint4', x4 @ a_)):
            est[(m, 'lin')][r] = risk_lin(z[tr], z, tr); est[(m, 'bil')][r] = risk_bilinear(z[tr], z, tr)
    C_['bilinear'][lab] = {'%s_%s' % k: dict(med=np.exp(np.median(np.log(v / true[None]), axis=0)).tolist(), sd=np.log(v / true[None]).std(axis=0).tolist(),
                                             rmse=float(np.sqrt(np.mean(np.log(v / true[None]) ** 2)))) for k, v in est.items()}
RES['hazard'] = C_

# =================================================================== D. sufficiency
from scipy import stats as _st
def p_resid(e, s):                     # customary: residual of the demand model regressed on the scenario variable
    return _st.linregress(s, e).pvalue
def p_joint(Z, d, s):                  # scenario variable entered in the regression beside the IM: two-sided t test of its coefficient
    Z = Z if Z.ndim == 2 else Z[:, None]; Xa = np.column_stack([np.ones(len(d)), Z, s]); b = np.linalg.lstsq(Xa, d, rcond=None)[0]; e = d - Xa @ b
    dof = len(d) - Xa.shape[1]; cov = (e @ e / dof) * np.linalg.inv(Xa.T @ Xa); return float(2 * tdist.sf(abs(b[-1]) / np.sqrt(cov[-1, -1]), dof))
def both_tests(Z, D3, Ms, lRs):
    Z = Z if Z.ndim == 2 else Z[:, None]; Xa = np.column_stack([np.ones(len(Ms)), Z]); f1 = np.zeros(3); f2 = np.zeros(3)
    for k in range(3):
        e = D3[:, k] - Xa @ np.linalg.lstsq(Xa, D3[:, k], rcond=None)[0]
        f1[k] = (p_resid(e, Ms) < 0.05) or (p_resid(e, lRs) < 0.05); f2[k] = (p_joint(Z, D3[:, k], Ms) < 0.05) or (p_joint(Z, D3[:, k], lRs) < 0.05)
    return f1, f2
def suff_clouds(Dd, draw, reps, rng, extra=None):
    """Failure rates of the two tests in clouds of 100. Dd: data set of suite_stats.load; draw(rng) returns the indices of one cloud."""
    Xd = Dd['X']; Dmat = Dd['Dm']; Md = Dd['M']; lRd = Dd['lnR']; xd4 = np.column_stack([Xd[n] for n in SETS['4']]); xd2 = np.column_stack([Xd[n] for n in SETS['2']])
    Sf, Cf, s2f = moments(xd4, Dmat); af = joint_eigen(Sf, Cf, LAM)[1][:, 0]
    names = ['Sa(T1)', 'PGA', 'PGV', 'CAV', 'Sa_avg', 'joint2', 'joint4', 'joint4_fixed', 'vec2', 'opt4'] + (list(extra) if extra else [])
    F1 = {m: np.zeros(3) for m in names}; F2 = {m: np.zeros(3) for m in names}
    for r in range(reps):
        tr = draw(rng); D3 = Dmat[tr]; Ms = Md[tr]; lRs = lRd[tr]
        S_, C__, s2_ = moments(xd4[tr], D3); V_ = joint_eigen(S_, C__, LAM)[1]; S2_, C2_, s22_ = moments(xd2[tr], D3); a2_ = joint_eigen(S2_, C2_, LAM)[1][:, 0]
        Zs = {'Sa(T1)': Xd['Sa(T1)'][tr], 'PGA': Xd['PGA'][tr], 'PGV': Xd['PGV'][tr], 'CAV': Xd['CAV'][tr], 'Sa_avg': Xd['Sa_avg'][tr], 'joint2': xd2[tr] @ a2_,
              'joint4': xd4[tr] @ V_[:, 0], 'joint4_fixed': xd4[tr] @ af, 'vec2': xd4[tr] @ V_[:, :2], 'opt4': xd4[tr]}
        if extra:
            for m, fn in extra.items(): Zs[m] = fn(tr)
        for m in names:
            f1, f2 = both_tests(Zs[m], D3, Ms, lRs); F1[m] += f1; F2[m] += f2
    return {m: dict(customary=(F1[m] / reps).tolist(), joint=(F2[m] / reps).tolist()) for m in names}
D_ = {}; rngD = np.random.default_rng(2026120504); REPD = 200 if FAST else 2000
x6 = np.column_stack([x4, lsa[:, 11], lsa[:, 9]])                                  # block E: the four IMs with S_a(T_2) and S_a(2 T_1)
def joint6(tr):
    S_, C__, s2_ = moments(x6[tr], Dm[tr]); return x6[tr] @ joint_eigen(S_, C__, LAM)[1][:, 0]
D_['simulated'] = suff_clouds(Ds, lambda g: g.choice(N, 100, replace=False), REPD, rngD, extra={'joint6': joint6})
D_['reps'] = REPD; D_['null_reps'] = 300 if FAST else 3000
# the two tests on demands that are sufficient by construction (simulated from the log-linear model fitted to the whole suite)
def null_rates(Z, reps, rng):
    Z = Z if Z.ndim == 2 else Z[:, None]; Xa = np.column_stack([np.ones(N), Z]); co = np.linalg.lstsq(Xa, Dm, rcond=None)[0]; sd = (Dm - Xa @ co).std(0, ddof=Xa.shape[1]); f1 = np.zeros(3); f2 = np.zeros(3)
    for r in range(reps):
        tr = rng.choice(N, 100, replace=False); D3 = Xa[tr] @ co + rng.standard_normal((100, 3)) * sd; a, b = both_tests(Z[tr], D3, M[tr], lnR[tr]); f1 += a; f2 += b
    return dict(customary=(f1 / reps).tolist(), joint=(f2 / reps).tolist())
D_['null'] = {m: null_rates(z, D_['null_reps'], rngD) for m, z in [('Sa(T1)', X['Sa(T1)']), ('joint4', x4 @ aj4), ('vec2', x4 @ OBJ['uniform']['V'][:, :2]), ('opt4', x4)]}
# recorded suite: clouds of 100 recordings, one randomly chosen component of each
rsn_r = Dr['raw']['rsn'][Dr['ok']]; rec_ids = np.unique(rsn_r); by_rec = {q: np.where(rsn_r == q)[0] for q in rec_ids}
def draw_rec(g): return np.array([g.choice(by_rec[q]) for q in g.choice(rec_ids, 100, replace=False)])
D_['recorded'] = suff_clouds(Dr, draw_rec, REPD, rngD)
# The tests treat the recordings of a cloud as independent, but recordings of one earthquake share an event term. Size of the two tests for the recorded suite
# when the demands are sufficient by construction and carry event terms: demands simulated from the log-linear model fitted to the whole recorded suite, plus a
# normal event term and a normal within-event residual with the variance components of the residuals of that fit (one-way analysis of variance by earthquake).
# If an IM is in fact insufficient with respect to magnitude, part of that shows up as between-event variance, so these rates are upper bounds for a sufficient IM.
ev_r = np.array([str(e) for e in Dr['raw']['eqid'][Dr['ok']]]); evu, evi = np.unique(ev_r, return_inverse=True); n_ev = np.bincount(evi)
def var_components(e):
    Nn = len(e); a_ = len(evu); mi = np.bincount(evi, weights=e) / n_ev; ssb = float(np.sum(n_ev * (mi - e.mean()) ** 2)); ssw = float(np.sum((e - mi[evi]) ** 2))
    msb = ssb / (a_ - 1); msw = ssw / (Nn - a_); n0 = (Nn - np.sum(n_ev ** 2) / Nn) / (a_ - 1); return max((msb - msw) / n0, 0.0), msw
def null_rates_rec(Z, reps, rng):
    Z = Z if Z.ndim == 2 else Z[:, None]; Nr = Dr['N']; Xa = np.column_stack([np.ones(Nr), Z]); co = np.linalg.lstsq(Xa, Dr['Dm'], rcond=None)[0]; E_ = Dr['Dm'] - Xa @ co
    vc = [var_components(E_[:, k]) for k in range(3)]; sb = np.sqrt([v[0] for v in vc]); sw = np.sqrt([v[1] for v in vc]); f1 = np.zeros(3); f2 = np.zeros(3)
    for r in range(reps):
        tr = draw_rec(rng); eta = rng.standard_normal((len(evu), 3)) * sb; D3 = Xa[tr] @ co + eta[evi[tr]] + rng.standard_normal((100, 3)) * sw
        a, b = both_tests(Z[tr], D3, Dr['M'][tr], Dr['lnR'][tr]); f1 += a; f2 += b
    return dict(customary=(f1 / reps).tolist(), joint=(f2 / reps).tolist(), icc=[float(v[0] / (v[0] + v[1])) for v in vc])
xr4_ = np.column_stack([Dr['X'][n] for n in SETS['4']]); Sr_, Cr_, s2r_ = moments(xr4_, Dr['Dm']); Vr_ = joint_eigen(Sr_, Cr_, LAM)[1]
rngN = np.random.default_rng(2026120508)
D_['null_recorded'] = {m: null_rates_rec(z, D_['null_reps'], rngN) for m, z in [('Sa(T1)', Dr['X']['Sa(T1)']), ('joint4', xr4_ @ Vr_[:, 0]), ('vec2', xr4_ @ Vr_[:, :2]), ('opt4', xr4_)]}
D_['null_recorded']['_n_events'] = int(len(evu)); D_['null_recorded']['_events_per_cloud'] = float(np.mean([len(np.unique(evi[draw_rec(rngN)])) for _ in range(200)]))
# effect sizes with further variables, whole suites: share of the residual variance explained by (M, ln R), then with ln V_S30 and ln D_5-95 added
def r2_cols(e, cols):
    Xc = np.column_stack([np.ones(len(e))] + cols); return float(1 - np.sum((e - Xc @ np.linalg.lstsq(Xc, e, rcond=None)[0]) ** 2) / np.sum((e - e.mean()) ** 2))
def more_vars(Dd):
    c = Dd['raw']; ok = Dd['ok']; lv = np.log(c['Vs30'][ok]); ld = Dd['ld595']; xd4 = np.column_stack([Dd['X'][n] for n in SETS['4']]); Sf, Cf, s2f = moments(xd4, Dd['Dm']); Vf = joint_eigen(Sf, Cf, LAM)[1]
    out = {}
    for m, Z in [('Sa(T1)', Dd['X']['Sa(T1)'][:, None]), ('joint4', (xd4 @ Vf[:, 0])[:, None]), ('vec2', xd4 @ Vf[:, :2]), ('opt4', xd4)]:
        rows = []
        for k in range(3):
            e = ols_multi(Z, Dd['Dm'][:, k])[3]
            rows.append(dict(MR=r2_cols(e, [Dd['M'], Dd['lnR']]), MRV=r2_cols(e, [Dd['M'], Dd['lnR'], lv]), MRVD=r2_cols(e, [Dd['M'], Dd['lnR'], lv, ld]), V=r2_cols(e, [lv]), D=r2_cols(e, [ld])))
        out[m] = rows
    return out
D_['more_recorded'] = more_vars(Dr); D_['more_frame'] = more_vars(Df)
def effect_sizes(Dd):
    """For each IM and demand: R2 of the residual regressed on (M, ln R) alone, as tabulated in the paper (two steps), and the share of the residual
    variance removed when M and ln R are entered in the regression beside the IM (partial R2); and how much of M and of ln R the IM itself explains."""
    Xd = Dd['X']; xd4 = np.column_stack([Xd[n] for n in SETS['4']]); xd2 = np.column_stack([Xd[n] for n in SETS['2']]); Dmat = Dd['Dm']; Md = Dd['M']; lRd = Dd['lnR']; n = len(Md)
    Sf, Cf, s2f = moments(xd4, Dmat); Vf = joint_eigen(Sf, Cf, LAM)[1]; S2_, C2_, s22_ = moments(xd2, Dmat); a2 = joint_eigen(S2_, C2_, LAM)[1][:, 0]; af = Vf[:, 0]
    specs = [('Sa(T1)', Xd['Sa(T1)'][:, None]), ('PGA', Xd['PGA'][:, None]), ('PGV', Xd['PGV'][:, None]), ('CAV', Xd['CAV'][:, None]), ('Sa_avg', Xd['Sa_avg'][:, None]),
             ('joint2', (xd2 @ a2)[:, None]), ('joint4', (xd4 @ af)[:, None]), ('joint4_noCAV', (xd4 @ (af * np.array([1., 1, 1, 0])))[:, None]), ('vec2', xd4 @ Vf[:, :2]), ('opt4', xd4)]
    out = {}
    for m, Z in specs:
        Xa = np.column_stack([np.ones(n), Z]); Xb = np.column_stack([Xa, Md, lRd]); rows = []
        for k in range(3):
            e = Dmat[:, k] - Xa @ np.linalg.lstsq(Xa, Dmat[:, k], rcond=None)[0]; e2 = Dmat[:, k] - Xb @ np.linalg.lstsq(Xb, Dmat[:, k], rcond=None)[0]
            rows.append(dict(two_step=float(resid_r2(e, Md, lRd)), partial=float(1 - (e2 @ e2) / (e @ e)), beta=float(np.sqrt(e @ e / (n - Xa.shape[1]))), beta_MR=float(np.sqrt(e2 @ e2 / (n - Xb.shape[1])))))
        out[m] = dict(rows=rows, r2_M=float(1 - np.sum((Md - Xa @ np.linalg.lstsq(Xa, Md, rcond=None)[0]) ** 2) / np.sum((Md - Md.mean()) ** 2)),
                      r2_lnR=float(1 - np.sum((lRd - Xa @ np.linalg.lstsq(Xa, lRd, rcond=None)[0]) ** 2) / np.sum((lRd - lRd.mean()) ** 2)))
    return out
D_['effect'] = dict(simulated=effect_sizes(Ds), recorded=effect_sizes(Dr), frame=effect_sizes(Df))
# collapse: log collapse intensity of each IM against the log of the scale factor at collapse (44 components; recordings resampled)
recs = RESF['collapse']['records']; lns = np.log([q['scale'] for q in recs]); grp = np.array([q['rsn'] for q in recs]); gid = np.unique(grp)
YC = {'Sa(T1)': np.log([q['sa1_check'] for q in recs]) + lns, 'PGA': np.log([q['pga_g'] for q in recs]) + lns, 'PGV': np.log([q['pgv'] for q in recs]) + lns, 'CAV': np.log([q['cav'] for q in recs]) + lns,
      'Sa_avg': np.log(RESF['collapse']['cap_norm']['Sa_avg']), 'Sa_avgE': np.log(RESF['collapse']['cap_norm']['Sa_avgE']), 'opt4': np.log(RESF['collapse']['cap_norm_opt4'])}
for m_ in ('Sa(T1)', 'PGA', 'PGV', 'CAV', 'Sa_avg', 'Sa_avgE'): assert abs(np.std(YC[m_], ddof=1) - RESF['collapse']['singles'][m_]) < 1e-6, m_          # the dispersions of Table 5 of the paper
ld_c = np.log([q['d595'] for q in recs]); rngS = np.random.default_rng(2026120505); D_['collapse_scale'] = {}
mrec = {int(q): i for i, q in enumerate(rsn_r)}; have = np.array([int(g) in mrec for g in grp])
for m, y in YC.items():
    al, ka, be, r2 = ols(lns, y); bs = []
    for _ in range(200 if FAST else 2000):
        I = np.concatenate([np.where(grp == g)[0] for g in rngS.choice(gid, len(gid), replace=True)]); bs.append(np.corrcoef(lns[I], y[I])[0, 1])
    D_['collapse_scale'][m] = dict(beta=float(np.std(y, ddof=1)), corr=float(np.corrcoef(lns, y)[0, 1]), slope=float(ka), p=float(_st.linregress(lns, y).pvalue), r2=float(r2),
                                   corr_boot=[float(np.percentile(bs, q)) for q in (5, 95)], corr_dur=float(np.corrcoef(ld_c, y)[0, 1]), p_dur=float(_st.linregress(ld_c, y).pvalue))
D_['collapse_scale']['_n_with_metadata'] = int(have.sum()); D_['collapse_scale']['_scale_range'] = [float(np.exp(lns.min())), float(np.exp(lns.max()))]
assert have.all()                                                                   # magnitude, distance and V_S30 of the far-field recordings are in the recorded catalog
Mc = np.array([Dr['M'][mrec[int(g)]] for g in grp]); lRc = np.array([Dr['lnR'][mrec[int(g)]] for g in grp]); lVc = np.log(np.array([Dr['raw']['Vs30'][Dr['ok']][mrec[int(g)]] for g in grp]))
D_['collapse_scale']['_M_range'] = [float(Mc.min()), float(Mc.max())]; D_['collapse_scale']['_R_range'] = [float(np.exp(lRc.min())), float(np.exp(lRc.max()))]; D_['collapse_scale']['_n_events'] = int(len(np.unique(np.round(Mc, 2))))
def r2_of(y, cols): return r2_cols(y - y.mean(), cols)
for m, y in YC.items():
    xrec = y - lns                                                                  # log of the IM of the component as recorded (all these IMs are of degree one)
    al, kx, be_, r2x = ols(xrec, y); XM = np.column_stack([np.ones(len(y)), Mc, lRc]); bM = np.linalg.lstsq(XM, y, rcond=None)[0]; r2mr = r2_of(y, [Mc, lRc])
    bsx = []; bsm = []; bsr2 = []
    for _ in range(200 if FAST else 2000):
        I = np.concatenate([np.where(grp == g)[0] for g in rngS.choice(gid, len(gid), replace=True)])
        bsx.append(np.corrcoef(xrec[I], y[I])[0, 1]); bsm.append(np.linalg.lstsq(XM[I], y[I], rcond=None)[0][1]); bsr2.append(r2_of(y[I], [Mc[I], lRc[I]]))
    perm = []                                                                       # the (M, R) pairs permuted among the recordings, both components kept together
    first = {g: np.where(grp == g)[0][0] for g in gid}
    for _ in range(500 if FAST else 10000):
        pg = rngS.permutation(gid); mp = {g: first[q] for g, q in zip(gid, pg)}; Mp = np.array([Mc[mp[g]] for g in grp]); Rp = np.array([lRc[mp[g]] for g in grp]); perm.append(r2_of(y, [Mp, Rp]))
    D_['collapse_scale'][m].update(corr_rec=float(np.corrcoef(xrec, y)[0, 1]), slope_rec=float(kx), corr_rec_boot=[float(np.percentile(bsx, q)) for q in (5, 95)],
                                   coef_M=float(bM[1]), coef_lnR=float(bM[2]), coef_M_boot=[float(np.percentile(bsm, q)) for q in (5, 95)], r2_MR=float(r2mr),
                                   r2_MR_boot=[float(np.percentile(bsr2, q)) for q in (5, 95)], p_perm_MR=float((np.sum(np.array(perm) >= r2mr) + 1) / (len(perm) + 1)), n_perm=int(len(perm)),
                                   r2_M=r2_of(y, [Mc]), r2_all=r2_of(y, [Mc, lRc, lVc, ld_c, xrec]), beta_given_MR=float(np.sqrt(np.sum((y - XM @ bM) ** 2) / (len(y) - 3))))
# collapse, recording level: the two components of a recording share its magnitude, distance and site, so the correlations are those of the 22 recording
# means; for magnitude also those of the means of the 14 earthquakes
ev_c = np.array([q['event'] for q in recs]); evs_c = np.unique(ev_c)
for e_ in evs_c: assert np.ptp(Mc[ev_c == e_]) < 1e-9
rmean = lambda v: np.array([v[grp == g].mean() for g in gid]); emean = lambda v: np.array([v[ev_c == e_].mean() for e_ in evs_c])
PROP = {'M': Mc, 'lnR': lRc, 'lnVs30': lVc, 'lnD595': ld_c, 'lnSF': lns}
for m, y in YC.items():
    row = {}
    for pn, pv in PROP.items():
        r_, p_ = _st.pearsonr(rmean(pv), rmean(y)); row[pn] = dict(r=float(r_), p=float(p_))
    r_, p_ = _st.pearsonr(rmean(y - lns), rmean(y)); row['lnIMrec'] = dict(r=float(r_), p=float(p_))
    r_, p_ = _st.pearsonr(emean(Mc), emean(y)); rs_, ps_ = _st.spearmanr(emean(Mc), emean(y))
    noch = np.array([e_ != 'CHICHI' for e_ in evs_c]); r2_, p2_ = _st.pearsonr(emean(Mc)[noch], emean(y)[noch])
    D_['collapse_scale'][m].update(rec=row, n_rec=int(len(gid)), event=dict(n=int(len(evs_c)), r=float(r_), p=float(p_), spearman=float(rs_), spearman_p=float(ps_), r_no_chichi=float(r2_), p_no_chichi=float(p2_)))
assert 'CHICHI' in evs_c
D_['collapse_scale']['_r_crit_22'] = float(tdist.ppf(0.975, 20) / np.sqrt(tdist.ppf(0.975, 20) ** 2 + 20))
# how the properties of the 22 recordings are related among themselves (magnitude with site stiffness, duration and distance)
D_['collapse_scale']['_prop_corr'] = {a_ + '_' + b_: float(np.corrcoef(rmean(PROP[a_]), rmean(PROP[b_]))[0, 1]) for a_, b_ in (('M', 'lnVs30'), ('M', 'lnD595'), ('M', 'lnR'), ('lnVs30', 'lnD595'))}
RES['sufficiency'] = D_

# =================================================================== E. a larger candidate set for the demands
def bigger(Dd, label):
    Xd = Dd['X']; Dmat = Dd['Dm']; xd4 = np.column_stack([Xd[n] for n in SETS['4']]); xd6 = np.column_stack([xd4, Dd['lsa'][:, 11], Dd['lsa'][:, 9]]); out = {}
    for nm, x in [('4', xd4), ('6', xd6), ('5_T2', np.column_stack([xd4, Dd['lsa'][:, 11]])), ('5_2T1', np.column_stack([xd4, Dd['lsa'][:, 9]]))]:
        S, C, s2 = moments(x, Dmat); A = separate_optima(S, C); nu, V = joint_eigen(S, C, LAM); a = V[:, 0]; G = A @ S @ A.T; tot = float(LAM @ s2)
        bj = dispersions(x @ a, Dmat); bmin = np.array([dispersions(x @ A[k], Dmat)[k] for k in range(3)]); bv = np.array([ols_multi(x @ V[:, :2], Dmat[:, k])[1] for k in range(3)])
        e = [Dmat[:, k] - np.column_stack([np.ones(len(x)), x @ a]) @ np.linalg.lstsq(np.column_stack([np.ones(len(x)), x @ a]), Dmat[:, k], rcond=None)[0] for k in range(3)]
        out[nm] = dict(w_joint=norm1(a), w_sep=[norm1(A[k]) for k in range(3)], g=[float(G[0, 1]), float(G[0, 2]), float(G[1, 2])], cond=float(np.linalg.cond(S)),
                       beta_joint=bj.tolist(), beta_min=bmin.tolist(), beta_vec2=bv.tolist(), rms_joint=rms(bj), rms_vec2=rms(bv), rms_opt=rms(bmin), J=float(np.mean(bj ** 2)),
                       inflation=((bj / bmin) ** 2).tolist(), share1=float(nu[0] / nu[:3].sum()), nu=nu[:3].tolist(),
                       suff_joint=[float(resid_r2(e[k], Dd['M'], Dd['lnR'])) for k in range(3)], rms_Sa=rms(dispersions(Xd['Sa(T1)'], Dmat)))
    out['T2'] = float(Dd['Tl'][11]); out['T2_over_bldT2'] = float(Dd['Tl'][11] / Dd['raw']['bldT'][1]); out['J6_over_J4'] = out['6']['J'] / out['4']['J']
    z_np = Dd['lsa'][:, 10] + 0.4 * (Dd['lsa'][:, IDX_NP].mean(1) - Dd['lsa'][:, 10]); out['phi6_INp'] = float(np.mean(dispersions(z_np, Dmat) ** 2) / out['6']['J'])
    out['phi6_Sa'] = float(np.mean(dispersions(Xd['Sa(T1)'], Dmat) ** 2) / out['6']['J'])
    return out
E_ = dict(simulated=bigger(Ds, 'sim'), recorded=bigger(Dr, 'rec'), frame=bigger(Df, 'frame'))
# out of sample, simulated suite: clouds of 100 records, 5,000 records held out (own split)
rngE = np.random.default_rng(2026120506); perm = rngE.permutation(N); test = perm[:5000]; pool = perm[5000:]
def fit_eval(Ztr, Zte, tr):
    Ztr = Ztr if Ztr.ndim == 2 else Ztr[:, None]; Zte = Zte if Zte.ndim == 2 else Zte[:, None]
    Xtr = np.column_stack([np.ones(len(Ztr)), Ztr]); Xte = np.column_stack([np.ones(len(Zte)), Zte])
    return np.array([np.sqrt(np.mean((Dm[test, k] - Xte @ np.linalg.lstsq(Xtr, Dm[tr, k], rcond=None)[0]) ** 2)) for k in range(3)])
E_['oos'] = {}
for Ntr in (30, 100):
    REPE = 60 if FAST else 400; rm = {m: np.zeros(REPE) for m in ('Sa(T1)', 'joint4', 'joint6', 'vec2_4', 'vec2_6', 'opt4', 'opt6')}
    for r in range(REPE):
        tr = rngE.choice(pool, Ntr, replace=False)
        rm['Sa(T1)'][r] = rms(fit_eval(X['Sa(T1)'][tr], X['Sa(T1)'][test], tr))
        for nm, x in (('4', x4), ('6', x6)):
            S_, C__, s2_ = moments(x[tr], Dm[tr]); V_ = joint_eigen(S_, C__, LAM)[1]
            rm['joint' + nm][r] = rms(fit_eval(x[tr] @ V_[:, 0], x[test] @ V_[:, 0], tr)); rm['vec2_' + nm][r] = rms(fit_eval(x[tr] @ V_[:, :2], x[test] @ V_[:, :2], tr)); rm['opt' + nm][r] = rms(fit_eval(x[tr], x[test], tr))
    E_['oos'][str(Ntr)] = {m: float(np.median(v)) for m, v in rm.items()}; E_['oos'][str(Ntr)]['p_joint6_beats_joint4'] = float(np.mean(rm['joint6'] < rm['joint4']))
RES['candidates'] = E_

# =================================================================== F. weights from the sensitivity of the exceedance rate to the dispersion
# Closed form of Cornell et al. (2002): the record-to-record dispersion multiplies the exceedance rate of demand k by exp(k_z^2 beta_k^2 / (2 kappa_k^2)), with k_z the
# logarithmic slope of the hazard curve of the IM and kappa_k the slope of the demand model. For one composite k_z is common to the demands, so the weights are
# proportional to 1/kappa_k^2, evaluated at the solution (fixed-point iteration).
def kap(a, S, C): return (C @ a) / (a @ S @ a)
def risk_weights(S, C, s2):
    lam = LAM.copy()
    for it in range(500):
        a = joint_eigen(S, C, lam)[1][:, 0]; a = a / a.sum(); new = 1 / kap(a, S, C) ** 2; new /= new.sum()
        if np.max(np.abs(new - lam)) < 1e-13: break
        lam = new
    return lam, a, it
def hazard_slope(a):                        # between the 475- and 2,475-year levels of the composite at the site
    z = x4 @ (a / a.sum()); return float(np.log(2475 / 475) / (haz_level(z, 1 / 2475) - haz_level(z, 1 / 475)))
def amp_row(a, S, C, s2):
    a = a / a.sum(); kz = hazard_slope(a); ka = kap(a, S, C); b2 = b2_scalar(a, S, C, s2)
    return dict(w=a.tolist(), k=kz, kappa=ka.tolist(), beta=np.sqrt(b2).tolist(), log_amp=(0.5 * kz ** 2 * b2 / ka ** 2).tolist(), amp=np.exp(0.5 * kz ** 2 * b2 / ka ** 2).tolist(),
                sum_log_amp=float(np.sum(0.5 * kz ** 2 * b2 / ka ** 2)))
F_ = {}
for nm in ('uniform', 'hazard'):
    o = OBJ[nm]; lam, a, it = risk_weights(o['S'], o['C'], o['s2'])
    lam_r2 = (1 / o['s2']) / np.sum(1 / o['s2']); a_r2 = joint_eigen(o['S'], o['C'], lam_r2)[1][:, 0]
    F_[nm] = dict(lam=lam.tolist(), iterations=int(it), risk=amp_row(a, o['S'], o['C'], o['s2']), equal=amp_row(o['a'], o['S'], o['C'], o['s2']), Sa=amp_row(E1, o['S'], o['C'], o['s2']),
                  r2=dict(amp_row(a_r2, o['S'], o['C'], o['s2']), lam=lam_r2.tolist()),
                  sep=[amp_row(o['A'][k], o['S'], o['C'], o['s2']) for k in range(3)])
    # direct minimization of the sum of the three logarithmic amplifications over the exponents (sum of exponents one), for comparison with the fixed point
    f = lambda q: amp_row(np.append(q, 1 - q.sum()), o['S'], o['C'], o['s2'])['sum_log_amp']
    best = min((minimize(f, np.array(F_[nm]['risk']['w'][:3]) + d, method='Nelder-Mead', options={'xatol': 1e-7, 'fatol': 1e-12, 'maxiter': 4000}) for d in (0.0, 0.03, -0.03)), key=lambda r: r.fun)
    F_[nm]['direct'] = amp_row(np.append(best.x, 1 - best.x.sum()), o['S'], o['C'], o['s2'])
RES['weights'] = F_

# =================================================================== G. stiffness of the Rayleigh damping (results of damping_check.py, when present)
DMP = os.path.join(OUT, 'damping_check.npz')
if os.path.exists(DMP):
    g = np.load(DMP); I = g['idx']; assert Ds['ok'].all() and len(I) == len(np.unique(I))
    assert max(float(g['dev_' + k]) for k in ('psdr', 'pfa', 'EI', 'mu', 'pga')) < 1e-9          # the damping of the paper reproduces the catalog
    def dem(tag): return np.column_stack([np.log(g['psdr_' + tag]), np.log(g['pfa_' + tag]), np.log(np.sqrt(2 * g['EI_' + tag]))])
    Di, Dc = dem('initial'), dem('committed'); assert np.allclose(Di, Dm[I], rtol=0, atol=1e-9) and int(g['ok_committed'].sum()) == 0
    mui = g['mu_initial']; muc = g['mu_committed']; xs = x4[I]; pga_s = pga_g[I]
    def one(Dd):
        S_, C__, s2_ = moments(xs, Dd); A = separate_optima(S_, C__); a = joint_eigen(S_, C__, LAM)[1][:, 0]
        bS = dispersions(X['Sa(T1)'][I], Dd); bj = dispersions(xs @ a, Dd); bm = np.array([dispersions(xs @ A[k], Dd)[k] for k in range(3)])
        return dict(w_joint=norm1(a), w_sep=[norm1(A[k]) for k in range(3)], beta_Sa=bS.tolist(), beta_joint=bj.tolist(), beta_min=bm.tolist(), rms_Sa=rms(bS), rms_joint=rms(bj), rms_opt=rms(bm),
                    red_joint=float(1 - rms(bj) / rms(bS)), inflation=((bj / bm) ** 2).tolist(), a=a)
    oi, oc = one(Di), one(Dc); ai = oi.pop('a'); ac = oc.pop('a'); G_ = dict(n=int(len(I)), initial=oi, committed=oc)
    G_['cost_initial_exponents'] = float(np.mean(dispersions(xs @ ai, Dc) ** 2) / np.mean(dispersions(xs @ ac, Dc) ** 2) - 1)       # exponents of the paper's damping used with the other
    dl = Dc - Di; grp_ = {'all': np.ones(len(I), bool), 'elastic': mui <= 1, 'yield': mui > 1, 'mu2': mui > 2, 'mu4': mui > 4}
    G_['ratio'] = {nm: dict(n=int(m_.sum()), median=np.exp(np.median(dl[m_], axis=0)).tolist(), p05=np.exp(np.percentile(dl[m_], 5, axis=0)).tolist(), p95=np.exp(np.percentile(dl[m_], 95, axis=0)).tolist()) for nm, m_ in grp_.items()}
    G_['frac_yield'] = dict(initial=float(np.mean(mui > 1)), committed=float(np.mean(muc > 1)))
    hi = pga_s > 0.25; lo = pga_s < 0.06
    G_['pfa_amp'] = {tag: dict(lo=float(np.median(np.exp(Dd[lo, 1]) / 9.81 / pga_s[lo])), hi=float(np.median(np.exp(Dd[hi, 1]) / 9.81 / pga_s[hi]))) for tag, Dd in (('initial', Di), ('committed', Dc))}
    G_['pfa_amp']['n_lo'] = int(lo.sum()); G_['pfa_amp']['n_hi'] = int(hi.sum())
    # the misfit of the log-linear form for floor acceleration: mean residual of ln PFA about the four-IM model among the records that it predicts to be the largest 3%
    def form_misfit(Dd):
        co, be, r2_, e = ols_multi(xs, Dd[:, 1]); pred = Dd[:, 1] - e; top = pred > np.quantile(pred, 0.97); return dict(resid_top=float(e[top].mean()), n_top=int(top.sum()), beta=float(be))
    G_['pfa_form'] = dict(initial=form_misfit(Di), committed=form_misfit(Dc))
    RES['damping'] = G_

json.dump(RES, open(os.path.join(OUT, 'results_checks.json'), 'w'), indent=1)
print('results written:', os.path.join(OUT, 'results_checks.json'))
