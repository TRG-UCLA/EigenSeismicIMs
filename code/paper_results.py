"""All numbers, tables and figure data for the paper. Usage: python paper_results.py catalog.npz outdir"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, skew, kurtosis
from scipy.linalg import eigh
from cim import *

CAT, OUT = sys.argv[1], sys.argv[2]
FAST = len(sys.argv) > 3 and sys.argv[3] == 'fast'
os.makedirs(OUT, exist_ok=True)
c = np.load(CAT)
ok = (c['ok'] == 0) & np.isfinite(c['EI']) & (c['EI'] > 0)
M = c['M'][ok]; R = c['R'][ok]; lnR = np.log(R); N = len(M)
Tl = c['Tlist']; sa = c['sa'][ok]
T1b = float(c['bldT'][0])
X = {'Sa(T1)': np.log(sa[:, 10]), 'PGA': np.log(c['pga'][ok]), 'PGV': np.log(c['pgv'][ok]), 'CAV': np.log(c['cav'][ok]),
     'Sa_avg': np.mean(np.log(sa[:, :10]), axis=1)}
DN = ['PSDR', 'PFA', 'VE']
Dm = np.column_stack([np.log(c['psdr'][ok]), np.log(c['pfa'][ok]), np.log(np.sqrt(2 * c['EI'][ok]))])
mu = c['mu'][ok]
LAM = np.ones(3) / 3
SETS = {'2': ['Sa(T1)', 'PGA'], '4': ['Sa(T1)', 'PGA', 'PGV', 'CAV']}
xs = {k: np.column_stack([X[n] for n in v]) for k, v in SETS.items()}
RES = {}
rng = np.random.default_rng(2026)
def rms(b): return float(np.sqrt(np.mean(np.asarray(b) ** 2)))

# ------------------------------------------------------------------ 1. suite and model statistics
g = 9.81
RES['suite'] = dict(N_total=int(len(c['M'])), N=int(N), n_fail=int((c['ok'] != 0).sum()),
                    frac_y=float(np.mean(mu > 1)), frac_mu2=float(np.mean(mu > 2)), frac_mu4=float(np.mean(mu > 4)),
                    psdr_pct=[float(100 * np.percentile(c['psdr'][ok], q)) for q in (50, 95, 99, 100)],
                    pfa_pct=[float(np.percentile(c['pfa'][ok], q) / g) for q in (50, 95, 99, 100)],
                    mu_pct=[float(np.percentile(mu, q)) for q in (50, 95, 99, 100)],
                    pga_pct=[float(np.percentile(c['pga'][ok], q) / 981.0) for q in (5, 50, 95, 100)],
                    T=[float(t) for t in c['bldT']], dy_pct=[float(100 * v / c['h']) for v in c['dy']],
                    VyW=float(c['Sy'][0] / (8 * 1000.0 * 9.8)), gov_story=np.bincount(np.argmax(c['drift'][ok], axis=1), minlength=8).tolist(),
                    gov_floor=np.bincount(np.argmax(c['pfaf'][ok], axis=1), minlength=8).tolist())
h_ = 10 ** (-0.05 + 0.15 * M); Re = np.sqrt(R ** 2 + h_ ** 2)
Xg = np.column_stack([np.ones(N), M, M ** 2, np.log(Re), M * np.log(Re), Re])
def gmm_resid(y):
    b = np.linalg.lstsq(Xg, y, rcond=None)[0]; return y - Xg @ b, b
imv = {'PGA': np.log(c['pga'][ok]), 'Sa(0.2)': np.log(sa[:, 14]), 'Sa(0.5)': np.log(sa[:, 16]), 'Sa(1.0)': np.log(sa[:, 17]),
       'Sa(2.0)': np.log(sa[:, 18]), 'Sa(3.0)': np.log(sa[:, 19]), 'PGV': np.log(c['pgv'][ok]), 'CAV': np.log(c['cav'][ok]), 'D595': np.log(c['d595'][ok])}
rr = {k: gmm_resid(v)[0] for k, v in imv.items()}
Cc = np.corrcoef(np.array(list(rr.values()))); nm = list(rr.keys()); cc = lambda a, b: float(Cc[nm.index(a), nm.index(b)])
pairs = [('PGA', 'Sa(1.0)', baker_jayaram(0.01, 1.0)), ('PGA', 'Sa(0.2)', baker_jayaram(0.01, 0.2)), ('Sa(0.2)', 'Sa(1.0)', baker_jayaram(0.2, 1.0)),
         ('Sa(0.5)', 'Sa(1.0)', baker_jayaram(0.5, 1.0)), ('Sa(1.0)', 'Sa(2.0)', baker_jayaram(1.0, 2.0)), ('Sa(1.0)', 'Sa(3.0)', baker_jayaram(1.0, 3.0))]
RES['imcorr'] = dict(sigma={k: float(v.std()) for k, v in rr.items()}, pairs=[[a, b, cc(a, b), float(t)] for a, b, t in pairs],
                     other={'PGV-PGA': cc('PGV', 'PGA'), 'PGV-Sa(1.0)': cc('PGV', 'Sa(1.0)'), 'CAV-PGA': cc('CAV', 'PGA'), 'CAV-PGV': cc('CAV', 'PGV'),
                            'CAV-Sa(1.0)': cc('CAV', 'Sa(1.0)'), 'D595-PGA': cc('D595', 'PGA'), 'D595-CAV': cc('D595', 'CAV')},
                     total_corr4=np.corrcoef(xs['4'].T).tolist())

# ------------------------------------------------------------------ 2. classical criteria for one demand (2 IMs, PSDR)
x2 = xs['2']; d = Dm[:, 0]
th = np.deg2rad(np.arange(-89.9, 90.0001, 0.1)); col = {k: np.zeros(len(th)) for k in ['beta', 'rho', 'b_raw', 'zeta_raw', 'b_std', 'zeta_std', 'suff']}
for i, t in enumerate(th):
    z = np.cos(t) * x2[:, 0] + np.sin(t) * x2[:, 1]
    al, ka, be, r2 = ols(z, d); sz = z.std(ddof=1)
    col['beta'][i] = be; col['rho'][i] = np.sign(ka) * np.sqrt(r2); col['b_raw'][i] = ka; col['zeta_raw'][i] = be / abs(ka)
    col['b_std'][i] = ka * sz; col['zeta_std'][i] = be / abs(ka * sz); col['suff'][i] = resid_r2(d - al - ka * z, M, lnR)
deg = np.rad2deg(th)
RES['collapse'] = dict(eff=float(deg[col['beta'].argmin()]), corr=float(deg[col['rho'].argmax()]), prac_std=float(deg[col['b_std'].argmax()]),
                       prof_std=float(deg[col['zeta_std'].argmin()]), prac_raw=float(deg[col['b_raw'].argmax()]), prof_raw=float(deg[col['zeta_raw'].argmin()]),
                       suff=float(deg[col['suff'].argmin()]), beta_min=float(col['beta'].min()), beta_at_prac_raw=float(col['beta'][col['b_raw'].argmax()]),
                       beta_at_prof_raw=float(col['beta'][col['zeta_raw'].argmin()]), beta_at_suff=float(col['beta'][col['suff'].argmin()]),
                       suff_at_eff=float(col['suff'][col['beta'].argmin()]), suff_min=float(col['suff'].min()),
                       beta_Sa=float(col['beta'][np.argmin(np.abs(deg))]), beta_PGA=float(col['beta'][-1]),
                       suff_Sa=float(col['suff'][np.argmin(np.abs(deg))]), suff_PGA=float(col['suff'][-1]))
S2, C2, s22 = moments(x2, Dm[:, :1]); a_cf = separate_optima(S2, C2)[0]
RES['collapse']['closed_form'] = float(np.rad2deg(np.arctan2(a_cf[1], a_cf[0])))
# curves for Fig: three demands vs theta
curves = np.zeros((len(th), 3))
for i, t in enumerate(th):
    curves[i] = dispersions(np.cos(t) * x2[:, 0] + np.sin(t) * x2[:, 1], Dm)
np.savez(os.path.join(OUT, 'theta_curves.npz'), deg=deg, beta=curves, suff=col['suff'])

# ------------------------------------------------------------------ 3. the two cases
def suff3(e_list): return [float(resid_r2(e, M, lnR)) for e in e_list]
def scalar_row(z):
    b = []; e = []
    for k in range(3):
        al, ka, be, r2 = ols(z, Dm[:, k]); b.append(float(be)); e.append(Dm[:, k] - al - ka * z)
    return dict(beta=b, rms=rms(b), suff=suff3(e))
def vector_row(Z):
    b = []; e = []
    for k in range(3):
        co, be, r2, ee = ols_multi(Z, Dm[:, k]); b.append(float(be)); e.append(ee)
    return dict(beta=b, rms=rms(b), suff=suff3(e))
CASE = {}
for key, names in SETS.items():
    x = xs[key]; n = x.shape[1]
    S, C, s2 = moments(x, Dm); A = separate_optima(S, C)
    nu, V = joint_eigen(S, C, LAM); wm, a_m, A_, Gm, e_k = reduced_eigen(S, C, LAM)
    a = V[:, 0]
    Jf = lambda q: float(np.mean(dispersions(x @ q, Dm) ** 2))
    best = None
    for _ in range(4 if FAST else 12):
        r = minimize(Jf, rng.standard_normal(n), method='Nelder-Mead', options={'xatol': 1e-9, 'fatol': 1e-14, 'maxiter': 40000, 'maxfev': 40000})
        if best is None or r.fun < best.fun: best = r
    ab = unit_var(best.x, S); ab *= np.sign(ab @ C.sum(0))
    tot = float(LAM @ s2); nr = min(n, 3)
    pred = [float(np.sqrt(max(tot - nu[:r].sum(), 0))) for r in range(1, nr + 1)]
    real = [rms([ols_multi(x @ V[:, :r], Dm[:, k])[1] for k in range(3)]) for r in range(1, nr + 1)]
    bmin = [float(dispersions(x @ A[k], Dm)[k]) for k in range(3)]
    CASE[key] = dict(names=names, w_sep=[(A[k] / A[k].sum()).tolist() for k in range(3)], w_joint=(a / a.sum()).tolist(), G=Gm.tolist(),
                     nu=nu[:nr].tolist(), nu_m=wm[:nr].tolist(), e_k=e_k.tolist(), s2=s2.tolist(), r2max=(e_k / s2).tolist(),
                     J_eig=Jf(a), J_bf=float(best.fun), cos_bf=float(abs(ab @ S @ a)), cos_nm=float(abs(a @ S @ a_m)),
                     pred_rms=pred, real_rms=real, beta_min=bmin, inflation=[float((b / bm) ** 2) for b, bm in zip(dispersions(x @ a, Dm), bmin)],
                     row_joint=scalar_row(x @ a), rows_sep=[scalar_row(x @ A[k]) for k in range(3)],
                     row_vec2=vector_row(x @ V[:, :2]) if n > 2 else None, row_all=vector_row(x),
                     gap_rel=float((nu[0] - nu[1]) / nu[0]))
    CASE[key]['_obj'] = (S, C, s2, A, V, nu)
RES['case'] = {k: {kk: vv for kk, vv in v.items() if kk != '_obj'} for k, v in CASE.items()}
RES['singles'] = {nm: scalar_row(X[nm]) for nm in ['Sa(T1)', 'PGA', 'PGV', 'CAV', 'Sa_avg']}
RES['theta_marks'] = dict(sep=[float(np.rad2deg(np.arctan2(w[1], w[0]))) for w in CASE['2']['w_sep']],
                          joint=float(np.rad2deg(np.arctan2(CASE['2']['w_joint'][1], CASE['2']['w_joint'][0]))))
# weight-scheme sensitivity (4 IMs)
S, C, s2, A, V, nu = CASE['4']['_obj']; bmin = np.array(CASE['4']['beta_min'])
RES['schemes'] = {}
for nm_, w in {'beta2': np.ones(3) / 3, 'r2': (1 / s2) / np.sum(1 / s2), 'inflation': (1 / bmin ** 2) / np.sum(1 / bmin ** 2)}.items():
    nu_, V_ = joint_eigen(S, C, w); a_ = V_[:, 0]; b_ = dispersions(xs['4'] @ a_, Dm)
    RES['schemes'][nm_] = dict(w=(a_ / a_.sum()).tolist(), beta=b_.tolist(), rms=rms(b_), inflation=((b_ / bmin) ** 2).tolist())
# alternative scalarisations: do their optima stay in the span of the separate optima?
def out_of_span(q):
    gq = np.linalg.solve(A @ S @ A.T, A @ S @ q); dq = q - A.T @ gq
    return float(np.sqrt(dq @ S @ dq / (q @ S @ q)))
alt = {'sum_beta': lambda q: float(np.sum(dispersions(xs['4'] @ q, Dm))), 'minimax': lambda q: float(np.max(dispersions(xs['4'] @ q, Dm) / bmin))}
RES['alt'] = {}
for nm_, f in alt.items():
    best = None
    for _ in range(4 if FAST else 16):
        r = minimize(f, V[:, 0] + 0.5 * rng.standard_normal(4), method='Nelder-Mead', options={'xatol': 1e-10, 'fatol': 1e-14, 'maxiter': 60000, 'maxfev': 60000})
        if best is None or r.fun < best.fun: best = r
    q = best.x; b_ = dispersions(xs['4'] @ q, Dm)
    RES['alt'][nm_] = dict(out_of_span=out_of_span(q), w=(q / q.sum()).tolist(), beta=b_.tolist())
# response-regime dependence of the per-demand optimal weights
RES['regime'] = {}
for nm_, msk in {'elastic': mu <= 1.0, 'inelastic': mu > 2.0}.items():
    S_, C_, s2_ = moments(xs['4'][msk], Dm[msk]); A_ = separate_optima(S_, C_)
    RES['regime'][nm_] = dict(n=int(msk.sum()), w=[(A_[k] / A_[k].sum()).tolist() for k in range(3)],
                              beta_local=[float(ols(xs['4'][msk] @ A_[k], Dm[msk, k])[2]) for k in range(3)],
                              beta_global=[float(ols(xs['4'][msk] @ A[k], Dm[msk, k])[2]) for k in range(3)],
                              beta_Sa=[float(ols(X['Sa(T1)'][msk], Dm[msk, k])[2]) for k in range(3)])

# ------------------------------------------------------------------ 4. finite-sample behaviour (out of sample)
perm = rng.permutation(N); ntest = min(5000, N // 3); test = perm[:ntest]; pool = perm[ntest:]
popV = {k: CASE[k]['_obj'][4][:, :2].copy() for k in SETS}
def fit_eval(Ztr, Zte, tr):
    Ztr = Ztr if Ztr.ndim == 2 else Ztr[:, None]; Zte = Zte if Zte.ndim == 2 else Zte[:, None]
    Xtr = np.column_stack([np.ones(len(Ztr)), Ztr]); Xte = np.column_stack([np.ones(len(Zte)), Zte])
    out = np.zeros(3); pf = np.zeros(3)
    for k in range(3):
        b = np.linalg.lstsq(Xtr, Dm[tr, k], rcond=None)[0]
        out[k] = np.sqrt(np.mean((Dm[test, k] - Xte @ b) ** 2)); e = Dm[tr, k] - Xtr @ b
        pM, pR = suff_pvalues(e, M[tr], lnR[tr]); pf[k] = (pM < 0.05) or (pR < 0.05)
    return out, pf
METH = ['Sa(T1)', 'PGA', 'PGV', 'CAV', 'Sa_avg', 'joint2', 'joint2_fixed', 'joint4', 'joint4_fixed', 'opt2', 'opt4', 'vec2', 'vec2_fixed']
REP = 60 if FAST else 400
RES['oos'] = {}
for Ntr in (30, 50, 100, 400):
    rm = {m: np.zeros((REP, 3)) for m in METH}; pf = {m: np.zeros((REP, 3)) for m in METH}; wts = {'2': np.zeros((REP, 2)), '4': np.zeros((REP, 4))}
    for r in range(REP):
        tr = rng.choice(pool, Ntr, replace=False)
        for m in METH[:5]: rm[m][r], pf[m][r] = fit_eval(X[m][tr], X[m][test], tr)
        for k in SETS:
            x = xs[k]; S_, C_, s2_ = moments(x[tr], Dm[tr]); nu_, V_ = joint_eigen(S_, C_, LAM); a_ = V_[:, 0]; wts[k][r] = a_ / a_.sum()
            rm['joint' + k][r], pf['joint' + k][r] = fit_eval(x[tr] @ a_, x[test] @ a_, tr)
            rm['joint%s_fixed' % k][r], pf['joint%s_fixed' % k][r] = fit_eval(x[tr] @ popV[k][:, 0], x[test] @ popV[k][:, 0], tr)
            rm['opt' + k][r], pf['opt' + k][r] = fit_eval(x[tr], x[test], tr)
            if k == '4':
                rm['vec2'][r], pf['vec2'][r] = fit_eval(x[tr] @ V_[:, :2], x[test] @ V_[:, :2], tr)
                rm['vec2_fixed'][r], pf['vec2_fixed'][r] = fit_eval(x[tr] @ popV[k], x[test] @ popV[k], tr)
    rs = lambda m: np.sqrt(np.mean(rm[m] ** 2, axis=1))
    RES['oos'][str(Ntr)] = {m: dict(beta=np.median(rm[m], axis=0).tolist(), rms=float(np.median(rs(m))), p05=float(np.percentile(rs(m), 5)),
                                    p95=float(np.percentile(rs(m), 95)), fail=pf[m].mean(axis=0).tolist()) for m in METH}
    RES['oos'][str(Ntr)]['_w'] = {k: dict(mean=wts[k].mean(0).tolist(), std=wts[k].std(0).tolist()) for k in wts}
    RES['oos'][str(Ntr)]['_pbeat'] = dict(j2_vs_Sa=float(np.mean(rs('joint2') < rs('Sa(T1)'))), j4_vs_Sa=float(np.mean(rs('joint4') < rs('Sa(T1)'))),
                                          j4_vs_Saavg=float(np.mean(rs('joint4') < rs('Sa_avg'))), v2_vs_j4=float(np.mean(rs('vec2') < rs('joint4'))))

# ------------------------------------------------------------------ 5. optimality gap of Sa_avg within its own family (10 spectral ordinates)
x10 = np.log(sa[:, :10]); S10, C10, s210 = moments(x10, Dm); A10 = separate_optima(S10, C10); nu10, V10 = joint_eigen(S10, C10, LAM)
eq = np.ones(10) / 10
RES['yard'] = dict(periods=(Tl[:10]).tolist(), beta_avg=dispersions(x10 @ eq, Dm).tolist(), beta_joint=dispersions(x10 @ V10[:, 0], Dm).tolist(),
                   beta_sep=[float(dispersions(x10 @ A10[k], Dm)[k]) for k in range(3)], w_joint=(V10[:, 0] / V10[:, 0].sum()).tolist(),
                   w_sep=[(A10[k] / A10[k].sum()).tolist() for k in range(3)], cond=float(np.linalg.cond(S10)))
RES['yard']['rms_avg'] = rms(RES['yard']['beta_avg']); RES['yard']['rms_joint'] = rms(RES['yard']['beta_joint'])
for Ntr in (100, 400):
    o = np.zeros((REP, 2))
    for r in range(REP):
        tr = rng.choice(pool, Ntr, replace=False); S_, C_, s2_ = moments(x10[tr], Dm[tr]); nu_, V_ = joint_eigen(S_, C_, LAM)
        o[r, 0] = rms(fit_eval(x10[tr] @ V_[:, 0], x10[test] @ V_[:, 0], tr)[0]); o[r, 1] = rms(fit_eval(x10[tr] @ eq, x10[test] @ eq, tr)[0])
    RES['yard']['oos_%d' % Ntr] = dict(joint=float(np.median(o[:, 0])), avg=float(np.median(o[:, 1])), p_beat=float(np.mean(o[:, 0] < o[:, 1])))

# ------------------------------------------------------------------ 6. risk benchmark against direct Monte Carlo
w = 10.0 ** (-(M - 5.5)) * R; w /= w.sum()
pga_g = np.exp(X['PGA']) / 981.0; p04 = float(np.sum(w[pga_g > 0.4])); NU = (1 / 475.0) / p04
def haz_level(v, maf):
    o = np.argsort(-v); cw = np.cumsum(w[o]) * NU; return v[o][np.searchsorted(cw, maf)]
RP = [475, 2475]
lev = np.array([[haz_level(Dm[:, k], 1 / rp) for rp in RP] for k in range(3)])
true = np.array([[NU * np.sum(w[Dm[:, k] > lev[k, j]]) for j in range(2)] for k in range(3)])
bs = []
for _ in range(100 if FAST else 300):
    i = rng.integers(0, N, N); ww = 10.0 ** (-(M[i] - 5.5)) * R[i]; ww /= ww.sum()
    bs.append([[np.sum(ww[Dm[i, k] > lev[k, j]]) * NU for j in range(2)] for k in range(3)])
def risk(Ztr, Zall, tr):
    Ztr = Ztr if Ztr.ndim == 2 else Ztr[:, None]; Zall = Zall if Zall.ndim == 2 else Zall[:, None]
    Xtr = np.column_stack([np.ones(len(Ztr)), Ztr]); Xall = np.column_stack([np.ones(len(Zall)), Zall]); out = np.zeros((3, 2))
    for k in range(3):
        b = np.linalg.lstsq(Xtr, Dm[tr, k], rcond=None)[0]; e = Dm[tr, k] - Xtr @ b
        beta = np.sqrt(e @ e / (len(tr) - Xtr.shape[1])); mu_ = Xall @ b
        for j in range(2): out[k, j] = NU * np.sum(w * norm.sf((lev[k, j] - mu_) / beta))
    return out
RM = ['Sa(T1)', 'PGA', 'PGV', 'CAV', 'Sa_avg', 'joint2', 'joint4', 'opt4', 'vec2']
RES['risk'] = dict(nu=float(NU), p04=p04, levels=np.exp(lev).tolist(), true=true.tolist(), boot=np.std(np.log(np.array(bs)), axis=0).tolist(),
                   n_exc=[[int(np.sum(Dm[:, k] > lev[k, j])) for j in range(2)] for k in range(3)],
                   pga2475=float(haz_level(pga_g, 1 / 2475)), sa475=float(np.exp(haz_level(X['Sa(T1)'], 1 / 475)) / 981), sa2475=float(np.exp(haz_level(X['Sa(T1)'], 1 / 2475)) / 981), runs={})
for label, pm in [('uniform', np.ones(N, bool)), ('strong', (M >= 6.5) & (R <= 40))]:
    pl = np.where(pm)[0]
    for Ntr in (50, 100):
        REPR = 40 if FAST else 300; est = {m: np.zeros((REPR, 3, 2)) for m in RM}
        for r in range(REPR):
            tr = rng.choice(pl, Ntr, replace=False)
            for m in RM[:5]: est[m][r] = risk(X[m][tr], X[m], tr)
            for k in SETS:
                x = xs[k]; S_, C_, s2_ = moments(x[tr], Dm[tr]); nu_, V_ = joint_eigen(S_, C_, LAM)
                est['joint' + k][r] = risk(x[tr] @ V_[:, 0], x @ V_[:, 0], tr)
                if k == '4':
                    est['opt4'][r] = risk(x[tr], x, tr); est['vec2'][r] = risk(x[tr] @ V_[:, :2], x @ V_[:, :2], tr)
        RES['risk']['runs']['%s_%d' % (label, Ntr)] = {m: dict(med=np.exp(np.median(np.log(est[m] / true[None]), axis=0)).tolist(),
                                                              sd=np.log(est[m] / true[None]).std(axis=0).tolist(),
                                                              p16=np.exp(np.percentile(np.log(est[m] / true[None]), 16, axis=0)).tolist(),
                                                              p84=np.exp(np.percentile(np.log(est[m] / true[None]), 84, axis=0)).tolist(),
                                                              rmse=float(np.sqrt(np.mean(np.log(est[m] / true[None]) ** 2)))) for m in RM}
        RES['risk']['runs']['%s_%d' % (label, Ntr)]['_npool'] = int(len(pl))

# ------------------------------------------------------------------ 7. hazard computability of the composite (GMM + joint lognormality)
B4 = np.column_stack([gmm_resid(xs['4'][:, j])[1] for j in range(4)]); mu4 = Xg @ B4; R4 = xs['4'] - mu4; Sw = np.cov(R4.T)
RES['hazard'] = dict(Sw_corr=np.corrcoef(R4.T).tolist(), sigma=np.sqrt(np.diag(Sw)).tolist(), items={})
aj = CASE['4']['_obj'][4][:, 0]
for nm_, q in [('Sa(T1)', np.array([1., 0, 0, 0])), ('PGA', np.array([0, 1., 0, 0])), ('PGV', np.array([0, 0, 1., 0])), ('CAV', np.array([0, 0, 0, 1.])), ('joint4', aj / aj.sum())]:
    z = xs['4'] @ q; mz = mu4 @ q; sz = float(np.sqrt(q @ Sw @ q)); item = dict(sigma=sz, skew=float(skew(z - mz)), exkurt=float(kurtosis(z - mz)))
    for rp in RP:
        zl = haz_level(z, 1 / rp); item['rate_ratio_%d' % rp] = float(NU * np.sum(w * norm.sf((zl - mz) / sz)) * rp)
        zz = np.linspace(zl - 1.0, zl + 1.0, 801); lamz = np.array([NU * np.sum(w * norm.sf((v - mz) / sz)) for v in zz[::8]])
        item['level_ratio_%d' % rp] = float(np.exp(np.interp(-np.log(1 / rp), -np.log(lamz), zz[::8]) - zl))
    RES['hazard']['items'][nm_] = item

# ------------------------------------------------------------------ 8. is the log-linear form adequate? (nonlinear benchmark with the same IMs)
from sklearn.ensemble import HistGradientBoostingRegressor
tr = pool; RES['ml'] = {}
for k in range(3):
    lin = np.linalg.lstsq(np.column_stack([np.ones(len(tr)), xs['4'][tr]]), Dm[tr, k], rcond=None)[0]
    e_lin = Dm[test, k] - np.column_stack([np.ones(len(test)), xs['4'][test]]) @ lin
    gb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, random_state=0).fit(xs['4'][tr], Dm[tr, k])
    Xp = np.column_stack([xs['4'], M, lnR]); gb2 = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, random_state=0).fit(Xp[tr], Dm[tr, k])
    RES['ml'][DN[k]] = dict(linear=float(np.sqrt(np.mean(e_lin ** 2))), gbm=float(np.sqrt(np.mean((Dm[test, k] - gb.predict(xs['4'][test])) ** 2))),
                            gbm_MR=float(np.sqrt(np.mean((Dm[test, k] - gb2.predict(Xp[test])) ** 2))))
# ------------------------------------------------------------------ 9. floor acceleration: where the log-linear form fails
kP = 1; lfa = Dm[:, kP]; RES['pfaform'] = {}
for lab_, mask_ in [('all', np.ones(N, bool)), ('strong', (M >= 6.5) & (R <= 40))]:
    Xf = np.column_stack([np.ones(mask_.sum()), xs['4'][mask_]]); bf = np.linalg.lstsq(Xf, lfa[mask_], rcond=None)[0]
    ef = lfa[mask_] - Xf @ bf; bet_ = float(np.sqrt(ef @ ef / (mask_.sum() - 5))); mf = np.column_stack([np.ones(N), xs['4']]) @ bf
    rat = [float(NU * np.sum(w * norm.sf((lev[kP, j] - mf) / bet_)) / true[kP, j]) for j in range(2)]
    efs = np.sort(ef); rat_emp = [float(NU * np.sum(w * (1 - np.searchsorted(efs, lev[kP, j] - mf) / len(efs))) / true[kP, j]) for j in range(2)]
    hi_ = mf > lev[kP, 0]; hi2_ = mf > lev[kP, 1]
    RES['pfaform'][lab_] = dict(beta=bet_, ratio=rat, ratio_emp=rat_emp, resid_hi=float(np.mean(lfa[hi_] - mf[hi_])), n_hi=int(hi_.sum()), resid_hi2=float(np.mean(lfa[hi2_] - mf[hi2_])), n_hi2=int(hi2_.sum()), slope_sum=float(bf[1:].sum()))
RES['pfaform']['pga_bins'] = []           # local slope of ln PFA on ln PGA in bins of the predictor
pga_g_ = np.exp(X['PGA']) / 981.0
for lo_, up_ in [(0, 0.06), (0.06, 0.12), (0.12, 0.25), (0.25, np.inf)]:
    m_ = (pga_g_ > lo_) & (pga_g_ <= up_); al_, ka_, be_, r2_ = ols(X['PGA'][m_], lfa[m_])
    RES['pfaform']['pga_bins'].append(dict(lo=lo_, hi=None if np.isinf(up_) else up_, n=int(m_.sum()), slope=float(ka_), yielded=float(np.mean(mu[m_] > 1)),
                                           amp=float(np.exp(np.median(lfa[m_] + np.log(100.0) - X['PGA'][m_])))))
# what makes the four-IM scalar insufficient for floor acceleration: drop one constituent at a time, other exponents unchanged
def _r2(e_, cols):
    Xc = np.column_stack([np.ones(N)] + cols); return float(1 - np.var(e_ - Xc @ np.linalg.lstsq(Xc, e_, rcond=None)[0]) / np.var(e_))
RES['suffmech'] = {}
for lab_, a_ in [('joint4', aj), ('noCAV', aj * np.array([1., 1, 1, 0])), ('noPGV', aj * np.array([1., 1, 0, 1]))]:
    z_ = xs['4'] @ a_; al_, ka_, be_, r2_ = ols(z_, lfa); e_ = lfa - al_ - ka_ * z_
    RES['suffmech'][lab_] = dict(beta=float(be_), r2=_r2(e_, [M, lnR]), r2_M=_r2(e_, [M]), r2_R=_r2(e_, [lnR]))
# ------------------------------------------------------------------ 10. composites from existing constructions, and named IMs
S4, C4, s24, A4, V4, nu4 = CASE['4']['_obj']; x4 = xs['4']; Jstar4 = float(CASE['4']['J_eig'])
Sdd = np.cov(Dm.T)
def _J(row): return float(np.mean(np.square(row['beta'])))
EX = {}
# canonical correlation analysis: IM-side variates, i.e. the eigenproblem with weight matrix inv(cov(demands))
wc, Uc = eigh(C4.T @ np.linalg.solve(Sdd, C4), S4); oc = np.argsort(wc)[::-1]; wc = wc[oc]; Uc = Uc[:, oc]
ac = Uc[:, 0] * np.sign(Uc[:, 0].sum()); bdem = np.linalg.solve(Sdd, C4 @ ac)
EX['CCA'] = dict(scalar_row(x4 @ ac), w=(ac / ac.sum()).tolist(), rho=[float(np.sqrt(v)) for v in wc[:3]], dem_w=(bdem / np.abs(bdem).sum()).tolist())
EX['CCA2'] = vector_row(x4 @ Uc[:, :2])
# partial least squares, one component, three standardized responses: weight = leading left singular vector of Xs'Ys
sx_ = x4.std(0, ddof=1); sd_ = Dm.std(0, ddof=1); Xs_ = (x4 - x4.mean(0)) / sx_; Ys_ = (Dm - Dm.mean(0)) / sd_
u_, sv_, vt_ = np.linalg.svd(Xs_.T @ Ys_ / (N - 1), full_matrices=False); ap = u_[:, 0] / sx_; ap *= np.sign(ap.sum())
EX['PLS'] = dict(scalar_row(x4 @ ap), w=(ap / ap.sum()).tolist())
# first principal component of the standardized IMs (unsupervised)
wp_, Up_ = np.linalg.eigh(np.corrcoef(x4.T)); apc = Up_[:, -1] / sx_; apc *= np.sign(apc.sum())
EX['PCA'] = dict(scalar_row(x4 @ apc), w=(apc / apc.sum()).tolist(), var_share=float(wp_[-1] / wp_.sum()))
for k_ in EX: EX[k_]['phi'] = _J(EX[k_]) / Jstar4
RES['existing'] = EX
# named composites with fixed exponents; phi = factor relative to the four-IM scalar optimum, phi_own = relative to the scalar optimum of the IM's own constituents
lsa = np.log(sa); ld595 = np.log(c['d595'][ok]); idx_np = [10, 7, 8, 9]          # T1 and the ordinates between T1 and 2 T1
assert abs(Tl[9] / T1b - 2.0) < 1e-6 and all(Tl[j] > T1b for j in idx_np[1:]) and Tl[6] < T1b
def fam_opt(cols):
    Xf = np.column_stack(cols); Sf, Cf, s2f = moments(Xf, Dm); nuf, Vf = joint_eigen(Sf, Cf, LAM); return float(np.mean(dispersions(Xf @ Vf[:, 0], Dm) ** 2))
NAMED = {}
def add_named(key, z, fam_cols, note):
    r_ = scalar_row(z); r_.update(phi=_J(r_) / Jstar4, phi_own=_J(r_) / fam_opt(fam_cols), n_fam=len(fam_cols), note=note); NAMED[key] = r_
add_named('Cordova', 0.5 * lsa[:, 10] + 0.5 * lsa[:, 9], [lsa[:, 10], lsa[:, 9]], 'Sa(T1)^0.5 Sa(2T1)^0.5')
add_named('INp', lsa[:, 10] + 0.4 * (lsa[:, idx_np].mean(1) - lsa[:, 10]), [lsa[:, j] for j in idx_np], 'Sa(T1) Np^0.4, Np from 4 ordinates between T1 and 2T1')
add_named('Sa_avg', X['Sa_avg'], [lsa[:, j] for j in range(10)], 'geometric mean of 10 ordinates between 0.2T1 and 2T1')
add_named('Fajfar', X['PGV'] + 0.25 * ld595, [X['PGV'], ld595], 'PGV tD^0.25, tD = 5-95% significant duration')
RES['named'] = NAMED
# ------------------------------------------------------------------ 12. the sufficiency test on an exactly sufficient IM; spread of fitted exponents
# Demands are simulated from the log-linear model fitted to the whole suite, with independent normal residuals, so that the IM is sufficient by
# construction; the customary test (residuals regressed on M and on ln R, 5% level each) is then applied in clouds of 100 records. This block has
# its own random stream and comes last, so that the random draws of the earlier sections do not depend on it.
rng2 = np.random.default_rng(20261127); REPN = 300 if FAST else 3000
def null_rate(Z):
    Z = Z if Z.ndim == 2 else Z[:, None]; A_ = np.column_stack([np.ones(N), Z]); co_ = np.linalg.lstsq(A_, Dm, rcond=None)[0]
    sd_ = (Dm - A_ @ co_).std(0, ddof=A_.shape[1]); f_ = np.zeros(3)
    for r in range(REPN):
        tr = rng2.choice(N, 100, replace=False); At = A_[tr]; dt_ = At @ co_ + rng2.standard_normal((100, 3)) * sd_; e_ = dt_ - At @ np.linalg.lstsq(At, dt_, rcond=None)[0]
        for k in range(3):
            pM, pR = suff_pvalues(e_[:, k], M[tr], lnR[tr]); f_[k] += (pM < 0.05) or (pR < 0.05)
    return (f_ / REPN).tolist()
def r2_on(v, Z):
    Z = Z if Z.ndim == 2 else Z[:, None]; A_ = np.column_stack([np.ones(N), Z]); e_ = v - A_ @ np.linalg.lstsq(A_, v, rcond=None)[0]; return float(1 - e_ @ e_ / np.sum((v - v.mean()) ** 2))
RES['suffnull'] = dict(reps=REPN, opt4=null_rate(xs['4']), Sa=null_rate(X['Sa(T1)']), r2_M=[r2_on(M, xs['4']), r2_on(M, X['Sa(T1)'])], r2_lnR=[r2_on(lnR, xs['4']), r2_on(lnR, X['Sa(T1)'])])
REPW = 200 if FAST else 2000; RES['wstd'] = {}
for Ntr in (30, 100):                              # standard deviation of the fitted exponents (scaled to sum to one), from more clouds than section 4 uses
    W_ = np.zeros((REPW, 4))
    for r in range(REPW):
        tr = rng2.choice(N, Ntr, replace=False); S_, C_, s2_ = moments(xs['4'][tr], Dm[tr]); a_ = joint_eigen(S_, C_, LAM)[1][:, 0]; W_[r] = a_ / a_.sum()
    RES['wstd'][str(Ntr)] = dict(reps=REPW, std=W_.std(0).tolist())
json.dump(RES, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
print("results written:", os.path.join(OUT, 'results.json'))
