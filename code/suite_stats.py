"""Statistics of one ground-motion suite for one structure: dispersions, optimal exponents, optimality factors, and the transfer
of exponents between suites. Shared by paper_results_rec.py (8-story building) and paper_results_smf.py (4-story frame).
A catalog must hold the period list of make_catalog_os.periods(): columns 0-9 of `sa` span 0.2 T1 to 2 T1 and column 10 is T1."""
import numpy as np
from scipy.linalg import eigh
from cim import *

LAM = np.ones(3) / 3
SETS = {'2': ['Sa(T1)', 'PGA'], '4': ['Sa(T1)', 'PGA', 'PGV', 'CAV']}
SINGLES = ['Sa(T1)', 'PGA', 'PGV', 'CAV', 'Sa_avg']
IDX_NP = [10, 7, 8, 9]                                   # T1 and the ordinates between T1 and 2 T1 (as in paper_results.py)
def rms(b): return float(np.sqrt(np.mean(np.asarray(b) ** 2)))

def load(path):
    c = np.load(path, allow_pickle=True)
    ok = (c['ok'] == 0) & np.isfinite(c['EI']) & (c['EI'] > 0)
    for k in ('pga', 'pgv', 'cav', 'd595', 'psdr', 'pfa'): ok &= np.isfinite(c[k]) & (c[k] > 0)
    ok &= np.all(np.isfinite(c['sa']) & (c['sa'] > 0), axis=1)
    sa = c['sa'][ok]
    D = dict(N=int(ok.sum()), n_all=int(len(ok)), Tl=c['Tlist'], T1=float(c['bldT'][0]), lsa=np.log(sa), ld595=np.log(c['d595'][ok]),
             X={'Sa(T1)': np.log(sa[:, 10]), 'PGA': np.log(c['pga'][ok]), 'PGV': np.log(c['pgv'][ok]), 'CAV': np.log(c['cav'][ok]),
                'Sa_avg': np.mean(np.log(sa[:, :10]), axis=1)},
             Dm=np.column_stack([np.log(c['psdr'][ok]), np.log(c['pfa'][ok]), np.log(np.sqrt(2 * c['EI'][ok]))]),
             M=c['M'][ok], R=c['R'][ok], lnR=np.log(np.maximum(c['R'][ok], 1.0)), mu=c['mu'][ok], raw=c, ok=ok)
    assert abs(D['Tl'][9] / D['T1'] - 2.0) < 1e-6 and all(D['Tl'][j] > D['T1'] for j in IDX_NP[1:]) and D['Tl'][6] < D['T1']
    return D

def stats(D, I=None, suff=True):
    """Dispersions, weights and optimality factors for the subset I of data set D. Returns (results, objects for transfer)."""
    I = np.arange(D['N']) if I is None else I
    X = {k: v[I] for k, v in D['X'].items()}; Dm = D['Dm'][I]; M = D['M'][I]; lnR = D['lnR'][I]; lsa = D['lsa'][I]; ld = D['ld595'][I]
    def srow(z):
        b = []; s = []
        for k in range(3):
            al, ka, be, r2 = ols(z, Dm[:, k]); b.append(float(be))
            if suff: s.append(float(resid_r2(Dm[:, k] - al - ka * z, M, lnR)))
        return dict(beta=b, rms=rms(b), J=float(np.mean(np.square(b))), suff=s)
    def vrow(Z):
        b = []; s = []
        for k in range(3):
            co, be, r2, e = ols_multi(Z, Dm[:, k]); b.append(float(be))
            if suff: s.append(float(resid_r2(e, M, lnR)))
        return dict(beta=b, rms=rms(b), J=float(np.mean(np.square(b))), suff=s)
    out = dict(n=int(len(I))); obj = {}
    for key, names in SETS.items():
        x = np.column_stack([X[n] for n in names]); S, C, s2 = moments(x, Dm); A = separate_optima(S, C); nu, V = joint_eigen(S, C, LAM); a = V[:, 0]
        nr = min(len(names), 3); tot = float(LAM @ s2)
        out['case' + key] = dict(w_joint=(a / a.sum()).tolist(), w_sep=[(A[k] / A[k].sum()).tolist() for k in range(3)], nu=nu[:nr].tolist(), s2=s2.tolist(),
                                 joint=srow(x @ a), opt=vrow(x), vec2=vrow(x @ V[:, :2]) if len(names) > 2 else None,
                                 beta_min=[float(dispersions(x @ A[k], Dm)[k]) for k in range(3)], gap_rel=float((nu[0] - nu[1]) / nu[0]),
                                 pred_rms=[float(np.sqrt(max(tot - nu[:r].sum(), 0))) for r in range(1, nr + 1)],
                                 real_rms=[rms([ols_multi(x @ V[:, :r], Dm[:, k])[1] for k in range(3)]) for r in range(1, nr + 1)])
        obj[key] = dict(a=a, V=V, A=A, S=S, C=C)
    Js = out['case4']['joint']['J']; x4 = np.column_stack([X[n] for n in SETS['4']]); S4, C4 = obj['4']['S'], obj['4']['C']
    out['singles'] = {n: srow(X[n]) for n in SINGLES}
    # composites of the four IMs from multivariate statistics (as in block 10 of paper_results.py)
    Sdd = np.cov(Dm.T); EX = {}
    wc, Uc = eigh(C4.T @ np.linalg.solve(Sdd, C4), S4); oc = np.argsort(wc)[::-1]; Uc = Uc[:, oc]; ac = Uc[:, 0] * np.sign(Uc[:, 0].sum())
    EX['CCA'] = dict(srow(x4 @ ac), w=(ac / ac.sum()).tolist()); EX['CCA2'] = vrow(x4 @ Uc[:, :2])
    sx_ = x4.std(0, ddof=1); sd_ = Dm.std(0, ddof=1); Xs_ = (x4 - x4.mean(0)) / sx_; Ys_ = (Dm - Dm.mean(0)) / sd_
    u_, sv_, vt_ = np.linalg.svd(Xs_.T @ Ys_ / (len(I) - 1), full_matrices=False); ap = u_[:, 0] / sx_; ap *= np.sign(ap.sum())
    EX['PLS'] = dict(srow(x4 @ ap), w=(ap / ap.sum()).tolist())
    wp_, Up_ = np.linalg.eigh(np.corrcoef(x4.T)); apc = Up_[:, -1] / sx_; apc *= np.sign(apc.sum())
    EX['PCA'] = dict(srow(x4 @ apc), w=(apc / apc.sum()).tolist(), var_share=float(wp_[-1] / wp_.sum()))
    out['existing'] = EX
    # named composites with fixed exponents
    def fam_opt(cols):
        Xf = np.column_stack(cols); Sf, Cf, s2f = moments(Xf, Dm); nuf, Vf = joint_eigen(Sf, Cf, LAM); return float(np.mean(dispersions(Xf @ Vf[:, 0], Dm) ** 2))
    NAMED = {}
    for key, z, fam in [('Cordova', 0.5 * lsa[:, 10] + 0.5 * lsa[:, 9], [lsa[:, 10], lsa[:, 9]]),
                        ('INp', lsa[:, 10] + 0.4 * (lsa[:, IDX_NP].mean(1) - lsa[:, 10]), [lsa[:, j] for j in IDX_NP]),
                        ('Sa_avg', X['Sa_avg'], [lsa[:, j] for j in range(10)]),
                        ('Fajfar', X['PGV'] + 0.25 * ld, [X['PGV'], ld])]:
        r_ = srow(z); r_['phi_own'] = r_['J'] / fam_opt(fam); NAMED[key] = r_
    out['named'] = NAMED
    for grp in (out['singles'], out['existing'], out['named']):
        for r_ in grp.values(): r_['phi'] = r_['J'] / Js
    for key in SETS:
        for nm in ('joint', 'opt', 'vec2'):
            if out['case' + key][nm] is not None: out['case' + key][nm]['phi'] = out['case' + key][nm]['J'] / Js
    obj['x4'] = x4; obj['Dm'] = Dm; obj['Jstar'] = Js; obj['srow'] = srow; obj['vrow'] = vrow; obj['X'] = X
    return out, obj

def transfer(src, dst_obj, dst_out):
    """Weights estimated on one suite (src objects) applied to the other (dst): cost in the joint objective."""
    x4 = dst_obj['x4']; X = dst_obj['X']; srow, vrow = dst_obj['srow'], dst_obj['vrow']; Js = dst_obj['Jstar']
    x2 = np.column_stack([X[n] for n in SETS['2']])
    j4 = srow(x4 @ src['4']['a']); j2 = srow(x2 @ src['2']['a']); v2 = vrow(x4 @ src['4']['V'][:, :2])
    sep = [float(dispersions(x4 @ src['4']['A'][k], dst_obj['Dm'])[k]) for k in range(3)]
    return dict(joint4=dict(j4, phi=j4['J'] / Js), joint2=dict(j2, phi=j2['J'] / Js, phi_own=j2['J'] / dst_out['case2']['joint']['J']),
                vec2=dict(v2, phi=v2['J'] / Js, rel=v2['J'] / dst_out['case4']['vec2']['J']),
                sep_beta=sep, sep_rel=[float((b / bm) ** 2) for b, bm in zip(sep, dst_out['case4']['beta_min'])])
