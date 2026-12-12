"""Definition of the horizontal component. The statistics of the recorded suites, recomputed with two-component measures of the IMs
(RotD50, and the geometric mean of the two as-recorded components) in place of the IMs of the component applied to the model.
The demands are unchanged: each analysis applies one component to a planar model.
Part A: 8-story shear building, recorded suite.  Part B: 4-story frame, cloud.  Part C: 4-story frame, collapse capacity.
Usage: python paper_results_rotd.py catalog_rec.npz catalog_rotd.npz catalog_smf.npz catalog_rotd_smf.npz catalog_rotd_ida.npz
                                   results_rec.json results_smf.json outdir [fast]"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from cim import *
from collapse_cim import *
from suite_stats import *          # LAM, SETS, SINGLES, rms, load, stats

CATR, ROTR, CATF, ROTF, ROTI, RESR, RESF, OUT = sys.argv[1:9]
FAST = len(sys.argv) > 9 and sys.argv[9] == 'fast'
os.makedirs(OUT, exist_ok=True)
DEFS = ('comp', 'rotd50', 'gm')                      # applied component; RotD50; geometric mean of the as-recorded components
TWO = {'rotd50': lambda v: np.log(v[..., 0]), 'gm': lambda v: 0.5 * (np.log(v[..., 3]) + np.log(v[..., 4]))}
NAMED = ('Cordova', 'INp', 'Fajfar')
RES = {}

def pairing(R):
    """How the two files of each recording fit together (see make_catalog_rotd.py)."""
    n1, n2 = R['n1'], R['n2']; ne = n1 != n2; g = R['gm_dev']; has = np.isfinite(g)
    azok = np.isfinite(R['azdeg1']) & np.isfinite(R['azdeg2']); dif = np.abs(R['azdeg1'] - R['azdeg2']) % 180.0; orth = azok & (np.abs(dif - 90.0) < 0.5)
    sa = R['sa'][:, 10]; lg = lambda k: np.abs(np.log(R[k][ne][:, 3:5] / R[k][ne][:, 5:7]))
    return dict(n=int(len(n1)), n_nofile=int(len(R['nofile'])), n_unequal=int(ne.sum()), max_len_diff_rel=float((np.abs(n1 - n2) / np.minimum(n1, n2)).max()),
                trunc_max=dict({k: float(lg(k).max()) if ne.any() else 0.0 for k in ('pga', 'pgv', 'cav', 'd595')},
                               sa=float(np.abs(np.log(R['sa'][ne][:, :11, 3:5] / R['sa'][ne][:, :11, 5:7])).max()) if ne.any() else 0.0),
                n_az=int(azok.sum()), n_orth=int(orth.sum()), n_notorth=int((azok & ~orth).sum()), n_code=int((~azok).sum()),
                notorth=[[int(R['rsn'][i]), str(R['fname1'][i]), str(R['fname2'][i]), float(dif[i]), float(g[i])] for i in np.where(azok & ~orth)[0]],
                codes=sorted({'%s/%s' % (a, b) for a, b in zip(R['az1'][~azok], R['az2'][~azok])}),
                gm_n=int(has.sum()), gm_lt1=int((g[has] < 0.01).sum()), gm_lt2=int((g[has] < 0.02).sum()), gm_max=float(g[has].max()), gm_med=float(np.median(g[has])),
                gm_nper=[int(R['gm_n'][has].min()), int(R['gm_n'][has].max())], rd50_dev_med=float(np.nanmedian(R['rd50_dev'])),
                rotd50_over_gm_T1=[float(np.percentile(sa[:, 0] / np.sqrt(sa[:, 3] * sa[:, 4]), q)) for q in (5, 50, 95)],
                rotd100_over_rotd50_T1=[float(np.percentile(sa[:, 2] / sa[:, 0], q)) for q in (5, 50, 95)],
                rotd50_over_tab_T1=float(np.nanmedian(sa[:, 0] / R['sa_meta_oi'][:, 10])))

def two_comp(D, R):
    """Data sets with the IMs of each analyzed component replaced by the two-component measures of its recording; rows that have them."""
    rsn = D['raw']['rsn'][D['ok']]; pos = {int(r): n for n, r in enumerate(R['rsn'])}
    idx = np.array([pos.get(int(r), -1) for r in rsn]); I = np.where(idx >= 0)[0]; j = np.where(idx >= 0, idx, 0); out = {'comp': D}
    for name, f in TWO.items():
        lsa = f(R['sa'])[j]; Dn = dict(D)
        Dn['X'] = {'Sa(T1)': lsa[:, 10], 'PGA': f(R['pga'])[j], 'PGV': f(R['pgv'])[j], 'CAV': f(R['cav'])[j], 'Sa_avg': lsa[:, :10].mean(1)}
        Dn['lsa'] = lsa; Dn['ld595'] = f(R['d595'])[j]; out[name] = Dn
    return out, I

def pick(o):
    """The rows of the tables from the output of suite_stats.stats."""
    j4 = o['case4']['joint']; sa = o['singles']['Sa(T1)']
    rows = dict({n: o['singles'][n] for n in SINGLES}, **{n: o['named'][n] for n in NAMED}, joint2=o['case2']['joint'], joint4=j4, vec2=o['case4']['vec2'], opt4=o['case4']['opt'])
    return dict(n=o['n'], rows={k: dict(beta=[float(b) for b in v['beta']], rms=float(v['rms']), phi=float(v['J'] / j4['J'])) for k, v in rows.items()},
                w4=[float(x) for x in o['case4']['w_joint']], w2=[float(x) for x in o['case2']['w_joint']],
                red4=float(1 - j4['rms'] / sa['rms']), red2=float(1 - o['case2']['joint']['rms'] / sa['rms']), red_vec2=float(1 - o['case4']['vec2']['rms'] / sa['rms']))

def flat(P):
    """Scalars of one bootstrap replicate: per definition, and differences between the definitions."""
    v = {}
    for d in DEFS:
        p = P[d]; r = p['rows']
        v.update({d + '_rms_Sa': r['Sa(T1)']['rms'], d + '_psdr_Sa': r['Sa(T1)']['beta'][0], d + '_rms_j4': r['joint4']['rms'], d + '_psdr_j4': r['joint4']['beta'][0],
                  d + '_rms_j2': r['joint2']['rms'], d + '_rms_vec2': r['vec2']['rms'], d + '_rms_opt4': r['opt4']['rms'], d + '_red4': p['red4'], d + '_red2': p['red2'],
                  d + '_phi_Sa': r['Sa(T1)']['phi'], d + '_phi_Sa_avg': r['Sa_avg']['phi'], d + '_phi_INp': r['INp']['phi'], d + '_phi_vec2': r['vec2']['phi']})
        v.update({d + '_w%d' % j: p['w4'][j] for j in range(4)})
    for d in DEFS[1:]:
        v[d + '_dred4'] = P['comp']['red4'] - P[d]['red4']; v[d + '_ratio_j4'] = P[d]['rows']['joint4']['rms'] / P['comp']['rows']['joint4']['rms']
        v[d + '_ratio_Sa'] = P[d]['rows']['Sa(T1)']['rms'] / P['comp']['rows']['Sa(T1)']['rms']
    return v

def cloud(cat, rot, seed, label, nmin=None):
    D = load(cat); R = np.load(rot, allow_pickle=True); DD, I = two_comp(D, R); c = D['raw']; ok = D['ok']
    rsn = c['rsn'][ok][I]; event = np.array([str(e) for e in c['eqid'][ok]])[I]
    out = dict(pairing=pairing(R), N_all=int(D['N']), N=int(len(I)), n_records=int(len(np.unique(rsn))), n_events=int(len(np.unique(event))),
               n_both_components=int(np.sum(np.unique(rsn, return_counts=True)[1] == 2)))
    S = {}; O = {}
    for d in DEFS: S[d], O[d] = stats(DD[d], I, suff=False)
    out['defs'] = {d: pick(S[d]) for d in DEFS}
    # exponents derived with one definition, used with the other: cost in the joint objective
    out['transfer'] = {'%s_to_%s' % (a, b): float(O[b]['srow'](O[b]['x4'] @ O[a]['4']['a'])['J'] / O[b]['Jstar']) for a in DEFS for b in DEFS if a != b and 'gm' not in (a, b)}
    # component-to-component deviations: ln(IM of the applied component / two-component measure)
    out['dev'] = {}
    for d in DEFS[1:]:
        dv = {n: DD['comp']['X'][n][I] - DD[d]['X'][n][I] for n in SINGLES}; d4 = np.column_stack([dv[n] for n in SETS['4']])
        wc = np.array(out['defs']['comp']['w4']); wd = np.array(out['defs'][d]['w4'])
        e = dict(mean={n: float(dv[n].mean()) for n in SINGLES}, sd={n: float(dv[n].std(ddof=1)) for n in SINGLES}, corr=np.corrcoef(d4.T).tolist(), cov=np.cov(d4.T).tolist(),
                 sd_joint4_comp_w=float((d4 @ wc).std(ddof=1)), sd_joint4_own_w=float((d4 @ wd).std(ddof=1)), mean_joint4_comp_w=float((d4 @ wc).mean()))
        # where the added dispersion comes from: beta_two^2 - beta_comp^2 against (slope on the applied-component IM)^2 x variance of the deviation
        bk = {}
        for key, zc, dz in (('Sa(T1)', DD['comp']['X']['Sa(T1)'][I], dv['Sa(T1)']), ('joint4', O['comp']['x4'] @ wc, d4 @ wc)):
            zt = zc - dz; lhs = []; rhs = []; kap = []
            for k in range(3):
                al, ka, be, r2 = ols(zc, O['comp']['Dm'][:, k]); al2, ka2, be2, r22 = ols(zt, O['comp']['Dm'][:, k])
                lhs.append(float(be2 ** 2 - be ** 2)); rhs.append(float(ka ** 2 * dz.var(ddof=1))); kap.append(float(ka))
            bk[key] = dict(added_var=lhs, kappa2_var_dev=rhs, kappa=kap, corr_dev_two=float(np.corrcoef(dz, zt)[0, 1]))
        e['bookkeeping'] = bk; out['dev'][d] = e
    # bootstrap that resamples earthquakes (rows of I only), the same resamples for the three definitions
    rng = np.random.default_rng(seed); ev = np.unique(event); loc = {e: I[event == e] for e in ev}; REP = 100 if FAST else 1000; bs = []
    for r in range(REP):
        Ib = np.concatenate([loc[e] for e in rng.choice(ev, len(ev), replace=True)])
        bs.append(flat({d: pick(stats(DD[d], Ib, suff=False)[0]) for d in DEFS}))
    pt = flat(out['defs'])
    out['boot'] = dict(reps=REP, unit='earthquake', stats={k: dict(est=float(pt[k]), p05=float(np.percentile([b[k] for b in bs], 5)), p50=float(np.percentile([b[k] for b in bs], 50)),
                                                                  p95=float(np.percentile([b[k] for b in bs], 95))) for k in pt},
                       p_joint4_beats_Sa={d: float(np.mean([b[d + '_rms_j4'] < b[d + '_rms_Sa'] for b in bs])) for d in DEFS},
                       p_red_smaller={d: float(np.mean([b[d + '_dred4'] > 0 for b in bs])) for d in DEFS[1:]})
    # out of sample across earthquakes: exponents and demand models from a random half of the earthquakes, evaluated on the others
    # (as in paper_results_rec.py and paper_results_smf.py), the same splits for the three definitions
    Dm = D['Dm']; nmin = max(30, len(I) // 5) if nmin is None else nmin; REPE = 40 if FAST else 300; ME = ('Sa(T1)', 'joint4', 'vec2', 'opt4')
    def fit_eval(Ztr, Zte, tr, te):
        Ztr = Ztr if Ztr.ndim == 2 else Ztr[:, None]; Zte = Zte if Zte.ndim == 2 else Zte[:, None]
        Xtr = np.column_stack([np.ones(len(Ztr)), Ztr]); Xte = np.column_stack([np.ones(len(Zte)), Zte]); o_ = np.zeros(3)
        for k in range(3): b = np.linalg.lstsq(Xtr, Dm[tr, k], rcond=None)[0]; o_[k] = np.sqrt(np.mean((Dm[te, k] - Xte @ b) ** 2))
        return rms(o_)
    rmE = {d: {m: [] for m in ME} for d in DEFS}; ntr_ = []; tries = 0
    while len(ntr_) < REPE and tries < 100000:
        tries += 1; pk = np.isin(event, ev[rng.random(len(ev)) < 0.5]); tr = I[pk]; te = I[~pk]
        if min(len(tr), len(te)) < nmin: continue
        ntr_.append(len(tr))
        for d in DEFS:
            X = DD[d]['X']; x = np.column_stack([X[n] for n in SETS['4']]); S_, C_, s2_ = moments(x[tr], Dm[tr]); nu_, V_ = joint_eigen(S_, C_, LAM); a_ = V_[:, 0]
            for m, (ztr, zte) in {'Sa(T1)': (X['Sa(T1)'][tr], X['Sa(T1)'][te]), 'joint4': (x[tr] @ a_, x[te] @ a_), 'vec2': (x[tr] @ V_[:, :2], x[te] @ V_[:, :2]), 'opt4': (x[tr], x[te])}.items():
                rmE[d][m].append(fit_eval(ztr, zte, tr, te))
    red = {d: 1 - np.array(rmE[d]['joint4']) / np.array(rmE[d]['Sa(T1)']) for d in DEFS}
    out['oos_event'] = dict(reps=len(ntr_), n_min=int(nmin), n_train_q=[float(np.percentile(ntr_, q)) for q in (5, 50, 95)],
                            defs={d: dict(rms={m: dict(med=float(np.median(v)), p05=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95))) for m, v in rmE[d].items()},
                                          red_j4=[float(np.percentile(red[d], q)) for q in (5, 50, 95)], p_j4_beats_Sa=float(np.mean(red[d] > 0)),
                                          red_vec2=[float(np.percentile(1 - np.array(rmE[d]['vec2']) / np.array(rmE[d]['Sa(T1)']), q)) for q in (5, 50, 95)]) for d in DEFS})
    print('%s: %d of %d components, %d recordings, %d earthquakes' % (label, len(I), D['N'], out['n_records'], out['n_events']))
    for d in DEFS:
        p = out['defs'][d]; print('   %-7s Sa(T1) %.3f  joint4 %.3f  reduction %.1f%%  exponents %s' % (d, p['rows']['Sa(T1)']['rms'], p['rows']['joint4']['rms'], 100 * p['red4'], np.round(p['w4'], 3)))
    return out, S

# ------------------------------------------------------------------ Part A: shear building, recorded suite
RES['shear'], S_sh = cloud(CATR, ROTR, 20261124, 'shear building', nmin=500)
rr = json.load(open(RESR))['recorded']                      # the paper's values for all components (applied-component IMs)
RES['shear']['paper_all'] = dict(rms_Sa=rr['singles']['Sa(T1)']['rms'], rms_j4=rr['case4']['joint']['rms'], red4=1 - rr['case4']['joint']['rms'] / rr['singles']['Sa(T1)']['rms'],
                                 w4=rr['case4']['w_joint'], n=rr['n'])

# ------------------------------------------------------------------ Part B: frame, cloud
RES['frame'], S_fr = cloud(CATF, ROTF, 20261125, 'frame')
rf = json.load(open(RESF)); ff = rf['frame']
RES['frame']['paper_all'] = dict(rms_Sa=ff['singles']['Sa(T1)']['rms'], rms_j4=ff['case4']['joint']['rms'], red4=1 - ff['case4']['joint']['rms'] / ff['singles']['Sa(T1)']['rms'],
                                 w4=ff['case4']['w_joint'], n=ff['n'])

# ------------------------------------------------------------------ Part C: frame, collapse capacity (as Part B of paper_results_smf.py)
Ri = np.load(ROTI, allow_pickle=True); recs = rf['collapse']['records']; NC = len(recs); pos = {int(r): n for n, r in enumerate(Ri['rsn'])}
ni = np.array([pos[int(q['rsn'])] for q in recs]); col = np.array([5 if q['file'] == str(Ri['fname1'][n]) else 6 for q, n in zip(recs, ni)])
assert all(q['file'] in (str(Ri['fname1'][n]), str(Ri['fname2'][n])) for q, n in zip(recs, ni))
lns = np.log([q['scale'] for q in recs]); grp = np.array([q['rsn'] for q in recs]); gid = np.unique(grp); rows_ = np.arange(NC)
def xc(f):
    lsa = f(Ri['sa']); g = lambda k: f(Ri[k])
    return lsa, {'PGA': g('pga'), 'PGV': g('pgv'), 'CAV': g('cav'), 'D595': g('d595')}
DEG = {'Sa(T1)': 1.0, 'PGA': 1.0, 'PGV': 1.0, 'CAV': 1.0, 'Sa(2T1)': 1.0, 'Sa_avg': 1.0, 'D595': 0.0}
CSETS = {'2': ['Sa(T1)', 'PGA'], '4': ['Sa(T1)', 'PGA', 'PGV', 'CAV'], '5': ['Sa(T1)', 'PGA', 'PGV', 'CAV', 'Sa(2T1)']}
NAMEDC = {'Cordova': (['sa10', 'sa9'], [0.5, 0.5]), 'INp': (['sa10', 'sa7', 'sa8', 'sa9'], [1 - 0.4 + 0.1, 0.1, 0.1, 0.1]),
          'Sa_avg': (['sa%d' % j for j in range(10)], [0.1] * 10), 'Fajfar': (['PGV', 'D595'], [1.0, 0.25])}
YCD = {}; XCD = {}
for d in DEFS:
    if d == 'comp': lsa = np.log(Ri['sa'][ni, :, col]); o_ = {k: np.log(Ri[q][ni, col]) for k, q in (('PGA', 'pga'), ('PGV', 'pgv'), ('CAV', 'cav'), ('D595', 'd595'))}
    else: lsa, o_ = xc(TWO[d]); lsa = lsa[ni]; o_ = {k: v[ni] for k, v in o_.items()}
    XC = dict({'Sa(T1)': lsa[:, 10], 'Sa(2T1)': lsa[:, 9], 'Sa_avg': lsa[:, :10].mean(1)}, **o_)
    YC = {k: v + DEG[k] * lns for k, v in XC.items()}
    for j in range(lsa.shape[1]): YC['sa%d' % j] = lsa[:, j] + lns
    YCD[d] = YC; XCD[d] = XC
def cstats(YC, I):
    sub = lambda names: (np.column_stack([YC[n][I] for n in names]), np.array([DEG.get(n, 1.0) for n in names]))
    out = dict(singles={n: float(np.std(YC[n][I], ddof=1)) for n in ['Sa(T1)', 'PGA', 'PGV', 'CAV', 'Sa(2T1)', 'Sa_avg']}, sets={}, named={})
    for key, names in CSETS.items():
        Y, p = sub(names); a, b = collapse_optimum(collapse_cov(Y), p); out['sets'][key] = dict(w=a.tolist(), beta=b)
    b4 = out['sets']['4']['beta']
    for key, (names, a) in NAMEDC.items():
        Y, p = sub(names); b = beta_c(a, collapse_cov(Y), p); out['named'][key] = dict(beta=b, phi=(b / b4) ** 2)
    out['phi'] = {n: (b / b4) ** 2 for n, b in out['singles'].items()}; out['phi_sets'] = {k: (v['beta'] / b4) ** 2 for k, v in out['sets'].items()}
    return out
CO = {d: cstats(YCD[d], rows_) for d in DEFS}
pc = rf['collapse']                                          # the applied-component values must be those of the paper
# (the results of the frame hold further measures, which are not repeated here: the comparison runs over the measures of this script)
assert max(abs(CO['comp']['singles'][n] / pc['singles'][n] - 1) for n in CO['comp']['singles']) < 1e-9 and abs(CO['comp']['sets']['4']['beta'] / pc['sets']['4']['beta'] - 1) < 1e-9
assert max(abs(CO['comp']['named'][n]['beta'] / pc['named'][n]['beta'] - 1) for n in CO['comp']['named']) < 1e-9
# exponents of one definition used with the other
def cross(a_from, d_to):
    Y = np.column_stack([YCD[d_to][n] for n in CSETS['4']]); p = np.ones(4); return beta_c(np.asarray(a_from), collapse_cov(Y), p)
gi = {g: np.where(grp == g)[0] for g in gid}; rng = np.random.default_rng(20261126); REPC = 200 if FAST else 2000; bc = []
def cflat(C):
    v = {}
    for d in DEFS:
        o = C[d]; v.update({d + '_b_' + n: b for n, b in o['singles'].items()}); v.update({d + '_b_opt' + k: s['beta'] for k, s in o['sets'].items()})
        v.update({d + '_b_' + k: s['beta'] for k, s in o['named'].items()}); v.update({d + '_phi_' + n: f for n, f in o['phi'].items()}); v.update({d + '_phi_' + k: s['phi'] for k, s in o['named'].items()})
        v[d + '_red4'] = 1 - o['sets']['4']['beta'] / o['singles']['Sa(T1)']; v.update({d + '_w%d' % j: o['sets']['4']['w'][j] for j in range(4)})
    for d in DEFS[1:]: v[d + '_ratio_opt4'] = C[d]['sets']['4']['beta'] / C['comp']['sets']['4']['beta']; v[d + '_ratio_Sa'] = C[d]['singles']['Sa(T1)'] / C['comp']['singles']['Sa(T1)']
    return v
for r in range(REPC):
    Ib = np.concatenate([gi[g] for g in rng.choice(gid, len(gid), replace=True)]); bc.append(cflat({d: cstats(YCD[d], Ib) for d in DEFS}))
ptc = cflat(CO)
devc = {d: dict(sd={n: float((XCD['comp'][n] - XCD[d][n]).std(ddof=1)) for n in ('Sa(T1)', 'PGA', 'PGV', 'CAV', 'Sa_avg')},
                mean={n: float((XCD['comp'][n] - XCD[d][n]).mean()) for n in ('Sa(T1)', 'PGA', 'PGV', 'CAV', 'Sa_avg')}) for d in DEFS[1:]}
RES['collapse'] = dict(n=NC, n_recordings=int(len(gid)), defs=CO, pairing=pairing(Ri), dev=devc,
                       cross={'comp_to_rotd50': cross(CO['comp']['sets']['4']['w'], 'rotd50'), 'rotd50_to_comp': cross(CO['rotd50']['sets']['4']['w'], 'comp')},
                       boot=dict(reps=REPC, unit='recording', stats={k: dict(est=float(ptc[k]), p05=float(np.percentile([b[k] for b in bc], 5)), p95=float(np.percentile([b[k] for b in bc], 95))) for k in ptc}))
print('collapse: %d components of %d recordings' % (NC, len(gid)))
for d in DEFS:
    o = CO[d]; print('   %-7s beta_c Sa(T1) %.3f  Sa_avg %.3f  PGV %.3f  S* %.3f  I_F %.3f  optimum of four %.3f  exponents %s' % (
        d, o['singles']['Sa(T1)'], o['singles']['Sa_avg'], o['singles']['PGV'], o['named']['Cordova']['beta'], o['named']['Fajfar']['beta'], o['sets']['4']['beta'], np.round(o['sets']['4']['w'], 2)))

RES['meta'] = dict(defs=dict(comp='IMs of the component applied to the model', rotd50='RotD50 of the two horizontal components (Boore 2010), 180 angles',
                             gm='geometric mean of the two as-recorded horizontal components'), fast=bool(FAST))
json.dump(RES, open(os.path.join(OUT, 'results_rotd.json'), 'w'), indent=1)
print('wrote', os.path.join(OUT, 'results_rotd.json'))
