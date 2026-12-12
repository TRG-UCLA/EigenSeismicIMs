"""Second structure of the paper: a 4-story steel moment frame that can collapse (OpenSeesPy port of the Elkady-Lignos SMF4B model).
Part A: recorded-motion cloud, with the same statistics as for the 8-story building (suite_stats.py).
Part B: collapse capacity from incremental dynamic analysis, and the collapse criterion for composite IMs (collapse_cim.py).
Part C: the demand criteria and the collapse criterion side by side.
Usage: python paper_results_smf.py catalog_smf.npz catalog_rec.npz ida_p695.json <catalog_smf_spectra.npz | dir with NGA####/ folders> outdir [fast]
The fourth argument is either the stored file of intensity measures and spectra computed from the record files (no record file is
needed then) or the folder of the record files, from which they are computed again and stored in catalog_smf_spectra.npz beside the catalog."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.optimize import minimize
from cim import *
from suite_stats import *
from collapse_cim import *
import gm_sim as gs
from make_catalog_rec import read_at2, spectrum, DT_MAX

CATF, CATR, IDA, ROOT, OUT = sys.argv[1:6]
FAST = len(sys.argv) > 6 and sys.argv[6] == 'fast'
os.makedirs(OUT, exist_ok=True)
RES = {}; rng = np.random.default_rng(20261125); G_IN = 386.1
pct = lambda v, qs: [float(np.percentile(v, q)) for q in qs]

# =================================================================== Part A: recorded-motion cloud on the frame
Df = load(CATF); Dr = load(CATR); c = Df['raw']; ok = Df['ok']; N = Df['N']
ran = c['ok'] >= 0; rsn = c['rsn'][ok]; event = np.array([str(e) for e in c['eqid'][ok]])
chi = np.array([str(e).startswith('CHICHI') for e in c['event'][ok]])
ev_names, ev_counts = np.unique(event, return_counts=True); o_ = np.argsort(-ev_counts)
bad = np.where(ran & ~ok)[0]
RES['suite'] = dict(n_qualify=int(len(c['rsn'])), n_components_qualifying=int(c['n_components_qualifying']), n_sample=int(c['n_sample']), n_run=int(ran.sum()),
                    N=int(N), n_collapse=int((c['ok'] == 1).sum()), n_nonconv=int((c['ok'] == 2).sum()), n_timelimit=int((c['ok'] == 3).sum()), n_error=int((c['ok'] == 9).sum()),
                    excluded=[dict(rsn=int(c['rsn'][i]), file=str(c['fname'][i]), status=int(c['ok'][i]), pga_g=float(c['pga'][i] / gs.G), sa_T1_g=float(c['sa'][i, 10] / gs.G),
                                   pgv=float(c['pgv'][i]), psdr=float(c['psdr'][i]) if np.isfinite(c['psdr'][i]) else None) for i in bad],
                    n_events=int(len(ev_names)), n_chichi=int(chi.sum()), n_chichi_events=int(len(np.unique(event[chi]))),
                    top_events=[[str(ev_names[i]), int(ev_counts[i])] for i in o_[:8]],
                    M_q=pct(Df['M'], (0, 25, 50, 75, 100)), R_q=pct(Df['R'], (0, 25, 50, 75, 100)), Vs30_q=pct(c['Vs30'][ok], (0, 25, 50, 75, 100)),
                    T=[float(t) for t in c['bldT']], flow_max=float(1.0 / (2.0 * c['bldT'][0])), step=str(c['step']), mass=float(c['mass']),
                    psdr_pct=[100 * v for v in pct(c['psdr'][ok], (50, 95, 99, 100))], pfa_pct=pct(c['pfa'][ok], (50, 95, 99, 100)),
                    sa_pct=[v / gs.G for v in pct(c['sa'][ok][:, 10], (5, 50, 95, 100))], pga_pct=[v / gs.G for v in pct(c['pga'][ok], (5, 50, 95, 100))],
                    frac_1pct=float(np.mean(c['psdr'][ok] > 0.01)), frac_2pct=float(np.mean(c['psdr'][ok] > 0.02)), n_gt4pct=int(np.sum(c['psdr'][ok] > 0.04)),
                    resid_max=float(np.nanmax(c['resid'][ok])), dur_q=pct((c['npts'] * c['dt'])[ok], (0, 50, 100)),
                    dt0=[[float(v), int(n)] for v, n in zip(*np.unique(np.round(c['dt0'][ok], 5), return_counts=True))],
                    wall_h=float(np.nansum(c['wall'][ran]) / 3600.0), fallbacks=int(c['fallbacks'][ran].sum()), n_fallback_runs=int((c['fallbacks'][ran] > 0).sum()))
frm_all, obj_f = stats(Df); rec_all, obj_r = stats(Dr)
RES['frame'] = frm_all
RES['bldg1'] = dict(w_joint=rec_all['case4']['w_joint'], rms_Sa=rec_all['singles']['Sa(T1)']['rms'], rms_joint4=rec_all['case4']['joint']['rms'], T1=Dr['T1'], N=Dr['N'])
RES['transfer'] = dict(b1_to_frame=transfer(obj_r, obj_f, frm_all), frame_to_b1=transfer(obj_f, obj_r, rec_all))

RES['subsets'] = {}
for nm, msk in [('inelastic', Df['mu'] > 1), ('elastic', Df['mu'] <= 1), ('noChiChi', ~chi), ('ChiChi', chi), ('drift_le4', c['psdr'][ok] <= 0.04)]:
    I = np.where(msk)[0]
    if len(I) < 40: continue
    o_s, ob_s = stats(Df, I); o_s['n_events'] = int(len(np.unique(event[I])))
    o_s['all_weights'] = dict(joint4=(lambda r: dict(r, phi=r['J'] / ob_s['Jstar']))(ob_s['srow'](ob_s['x4'] @ obj_f['4']['a'])))
    RES['subsets'][nm] = o_s

# uncertainty: bootstrap that resamples earthquakes
ev_index = {e: np.where(event == e)[0] for e in ev_names}
def collect(o, tr):
    v = {'w%d' % j: o['case4']['w_joint'][j] for j in range(4)}
    v.update({'phi_' + k: r['phi'] for k, r in o['singles'].items()}); v.update({'phi_' + k: r['phi'] for k, r in o['named'].items()})
    v.update({'own_' + k: r['phi_own'] for k, r in o['named'].items()}); v.update({'phi_' + k: r['phi'] for k, r in o['existing'].items()})
    v.update(phi_joint2=o['case2']['joint']['phi'], phi_vec2=o['case4']['vec2']['phi'], phi_opt4=o['case4']['opt']['phi'],
             rms_Sa=o['singles']['Sa(T1)']['rms'], rms_joint4=o['case4']['joint']['rms'], rms_vec2=o['case4']['vec2']['rms'], rms_opt4=o['case4']['opt']['rms'],
             red_joint4=1 - o['case4']['joint']['rms'] / o['singles']['Sa(T1)']['rms'], red_vec2=1 - o['case4']['vec2']['rms'] / o['singles']['Sa(T1)']['rms'],
             red_opt4=1 - o['case4']['opt']['rms'] / o['singles']['Sa(T1)']['rms'], phi_b1=tr['joint4']['phi'])
    for k in range(3): v['beta_Sa_%d' % k] = o['singles']['Sa(T1)']['beta'][k]; v['beta_j4_%d' % k] = o['case4']['joint']['beta'][k]
    return v
REPB = 100 if FAST else 1000; bs = []; n_redraw = 0
while len(bs) < REPB:
    I = np.concatenate([ev_index[e] for e in rng.choice(ev_names, len(ev_names), replace=True)])
    try: o_b, ob_b = stats(Df, I, suff=False)
    except np.linalg.LinAlgError: n_redraw += 1; continue          # a draw with too few distinct recordings for the ten-ordinate family
    bs.append(collect(o_b, transfer(obj_r, ob_b, o_b)))
point = collect(frm_all, RES['transfer']['b1_to_frame'])
RES['boot'] = dict(reps=REPB, unit='earthquake', stats={k: dict(est=float(point[k]), p05=float(np.percentile([b[k] for b in bs], 5)), p50=float(np.percentile([b[k] for b in bs], 50)),
                                                              p95=float(np.percentile([b[k] for b in bs], 95))) for k in point})
RES['boot']['n_redraw'] = n_redraw
RES['boot']['p_joint4_beats_Sa'] = float(np.mean([b['rms_joint4'] < b['rms_Sa'] for b in bs]))
RES['boot']['p_INp_beats_Sa'] = float(np.mean([b['phi_INp'] < b['phi_Sa(T1)'] for b in bs]))
RES['boot']['p_Saavg_beats_Sa'] = float(np.mean([b['phi_Sa_avg'] < b['phi_Sa(T1)'] for b in bs]))

# out of sample across earthquakes: exponents and regressions from some earthquakes, errors on the others
X = Df['X']; Dm = Df['Dm']; x4 = obj_f['x4']
def fit_eval(Ztr, Zte, tr, te):
    Ztr = Ztr if Ztr.ndim == 2 else Ztr[:, None]; Zte = Zte if Zte.ndim == 2 else Zte[:, None]
    Xtr = np.column_stack([np.ones(len(Ztr)), Ztr]); Xte = np.column_stack([np.ones(len(Zte)), Zte]); out = np.zeros(3)
    for k in range(3):
        b = np.linalg.lstsq(Xtr, Dm[tr, k], rcond=None)[0]; out[k] = np.sqrt(np.mean((Dm[te, k] - Xte @ b) ** 2))
    return out
z_np = Df['lsa'][:, 10] + 0.4 * (Df['lsa'][:, IDX_NP].mean(1) - Df['lsa'][:, 10]); a_b1 = obj_r['4']['a']
REPE = 40 if FAST else 300; ME = ['Sa(T1)', 'Sa_avg', 'INp', 'joint4', 'joint4_b1', 'opt4', 'vec2']; rmE = {m: [] for m in ME}; ntr_ = []; nmin = max(30, N // 5); tries = 0
while len(ntr_) < REPE and tries < 100000:
    tries += 1; pick = rng.random(len(ev_names)) < 0.5; tr = np.where(np.isin(event, ev_names[pick]))[0]; te = np.where(~np.isin(event, ev_names[pick]))[0]
    if min(len(tr), len(te)) < nmin: continue
    ntr_.append(len(tr)); S_, C_, s2_ = moments(x4[tr], Dm[tr]); nu_, V_ = joint_eigen(S_, C_, LAM); a_ = V_[:, 0]
    for m, (ztr, zte) in {'Sa(T1)': (X['Sa(T1)'][tr], X['Sa(T1)'][te]), 'Sa_avg': (X['Sa_avg'][tr], X['Sa_avg'][te]), 'INp': (z_np[tr], z_np[te]),
                          'joint4': (x4[tr] @ a_, x4[te] @ a_), 'joint4_b1': (x4[tr] @ a_b1, x4[te] @ a_b1), 'opt4': (x4[tr], x4[te]),
                          'vec2': (x4[tr] @ V_[:, :2], x4[te] @ V_[:, :2])}.items():
        rmE[m].append(rms(fit_eval(ztr, zte, tr, te)))
assert len(ntr_) > 0, 'no admissible split of the earthquakes'
RES['oos_event'] = dict(reps=len(ntr_), n_min=int(nmin), n_train_q=pct(ntr_, (5, 50, 95)),
                        rms={m: dict(med=float(np.median(v)), p05=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95))) for m, v in rmE.items()},
                        pbeat=dict(j4_vs_Sa=float(np.mean(np.array(rmE['joint4']) < np.array(rmE['Sa(T1)']))), j4b1_vs_Sa=float(np.mean(np.array(rmE['joint4_b1']) < np.array(rmE['Sa(T1)']))),
                                   j4b1_vs_j4=float(np.mean(np.array(rmE['joint4_b1']) < np.array(rmE['joint4']))), v2_vs_j4=float(np.mean(np.array(rmE['vec2']) < np.array(rmE['joint4'])))),
                        red_j4=pct(1 - np.array(rmE['joint4']) / np.array(rmE['Sa(T1)']), (5, 50, 95)),
                        red_j4b1=pct(1 - np.array(rmE['joint4_b1']) / np.array(rmE['Sa(T1)']), (5, 50, 95)))

# =================================================================== Part B: collapse capacity (incremental dynamic analysis)
ida = json.load(open(IDA)); Tl = Df['Tl']; T1 = Df['T1']; rows = []; LX = []
# Periods beyond the stored list: the grid of the average spectral acceleration over 0.2 T1 to 3 T1 that Eads et al. (2015) define for collapse
# (uniform period spacing of 0.01 s), ten logarithmically spaced periods over the same range, and candidate ordinates beyond 2 T1.
T_E = np.arange(0.2 * T1, 3.0 * T1 + 1e-9, 0.01); T_L3 = T1 * np.geomspace(0.2, 3.0, 10); T_X = T1 * np.array([1.5, 2.5, 3.0]); TXL = np.concatenate([T_E, T_L3, T_X]); nE = len(T_E)
FROM_RECORDS = os.path.isdir(ROOT); SPX = {} if FROM_RECORDS else np.load(ROOT, allow_pickle=False); NEWX = dict(ida_file=[], ida_ims=[], ida_sa=[], ida_sax=[], ida_dur=[])
if not FROM_RECORDS: assert np.array_equal(SPX['Tl'], Tl) and np.array_equal(SPX['TXL'], TXL), 'the stored spectra are for other periods'
for kx, (fn, r) in enumerate(sorted(ida.items(), key=lambda kv: (kv[1]['dir'], kv[0]))):
    if FROM_RECORDS:
        a0, dt0, fl = read_at2(os.path.join(ROOT, r['dir'], fn))
        sub = int(np.ceil(dt0 / DT_MAX - 1e-9)); dt = dt0 / sub
        a = np.interp(np.arange((len(a0) - 1) * sub + 1) * dt, np.arange(len(a0)) * dt0, a0) if sub > 1 else a0
        acc = a * gs.G; pga, pgv, cav, ia, d595 = [float(v[0]) for v in gs.basic_ims(acc[None, :], dt)]; sa = spectrum(acc, dt, Tl); sax = spectrum(acc, dt, TXL); dur = float(len(a0) * dt0)
        NEWX['ida_file'].append(fn); NEWX['ida_ims'].append([pga, pgv, cav, ia, d595]); NEWX['ida_sa'].append(sa); NEWX['ida_sax'].append(sax); NEWX['ida_dur'].append(dur)
    else:
        assert str(SPX['ida_file'][kx]) == fn, fn
        pga, pgv, cav, ia, d595 = [float(v) for v in SPX['ida_ims'][kx]]; sa = SPX['ida_sa'][kx]; sax = SPX['ida_sax'][kx]; dur = float(SPX['ida_dur'][kx])
    assert r['lo'] and r['hi'], 'no bracket for ' + fn
    st = [q['status'] for q in r['runs']]; okr = [q for q in r['runs'] if q['status'] == 'ok']; cr = [q for q in r['runs'] if q['status'] != 'ok']
    lo10 = max([q['sa'] for q in okr if q['psdr_max'] <= 0.10] or [np.nan]); hi10 = min([q['sa'] for q in r['runs'] if q['status'] != 'ok' or q['psdr_max'] > 0.10])
    rows.append(dict(file=fn, rsn=int(r['dir'][3:]), event=fn.split('_')[0], sa1=float(r['sa1']), sa1_check=float(sa[10] / gs.G), lo=float(r['lo']), hi=float(r['hi']),
                     cap=float(np.sqrt(r['lo'] * r['hi'])), scale=float(np.sqrt(r['lo'] * r['hi']) / r['sa1']), n_runs=int(len(st)), n_other=int(sum(s not in ('ok', 'collapse') for s in st)),
                     fallbacks=int(sum(q['fallbacks'] for q in r['runs'])), wall=float(sum(q['wall'] for q in r['runs'])), drift_last_stable=float(max(q['psdr_max'] for q in okr)),
                     pga_g=pga / gs.G, pgv=pgv, cav=cav, d595=d595, lo10=float(lo10), hi10=float(hi10), dur=dur))
    LX.append(dict(lsa=np.log(sa), lsx=np.log(sax), pga=np.log(pga), pgv=np.log(pgv), cav=np.log(cav), d595=np.log(d595)))
NC = len(rows); grp = np.array([q['rsn'] for q in rows]); gid = np.unique(grp)
lsaC = np.array([q['lsa'] for q in LX]); lns = np.log([q['scale'] for q in rows])
XC = {'Sa(T1)': lsaC[:, 10], 'PGA': np.array([q['pga'] for q in LX]), 'PGV': np.array([q['pgv'] for q in LX]), 'CAV': np.array([q['cav'] for q in LX]),
      'Sa(2T1)': lsaC[:, 9], 'Sa_avg': lsaC[:, :10].mean(1), 'D595': np.array([q['d595'] for q in LX])}
DEG = {'Sa(T1)': 1.0, 'PGA': 1.0, 'PGV': 1.0, 'CAV': 1.0, 'Sa(2T1)': 1.0, 'Sa_avg': 1.0, 'D595': 0.0}       # degree of homogeneity under amplitude scaling
lsxC = np.array([q['lsx'] for q in LX]); nE2 = int(np.sum(T_E <= 2.0 * T1 + 1e-9))
XC.update({'Sa_avgE': lsxC[:, :nE].mean(1), 'Sa_avgL3': lsxC[:, nE:nE + 10].mean(1), 'Sa_avgE2': lsxC[:, :nE2].mean(1),            # E: 0.01 s spacing to 3 T1; L3: ten log-spaced to 3 T1; E2: 0.01 s spacing to 2 T1
           'Sa(1.5T1)': lsxC[:, nE + 10], 'Sa(2.5T1)': lsxC[:, nE + 11], 'Sa(3T1)': lsxC[:, nE + 12]})
SINGX = ['Sa_avgE', 'Sa_avgL3', 'Sa_avgE2', 'Sa(3T1)']; DEG.update({k: 1.0 for k in XC if k not in DEG})
YC = {k: v + DEG[k] * lns for k, v in XC.items()}                                                          # log IMs at the collapse scale
for j in range(lsaC.shape[1]): YC['sa%d' % j] = lsaC[:, j] + lns
for j in range(10): YC['sb%d' % j] = lsxC[:, nE + j] + lns                                                 # the ten log-spaced ordinates from 0.2 T1 to 3 T1
CSETS = {'2': ['Sa(T1)', 'PGA'], '4': ['Sa(T1)', 'PGA', 'PGV', 'CAV'], '5': ['Sa(T1)', 'PGA', 'PGV', 'CAV', 'Sa(2T1)']}
CSETX = {'s3': ['Sa(T1)', 'Sa(2T1)', 'Sa(3T1)'], 's5': ['Sa(T1)', 'Sa(1.5T1)', 'Sa(2T1)', 'Sa(2.5T1)', 'Sa(3T1)'], '4t': CSETS['4'] + ['Sa(3T1)'], '6': CSETS['5'] + ['Sa(3T1)'],
         'l3': ['sb%d' % j for j in range(10)], '4E': CSETS['4'] + ['Sa_avgE'], 'Ed': ['Sa_avgE', 'D595'], 'E3': ['Sa_avgE', 'PGA', 'PGV', 'CAV']}     # sets that reach 3 T1, and Sa_avgE with other IMs
def ymat(names): return np.column_stack([YC[n] for n in names]), np.array([DEG.get(n, 1.0) for n in names])
NAMEDC = {'Cordova': (['sa10', 'sa9'], [0.5, 0.5]), 'INp': (['sa10', 'sa7', 'sa8', 'sa9'], [1 - 0.4 + 0.1, 0.1, 0.1, 0.1]),
          'Sa_avg': (['sa%d' % j for j in range(10)], [0.1] * 10), 'Fajfar': (['PGV', 'D595'], [1.0, 0.25])}
def cstats(I):
    """Collapse statistics for the records I (indices): single IMs, optima of the candidate sets, named IMs."""
    sub = lambda names: (np.column_stack([YC[n][I] for n in names]), np.array([DEG.get(n, 1.0) for n in names]))
    out = dict(singles={n: float(np.std(YC[n][I], ddof=1)) for n in ['Sa(T1)', 'PGA', 'PGV', 'CAV', 'Sa(2T1)', 'Sa_avg'] + SINGX}, sets={}, named={}, setsx={})
    for key, names in CSETS.items():
        Y, p = sub(names); a, b = collapse_optimum(collapse_cov(Y), p); out['sets'][key] = dict(w=a.tolist(), beta=b)
    for key, names in CSETX.items():
        Y, p = sub(names); a, b = collapse_optimum(collapse_cov(Y), p); out['setsx'][key] = dict(w=a.tolist(), beta=b)
    b4 = out['sets']['4']['beta']
    for key, (names, a) in NAMEDC.items():
        Y, p = sub(names); Sc = collapse_cov(Y); b = beta_c(a, Sc, p); out['named'][key] = dict(beta=b, phi=(b / b4) ** 2, phi_own=(b / collapse_optimum(Sc, p)[1]) ** 2)
    out['phi'] = {n: (b / b4) ** 2 for n, b in out['singles'].items()}; out['phi_sets'] = {k: (v['beta'] / b4) ** 2 for k, v in out['sets'].items()}
    out['phi_setsx'] = {k: (v['beta'] / b4) ** 2 for k, v in out['setsx'].items()}
    return out
call = cstats(np.arange(NC))
# the three routes to the optimum agree (closed form, rank-one eigenproblem, direct minimisation)
Y4, p4 = ymat(CSETS['4']); Sc4 = collapse_cov(Y4); a_c, bc_min = collapse_optimum(Sc4, p4); nu_c, a_e = collapse_eigen(Sc4, p4); a_dm, b_dm = collapse_direct(Sc4, p4)
call['check'] = dict(w_closed=a_c.tolist(), w_eigen=a_e.tolist(), w_direct=a_dm.tolist(), beta_closed=bc_min, beta_eigen=float(1 / np.sqrt(nu_c)), beta_direct=b_dm,
                     max_dw=float(max(np.abs(a_c - a_e).max(), np.abs(a_c - a_dm).max())))
# the regression reading: collapse intensity of Sa(T1) regressed on the log ratios of the other candidates to Sa(T1)
Zr = np.column_stack([XC[n] - XC['Sa(T1)'] for n in CSETS['4'][1:]]); co, be, r2, e = ols_multi(Zr, YC['Sa(T1)'])
call['regression'] = dict(coef=co[1:].tolist(), w_from_regression=[float(1 + co[1:].sum())] + (-co[1:]).tolist(), resid_sd=float(np.std(e, ddof=1)), r2=float(r2))
# leave one recording (both components) out: exponents and the median from the others, error of the two left-out components
def loo_err(names, fit=True, a_fix=None):
    Y, p = ymat(names); err = np.zeros(NC)
    for g in gid:
        te = grp == g; tr = ~te
        a = collapse_optimum(collapse_cov(Y[tr]), p)[0] if fit else np.asarray(a_fix, float) / float(p @ np.asarray(a_fix, float))
        err[te] = (Y[te] @ a) - (Y[tr] @ a).mean()
    return err
def loo(names, fit=True, a_fix=None): return float(np.sqrt(np.mean(np.square(loo_err(names, fit, a_fix)))))
call['loo'] = dict({n: loo([n], fit=False, a_fix=[1.0]) for n in ['Sa(T1)', 'PGA', 'PGV', 'CAV', 'Sa(2T1)', 'Sa_avg']},
                   **{'opt' + k: loo(v) for k, v in CSETS.items()}, **{k: loo(v[0], fit=False, a_fix=v[1]) for k, v in NAMEDC.items()},
                   **{'fam_' + k: loo(v[0]) for k, v in NAMEDC.items()})          # fam_*: exponents of the IM's own constituents fitted to the other recordings
call['loo'].update(dict({n: loo([n], fit=False, a_fix=[1.0]) for n in SINGX}, **{'x' + k: loo(v) for k, v in CSETX.items()}))
# paired comparison of the left-out errors: recordings resampled, errors kept as computed
E_ = dict(opt4=loo_err(CSETS['4']), opt5=loo_err(CSETS['5']), Cordova=loo_err(NAMEDC['Cordova'][0], False, NAMEDC['Cordova'][1]),
          Fajfar=loo_err(NAMEDC['Fajfar'][0], False, NAMEDC['Fajfar'][1]), PGV=loo_err(['PGV'], False, [1.0]), Sa=loo_err(['Sa(T1)'], False, [1.0]), famINp=loo_err(NAMEDC['INp'][0]), famCordova=loo_err(NAMEDC['Cordova'][0]))
rng2 = np.random.default_rng(20261126); gi_ = {g: np.where(grp == g)[0] for g in gid}; REPL = 500 if FAST else 5000
draws = [np.concatenate([gi_[g] for g in rng2.choice(gid, len(gid), replace=True)]) for r in range(REPL)]
pb = lambda u, v: float(np.mean([np.mean(E_[u][I] ** 2) < np.mean(E_[v][I] ** 2) for I in draws]))
call['loo_paired'] = dict(reps=REPL, opt4_vs_Cordova=pb('opt4', 'Cordova'), opt5_vs_Cordova=pb('opt5', 'Cordova'), opt5_vs_opt4=pb('opt5', 'opt4'), opt4_vs_PGV=pb('opt4', 'PGV'),
                          opt4_vs_Sa=pb('opt4', 'Sa'), Cordova_vs_Sa=pb('Cordova', 'Sa'), Cordova_vs_PGV=pb('Cordova', 'PGV'), Fajfar_vs_PGV=pb('Fajfar', 'PGV'), famINp_vs_Cordova=pb('famINp', 'Cordova'), famCordova_vs_Cordova=pb('famCordova', 'Cordova'))
E_.update(SavgE=loo_err(['Sa_avgE'], False, [1.0]), **{'x' + k: loo_err(CSETX[k]) for k in ('s3', 's5', '4t', '6', 'l3', '4E')})
call['loo_paired_ext'] = {u + '_vs_SavgE': pb(u, 'SavgE') for u in ('opt4', 'opt5', 'Cordova', 'xs3', 'xs5', 'x4t', 'x6', 'xl3', 'x4E')}
# bootstrap that resamples recordings (both components together)
gi = {g: np.where(grp == g)[0] for g in gid}; REPC = 200 if FAST else 2000; bc = []
for r in range(REPC):
    I = np.concatenate([gi[g] for g in rng.choice(gid, len(gid), replace=True)]); o = cstats(I)
    v = dict({'b_' + n: b for n, b in o['singles'].items()}, **{'b_opt' + k: s['beta'] for k, s in o['sets'].items()}, **{'b_' + k: s['beta'] for k, s in o['named'].items()})
    v.update({'w%d' % j: o['sets']['4']['w'][j] for j in range(4)}); v.update({'phi_' + n: f for n, f in o['phi'].items()}); v.update({'phi_' + k: s['phi'] for k, s in o['named'].items()})
    v.update({'b_x' + k: s['beta'] for k, s in o['setsx'].items()}); v['red4'] = 1 - o['sets']['4']['beta'] / o['singles']['Sa(T1)']; v['red4_pgv'] = 1 - o['sets']['4']['beta'] / o['singles']['PGV']; bc.append(v)
pt = dict({'b_' + n: b for n, b in call['singles'].items()}, **{'b_opt' + k: s['beta'] for k, s in call['sets'].items()}, **{'b_' + k: s['beta'] for k, s in call['named'].items()})
pt.update({'w%d' % j: call['sets']['4']['w'][j] for j in range(4)}); pt.update({'phi_' + n: f for n, f in call['phi'].items()}); pt.update({'phi_' + k: s['phi'] for k, s in call['named'].items()})
pt.update({'b_x' + k: s['beta'] for k, s in call['setsx'].items()}); pt['red4'] = 1 - call['sets']['4']['beta'] / call['singles']['Sa(T1)']; pt['red4_pgv'] = 1 - call['sets']['4']['beta'] / call['singles']['PGV']
call['boot'] = dict(reps=REPC, unit='recording', stats={k: dict(est=float(pt[k]), p05=float(np.percentile([b[k] for b in bc], 5)), p95=float(np.percentile([b[k] for b in bc], 95))) for k in pt},
                    p_pgv_beats_sa=float(np.mean([b['b_PGV'] < b['b_Sa(T1)'] for b in bc])), p_saavg_beats_sa=float(np.mean([b['b_Sa_avg'] < b['b_Sa(T1)'] for b in bc])),
                    p_saavg_beats_opt4=float(np.mean([b['b_Sa_avg'] < b['b_opt4'] for b in bc])),
                    p_saavgE_beats_opt4=float(np.mean([b['b_Sa_avgE'] < b['b_opt4'] for b in bc])), p_saavgE_beats_opt5=float(np.mean([b['b_Sa_avgE'] < b['b_opt5'] for b in bc])),
                    p_saavgE_beats_Cordova=float(np.mean([b['b_Sa_avgE'] < b['b_Cordova'] for b in bc])))
cap = np.array([q['cap'] for q in rows]); cap10 = np.sqrt(np.array([q['lo10'] for q in rows]) * np.array([q['hi10'] for q in rows]))
call.update(n=NC, n_recordings=int(len(gid)), n_runs=int(sum(q['n_runs'] for q in rows)), n_other_status=int(sum(q['n_other'] for q in rows)), fallbacks=int(sum(q['fallbacks'] for q in rows)),
            wall_h=float(sum(q['wall'] for q in rows) / 3600.0), bracket_max=float(max(q['hi'] / q['lo'] for q in rows)), median_cap=float(np.exp(np.mean(np.log(cap)))),
            cap_q=pct(cap, (0, 16, 50, 84, 100)), scale_q=pct([q['scale'] for q in rows], (0, 50, 100)), sa1_check_max=float(max(abs(q['sa1_check'] / q['sa1'] - 1) for q in rows)),
            drift_last_stable_q=pct([100 * q['drift_last_stable'] for q in rows], (0, 50, 100)), T1=float(T1),
            alt10=dict(n_bracketed=int(np.isfinite(cap10).sum()), median_ratio=float(np.nanmedian(cap10 / cap)), min_ratio=float(np.nanmin(cap10 / cap)),
                       beta_Sa=float(np.nanstd(np.log(cap10), ddof=1)), max_bracket=float(np.nanmax(np.array([q['hi10'] for q in rows]) / np.array([q['lo10'] for q in rows])))),
            records=rows, cap_norm={n: np.sort(np.exp(YC[n] - YC[n].mean())).tolist() for n in ['Sa(T1)', 'PGV', 'Sa_avg', 'Sa_avgE']},
            cap_norm_opt4=np.sort(np.exp(Y4 @ a_c - (Y4 @ a_c).mean())).tolist())
# Sa,avg over 0.2 T1 to 3 T1: share of its ordinates beyond T1, and the recordings whose usable bandwidth reaches 3 T1 (lowest usable frequencies from the catalog of the frame)
flow_of = {int(r_): float(f_) for r_, f_ in zip(c['rsn'], c['flow'])}; assert all(int(g) in flow_of for g in gid)
flc = np.array([flow_of[int(g)] for g in grp]); use3 = flc <= 1.0 / (3.0 * T1); o3 = cstats(np.where(use3)[0])
call['ext3'] = dict(n_periods=int(nE), spacing_s=0.01, share_beyond_T1=float(np.mean(T_E > T1)), share_beyond_T1_log3=float(np.mean(T_L3 > T1 * (1 + 1e-9))),
                    share_beyond_T1_log2=float(np.mean(np.asarray(Tl[:10]) > T1 * (1 + 1e-9))), flow_limit=float(1.0 / (3.0 * T1)), n_rec_usable=int(len(np.unique(grp[use3]))),
                    n_comp_usable=int(use3.sum()), flow_above=sorted(set(float(v_) for v_ in flc[~use3])),
                    usable=dict(singles=o3['singles'], sets={k: v_['beta'] for k, v_ in o3['sets'].items()}, Cordova=o3['named']['Cordova']['beta']))
RES['collapse'] = call

# =================================================================== Part C: demand criteria (cloud) and collapse criterion (IDA) together
x4f = obj_f['x4']; Dmf = obj_f['Dm']; one = np.ones(4)
bd = lambda a: dispersions(x4f @ a, Dmf)                                  # the three demand dispersions of a composite (frame cloud)
Jd = lambda a: float(np.mean(bd(a) ** 2)); bc_ = lambda a: beta_c(a, Sc4, p4)
a_d = obj_f['4']['a'] / obj_f['4']['a'].sum()                             # demand-optimal joint composite, unit degree
A_sep = [obj_f['4']['A'][k] / obj_f['4']['A'][k].sum() for k in range(3)]
F4 = lambda a: 0.25 * (3.0 * Jd(a) + bc_(a) ** 2)                         # equal weights on the four squared dispersions
full = lambda u: np.concatenate([[1.0 - u.sum()], u])
fits = [minimize(lambda u: F4(full(u)), a0[1:], method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-13, maxiter=40000, maxfev=40000))
        for a0 in (a_d, a_c, np.array([1.0, 0, 0, 0]), np.array([0.25] * 4))]
best = min(fits, key=lambda q: q.fun); a_j = full(best.x)
starts_dx = float(max(np.abs(q.x - best.x).max() for q in fits)); starts_df = float(max(q.fun - best.fun for q in fits))      # do the four starts end at the same point?
def row(a): b = bd(a); return dict(w=np.asarray(a, float).tolist(), beta_d=b.tolist(), rms_d=rms(b), beta_c=bc_(a), rms4=float(np.sqrt(F4(a))), phi_d=Jd(a) / Jd(a_d), phi_c=(bc_(a) / bc_min) ** 2)
RES['both'] = dict(demand_opt=row(a_d), collapse_opt=row(a_c), joint4=row(a_j), SaT1=row(np.array([1.0, 0, 0, 0])), PGV=row(np.array([0, 0, 1.0, 0])),
                   sep=[row(a) for a in A_sep], n_starts_agree=bool(starts_dx < 1e-4), starts_dx=starts_dx, starts_df=starts_df, n_cloud=int(N), n_ida=int(NC))
tr_curve = []
for w in [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 1.0]:
    if w == 0.0: a = a_d
    elif w == 1.0: a = a_c
    else:
        rr = min((minimize(lambda u: (1 - w) * Jd(full(u)) + w * bc_(full(u)) ** 2, a0[1:], method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-13, maxiter=40000, maxfev=40000))
                  for a0 in (a_d, a_c)), key=lambda q: q.fun); a = full(rr.x)
    tr_curve.append(dict(w=w, rms_d=float(np.sqrt(Jd(a))), beta_c=bc_(a), a=a.tolist()))
RES['both']['tradeoff'] = tr_curve

# =================================================================== Part D: the averages over 0.2 T1 to 3 T1 as IMs for the cloud demands of the frame
TXF = np.concatenate([[T1], T_E, T_L3]); cfile = np.array([str(x) for x in c['fname'][ok]])
if FROM_RECORDS:
    lsxF = []
    for i in np.where(ok)[0]:
        a0, dt0, fl = read_at2(os.path.join(ROOT, 'NGA%04d' % c['rsn'][i], str(c['fname'][i]))); sub = int(np.ceil(dt0 / DT_MAX - 1e-9)); dt = dt0 / sub
        a = np.interp(np.arange((len(a0) - 1) * sub + 1) * dt, np.arange(len(a0)) * dt0, a0) if sub > 1 else a0
        lsxF.append(np.log(spectrum(a * gs.G, dt, TXF)))
    lsxF = np.array(lsxF)
    np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(CATF)), 'catalog_smf_spectra.npz'), Tl=np.asarray(Tl, float), TXL=TXL, TXF=TXF,
                        ida_file=np.array(NEWX['ida_file']), ida_ims=np.array(NEWX['ida_ims'], float), ida_sa=np.array(NEWX['ida_sa'], float), ida_sax=np.array(NEWX['ida_sax'], float),
                        ida_dur=np.array(NEWX['ida_dur'], float), cloud_rsn=np.asarray(c['rsn'][ok]), cloud_file=cfile, cloud_lsx=lsxF)
else:
    assert np.array_equal(SPX['TXF'], TXF) and np.array_equal(SPX['cloud_rsn'], c['rsn'][ok]) and list(SPX['cloud_file']) == list(cfile), 'the stored spectra do not match the catalog'
    lsxF = SPX['cloud_lsx']
zE = lsxF[:, 1:1 + nE].mean(1); zL = lsxF[:, 1 + nE:].mean(1); u3 = c['flow'][ok] <= 1.0 / (3.0 * T1); I3f = np.where(u3)[0]; o3f, ob3f = stats(Df, I3f)
def crow3(ob, I): return {k: (lambda r_: dict(r_, phi=r_['J'] / ob['Jstar']))(ob['srow'](z_[I])) for k, z_ in (('SavgE', zE), ('SavgL3', zL))}
RES['cloud3'] = dict(sa_check=float(np.abs(np.exp(lsxF[:, 0]) / c['sa'][ok][:, 10] - 1).max()), all=crow3(obj_f, np.arange(N)), n_usable=int(u3.sum()),
                     usable=dict(crow3(ob3f, I3f), Savg=o3f['named']['Sa_avg'], Sa=o3f['singles']['Sa(T1)'], joint=o3f['case4']['joint']))

json.dump(RES, open(os.path.join(OUT, 'results_smf.json'), 'w'), indent=1)
with open(os.path.join(OUT, 'collapse_records.csv'), 'w') as f:
    f.write('RSN,file,Sa_T1_recorded_g,collapse_Sa_T1_lower_g,collapse_Sa_T1_upper_g,collapse_scale_factor,runs,PGA_g,PGV_cm_s,CAV_cm_s,D5_95_s\n')
    for q in rows: f.write('%d,%s,%.4f,%.4f,%.4f,%.3f,%d,%.4f,%.2f,%.1f,%.2f\n' % (q['rsn'], q['file'], q['sa1'], q['lo'], q['hi'], q['scale'], q['n_runs'], q['pga_g'], q['pgv'], q['cav'], q['d595']))
with open(os.path.join(OUT, 'frame_suite.csv'), 'w') as f:
    f.write('RSN,component,file,earthquake,magnitude,Rjb_km,Vs30_m_s,lowest_usable_freq_Hz,PGA_g,SaT1_g,PSDR,PFA_g,VE_in_s,status\n')
    for i in np.where(ran)[0]:
        f.write('%d,%d,%s,%s,%.2f,%.2f,%.1f,%.4f,%.5f,%.5f,%s,%s,%s,%d\n' % (c['rsn'][i], c['comp'][i], c['fname'][i], c['eqid'][i], c['M'][i], c['R'][i], c['Vs30'][i], c['flow'][i],
                c['pga'][i] / gs.G, c['sa'][i, 10] / gs.G, '%.6f' % c['psdr'][i], '%.5f' % c['pfa'][i], '%.4f' % np.sqrt(2 * c['EI'][i]) if c['EI'][i] > 0 else 'nan', c['ok'][i]))
print('results written:', os.path.join(OUT, 'results_smf.json'))
