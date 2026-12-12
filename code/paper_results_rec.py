"""Recorded-motion check for the paper: the analyses of paper_results.py that need no known hazard, repeated on the
recorded suite, plus transfer of weights between the synthetic and the recorded suites.
Usage: python paper_results_rec.py catalog_rec.npz catalog_os.npz outdir [fast]"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.linalg import eigh
from cim import *

CATR, CATS, OUT = sys.argv[1:4]
FAST = len(sys.argv) > 4 and sys.argv[4] == 'fast'
os.makedirs(OUT, exist_ok=True)
from suite_stats import *          # LAM, SETS, SINGLES, IDX_NP, rms, load, stats, transfer

RES = {}
Dr = load(CATR); Ds = load(CATS); c = Dr['raw']; ok = Dr['ok']
rsn = c['rsn'][ok]; comp = c['comp'][ok]; chi = np.array([str(e).startswith('CHICHI') for e in c['event'][ok]])
event = np.array([str(e) for e in c['eqid'][ok]])                    # earthquake identifier: event directory of the database and magnitude
N = Dr['N']; rng = np.random.default_rng(20261123)

# ------------------------------------------------------------------ 1. suite
g = 9.81; ev_names, ev_counts = np.unique(event, return_counts=True); o_ = np.argsort(-ev_counts)
rec_ids, rec_first = np.unique(rsn, return_index=True)
RES['suite'] = dict(n_components=int(Dr['n_all']), N=int(N), n_dropped=int(Dr['n_all'] - N), n_nonconv=int((c['ok'] > 0).sum()), n_flag=int(c['flag'].sum()),
                    n_records=int(len(rec_ids)), n_events=int(len(ev_names)), n_chichi=int(chi.sum()), n_chichi_records=int(len(np.unique(rsn[chi]))),
                    n_chichi_events=int(len(np.unique(event[chi]))), top_events=[[str(ev_names[i]), int(ev_counts[i])] for i in o_[:12]],
                    n_both=int(np.sum(np.bincount(np.searchsorted(rec_ids, rsn)) == 2)),
                    M_q=[float(np.percentile(Dr['M'], q)) for q in (0, 25, 50, 75, 100)], R_q=[float(np.percentile(Dr['R'], q)) for q in (0, 25, 50, 75, 100)],
                    Vs30_q=[float(np.percentile(c['Vs30'][ok], q)) for q in (0, 25, 50, 75, 100)], n_R0=int(np.sum(Dr['R'][rec_first] == 0)),
                    dt0=[[float(v), int(n)] for v, n in zip(*np.unique(c['dt0'][ok], return_counts=True))],
                    dur_q=[float(np.percentile((c['npts'] * c['dt'])[ok], q)) for q in (0, 50, 100)],
                    frac_y=float(np.mean(Dr['mu'] > 1)), frac_mu2=float(np.mean(Dr['mu'] > 2)), frac_mu4=float(np.mean(Dr['mu'] > 4)),
                    psdr_pct=[float(100 * np.percentile(c['psdr'][ok], q)) for q in (50, 95, 99, 100)],
                    pfa_pct=[float(np.percentile(c['pfa'][ok], q) / g) for q in (50, 95, 99, 100)],
                    mu_pct=[float(np.percentile(Dr['mu'], q)) for q in (50, 95, 99, 100)],
                    pga_pct=[float(np.percentile(c['pga'][ok], q) / 981.0) for q in (5, 50, 95, 100)],
                    sa_meta_ratio=[float(np.exp(np.nanpercentile(np.log(c['sa'][ok][:, j] / c['sa_meta'][ok][:, j]), q))) for j in (13, 17, 19) for q in (1, 50, 99)],
                    mech=[[float(v), int(n)] for v, n in zip(*np.unique(c['mech'][ok][rec_first], return_counts=True))])

RES['suite']['n_Rlt1'] = int(np.sum(Dr['R'][rec_first] < 1.0))        # recordings whose distance is set to 1 km in the sufficiency regressions

# ------------------------------------------------------------------ 2. full-sample statistics, both suites, and transfer of weights
rec_all, obj_r = stats(Dr); syn_all, obj_s = stats(Ds)
RES['recorded'] = rec_all; RES['synthetic'] = syn_all
RES['transfer'] = dict(syn_to_rec=transfer(obj_s, obj_r, rec_all), rec_to_syn=transfer(obj_r, obj_s, syn_all))
# does the cloud fitted to the synthetic suite predict the recorded demands? (bias and scatter of ln demand, same IM)
def frozen(zs, ds, zr, dr):
    al, ka, be, r2 = ols(zs, ds); e = dr - al - ka * zr; al2, ka2, be2, r22 = ols(zr, dr)
    return dict(bias=float(e.mean()), rmse=float(np.sqrt(np.mean(e ** 2))), beta_syn=float(be), beta_rec=float(be2), slope_syn=float(ka), slope_rec=float(ka2))
RES['frozen'] = {}
for nm, zs, zr in [('Sa(T1)', Ds['X']['Sa(T1)'], Dr['X']['Sa(T1)']), ('joint4', obj_s['x4'] @ obj_s['4']['a'], obj_r['x4'] @ obj_s['4']['a'])]:
    RES['frozen'][nm] = [frozen(zs, Ds['Dm'][:, k], zr, Dr['Dm'][:, k]) for k in range(3)]

# ------------------------------------------------------------------ 3. sensitivity to the composition of the recorded suite
RES['subsets'] = {}
for nm, msk in [('noChiChi', ~chi), ('ChiChi', chi), ('H1', comp == 1), ('H2', comp == 2), ('M65', Dr['M'] >= 6.5), ('Mlt65', Dr['M'] < 6.5),
                ('R40', Dr['R'] <= 40), ('Rgt40', Dr['R'] > 40), ('yield', Dr['mu'] > 1), ('elastic', Dr['mu'] <= 1)]:
    I = np.where(msk)[0]; o_s, ob_s = stats(Dr, I)
    o_s['transfer_syn'] = transfer(obj_s, ob_s, o_s); o_s['n_records'] = int(len(np.unique(rsn[I]))); o_s['n_events'] = int(len(np.unique(event[I])))
    o_s['all_weights'] = dict(joint4=(lambda r: dict(r, phi=r['J'] / ob_s['Jstar']))(ob_s['srow'](ob_s['x4'] @ obj_r['4']['a'])))   # all-suite weights on the subset
    RES['subsets'][nm] = o_s

# ------------------------------------------------------------------ 4. uncertainty: bootstrap that resamples earthquakes
ev_index = {e: np.where(event == e)[0] for e in ev_names}
def collect(o, tr):
    v = {'w%d' % j: o['case4']['w_joint'][j] for j in range(4)}; v.update({'w2_%d' % j: o['case2']['w_joint'][j] for j in range(2)})
    v.update({'phi_' + k: r['phi'] for k, r in o['singles'].items()}); v.update({'phi_' + k: r['phi'] for k, r in o['named'].items()})
    v.update({'own_' + k: r['phi_own'] for k, r in o['named'].items()}); v.update({'phi_' + k: r['phi'] for k, r in o['existing'].items()})
    v.update(phi_joint2=o['case2']['joint']['phi'], phi_vec2=o['case4']['vec2']['phi'], phi_opt4=o['case4']['opt']['phi'],
             rms_Sa=o['singles']['Sa(T1)']['rms'], rms_joint4=o['case4']['joint']['rms'], rms_vec2=o['case4']['vec2']['rms'], rms_opt4=o['case4']['opt']['rms'],
             red_joint4=1 - o['case4']['joint']['rms'] / o['singles']['Sa(T1)']['rms'], red_vec2=1 - o['case4']['vec2']['rms'] / o['singles']['Sa(T1)']['rms'],
             phi_syn4=tr['joint4']['phi'], phi_syn2own=tr['joint2']['phi_own'], rel_synvec2=tr['vec2']['rel'])
    return v
REPB = 100 if FAST else 1000; bs = []
for r in range(REPB):
    I = np.concatenate([ev_index[e] for e in rng.choice(ev_names, len(ev_names), replace=True)])
    o_b, ob_b = stats(Dr, I, suff=False); bs.append(collect(o_b, transfer(obj_s, ob_b, o_b)))
point = collect(rec_all, RES['transfer']['syn_to_rec'])
RES['boot'] = dict(reps=REPB, unit='earthquake', stats={k: dict(est=float(point[k]), p05=float(np.percentile([b[k] for b in bs], 5)), p50=float(np.percentile([b[k] for b in bs], 50)),
                                                              p95=float(np.percentile([b[k] for b in bs], 95))) for k in point})
RES['boot']['p_joint4_beats_Sa'] = float(np.mean([b['rms_joint4'] < b['rms_Sa'] for b in bs]))
RES['boot']['p_INp_beats_Sa'] = float(np.mean([b['phi_INp'] < b['phi_Sa(T1)'] for b in bs]))
RES['boot']['p_Saavg_beats_Sa'] = float(np.mean([b['phi_Sa_avg'] < b['phi_Sa(T1)'] for b in bs]))

# ------------------------------------------------------------------ 5. out of sample, clouds of N records (one component per record)
X = Dr['X']; Dm = Dr['Dm']; Mr = Dr['M']; lnRr = Dr['lnR']; xs = {k: np.column_stack([X[n] for n in v]) for k, v in SETS.items()}
pr = rng.permutation(rec_ids); ntest = len(rec_ids) // 3; test_rec = pr[:ntest]; pool_rec = pr[ntest:]
test = np.where(np.isin(rsn, test_rec))[0]; by_rec = {r: np.where(rsn == r)[0] for r in pool_rec}
def fit_eval(Ztr, Zte, tr, te):
    Ztr = Ztr if Ztr.ndim == 2 else Ztr[:, None]; Zte = Zte if Zte.ndim == 2 else Zte[:, None]
    Xtr = np.column_stack([np.ones(len(Ztr)), Ztr]); Xte = np.column_stack([np.ones(len(Zte)), Zte]); out = np.zeros(3); pf = np.zeros(3)
    for k in range(3):
        b = np.linalg.lstsq(Xtr, Dm[tr, k], rcond=None)[0]; out[k] = np.sqrt(np.mean((Dm[te, k] - Xte @ b) ** 2)); e = Dm[tr, k] - Xtr @ b
        pM, pR = suff_pvalues(e, Mr[tr], lnRr[tr]); pf[k] = (pM < 0.05) or (pR < 0.05)
    return out, pf
synw = {k: obj_s[k]['a'] for k in SETS}; synV = obj_s['4']['V'][:, :2]
z_np = Dr['lsa'][:, 10] + 0.4 * (Dr['lsa'][:, IDX_NP].mean(1) - Dr['lsa'][:, 10])
METH = ['Sa(T1)', 'PGA', 'PGV', 'CAV', 'Sa_avg', 'INp', 'joint2', 'joint4', 'joint4_syn', 'opt4', 'vec2', 'vec2_syn']
REP = 60 if FAST else 400; RES['oos'] = dict(n_test_records=int(ntest), n_test=int(len(test)), n_pool_records=int(len(pool_rec)), reps=REP)
for Ntr in (30, 50, 100, 400):
    rm = {m: np.zeros((REP, 3)) for m in METH}; pf = {m: np.zeros((REP, 3)) for m in METH}; wts = np.zeros((REP, 4))
    for r in range(REP):
        tr = np.array([rng.choice(by_rec[q]) for q in rng.choice(pool_rec, Ntr, replace=False)])
        for m in METH[:5]: rm[m][r], pf[m][r] = fit_eval(X[m][tr], X[m][test], tr, test)
        rm['INp'][r], pf['INp'][r] = fit_eval(z_np[tr], z_np[test], tr, test)
        for k in SETS:
            x = xs[k]; S_, C_, s2_ = moments(x[tr], Dm[tr]); nu_, V_ = joint_eigen(S_, C_, LAM); a_ = V_[:, 0]
            rm['joint' + k][r], pf['joint' + k][r] = fit_eval(x[tr] @ a_, x[test] @ a_, tr, test)
            if k == '4':
                wts[r] = a_ / a_.sum()
                rm['joint4_syn'][r], pf['joint4_syn'][r] = fit_eval(x[tr] @ synw[k], x[test] @ synw[k], tr, test)
                rm['opt4'][r], pf['opt4'][r] = fit_eval(x[tr], x[test], tr, test)
                rm['vec2'][r], pf['vec2'][r] = fit_eval(x[tr] @ V_[:, :2], x[test] @ V_[:, :2], tr, test)
                rm['vec2_syn'][r], pf['vec2_syn'][r] = fit_eval(x[tr] @ synV, x[test] @ synV, tr, test)
    rs = lambda m: np.sqrt(np.mean(rm[m] ** 2, axis=1))
    RES['oos'][str(Ntr)] = {m: dict(beta=np.median(rm[m], axis=0).tolist(), rms=float(np.median(rs(m))), p05=float(np.percentile(rs(m), 5)),
                                    p95=float(np.percentile(rs(m), 95)), fail=pf[m].mean(axis=0).tolist()) for m in METH}
    RES['oos'][str(Ntr)]['_w'] = dict(mean=wts.mean(0).tolist(), std=wts.std(0).tolist())
    RES['oos'][str(Ntr)]['_pbeat'] = dict(j4_vs_Sa=float(np.mean(rs('joint4') < rs('Sa(T1)'))), j4syn_vs_Sa=float(np.mean(rs('joint4_syn') < rs('Sa(T1)'))),
                                          j4syn_vs_j4=float(np.mean(rs('joint4_syn') < rs('joint4'))), v2_vs_j4=float(np.mean(rs('vec2') < rs('joint4'))),
                                          v2_vs_Sa=float(np.mean(rs('vec2') < rs('Sa(T1)'))), INp_vs_Sa=float(np.mean(rs('INp') < rs('Sa(T1)'))))

# ------------------------------------------------------------------ 6. out of sample across earthquakes (train on some events, test on the others)
REPE = 40 if FAST else 300; ME = ['Sa(T1)', 'Sa_avg', 'INp', 'joint4', 'joint4_syn', 'opt4', 'vec2', 'vec2_syn']; rmE = {m: [] for m in ME}; ntr_ = []
while len(ntr_) < REPE:
    pick = rng.random(len(ev_names)) < 0.5; tr = np.where(np.isin(event, ev_names[pick]))[0]; te = np.where(~np.isin(event, ev_names[pick]))[0]
    if min(len(tr), len(te)) < 500: continue
    ntr_.append(len(tr)); x = xs['4']; S_, C_, s2_ = moments(x[tr], Dm[tr]); nu_, V_ = joint_eigen(S_, C_, LAM); a_ = V_[:, 0]
    for m, (ztr, zte) in {'Sa(T1)': (X['Sa(T1)'][tr], X['Sa(T1)'][te]), 'Sa_avg': (X['Sa_avg'][tr], X['Sa_avg'][te]), 'INp': (z_np[tr], z_np[te]),
                          'joint4': (x[tr] @ a_, x[te] @ a_), 'joint4_syn': (x[tr] @ synw['4'], x[te] @ synw['4']), 'opt4': (x[tr], x[te]),
                          'vec2': (x[tr] @ V_[:, :2], x[te] @ V_[:, :2]), 'vec2_syn': (x[tr] @ synV, x[te] @ synV)}.items():
        rmE[m].append(rms(fit_eval(ztr, zte, tr, te)[0]))
RES['oos_event'] = dict(reps=REPE, n_train_q=[float(np.percentile(ntr_, q)) for q in (5, 50, 95)],
                        rms={m: dict(med=float(np.median(v)), p05=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95))) for m, v in rmE.items()},
                        pbeat=dict(j4_vs_Sa=float(np.mean(np.array(rmE['joint4']) < np.array(rmE['Sa(T1)']))), j4syn_vs_Sa=float(np.mean(np.array(rmE['joint4_syn']) < np.array(rmE['Sa(T1)']))),
                                   v2_vs_j4=float(np.mean(np.array(rmE['vec2']) < np.array(rmE['joint4']))), opt_vs_v2=float(np.mean(np.array(rmE['opt4']) < np.array(rmE['vec2'])))),
                        red_j4=[float(np.percentile(1 - np.array(rmE['joint4']) / np.array(rmE['Sa(T1)']), q)) for q in (5, 50, 95)])

# ------------------------------------------------------------------ 7. correlation structure of the IMs, recorded against synthetic
def gmm_resid(D, y, extra=None):
    h_ = 10 ** (-0.05 + 0.15 * D['M']); Re = np.sqrt(D['R'] ** 2 + h_ ** 2)
    Xg = np.column_stack([np.ones(D['N']), D['M'], D['M'] ** 2, np.log(Re), D['M'] * np.log(Re), Re] + ([] if extra is None else [extra]))
    return y - Xg @ np.linalg.lstsq(Xg, y, rcond=None)[0]
def imcorr(D, extra=None):
    sa_ = D['lsa']; imv = {'PGA': D['X']['PGA'], 'Sa(0.2)': sa_[:, 14], 'Sa(0.5)': sa_[:, 16], 'Sa(1.0)': sa_[:, 17], 'Sa(2.0)': sa_[:, 18], 'Sa(3.0)': sa_[:, 19],
                           'PGV': D['X']['PGV'], 'CAV': D['X']['CAV'], 'D595': D['ld595'], 'Sa(T1)': D['X']['Sa(T1)']}
    rr = {k: gmm_resid(D, v, extra) for k, v in imv.items()}; nm = list(rr); Cc = np.corrcoef(np.array(list(rr.values()))); cc = lambda a, b: float(Cc[nm.index(a), nm.index(b)])
    pairs = [('PGA', 'Sa(1.0)', baker_jayaram(0.01, 1.0)), ('PGA', 'Sa(0.2)', baker_jayaram(0.01, 0.2)), ('Sa(0.2)', 'Sa(1.0)', baker_jayaram(0.2, 1.0)),
             ('Sa(0.5)', 'Sa(1.0)', baker_jayaram(0.5, 1.0)), ('Sa(1.0)', 'Sa(2.0)', baker_jayaram(1.0, 2.0)), ('Sa(1.0)', 'Sa(3.0)', baker_jayaram(1.0, 3.0))]
    oth = [('PGV', 'PGA'), ('PGV', 'Sa(1.0)'), ('CAV', 'PGA'), ('CAV', 'PGV'), ('CAV', 'Sa(1.0)'), ('D595', 'PGA'), ('D595', 'CAV'), ('D595', 'PGV')]
    return dict(sigma={k: float(v.std()) for k, v in rr.items()}, pairs=[[a, b, cc(a, b), float(t)] for a, b, t in pairs], other={a + '-' + b: cc(a, b) for a, b in oth},
                total_corr4=np.corrcoef(np.column_stack([D['X'][n] for n in SETS['4']]).T).tolist(), resid_corr4=[[cc(a, b) for b in SETS['4']] for a in SETS['4']])
RES['imcorr'] = dict(recorded=imcorr(Dr, np.log(c['Vs30'][ok])), recorded_noVs=imcorr(Dr), synthetic=imcorr(Ds))

# ------------------------------------------------------------------ 8. dependence of the out-of-sample figures of part 5 on the split of the recordings
# Part 5 uses one random split into a pool (two thirds of the recordings) and a test set. Here the experiment with clouds of 100 recordings is
# repeated for other splits, with its own random stream (so that the draws of the earlier sections are unchanged).
rng3 = np.random.default_rng(20261127); NSPL = 4 if FAST else 40; REPS = 60 if FAST else 400
SP = {m: [] for m in ('Sa(T1)', 'joint4', 'vec2', 'opt4')}; SR = {m: [] for m in ('joint4', 'vec2', 'opt4')}; x = xs['4']
for s_ in range(NSPL):
    pr_ = rng3.permutation(rec_ids); test_ = np.where(np.isin(rsn, pr_[:ntest]))[0]; pool_ = pr_[ntest:]; by_ = {r: np.where(rsn == r)[0] for r in pool_}
    rm_ = {m: np.zeros((REPS, 3)) for m in SP}; pf_ = {m: np.zeros((REPS, 3)) for m in SP}
    for r in range(REPS):
        tr = np.array([rng3.choice(by_[q]) for q in rng3.choice(pool_, 100, replace=False)]); S_, C_, s2_ = moments(x[tr], Dm[tr]); V_ = joint_eigen(S_, C_, LAM)[1]
        for m, (ztr, zte) in {'Sa(T1)': (X['Sa(T1)'][tr], X['Sa(T1)'][test_]), 'joint4': (x[tr] @ V_[:, 0], x[test_] @ V_[:, 0]),
                              'vec2': (x[tr] @ V_[:, :2], x[test_] @ V_[:, :2]), 'opt4': (x[tr], x[test_])}.items():
            rm_[m][r], pf_[m][r] = fit_eval(ztr, zte, tr, test_)
    med_ = {m: float(np.median(np.sqrt(np.mean(rm_[m] ** 2, axis=1)))) for m in SP}
    for m in SP: SP[m].append(pf_[m].mean(axis=0).tolist())
    for m in SR: SR[m].append(1 - med_[m] / med_['Sa(T1)'])
RES['splits'] = dict(n=NSPL, reps=REPS, fail={m: dict(min=np.min(v, axis=0).tolist(), med=np.median(v, axis=0).tolist(), max=np.max(v, axis=0).tolist()) for m, v in SP.items()},
                     red={m: dict(min=float(np.min(v)), med=float(np.median(v)), max=float(np.max(v))) for m, v in SR.items()})
json.dump(RES, open(os.path.join(OUT, 'results_rec.json'), 'w'), indent=1)
# list of the records used (results/recorded_suite.csv)
with open(os.path.join(OUT, 'recorded_suite.csv'), 'w') as f:
    f.write('RSN,component,file,event,magnitude,Rjb_km,Vs30_m_s,lowest_usable_freq_Hz,dt_s,npts_at_analysis_step,PGA_g,SaT1_g,PSDR,PFA_g,VE_m_s,ductility\n')
    fn = c['fname'][ok]; o2 = np.lexsort((comp, rsn))
    for i in o2:
        f.write('%d,%d,%s,%s,%.2f,%.2f,%.1f,%.4f,%.5f,%d,%.5f,%.5f,%.6f,%.5f,%.5f,%.3f\n' % (rsn[i], comp[i], fn[i], event[i], Dr['M'][i], Dr['R'][i], c['Vs30'][ok][i], c['flow'][ok][i],
                c['dt'][ok][i], c['npts'][ok][i], c['pga'][ok][i] / 981.0, np.exp(X['Sa(T1)'][i]) / 981.0, c['psdr'][ok][i], c['pfa'][ok][i] / g, np.sqrt(2 * c['EI'][ok][i]), Dr['mu'][i]))
print("results written:", os.path.join(OUT, 'results_rec.json'))
