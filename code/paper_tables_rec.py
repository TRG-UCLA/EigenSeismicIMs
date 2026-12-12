"""Macros (numbers_rec.tex) and table bodies for the recorded-motion check, from results_rec.json.
Run after paper_tables.py. Usage: python paper_tables_rec.py resultsdir texdir"""
import sys, os, json, re
import numpy as np
RD, TD = sys.argv[1], sys.argv[2]
R = json.load(open(os.path.join(RD, 'results_rec.json')))
MAC = {}
def mac(name, val, fmt='%.3f'):
    assert name.isalpha() and name.startswith('Rx') and name not in MAC, name
    MAC[name] = (fmt % val) if not isinstance(val, str) else val
def commas(n): return '{:,}'.format(int(n)).replace(',', '{,}')
def w(name, body):
    body = re.sub(r'(?<![\w$\\{^.-])-(\d)', r'$-$\1', body)      # typeset negative numbers with a minus sign
    open(os.path.join(TD, name), 'w').write(body + '\n')
S = R['suite']; A = R['recorded']; Y = R['synthetic']; B = R['boot']['stats']; T = R['transfer']; O = R['oos']; E = R['oos_event']; U = R['subsets']; IC = R['imcorr']
c2, c4, y2, y4 = A['case2'], A['case4'], Y['case2'], Y['case4']
rmsB = c4['joint']['rms']; rmsBs = y4['joint']['rms']
pct = lambda v: 100.0 * v

# ------------------------------------------------------------------ suite
mac('RxNcomp', commas(S['n_components'])); mac('RxN', commas(S['N'])); mac('RxNdrop', '%d' % S['n_dropped']); mac('RxNrec', commas(S['n_records'])); mac('RxNeq', '%d' % S['n_events'])
mac('RxNchiRec', commas(S['n_chichi_records'])); mac('RxNchiEq', '%d' % S['n_chichi_events']); mac('RxChiShare', pct(S['n_chichi_records'] / S['n_records']), '%.0f')
mac('RxNboth', commas(S['n_components'] - S['n_records']))        # recordings with both horizontal components available
mac('RxNRzero', '%d' % S['n_R0']); mac('RxNRltOne', '%d' % S['n_Rlt1']);
_sp = R['splits']; _f = _sp['fail']; mac('RxSplN', '%d' % _sp['n'])
# (the failure rates of the customary sufficiency test over the splits, _f, are no longer printed; the paper gives the rates of both
#  tests from one set of clouds, written by paper_tables_checks.py)
for _nm, _m in (('JB', 'joint4'), ('Vec', 'vec2'), ('Opt', 'opt4')): mac('RxSplRed%sLo' % _nm, 100 * _sp['red'][_m]['min'], '%.0f'); mac('RxSplRed%sHi' % _nm, 100 * _sp['red'][_m]['max'], '%.0f')
mac('RxNnonconv', '%d' % S['n_nonconv'])
mac('RxFracYield', pct(S['frac_y']), '%.0f'); mac('RxFracMuTwo', pct(S['frac_mu2']), '%.0f'); mac('RxFracMuFour', pct(S['frac_mu4']), '%.0f')
mac('RxPSDRmed', S['psdr_pct'][0], '%.2f'); mac('RxPSDRnn', S['psdr_pct'][2], '%.2f'); mac('RxPSDRmax', S['psdr_pct'][3], '%.1f'); mac('RxMuMax', S['mu_pct'][3], '%.0f')
mac('RxPGAmed', S['pga_pct'][1], '%.2f'); mac('RxPGAnf', S['pga_pct'][2], '%.2f'); mac('RxPGAmax', S['pga_pct'][3], '%.2f'); mac('RxPFAmax', S['pfa_pct'][3], '%.2f')
mac('RxMmed', S['M_q'][2], '%.1f'); mac('RxMmax', S['M_q'][4], '%.1f'); mac('RxRmed', S['R_q'][2], '%.0f'); mac('RxVsLoQ', S['Vs30_q'][1], '%.0f'); mac('RxVsHiQ', S['Vs30_q'][3], '%.0f')
mac('RxDurMed', S['dur_q'][1], '%.0f'); mac('RxDurMax', S['dur_q'][2], '%.0f')
dt = S['dt0']; mac('RxDtMin', min(v for v, n in dt), '%.4f'); mac('RxDtMax', max(v for v, n in dt), '%.2f'); mac('RxNdtCoarse', commas(sum(n for v, n in dt if v > 0.005 + 1e-9)))
sr = S['sa_meta_ratio']                                   # (T = 0.1, 1.0, 3.0 s) x (1st, 50th, 99th percentile)
mac('RxSpecDev', pct(max(abs(sr[3] - 1), abs(sr[5] - 1), abs(sr[6] - 1), abs(sr[8] - 1))), '%.1f'); mac('RxSpecDevShort', pct(max(abs(sr[0] - 1), abs(sr[2] - 1))), '%.0f')
assert abs(sr[1] - 1) < 2e-3 and abs(sr[4] - 1) < 2e-3 and abs(sr[7] - 1) < 2e-3

# ------------------------------------------------------------------ weights, dispersions, optimality factors
for nm, j in [('Sa', 0), ('PGA', 1), ('PGV', 2), ('CAV', 3)]:
    mac('RxW' + nm, c4['w_joint'][j], '%.2f'); mac('RxW%sLo' % nm, B['w%d' % j]['p05'], '%.2f'); mac('RxW%sHi' % nm, B['w%d' % j]['p95'], '%.2f')
mac('RxWASa', c2['w_joint'][0], '%.2f'); mac('RxWAPGA', c2['w_joint'][1], '%.2f')
SG = A['singles']; NM = A['named']; EX = A['existing']
mac('RxRmsSa', SG['Sa(T1)']['rms']); mac('RxRmsSaavg', SG['Sa_avg']['rms']); mac('RxRmsJA', c2['joint']['rms']); mac('RxRmsJB', rmsB); mac('RxRmsVec', c4['vec2']['rms'])
rms_opt = float(np.sqrt(np.mean(np.square(c4['beta_min'])))); rms_opt_s = float(np.sqrt(np.mean(np.square(y4['beta_min']))))
mac('RxRmsOpt', rms_opt); mac('RxRmsINp', NM['INp']['rms'])
mac('RxRedJB', pct(B['red_joint4']['est']), '%.0f'); mac('RxRedJBLo', pct(B['red_joint4']['p05']), '%.0f'); mac('RxRedJBHi', pct(B['red_joint4']['p95']), '%.0f')
mac('RxRedVec', pct(B['red_vec2']['est']), '%.0f'); mac('RxRedVecLo', pct(B['red_vec2']['p05']), '%.0f'); mac('RxRedVecHi', pct(B['red_vec2']['p95']), '%.0f')
mac('RxRedOpt', pct(1 - rms_opt / SG['Sa(T1)']['rms']), '%.0f')
assert MAC['RxRedJB'] == '%.0f' % pct(1 - rmsBs / Y['singles']['Sa(T1)']['rms'])     # the abstract states one reduction for both suites
for key, nm in [('Sa(T1)', 'Sa'), ('PGA', 'PGA'), ('PGV', 'PGV'), ('CAV', 'CAV'), ('Sa_avg', 'Saavg')]:
    mac('RxPhi' + nm, SG[key]['phi'], '%.2f'); mac('RxPhi%sLo' % nm, B['phi_' + key]['p05'], '%.2f'); mac('RxPhi%sHi' % nm, B['phi_' + key]['p95'], '%.2f')
for key, nm in [('Cordova', 'Cord'), ('INp', 'INp'), ('Sa_avg', 'Savg'), ('Fajfar', 'Faj')]:
    if key != 'Sa_avg': mac('RxPhi' + nm, NM[key]['phi'], '%.2f')
    mac('RxOwn' + nm, NM[key]['phi_own'], '%.2f'); mac('RxOwn%sLo' % nm, B['own_' + key]['p05'], '%.2f'); mac('RxOwn%sHi' % nm, B['own_' + key]['p95'], '%.2f')
mac('RxPhiINpLo', B['phi_INp']['p05'], '%.2f'); mac('RxPhiINpHi', B['phi_INp']['p95'], '%.2f')
mac('RxPhiPCA', EX['PCA']['phi'], '%.2f'); mac('RxPhiPLS', EX['PLS']['phi'], '%.2f'); mac('RxPhiCCA', EX['CCA']['phi'], '%.2f'); mac('RxPhiCCAtwo', EX['CCA2']['phi'], '%.2f')
mac('RxCCAdiff', pct(EX['CCA']['rms'] / rmsB - 1), '%.1f'); mac('RxPhiJA', c2['joint']['phi'], '%.2f'); mac('RxPhiVec', c4['vec2']['phi'], '%.2f'); mac('RxPhiOpt', (rms_opt / rmsB) ** 2, '%.2f')
mac('RxPSaavgWorse', pct(1 - R['boot']['p_Saavg_beats_Sa']), '%.0f'); mac('RxPINpBetter', pct(R['boot']['p_INp_beats_Sa']), '%.0f'); mac('RxBootReps', commas(R['boot']['reps']))
mac('RxPJBbetter', pct(R['boot']['p_joint4_beats_Sa']), '%.0f')
mac('RxSuffJBPFA', c4['joint']['suff'][1], '%.2f'); mac('RxSuffJBVE', c4['joint']['suff'][2], '%.2f'); mac('RxPredTwo', c4['pred_rms'][1]); mac('RxRealTwo', c4['real_rms'][1])
tc = np.array(IC['recorded']['total_corr4']); off = tc[np.triu_indices(4, 1)]; mac('RxCorrTotMin', off.min(), '%.2f'); mac('RxCorrTotMax', off.max(), '%.2f')
mac('RxCorrPGASa', IC['recorded']['pairs'][0][2], '%.2f'); mac('RxCorrCAVPGV', IC['recorded']['other']['CAV-PGV'], '%.2f'); mac('RxSynCorrCAVPGV', IC['synthetic']['other']['CAV-PGV'], '%.2f')
mac('RxCorrSaShortLong', IC['recorded']['pairs'][2][2], '%.2f'); mac('RxSynCorrSaShortLong', IC['synthetic']['pairs'][2][2], '%.2f')
assert IC['recorded']['pairs'][2][:2] == ['Sa(0.2)', 'Sa(1.0)']
mac('RxCorrMaxDiffBJ', max(abs(p[2] - p[3]) for p in IC['recorded']['pairs']), '%.2f'); mac('RxSynCorrMaxDiffBJ', max(abs(p[2] - p[3]) for p in IC['synthetic']['pairs']), '%.2f')

# ------------------------------------------------------------------ transfer between the suites
t = T['syn_to_rec']; tr = T['rec_to_syn']
mac('RxTrCost', pct(t['joint4']['phi'] - 1), '%.1f'); mac('RxTrCostLo', pct(B['phi_syn4']['p05'] - 1), '%.1f'); mac('RxTrCostHi', pct(B['phi_syn4']['p95'] - 1), '%.1f')
mac('RxTrCostRev', pct(tr['joint4']['phi'] - 1), '%.1f'); mac('RxTrVec', pct(t['vec2']['rel'] - 1), '%.0f'); mac('RxTrVecRev', pct(tr['vec2']['rel'] - 1), '%.0f')
mac('RxTrSepMin', pct(min(t['sep_rel']) - 1), '%.0f'); mac('RxTrSepMax', pct(max(t['sep_rel']) - 1), '%.0f'); mac('RxTrRms', t['joint4']['rms'])
F = R['frozen']
for nm, key in [('Sa', 'Sa(T1)'), ('JB', 'joint4')]:
    for d, k in [('PSDR', 0), ('PFA', 1), ('VE', 2)]: mac('RxBias%s%s' % (nm, d), F[key][k]['bias'], '%.2f')
mac('RxBiasVEpct', pct(np.exp(F['Sa(T1)'][2]['bias']) - 1), '%.0f'); mac('RxBiasVEpctJB', pct(np.exp(F['joint4'][2]['bias']) - 1), '%.0f')

# ------------------------------------------------------------------ out of sample
o1 = O['100']; o3 = O['30']
mac('RxOosNtest', commas(O['n_test_records'])); mac('RxOosNpool', commas(O['n_pool_records'])); mac('RxOosReps', '%d' % O['reps'])
mac('RxOosSa', o1['Sa(T1)']['rms']); mac('RxOosJB', o1['joint4']['rms']); mac('RxOosJBsyn', o1['joint4_syn']['rms']); mac('RxOosVec', o1['vec2']['rms']); mac('RxOosOpt', o1['opt4']['rms'])
for nm, key in [('JB', 'joint4'), ('Vec', 'vec2'), ('Opt', 'opt4')]: mac('RxOosRed' + nm, pct(1 - o1[key]['rms'] / o1['Sa(T1)']['rms']), '%.0f')
mac('RxOosJBThirty', o3['joint4']['rms']); mac('RxOosJBsynThirty', o3['joint4_syn']['rms']); mac('RxOosSaThirty', o3['Sa(T1)']['rms']); mac('RxPsynThirty', pct(o3['_pbeat']['j4syn_vs_j4']), '%.0f')
mac('RxOosRedJBThirty', pct(1 - o3['joint4']['rms'] / o3['Sa(T1)']['rms']), '%.0f'); mac('RxWstdThirty', max(o3['_w']['std']), '%.2f')
mac('RxPJBThirty', pct(o3['_pbeat']['j4_vs_Sa']), '%.1f')
er = E['rms']; mac('RxEvSa', er['Sa(T1)']['med']); mac('RxEvJB', er['joint4']['med']); mac('RxEvJBsyn', er['joint4_syn']['med']); mac('RxEvVec', er['vec2']['med']); mac('RxEvOpt', er['opt4']['med'])
mac('RxEvRed', pct(E['red_j4'][1]), '%.0f'); mac('RxEvRedLo', pct(E['red_j4'][0]), '%.0f'); mac('RxEvRedHi', pct(E['red_j4'][2]), '%.0f'); mac('RxEvReps', '%d' % E['reps'])
mac('RxEvPJB', pct(E['pbeat']['j4_vs_Sa']), '%.0f')

# ------------------------------------------------------------------ subsets
nc = U['noChiChi']; mac('RxNoChiNrec', commas(nc['n_records'])); mac('RxNoChiNeq', '%d' % nc['n_events']); mac('RxNoChiRmsSa', nc['singles']['Sa(T1)']['rms']); mac('RxNoChiRmsJB', nc['case4']['joint']['rms'])
for nm, j in [('Sa', 0), ('PGA', 1), ('PGV', 2), ('CAV', 3)]: mac('RxNoChiW' + nm, nc['case4']['w_joint'][j], '%.2f')
mac('RxNoChiTrCost', pct(nc['transfer_syn']['joint4']['phi'] - 1), '%.1f'); mac('RxNoChiRedJB', pct(1 - nc['case4']['joint']['rms'] / nc['singles']['Sa(T1)']['rms']), '%.0f')
mac('RxWPGVel', U['elastic']['case4']['w_joint'][2], '%.2f'); mac('RxWPGVyl', U['yield']['case4']['w_joint'][2], '%.2f')
mac('RxPhiINpEl', U['elastic']['named']['INp']['phi'], '%.2f'); mac('RxPhiINpYl', U['yield']['named']['INp']['phi'], '%.2f')
sub_cost = [pct(v['transfer_syn']['joint4']['phi'] - 1) for v in U.values()]; mac('RxSubCostMax', max(sub_cost), '%.1f')
sub_red = [pct(1 - v['case4']['joint']['rms'] / v['singles']['Sa(T1)']['rms']) for v in U.values()]; mac('RxSubRedMin', min(sub_red), '%.0f'); mac('RxSubRedMax', max(sub_red), '%.0f')

# ------------------------------------------------------------------ helpers for the tables
# The table that set the two suites side by side is now part of tab_summary.tex, written by paper_tables_summary.py.
def iv(key): return '%.2f--%.2f' % (B[key]['p05'], B[key]['p95'])
grp = lambda t_, n=8: '\\multicolumn{%d}{@{}l}{\\emph{%s}} \\\\\n' % (n, t_)

# ------------------------------------------------------------------ Table (SI): recorded suite, per-demand dispersions
def prow(lbl, r, ci='---', own=None, beta=None):
    b = r['beta'] if beta is None else beta; rm = float(np.sqrt(np.mean(np.square(b))))
    return ' %s & %.3f & %.3f & %.3f & %.3f & %.2f & %s & %s & %.3f & %.3f & %.3f \\\\' % (lbl, *b, rm, (rm / rmsB) ** 2, ci, ('%.2f' % own) if own is not None else '---', *r['suff'])
body = ('\\begin{tabular}{@{}lcccccccccc@{}}\n\\toprule\n & \\multicolumn{4}{c}{Dispersion $\\beta$} & \\multicolumn{2}{c}{$\\varphi$} & & \\multicolumn{3}{c}{$R^2$ of residual on $(M,\\ln R_{JB})$} \\\\\n'
        '\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(l){9-11}\nIntensity measure & PSDR & PFA & $V_E$ & RMS & & 5--95\\% & $\\varphi_{\\mathrm{own}}$ & PSDR & PFA & $V_E$ \\\\\n\\midrule\n')
body += grp('Single IMs', 11)
for key, lbl in [('Sa(T1)', '$S_a(T_1)$'), ('PGA', 'PGA'), ('PGV', 'PGV'), ('CAV', 'CAV')]: body += prow(lbl, SG[key], iv('phi_' + key)) + '\n'
body += '\\addlinespace\n' + grp('Composites with fixed exponents from the literature', 11)
for key, lbl in [('Cordova', '$S^{*}=S_a(T_1)^{0.5}\\,S_a(2T_1)^{0.5}$'), ('INp', '$I_{N_p}=S_a(T_1)\\,N_p^{0.4}$'), ('Sa_avg', '$S_{a,\\mathrm{avg}}$ over $0.2T_1$ to $2T_1$'), ('Fajfar', '$I_F=\\mathrm{PGV}\\,t_D^{0.25}$')]:
    body += prow(lbl, NM[key], iv('phi_' + key), NM[key]['phi_own']) + '\n'
body += '\\addlinespace\n' + grp('Composites of the four IMs from multivariate statistics', 11)
for key, lbl in [('PCA', 'First principal component'), ('PLS', 'Partial least squares, one component'), ('CCA', 'Canonical correlation, first variate'), ('CCA2', 'Canonical correlation, two variates')]: body += prow(lbl, EX[key], iv('phi_' + key)) + '\n'
body += '\\addlinespace\n' + grp('Present formulation, equal weights', 11)
body += prow('Joint scalar, two IMs', c2['joint'], iv('phi_joint2')) + '\n' + prow('Joint scalar, four IMs', c4['joint']) + '\n'
body += prow('Joint scalar, four IMs, exponents from the simulated suite', t['joint4'], iv('phi_syn4')) + '\n' + prow('Two-component vector, four IMs', c4['vec2'], iv('phi_vec2')) + '\n'
body += prow('Per-criterion optimum, two IMs', c2['opt'], beta=c2['beta_min']) + '\n' + prow('Per-criterion optimum, four IMs', c4['opt'], iv('phi_opt4'), beta=c4['beta_min']) + '\n'
w('tab_recperf.tex', body + '\\bottomrule\n\\end{tabular}')

# ------------------------------------------------------------------ Table (SI): subsets of the recorded suite
def srow(lbl, a):
    k4 = a['case4']; ro = float(np.sqrt(np.mean(np.square(k4['beta_min'])))); return (' %s & %s & %s & %d & %.2f & %.2f & %.2f & %.2f & %.3f & %.3f & %.2f & %.2f & %.2f & %.2f & %.2f & %.1f \\\\' % (
        lbl, commas(a['n']), commas(a['n_records']), a['n_events'], *k4['w_joint'], a['singles']['Sa(T1)']['rms'], k4['joint']['rms'], a['singles']['Sa(T1)']['phi'], a['named']['INp']['phi'],
        a['named']['Sa_avg']['phi'], k4['vec2']['phi'], (ro / k4['joint']['rms']) ** 2, pct(a['transfer_syn']['joint4']['phi'] - 1)))
allrow = dict(A, n_records=S['n_records'], n_events=S['n_events'], transfer_syn=t)
body = ('\\begin{tabular}{@{}lrrrcccccccccccc@{}}\n\\toprule\n & & & & \\multicolumn{4}{c}{Exponents of the optimal scalar} & \\multicolumn{2}{c}{RMS dispersion} & \\multicolumn{5}{c}{Optimality factor $\\varphi$} & \\\\\n'
        '\\cmidrule(lr){5-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-15}\nSubset & Comp. & Rec. & Eq. & $S_a(T_1)$ & PGA & PGV & CAV & $S_a(T_1)$ & Scalar & $S_a(T_1)$ & $I_{N_p}$ & $S_{a,\\mathrm{avg}}$ & Vector & Per dem. & Cost (\\%) \\\\\n\\midrule\n')
body += srow('All', allrow) + '\n\\addlinespace\n'
for key, lbl in [('noChiChi', 'Without the Chi-Chi sequence'), ('ChiChi', 'Chi-Chi sequence only'), ('H1', 'First horizontal component'), ('H2', 'Second horizontal component'),
                 ('M65', '$M\\ge6.5$'), ('Mlt65', '$M<6.5$'), ('R40', '$R_{JB}\\le40$ km'), ('Rgt40', '$R_{JB}>40$ km'), ('yield', 'Yielding ($\\mu>1$)'), ('elastic', 'Elastic ($\\mu\\le1$)')]:
    body += srow(lbl, U[key]) + '\n' + ('\\addlinespace\n' if key in ('ChiChi', 'H2', 'Mlt65', 'Rgt40') else '')
w('tab_recsub.tex', body + '\\bottomrule\n\\end{tabular}')

# ------------------------------------------------------------------ Table (SI): out of sample
cols = ['Sa(T1)', 'Sa_avg', 'INp', 'joint2', 'joint4', 'joint4_syn', 'vec2', 'vec2_syn', 'opt4']
body = ('\\begin{tabular}{@{}lccccccccc@{}}\n\\toprule\n & & & & & \\multicolumn{2}{c}{Scalar, four IMs} & \\multicolumn{2}{c}{Two-component vector} & \\\\\n\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n'
        'Training set & $S_a(T_1)$ & $S_{a,\\mathrm{avg}}$ & $I_{N_p}$ & Scalar, two IMs & fitted & simulated & fitted & simulated & Per demand \\\\\n\\midrule\n')
for n_ in ('30', '50', '100', '400'): body += ' %s recordings & ' % n_ + ' & '.join('%.3f' % O[n_][m]['rms'] for m in cols) + ' \\\\\n'
body += '\\addlinespace\n Half of the earthquakes & ' + ' & '.join(('%.3f' % er[m]['med']) if m in er else '---' for m in cols) + ' \\\\\n'
w('tab_recoos.tex', body + '\\bottomrule\n\\end{tabular}')

# ------------------------------------------------------------------ Table (SI): IM correlations, simulated, recorded, empirical model
lab = {'PGA': 'PGA', 'Sa(0.2)': '$S_a(0.2)$', 'Sa(0.5)': '$S_a(0.5)$', 'Sa(1.0)': '$S_a(1.0)$', 'Sa(2.0)': '$S_a(2.0)$', 'Sa(3.0)': '$S_a(3.0)$', 'PGV': 'PGV', 'CAV': 'CAV', 'D595': '$D_{5\\text{--}95}$'}
rows = [' %s -- %s & %.2f & %.2f & %.2f \\\\' % (lab[a], lab[b], s_, r_[2], t_) for (a, b, s_, t_), r_ in zip(IC['synthetic']['pairs'], IC['recorded']['pairs'])]
# Published correlations for the pairs with PGV, CAV and significant duration. Supplied by O. F. Nemutlu on 23 November 2026, who read
# them from Bradley (2012a), Table 1 and Eq. 13 with Table 2 (PGV); Bradley (2012b), Table 1 and Eq. 11 with Table 2 (CAV); and Bradley (2011),
# Table 1 (duration); the pairs with Sa(1.0) are the period-dependent equations evaluated at T = 1.0 s. Rechecked on 25 November 2026: CAV-PGA
# (0.700) and CAV-PGV (0.691) against Table 1 of the author's version of Bradley (2012b); CAV-Sa(1.0) from its Eq. 11 (the assertion below);
# PGV-PGA (0.733) as quoted in a later paper. Not rechecked: PGV-Sa(1.0) and D595-PGA. No published value is entered yet for D595-CAV and D595-PGV.
# Added on 27 November 2026: D595-PGV (-0.211) and D595-CAV (0.122) from Bradley (2011), Table 1, read by O. F. Nemutlu and found quoted with the
# same values in Table 2 of Huang and Galasso (2020); he also rechecked PGV-Sa(1.0) (0.786, Bradley 2012a, Equation 13) and D595-PGA (-0.405).
PUB = {'PGV-PGA': 0.73, 'PGV-Sa(1.0)': 0.79, 'CAV-PGA': 0.70, 'CAV-PGV': 0.69, 'CAV-Sa(1.0)': 0.57, 'D595-PGA': -0.41, 'D595-CAV': 0.12, 'D595-PGV': -0.21}
a_, b_, c_, d_ = 0.635, 0.525, 0.95, 3.0                           # Bradley (2012b), Table 2, range 0.2 s <= T < 3.0 s
assert '%.2f' % (0.5 * (a_ + b_) - 0.5 * (a_ - b_) * np.tanh(d_ * np.log(1.0 / c_))) == '%.2f' % PUB['CAV-Sa(1.0)'] and set(PUB) <= set(IC['recorded']['other'])
dR = {k: abs(IC['recorded']['other'][k] - v) for k, v in PUB.items()}; dS = {k: abs(IC['synthetic']['other'][k] - v) for k, v in PUB.items()}
assert len(PUB) == 8 and set(PUB) == set(IC['recorded']['other'])
assert max(dR, key=dR.get) == 'D595-CAV' and sorted(dS, key=dS.get)[-2:] == ['CAV-PGV', 'D595-PGV']      # the text names these pairs as the largest differences
mac('RxCorrMaxDiffBr', max(dR.values()), '%.2f'); mac('RxSynCorrMaxDiffBr', max(dS.values()), '%.2f')
rows2 = [' %s -- %s & %.2f & %.2f & %s\\\\' % (lab[k.split('-')[0]], lab[k.split('-')[1]], IC['synthetic']['other'][k], IC['recorded']['other'][k], ('%.2f ' % PUB[k]) if k in PUB else '') for k in IC['recorded']['other']]
w('tab_imcorr_rec.tex', '\\begin{tabular}{@{}lccc@{}}\n\\toprule\nPair & Simulated suite & Recorded suite & Empirical model \\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\midrule\n' + '\n'.join(rows2) + '\n\\bottomrule\n\\end{tabular}')
for k, nm in [('PGA', 'PGA'), ('Sa(1.0)', 'Sa'), ('PGV', 'PGV'), ('CAV', 'CAV')]: mac('RxSig' + nm, IC['recorded']['sigma'][k], '%.2f')

# ------------------------------------------------------------------ write macros (no clash with numbers.tex)
old = set(re.findall(r'\\newcommand\{\\([A-Za-z]+)\}', open(os.path.join(TD, 'numbers.tex')).read()))
assert not (old & set(MAC)), old & set(MAC)
with open(os.path.join(TD, 'numbers_rec.tex'), 'w') as f:
    for k in sorted(MAC): f.write('\\newcommand{\\%s}{%s}\n' % (k, MAC[k]))
print('%d macros written to numbers_rec.tex; tables: tab_recperf, tab_recsub, tab_recoos, tab_imcorr_rec' % len(MAC))
