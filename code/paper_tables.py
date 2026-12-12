"""Generate numbers.tex (macros) and table bodies from results.json. Usage: python paper_tables.py resultsdir texdir"""
import sys, os, json, re
import numpy as np
RD, TD = sys.argv[1], sys.argv[2]
os.makedirs(TD, exist_ok=True)
R = json.load(open(os.path.join(RD, 'results.json')))
MAC = {}
def mac(name, val, fmt='%.3f'):
    assert name.isalpha(), name
    MAC[name] = (fmt % val) if not isinstance(val, str) else val
def commas(n): return '{:,}'.format(int(n)).replace(',', '{,}')
f2 = lambda v: '%.2f' % v
f3 = lambda v: '%.3f' % v
def sci(v):
    m, e = ('%.0e' % v).split('e'); return '%s\\times10^{%d}' % (m, int(e))
def w(name, body):
    body = re.sub(r'(?<![\w$\\{^.-])-(\d)', r'$-$\1', body)      # typeset negative numbers with a minus sign
    open(os.path.join(TD, name), 'w').write(body + '\n')

S = R['suite']
if len(sys.argv) > 3:
    _c = np.load(sys.argv[3]); _ps = _c['psdr']
    mac('NDriftTen', '%d' % int((_ps > 0.10).sum())); mac('NDriftFive', '%d' % int((_ps > 0.05).sum()))
mac('NTot', commas(S['N_total'])); mac('NValid', commas(S['N'])); mac('NFail', '%d' % S['n_fail'])
mac('FracYield', 100 * S['frac_y'], '%.0f'); mac('FracMuTwo', 100 * S['frac_mu2'], '%.0f'); mac('FracMuFour', 100 * S['frac_mu4'], '%.0f')
mac('PSDRmed', S['psdr_pct'][0], '%.2f'); mac('PSDRnf', S['psdr_pct'][1], '%.2f'); mac('PSDRnn', S['psdr_pct'][2], '%.2f'); mac('PSDRmax', S['psdr_pct'][3], '%.1f')
mac('PFAmed', S['pfa_pct'][0], '%.2f'); mac('PFAnn', S['pfa_pct'][2], '%.2f'); mac('PFAmax', S['pfa_pct'][3], '%.2f')
mac('MuNn', S['mu_pct'][2], '%.1f'); mac('MuMax', S['mu_pct'][3], '%.0f'); mac('PGAmax', S['pga_pct'][3], '%.1f'); mac('PGAmed', S['pga_pct'][1], '%.2f')
mac('TOne', S['T'][0], '%.2f'); mac('TTwo', S['T'][1], '%.2f'); mac('TThree', S['T'][2], '%.2f'); mac('VyW', S['VyW'], '%.3f')
mac('DyOne', S['dy_pct'][0], '%.2f'); mac('DyTop', S['dy_pct'][-1], '%.2f')
mac('GovRoof', 100 * S['gov_floor'][-1] / sum(S['gov_floor']), '%.0f'); mac('GovFirst', 100 * S['gov_story'][0] / sum(S['gov_story']), '%.0f')
IC = R['imcorr']
for k, nm in [('PGA', 'SigPGA'), ('Sa(1.0)', 'SigSa'), ('PGV', 'SigPGV'), ('CAV', 'SigCAV'), ('D595', 'SigDur')]: mac(nm, IC['sigma'][k], '%.2f')
tc = np.array(IC['total_corr4']); off = tc[np.triu_indices(4, 1)]; mac('CorrTotMin', off.min(), '%.2f'); mac('CorrTotMax', off.max(), '%.2f')
lab = {'PGA': 'PGA', 'Sa(0.2)': '$S_a(0.2)$', 'Sa(0.5)': '$S_a(0.5)$', 'Sa(1.0)': '$S_a(1.0)$', 'Sa(2.0)': '$S_a(2.0)$', 'Sa(3.0)': '$S_a(3.0)$'}
rows = [' %s -- %s & %.2f & %.2f \\\\' % (lab[a], lab[b], s_, t_) for a, b, s_, t_ in IC['pairs']]
o = IC['other']
rows2 = [' PGV -- PGA & %.2f & \\\\' % o['PGV-PGA'], ' PGV -- $S_a(1.0)$ & %.2f & \\\\' % o['PGV-Sa(1.0)'], ' CAV -- PGA & %.2f & \\\\' % o['CAV-PGA'],
         ' CAV -- PGV & %.2f & \\\\' % o['CAV-PGV'], ' CAV -- $S_a(1.0)$ & %.2f & \\\\' % o['CAV-Sa(1.0)'], ' $D_{5\\text{--}95}$ -- PGA & %.2f & \\\\' % o['D595-PGA']]
w('tab_imcorr.tex', '\\begin{tabular}{@{}lcc@{}}\n\\toprule\nPair & Simulated suite & Empirical model \\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\midrule\n' + '\n'.join(rows2) + '\n\\bottomrule\n\\end{tabular}')

C = R['collapse']
for k, nm in [('eff', 'ThEff'), ('prac_raw', 'ThPracRaw'), ('prof_raw', 'ThProfRaw'), ('suff', 'ThSuff')]: mac(nm, C[k], '%.1f')
for k, nm in [('beta_min', 'BetaEffTwo'), ('beta_at_prac_raw', 'BetaAtPracRaw'), ('beta_at_prof_raw', 'BetaAtProfRaw'), ('beta_at_suff', 'BetaAtSuff'),
              ('beta_Sa', 'BetaSaPSDR'), ('beta_PGA', 'BetaPGAPSDR')]: mac(nm, C[k], '%.3f')
for k, nm in [('suff_at_eff', 'SuffAtEff'), ('suff_min', 'SuffMin'), ('suff_Sa', 'SuffSa'), ('suff_PGA', 'SuffPGA')]: mac(nm, C[k], '%.3f')
crit = [('Efficiency, $\\min\\beta$', C['eff'], C['beta_min']), ('Correlation, $\\max\\rho$', C['corr'], C['beta_min']),
        ('Practicality, standardized composite', C['prac_std'], C['beta_min']), ('Proficiency, standardized composite', C['prof_std'], C['beta_min']),
        ('Practicality, unit-norm exponents', C['prac_raw'], C['beta_at_prac_raw']), ('Proficiency, unit-norm exponents', C['prof_raw'], C['beta_at_prof_raw']),
        ('Sufficiency, $\\min R^2_{\\varepsilon\\mid M,R}$', C['suff'], C['beta_at_suff'])]
w('tab_collapse.tex', '\\begin{tabular}{@{}lcc@{}}\n\\toprule\nCriterion optimized & $\\theta^{\\star}$ (deg) & $\\beta_{\\mathrm{PSDR}}$ at $\\theta^{\\star}$ \\\\\n\\midrule\n' +
  '\n'.join(' %s & %.1f & %.3f \\\\' % r for r in crit[:4]) + '\n\\midrule\n' + '\n'.join(' %s & %.1f & %.3f \\\\' % r for r in crit[4:]) + '\n\\bottomrule\n\\end{tabular}')

CA, CB = R['case']['2'], R['case']['4']; SG = R['singles']
mac('WASa', CA['w_joint'][0], '%.2f'); mac('WAPGA', CA['w_joint'][1], '%.2f')
for nm, v in zip(['WBSa', 'WBPGA', 'WBPGV', 'WBCAV'], CB['w_joint']): mac(nm, v, '%.2f')
rmsA, rmsB = CA['row_joint']['rms'], CB['row_joint']['rms']; rSa, rAvg, rPGA = SG['Sa(T1)']['rms'], SG['Sa_avg']['rms'], SG['PGA']['rms']
mac('RmsA', rmsA); mac('RmsB', rmsB); mac('RmsSa', rSa); mac('RmsSaavg', rAvg); mac('RmsPGA', rPGA)
mac('RedAvsSa', 100 * (1 - rmsA / rSa), '%.0f'); mac('RedBvsSa', 100 * (1 - rmsB / rSa), '%.0f'); mac('RedBvsSaavg', 100 * (1 - rmsB / rAvg), '%.0f')
mac('RecA', (rmsA / rSa) ** 2, '%.2f'); mac('RecB', (rmsB / rSa) ** 2, '%.2f'); mac('RedAB', 100 * (1 - rmsB / rmsA), '%.0f')
mac('PredAOne', CA['pred_rms'][0]); mac('PredATwo', CA['pred_rms'][1])
for nm, v in zip(['PredBOne', 'PredBTwo', 'PredBThree'], CB['pred_rms']): mac(nm, v)
for nm, v in zip(['InfBone', 'InfBtwo', 'InfBthree'], CB['inflation']): mac(nm, v, '%.2f')
for nm, v in zip(['InfAone', 'InfAtwo', 'InfAthree'], CA['inflation']): mac(nm, v, '%.2f')
mac('RmsVecTwo', CB['row_vec2']['rms']); mac('RedVecTwo', 100 * (1 - CB['row_vec2']['rms'] / rmsB), '%.0f'); mac('RmsCeilB', CB['row_all']['rms']); mac('RmsCeilA', CA['row_all']['rms'])
mac('RedCeilAB', 100 * (1 - CB['row_all']['rms'] / CA['row_all']['rms']), '%.0f')
GB = np.array(CB['G']); offB = GB[np.triu_indices(3, 1)]; mac('GBmin', offB.min(), '%.3f'); mac('GBmax', offB.max(), '%.3f')
GA = np.array(CA['G']); offA = GA[np.triu_indices(3, 1)]; mac('GAmin', offA.min(), '%.3f')
bf_ = max(abs(CA['J_bf'] - CA['J_eig']) / CA['J_eig'], abs(CB['J_bf'] - CB['J_eig']) / CB['J_eig'])
assert bf_ < 1e-12, bf_                                           # printed as a bound: the value depends on the platform (3e-16 and 4e-16 seen)
mac('BFdiff', '10^{-12}')
mac('NuShareB', 100 * CB['nu'][0] / sum(CB['nu']), '%.1f'); mac('GapRelB', CB['gap_rel'], '%.2f')
as_ = max(v['out_of_span'] for v in R['alt'].values())
assert as_ < 1e-8, as_                                            # printed as a bound (1e-9 and 3e-9 seen on two platforms)
mac('AltSpan', '10^{-8}')
mac('PhiSaB', (rSa / rmsB) ** 2, '%.2f'); mac('PhiSaavgB', (rAvg / rmsB) ** 2, '%.2f')
dn = ['PSDR', 'PFA', '$V_E$']
def wrow(lbl, wts, n): return ' %s & ' % lbl + ' & '.join(('%.2f' % v) for v in wts) + (' & --- & ---' if n == 2 else '') + ' \\\\'
body = '\\begin{tabular}{@{}llcccc@{}}\n\\toprule\nCandidates & Objective & $S_a(T_1)$ & PGA & PGV & CAV \\\\\n\\midrule\n'
for key, CC, n in [('2', CA, 2), ('4', CB, 4)]:
    for k in range(3): body += wrow(('Two IMs' if (k == 0 and n == 2) else 'Four IMs' if k == 0 else '') + ' & Optimal for %s' % dn[k], CC['w_sep'][k], n) + '\n'
    body += wrow(' & Joint, equal weights', CC['w_joint'], n) + '\n' + ('\\midrule\n' if n == 2 else '')
w('tab_weights.tex', body + '\\bottomrule\n\\end{tabular}')
EXm = R['existing']; NMD = R['named']
od = lambda CC: dict(beta=[CC['rows_sep'][k]['beta'][k] for k in range(3)], rms=float(np.sqrt(np.mean([CC['rows_sep'][k]['beta'][k] ** 2 for k in range(3)]))), suff=[CC['rows_sep'][k]['suff'][k] for k in range(3)])
def prow(lbl, row, own=None):
    return ' %s & %.3f & %.3f & %.3f & %.3f & %.2f & %s & %.3f & %.3f & %.3f \\\\' % (lbl, *row['beta'], row['rms'], (row['rms'] / rmsB) ** 2, ('%.2f' % own) if own is not None else '---', *row['suff'])
grp = lambda t: '\\multicolumn{10}{@{}l}{\\emph{%s}} \\\\\n' % t
body = ('\\begin{tabular}{@{}lccccccccc@{}}\n\\toprule\n & \\multicolumn{4}{c}{Dispersion $\\beta$} & & & \\multicolumn{3}{c}{$R^2$ of residual on $(M,\\ln R)$} \\\\\n'
        '\\cmidrule(lr){2-5}\\cmidrule(l){8-10}\nIntensity measure & PSDR & PFA & $V_E$ & RMS & $\\varphi$ & $\\varphi_{\\mathrm{own}}$ & PSDR & PFA & $V_E$ \\\\\n\\midrule\n')
body += grp('Single IMs')
for nm, lbl in [('Sa(T1)', '$S_a(T_1)$'), ('PGA', 'PGA'), ('PGV', 'PGV'), ('CAV', 'CAV')]: body += prow(lbl, SG[nm]) + '\n'
body += '\\addlinespace\n' + grp('Composites with fixed exponents from the literature')
for key, lbl in [('Cordova', '$S^{*}=S_a(T_1)^{0.5}\\,S_a(2T_1)^{0.5}$ \\citep{CordovaEtAl2000}'), ('INp', '$I_{N_p}=S_a(T_1)\\,N_p^{0.4}$ \\citep{BojorquezIervolino2011}'),
                 ('Sa_avg', '$S_{a,\\mathrm{avg}}$ over $0.2T_1$ to $2T_1$ \\citep{BianchiniEtAl2009,EadsEtAl2015}'), ('Fajfar', '$I_F=\\mathrm{PGV}\\,t_D^{0.25}$ \\citep{FajfarEtAl1990}')]:
    body += prow(lbl, NMD[key], NMD[key]['phi_own']) + '\n'
body += '\\addlinespace\n' + grp('Composites of the four IMs from multivariate statistics')
body += prow('First principal component', EXm['PCA']) + '\n' + prow('Partial least squares, one component', EXm['PLS']) + '\n'
body += prow('Canonical correlation, first variate', EXm['CCA']) + '\n' + prow('Canonical correlation, two variates', EXm['CCA2']) + '\n'
body += '\\addlinespace\n' + grp('Present formulation, equal weights')
body += prow('Joint scalar, two IMs', CA['row_joint']) + '\n' + prow('Joint scalar, four IMs', CB['row_joint']) + '\n' + prow('Two-component vector, four IMs', CB['row_vec2']) + '\n'
body += prow('Per-criterion optimum, two IMs', od(CA)) + '\n' + prow('Per-criterion optimum, four IMs', od(CB)) + '\n'
w('tab_perf.tex', body + '\\bottomrule\n\\end{tabular}')
mac('RmsCCA', EXm['CCA']['rms']); mac('PhiCCA', EXm['CCA']['phi'], '%.2f'); mac('RmsCCAtwo', EXm['CCA2']['rms']); mac('CCAdiff', 100 * (EXm['CCA']['rms'] / rmsB - 1), '%.1f')
for j_, nm_ in enumerate(['PSDR', 'PFA', 'VE']):
    mac('CCAb' + nm_, EXm['CCA']['beta'][j_]); mac('JBb' + nm_, CB['row_joint']['beta'][j_]); mac('CCAdem' + nm_, EXm['CCA']['dem_w'][j_], '%.2f')
for j_, nm_ in enumerate(['Sa', 'PGA', 'PGV', 'CAV']): mac('CCAw' + nm_, EXm['CCA']['w'][j_], '%.2f')
mac('RmsPLS', EXm['PLS']['rms']); mac('PhiPLS', EXm['PLS']['phi'], '%.2f'); mac('RmsPCA', EXm['PCA']['rms']); mac('PhiPCA', EXm['PCA']['phi'], '%.2f'); mac('PCAshare', 100 * EXm['PCA']['var_share'], '%.0f')
for key_, nm_ in [('Cordova', 'Cord'), ('INp', 'INp'), ('Sa_avg', 'Savg'), ('Fajfar', 'Faj')]:
    mac('Rms' + nm_, NMD[key_]['rms']); mac('Phi' + nm_, NMD[key_]['phi'], '%.2f'); mac('PhiOwn' + nm_, NMD[key_]['phi_own'], '%.2f')

body = '\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n & & \\multicolumn{2}{c}{RMS dispersion} & & \\\\\n\\cmidrule(lr){3-4}\nCandidates & Components $r$ & Predicted from eigenvalues & Realized & Eigenvalue $\\nu_r$ & Cumulative share \\\\\n\\midrule\n'
for lbl, CC in [('Two IMs', CA), ('Four IMs', CB)]:
    cs = np.cumsum(CC['nu']) / np.sum(CC['nu'])
    for r in range(len(CC['pred_rms'])):
        body += ' %s & %d & %.4f & %.4f & %.4f & %.4f \\\\\n' % (lbl if r == 0 else '', r + 1, CC['pred_rms'][r], CC['real_rms'][r], CC['nu'][r], cs[r])
    if lbl == 'Two IMs': body += '\\midrule\n'
w('tab_spectrum.tex', body + '\\bottomrule\n\\end{tabular}')

O = R['oos']                                    # Table 4 of the paper (gen/tab_oos.tex) is written by paper_tables_checks.py: its sufficiency columns come from results_checks.json
o1 = O['100']
mac('OosSa', o1['Sa(T1)']['rms']); mac('OosSaavg', o1['Sa_avg']['rms']); mac('OosJB', o1['joint4']['rms']); mac('OosJBfix', o1['joint4_fixed']['rms']); mac('OosJA', o1['joint2']['rms'])
mac('OosVec', o1['vec2']['rms']); mac('OosOpt', o1['opt4']['rms']); mac('OosRedJB', 100 * (1 - o1['joint4']['rms'] / o1['Sa(T1)']['rms']), '%.0f')
mac('OosRedVec', 100 * (1 - o1['vec2']['rms'] / o1['Sa(T1)']['rms']), '%.0f'); mac('OosRedOpt', 100 * (1 - o1['opt4']['rms'] / o1['Sa(T1)']['rms']), '%.0f')
mac('OosJBThirty', O['30']['joint4']['rms']); mac('OosSaThirty', O['30']['Sa(T1)']['rms']); mac('OosVecThirty', O['30']['vec2']['rms']); mac('OosOptThirty', O['30']['opt4']['rms'])
mac('OosPenaltyThirty', 100 * (O['30']['joint4']['rms'] / O['30']['joint4_fixed']['rms'] - 1), '%.1f')
mac('WstdThirty', max(R['wstd']['30']['std']), '%.2f'); mac('WstdHundred', max(R['wstd']['100']['std']), '%.2f')          # from 2,000 clouds
_sn = R['suffnull']; mac('NullOptLo', 100 * min(_sn['opt4']), '%.1f'); mac('NullOptHi', 100 * max(_sn['opt4']), '%.1f'); mac('NullSa', 100 * max(_sn['Sa']), '%.0f'); mac('NullReps', commas(_sn['reps']))
mac('NullShareM', 100 * _sn['r2_M'][0], '%.0f'); mac('NullShareR', 100 * _sn['r2_lnR'][0], '%.0f'); mac('NullShareMSa', 100 * _sn['r2_M'][1], '%.0f'); mac('NullShareRSa', 100 * _sn['r2_lnR'][1], '%.0f')
mac('PBeatMin', 100 * min(O[n]['_pbeat']['j4_vs_Sa'] for n in O), '%.0f'); mac('PBeatAvgMin', 100 * min(O[n]['_pbeat']['j4_vs_Saavg'] for n in O), '%.0f')
mac('PVecBeatsMin', 100 * min(O[n]['_pbeat']['v2_vs_j4'] for n in O), '%.1f'); mac('PVecBeatsFifty', 100 * min(O[n]['_pbeat']['v2_vs_j4'] for n in O if n != '30'), '%.1f')

Y = R['yard']
mac('YardAvg', Y['rms_avg']); mac('YardOpt', Y['rms_joint']); mac('YardRed', 100 * (1 - Y['rms_joint'] / Y['rms_avg']), '%.0f'); mac('YardPhi', (Y['rms_avg'] / Y['rms_joint']) ** 2, '%.2f')
mac('YardOosAvg', Y['oos_100']['avg']); mac('YardOosOpt', Y['oos_100']['joint']); mac('YardOosBeat', 100 * Y['oos_100']['p_beat'], '%.0f'); mac('YardCond', Y['cond'], '%.0f')
mac('YardOosOptFour', Y['oos_400']['joint']); mac('YardOosAvgFour', Y['oos_400']['avg'])
body = '\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nWeights on the ten ordinates & $\\beta_{\\mathrm{PSDR}}$ & $\\beta_{\\mathrm{PFA}}$ & $\\beta_{V_E}$ & RMS \\\\\n\\midrule\n'
body += ' Equal ($S_{a,\\mathrm{avg}}$) & %.3f & %.3f & %.3f & %.3f \\\\\n' % (*Y['beta_avg'], Y['rms_avg'])
body += ' Joint optimum, Eq.~\\eqref{eq:eig} & %.3f & %.3f & %.3f & %.3f \\\\\n' % (*Y['beta_joint'], Y['rms_joint'])
body += ' Per-criterion optimum & %.3f & %.3f & %.3f & %.3f \\\\\n' % (*Y['beta_sep'], float(np.sqrt(np.mean(np.array(Y['beta_sep']) ** 2))))
w('tab_yard.tex', body + '\\bottomrule\n\\end{tabular}')

K = R['risk']
mac('RiskNu', K['nu'], '%.2f'); mac('RiskRet', 1 / K['nu'], '%.1f'); mac('RiskBootMax', max(max(r) for r in K['boot']), '%.2f')
L = K['levels']; mac('LevPSDRa', 100 * L[0][0], '%.2f'); mac('LevPSDRb', 100 * L[0][1], '%.2f'); mac('LevPFAa', L[1][0] / 9.81, '%.2f'); mac('LevPFAb', L[1][1] / 9.81, '%.2f')
mac('LevVEa', 100 * L[2][0], '%.0f'); mac('LevVEb', 100 * L[2][1], '%.0f'); mac('HazPGAb', K['pga2475'], '%.2f'); mac('HazSaA', K['sa475'], '%.2f'); mac('HazSaB', K['sa2475'], '%.2f')
mac('RiskNexcMin', commas(min(min(r) for r in K['n_exc'])))
rn = [('Sa(T1)', '$S_a(T_1)$'), ('PGA', 'PGA'), ('PGV', 'PGV'), ('CAV', 'CAV'), ('Sa_avg', '$S_{a,\\mathrm{avg}}$'), ('joint2', 'Joint scalar, two IMs'), ('joint4', 'Joint scalar, four IMs'),
      ('vec2', 'Two-component vector, four IMs'), ('opt4', 'Per-criterion optimum, four IMs')]
st, un = K['runs']['strong_100'], K['runs']['uniform_100']
body = ('\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{PSDR} & \\multicolumn{2}{c}{PFA} & \\multicolumn{2}{c}{$V_E$} & \\multicolumn{2}{c}{RMSE of $\\ln$ ratio} \\\\\n'
        '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}\nIntensity measure & 475 & 2475 & 475 & 2475 & 475 & 2475 & Strong & Uniform \\\\\n\\midrule\n')
for m, lbl in rn:
    v = st[m]; body += ' %s & ' % lbl + ' & '.join('%.2f (%.2f)' % (v['med'][k][j], v['sd'][k][j]) for k in range(3) for j in range(2)) + ' & %.2f & %.2f \\\\\n' % (v['rmse'], un[m]['rmse'])
    if m == 'Sa_avg': body += '\\midrule\n'
w('tab_risk.tex', body + '\\bottomrule\n\\end{tabular}')
for m, nm in [('Sa(T1)', 'RmseSa'), ('PGA', 'RmsePGA'), ('Sa_avg', 'RmseSaavg'), ('joint2', 'RmseJA'), ('joint4', 'RmseJB'), ('vec2', 'RmseVec'), ('opt4', 'RmseOpt'), ('CAV', 'RmseCAV'), ('PGV', 'RmsePGV')]:
    mac(nm + 'S', st[m]['rmse'], '%.2f'); mac(nm + 'U', un[m]['rmse'], '%.2f')
flat = lambda v: [x for r_ in v['med'] for x in r_]
mac('OptRatioMin', min(flat(st['opt4'])), '%.2f'); mac('OptRatioMax', max(flat(st['opt4'])), '%.2f')
mac('SaRatioMin', min(flat(st['Sa(T1)'])), '%.2f'); mac('SaRatioMax', max(flat(st['Sa(T1)'])), '%.2f')
mac('JBRatioMin', min(flat(st['joint4'])), '%.2f'); mac('JBRatioMax', max(flat(st['joint4'])), '%.2f')
mac('VecRatioMin', min(flat(st['vec2'])), '%.2f'); mac('VecRatioMax', max(flat(st['vec2'])), '%.2f')
mac('PGARatioMax', max(flat(st['PGA'])), '%.1f'); mac('NPoolStrong', commas(st['_npool']))
H = R['hazard']['items']['joint4']
_hc = [R['hazard']['items'][k_]['rate_ratio_%d' % rp_] for k_ in ('Sa(T1)', 'PGA', 'PGV', 'CAV') for rp_ in (475, 2475)]; mac('HazRateConMin', min(_hc), '%.2f'); mac('HazRateConMax', max(_hc), '%.2f')
mac('HazRateA', H['rate_ratio_475'], '%.2f'); mac('HazRateB', H['rate_ratio_2475'], '%.2f'); mac('HazLevA', H['level_ratio_475'], '%.3f'); mac('HazLevB', H['level_ratio_2475'], '%.3f')
mac('HazSigJ', H['sigma'], '%.2f'); mac('HazSkewJ', H['skew'], '%.2f'); mac('HazKurtJ', H['exkurt'], '%.2f')
hp = R['hazard']['items']['PGA']; mac('HazRatePGAb', hp['rate_ratio_2475'], '%.2f')
ML = R['ml']
for k, sfx in [('PSDR', 'PSDR'), ('PFA', 'PFA'), ('VE', 'VE')]:
    mac('MLlin' + sfx, ML[k]['linear']); mac('MLgbm' + sfx, ML[k]['gbm']); mac('MLgbmMR' + sfx, ML[k]['gbm_MR']); mac('MLred' + sfx, 100 * (1 - ML[k]['gbm'] / ML[k]['linear']), '%.0f')
RG = R['regime']
body = ('\\begin{tabular}{@{}llcccccc@{}}\n\\toprule\n & & \\multicolumn{4}{c}{Per-criterion optimal exponents} & \\multicolumn{2}{c}{$\\beta$ within regime} \\\\\n'
        '\\cmidrule(lr){3-6}\\cmidrule(l){7-8}\nCriterion & Regime (records) & $S_a(T_1)$ & PGA & PGV & CAV & Regime exponents & Global exponents \\\\\n\\midrule\n')
for k in range(3):
    for rg, lbl in [('elastic', '$\\mu\\le1$'), ('inelastic', '$\\mu>2$')]:
        body += ' %s & %s (%s) & ' % (dn[k] if rg == 'elastic' else '', lbl, commas(RG[rg]['n'])) + ' & '.join('%.2f' % v for v in RG[rg]['w'][k]) + ' & %.3f & %.3f \\\\\n' % (RG[rg]['beta_local'][k], RG[rg]['beta_global'][k])
w('tab_regime.tex', body + '\\bottomrule\n\\end{tabular}')
mac('NElastic', commas(RG['elastic']['n'])); mac('NInelastic', commas(RG['inelastic']['n']))
# (the table of weighting schemes, gen/tab_schemes.tex, is written by paper_tables_checks.py, with a row of risk-sensitivity weights)
PF = R['pfaform']
mac('PfaAllA', PF['all']['ratio'][0], '%.2f'); mac('PfaAllB', PF['all']['ratio'][1], '%.2f'); mac('PfaStrA', PF['strong']['ratio'][0], '%.2f'); mac('PfaStrB', PF['strong']['ratio'][1], '%.2f')
mac('PfaAllEmpB', PF['all']['ratio_emp'][1], '%.2f'); mac('PfaStrEmpB', PF['strong']['ratio_emp'][1], '%.2f')
for nm_, rg_ in zip(['Lo', 'Tr', 'Mid', 'Hi'], PF['pga_bins']): mac('PfaSlope' + nm_, rg_['slope'], '%.2f'); mac('PfaAmp' + nm_, rg_['amp'], '%.1f'); mac('PfaYield' + nm_, 100 * rg_['yielded'], '%.0f')
mac('PfaResStrB', PF['strong']['resid_hi2'], '%+.2f'); mac('PfaResAllB', PF['all']['resid_hi2'], '%+.2f')
SM = R['suffmech']
mac('SuffMechFull', SM['joint4']['r2'], '%.2f'); mac('SuffMechNoCAV', SM['noCAV']['r2'], '%.2f'); mac('SuffMechFullM', SM['joint4']['r2_M'], '%.2f'); mac('SuffMechNoCAVM', SM['noCAV']['r2_M'], '%.2f')
mac('SuffMechBeta', SM['joint4']['beta']); mac('SuffMechBetaNoCAV', SM['noCAV']['beta'])
_yw = np.array(R['yard']['w_joint']); _yp = np.array(R['yard']['periods']); _T = R['suite']['T']
_i1 = np.argsort(np.abs(np.log(_yp / _T[0])))[:2]; _i2 = int(np.argmin(np.abs(np.log(_yp / _T[1]))))
mac('YardWTone', 100 * _yw[_i1].sum() / _yw.sum(), '%.0f'); mac('YardWTtwo', 100 * _yw[_i2] / _yw.sum(), '%.0f')
mac('YardPa', min(_yp[_i1]), '%.2f'); mac('YardPb', max(_yp[_i1]), '%.2f'); mac('YardPc', _yp[_i2], '%.2f')
mac('CorrPGASaSim', R['imcorr']['pairs'][0][2], '%.2f'); mac('CorrPGASaBJ', R['imcorr']['pairs'][0][3], '%.2f')
mac('INpbPSDR', NMD['INp']['beta'][0])
open(os.path.join(TD, 'numbers.tex'), 'w').write('% Auto-generated by paper_tables.py -- do not edit by hand.\n' + '\n'.join('\\newcommand{\\%s}{%s}' % kv for kv in sorted(MAC.items())) + '\n')
print("wrote", len(MAC), "macros and tables to", TD)
