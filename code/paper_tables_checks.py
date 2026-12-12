"""Macros and table bodies for the checks of paper_results_checks.py, from results_checks.json.

Usage: python paper_tables_checks.py resultsdir texdir

Writes gen/numbers_checks.tex (macros \\Ck...); Table 4 of the paper (gen/tab_oos.tex: dispersions from results.json, sufficiency
tests from results_checks.json); gen/tab_schemes.tex (with the row of risk-sensitivity weights); and seven tables of the
technical report, six of which are also in the Supporting Information: record-set design, response regime, hazard estimates without a functional form, the two sufficiency
tests, shares of residual variance, the larger candidate set, and the collapse intensities against the properties of the records.
Run it after the other table scripts: its macro names are checked against theirs."""
import sys, os, json, re, glob
import numpy as np
RD, TD = sys.argv[1], sys.argv[2]
R = json.load(open(os.path.join(RD, 'results_checks.json'))); R0 = json.load(open(os.path.join(RD, 'results.json')))
MAC = {}
def mac(name, val, fmt='%.3f'):
    assert name.isalpha() and name.startswith('Ck') and name not in MAC, name
    MAC[name] = (fmt % val) if not isinstance(val, str) else val
def commas(n): return '{:,}'.format(int(round(n))).replace(',', '{,}')
def w(name, body):
    body = re.sub(r'(?<![\d.])[-+]0\.0+(?![\d])', lambda m_: m_.group(0)[1:], body)      # a rounded zero carries no sign
    body = re.sub(r'(?<![\w$\\{^.-])-(\d)', r'$-$\1', body)      # typeset negative numbers with a minus sign
    open(os.path.join(TD, name), 'w').write(body + '\n')
DS = ['PSDR', 'PFA', 'VE']; dn = ['PSDR', 'PFA', '$V_E$']
flat = lambda v: [float(x) for row in v for x in row]
rng_ = lambda v: '%.2f--%.2f' % (min(v), max(v))
LBL = [('Sa(T1)', '$S_a(T_1)$'), ('PGA', 'PGA'), ('PGV', 'PGV'), ('CAV', 'CAV'), ('Sa_avg', '$S_{a,\\mathrm{avg}}$'), ('joint2', 'Joint scalar, two IMs'),
       ('joint4', 'Joint scalar, four IMs'), ('joint4_fixed', 'Joint scalar, four IMs, fixed exponents'), ('vec2', 'Two-component vector, four IMs'), ('opt4', 'Per-criterion optimum, four IMs')]

# ================================================================ Table 4 of the paper and the sufficiency tests
O = R0['oos']; SU = R['sufficiency']
body = ('\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n & \\multicolumn{4}{c}{RMS dispersion, records in cloud} & \\multicolumn{3}{c}{Sufficiency-test failure rate, $N=100$} \\\\\n'
        '\\cmidrule(lr){2-5}\\cmidrule(l){6-8}\nIntensity measure & 30 & 50 & 100 & 400 & PSDR & PFA & $V_E$ \\\\\n\\midrule\n')
for m, lbl in LBL:
    body += ' %s & %.3f & %.3f & %.3f & %.3f & %.2f & %.2f & %.2f \\\\\n' % (lbl, O['30'][m]['rms'], O['50'][m]['rms'], O['100'][m]['rms'], O['400'][m]['rms'], *SU['simulated'][m]['joint'])
    if m in ('Sa_avg',): body += '\\midrule\n'
w('tab_oos.tex', body + '\\bottomrule\n\\end{tabular}')
mac('CkSuffReps', commas(SU['reps'])); mac('CkNullReps', commas(SU['null_reps']))
nj = [x for v in SU['null'].values() for x in v['joint']]; mac('CkNullLo', 100 * min(nj), '%.0f'); mac('CkNullHi', 100 * max(nj), '%.0f')
nc = SU['null']; mac('CkNullCustSaLo', 100 * min(nc['Sa(T1)']['customary']), '%.1f'); mac('CkNullCustSaHi', 100 * max(nc['Sa(T1)']['customary']), '%.1f')
mac('CkNullCustOptLo', 100 * min(nc['opt4']['customary']), '%.1f'); mac('CkNullCustOptHi', 100 * max(nc['opt4']['customary']), '%.1f')
mac('CkNullCustVecLo', 100 * min(nc['vec2']['customary']), '%.1f'); mac('CkNullCustVecHi', 100 * max(nc['vec2']['customary']), '%.1f')
pcr = lambda x: '%d' % round(100 * float('%.2f' % x))       # percentages of the text from the two decimals printed in the tables
SHORT = [('Sa(T1)', 'Sa'), ('PGV', 'PGV'), ('Sa_avg', 'Saavg'), ('joint2', 'JA'), ('joint4', 'JB'), ('vec2', 'Vec'), ('opt4', 'Opt')]
for suite, pre in (('simulated', ''), ('recorded', 'Rx')):
    for m, nm in SHORT:
        for k, sfx in enumerate(DS):
            mac('Ck%sFail%s%s' % (pre, nm, sfx), pcr(SU[suite][m]['joint'][k])); mac('Ck%sCust%s%s' % (pre, nm, sfx), pcr(SU[suite][m]['customary'][k]))
for k, sfx in enumerate(DS): mac('CkFailJS' + sfx, pcr(SU['simulated']['joint6']['joint'][k]))
# the customary test of these clouds against the 400 clouds of results.json (the rates of earlier versions of the paper): same test, other clouds
for m, lbl in LBL:
    assert max(abs(a - b) for a, b in zip(SU['simulated'][m]['customary'], O['100'][m]['fail'])) < 0.06, (m, SU['simulated'][m]['customary'], O['100'][m]['fail'])
body = ('\\begin{tabular}{@{}lcccccccccccc@{}}\n\\toprule\n & \\multicolumn{6}{c}{Simulated suite} & \\multicolumn{6}{c}{Recorded suite} \\\\\n\\cmidrule(lr){2-7}\\cmidrule(l){8-13}\n'
        ' & \\multicolumn{3}{c}{Customary test} & \\multicolumn{3}{c}{Test of correct size} & \\multicolumn{3}{c}{Customary test} & \\multicolumn{3}{c}{Test of correct size} \\\\\n'
        '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(l){11-13}\nIntensity measure' + ' & PSDR & PFA & $V_E$' * 4 + ' \\\\\n\\midrule\n')
for m, lbl in LBL:
    body += ' %s & ' % lbl + ' & '.join('%.2f' % x for s_ in ('simulated', 'recorded') for t_ in ('customary', 'joint') for x in SU[s_][m][t_]) + ' \\\\\n'
    if m in ('Sa_avg',): body += '\\midrule\n'
w('tab_sufftest.tex', body + '\\bottomrule\n\\end{tabular}')
# the tests for the recorded suite when the demands are sufficient by construction and carry event terms (upper bounds for a sufficient IM)
NR = SU['null_recorded']; nrj = {m: [100 * x for x in NR[m]['joint']] for m in ('Sa(T1)', 'joint4', 'vec2', 'opt4')}
mac('CkRxNullLo', min(min(v) for v in nrj.values()), '%.0f'); mac('CkRxNullHi', max(max(v) for v in nrj.values()), '%.0f')
for m, nm in (('Sa(T1)', 'Sa'), ('joint4', 'JB'), ('vec2', 'Vec'), ('opt4', 'Opt')): mac('CkRxNull%sLo' % nm, min(nrj[m]), '%.0f'); mac('CkRxNull%sHi' % nm, max(nrj[m]), '%.0f')
icc = [100 * x for m in nrj for x in NR[m]['icc']]; mac('CkRxIccLo', min(icc), '%.0f'); mac('CkRxIccHi', max(icc), '%.0f'); mac('CkRxEvPerCloud', NR['_events_per_cloud'], '%.0f')
obs = lambda m: [100 * x for x in SU['recorded'][m]['joint']]                       # the statements of Section R3.2 of the technical report on the recorded suite
assert obs('joint4')[0] - nrj['joint4'][0] < 10 and all(obs('joint4')[k] > 2 * nrj['joint4'][k] for k in (1, 2)), (obs('joint4'), nrj['joint4'])
assert all(obs('vec2')[k] > 2 * nrj['vec2'][k] for k in range(3)) and all(obs('opt4')[k] > 2 * nrj['opt4'][k] for k in (0, 1)), (obs('vec2'), nrj['vec2'], obs('opt4'), nrj['opt4'])
# the statements of Section 3.4 of the paper and Section R3.2 of the technical report on the simulated suite
sj = lambda m: SU['simulated'][m]['joint']
assert all(sj(m)[2] > 0.995 for m in ('Sa(T1)', 'PGA', 'Sa_avg', 'joint2', 'joint4')) and 0.85 < sj('CAV')[2] < 0.93 and sj('PGV')[2] < 0.5
assert sj('joint4')[1] > sj('Sa(T1)')[1] > sj('joint2')[1] and sj('vec2')[0] > sj('joint4')[0] and min(sj('opt4')) > max(nj)
assert min(x for m, lbl in LBL for x in sj(m)) > max(nj) + 0.02                    # no IM of Table 4 of the paper passes at the rate of a sufficient one
# shares of the residual variance (partial R2), three data sets
EF = SU['effect']
LBE = LBL[:7] + [('joint4_noCAV', 'Joint scalar, four IMs, CAV term removed')] + LBL[8:]
body = ('\\begin{tabular}{@{}lccccccccccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{Simulated suite} & \\multicolumn{3}{c}{Recorded suite} & \\multicolumn{3}{c}{Steel frame} & \\multicolumn{2}{c}{$R^2$ on the IM (sim.)} \\\\\n'
        '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(l){11-12}\nIntensity measure' + ' & PSDR & PFA & $V_E$' * 3 + ' & $M$ & $\\ln R$ \\\\\n\\midrule\n')
for m, lbl in LBE:
    body += ' %s & ' % lbl + ' & '.join('%.3f' % r_['partial'] for s_ in ('simulated', 'recorded', 'frame') for r_ in EF[s_][m]['rows']) + ' & %.2f & %.2f \\\\\n' % (EF['simulated'][m]['r2_M'], EF['simulated'][m]['r2_lnR'])
    if m in ('Sa_avg',): body += '\\midrule\n'
w('tab_suffeffect.tex', body + '\\bottomrule\n\\end{tabular}')
pe = lambda s_, m, k: 100 * EF[s_][m]['rows'][k]['partial']
mac('CkPartOptMax', max(pe('simulated', 'opt4', k) for k in range(3)), '%.0f'); mac('CkPartRxOptMax', max(pe('recorded', 'opt4', k) for k in range(3)), '%.0f')
for nm, m in (('JB', 'joint4'), ('Vec', 'vec2'), ('Sa', 'Sa(T1)')):
    for k, sfx in enumerate(DS): mac('CkPart%s%s' % (nm, sfx), pe('simulated', m, k), '%.0f'); mac('CkPartRx%s%s' % (nm, sfx), pe('recorded', m, k), '%.0f')
mac('CkPartNoCAVPFA', pe('simulated', 'joint4_noCAV', 1), '%.0f'); mac('CkPartJAPFA', pe('simulated', 'joint2', 1), '%.0f')
# the two-step shares of these routines are those of the table of per-demand results (gen/tab_perf.tex, from results.json)
for m, key in (('Sa(T1)', R0['singles']['Sa(T1)']), ('joint4', R0['case']['4']['row_joint']), ('vec2', R0['case']['4']['row_vec2'])):
    assert max(abs(EF['simulated'][m]['rows'][k]['two_step'] - key['suff'][k]) for k in range(3)) < 1e-9, m
mac('CkShareMFour', 100 * EF['simulated']['opt4']['r2_M'], '%.0f'); mac('CkShareRFour', 100 * EF['simulated']['opt4']['r2_lnR'], '%.0f')
# further variables (recorded suite and frame): share of the residual variance explained by the significant duration alone, and by V_S30 alone
MR, MF = SU['more_recorded'], SU['more_frame']
mac('CkDurRecSaPFA', 100 * MR['Sa(T1)'][1]['D'], '%.0f'); mac('CkDurRecJBPFA', 100 * MR['joint4'][1]['D'], '%.0f'); mac('CkDurRecJBVE', 100 * MR['joint4'][2]['D'], '%.0f')
mac('CkDurFrSaPFA', 100 * MF['Sa(T1)'][1]['D'], '%.0f'); mac('CkDurFrJBPFA', 100 * MF['joint4'][1]['D'], '%.0f')
mac('CkDurOtherMax', 100 * max(r_['D'] for S_ in (MR, MF) for m in ('vec2', 'opt4') for r_ in S_[m]), '%.0f')
mac('CkVsMax', 100 * max(r_['V'] for S_ in (MR, MF) for m in S_ for r_ in S_[m]), '%.0f')
mac('CkMRVDRecJBPFA', 100 * MR['joint4'][1]['MRVD'], '%.0f'); mac('CkMRRecJBPFA', 100 * MR['joint4'][1]['MR'], '%.0f')

# ================================================================ record-set design
A = R['design']; U, H, S = A['uniform'], A['hazard'], A['strong']; HZ = R['hazard']
ex = lambda d: ', '.join('%.2f' % x for x in d['w_joint'])
def row3(lbl, f): return ' %s & %s & %s & %s \\\\\n' % (lbl, f(U), f(H), f(S))
body = ('\\begin{tabular}{@{}lccc@{}}\n\\toprule\n & Whole suite & Population at the site & Strong-motion subset \\\\\n'
        ' & (uniform in $M$ and $R_{JB}$) & (importance weights) & ($M\\ge6.5$, $R_{JB}\\le40$~km) \\\\\n\\midrule\n')
body += ' Records & %s & %s (effective: %s) & %s \\\\\n' % (commas(U['n']), commas(H['n']), commas(HZ['neff']['all']), commas(S['n']))
body += row3('Mean magnitude; mean distance (km)', lambda d: '%.2f; %.0f' % (d['M_mean'], d['R_mean']))
body += row3('Motions that cause yielding (\\%)', lambda d: '%.0f' % (100 * d['frac_yield']))
body += row3('Correlations among the four $\\ln IM$', lambda d: '%.2f--%.2f' % (d['corr_im_min'], d['corr_im_max']))
body += '\\addlinespace\n' + row3('Optimal exponents of $S_a(T_1)$, PGA, PGV, CAV', ex)
body += row3('RMS dispersion: $S_a(T_1)$', lambda d: '%.3f' % d['rms_Sa'])
body += row3('\\quad optimal scalar (reduction)', lambda d: '%.3f (%.0f\\%%)' % (d['rms_joint'], 100 * d['red_joint']))
body += row3('\\quad two-component vector (further reduction)', lambda d: '%.3f (%.0f\\%%)' % (d['rms_vec2'], 100 * d['red_vec2_vs_joint']))
body += row3('\\quad per-demand optima', lambda d: '%.3f' % d['rms_opt'])
body += row3('Inflation of $\\beta^2$ by the scalar: PSDR, PFA, $V_E$', lambda d: ', '.join('%.2f' % x for x in d['inflation']))
body += row3('Correlations between the per-demand optima', lambda d: '%.3f--%.3f' % (min(d['g']), max(d['g'])))
body += row3('Share of the leading eigenvalue (\\%)', lambda d: '%.1f' % (100 * d['share1']))
body += '\\addlinespace\n' + row3('Optimality factor $\\varphi$: $S_a(T_1)$', lambda d: '%.2f' % d['phi_Sa'])
body += row3('\\quad $S_{a,\\mathrm{avg}}$', lambda d: '%.2f' % d['phi_Sa_avg']) + row3('\\quad $I_{N_p}$', lambda d: '%.2f' % d['phi_INp'])
body += row3('\\quad two-component vector', lambda d: '%.2f' % d['phi_vec2']) + row3('\\quad per-demand optima', lambda d: '%.2f' % d['phi_opt'])
c_ = A['cost']; t_ = A['target_form']
body += '\\addlinespace\n Increase of $J$ with the exponents of the whole suite (\\%%) & --- & %.1f & %.1f \\\\\n' % (100 * c_['uniform_on_hazard'], 100 * c_['uniform_on_strong'])
# The row on the eigenproblem with a target covariance belongs to the technical report, which defines that form (its equation
# label eq:target). The table of the Supporting Information (tab_design.tex) is written without it.
row_t = ' \\quad with the form \\eqref{eq:target} & --- & %.1f & %.1f \\\\\n' % (100 * t_['uniform_to_hazard']['cost'], 100 * t_['uniform_to_strong']['cost'])
row_l = ' Increase of $J$ of the whole suite with the exponents of this design (\\%%) & --- & %.1f & %.1f \\\\\n' % (100 * c_['hazard_on_uniform'], 100 * c_['strong_on_uniform'])
w('tab_design.tex', body + row_l + '\\bottomrule\n\\end{tabular}')
w('tab_design_report.tex', body + row_t + row_l + '\\bottomrule\n\\end{tabular}')
mac('CkDesHazYield', 100 * H['frac_yield'], '%.0f'); mac('CkDesStrYield', 100 * S['frac_yield'], '%.0f'); mac('CkDesStrMuTwo', 100 * R['regime']['levels']['frac_mu2_strong'], '%.0f')
mac('CkDesHazRed', 100 * H['red_joint'], '%.0f'); mac('CkDesStrRed', 100 * S['red_joint'], '%.0f'); mac('CkDesHazVec', 100 * H['red_vec2_vs_joint'], '%.0f'); mac('CkDesStrVec', 100 * S['red_vec2_vs_joint'], '%.0f')
mac('CkDesCostMin', 100 * min(c_.values()), '%.0f'); mac('CkDesCostMax', 100 * max(c_.values()), '%.0f')
mac('CkDesCostSepMax', 100 * max(x for v in A['cost_sep'].values() for x in v), '%.0f'); mac('CkDesCostVecMin', 100 * min(A['cost_vec2'].values()), '%.0f'); mac('CkDesCostVecMax', 100 * max(A['cost_vec2'].values()), '%.0f')
mac('CkDesHazInfPFA', H['inflation'][1], '%.2f'); mac('CkDesStrInfPFA', S['inflation'][1], '%.2f')
mac('CkDesHazPhiINp', H['phi_INp'], '%.2f'); mac('CkDesStrPhiINp', S['phi_INp'], '%.2f'); mac('CkDesHazPhiSa', H['phi_Sa'], '%.2f'); mac('CkDesStrPhiSa', S['phi_Sa'], '%.2f')
mac('CkDesHazPhiSaavg', H['phi_Sa_avg'], '%.2f'); mac('CkDesStrPhiSaavg', S['phi_Sa_avg'], '%.2f')
for nm, d in (('Haz', H), ('Str', S)): mac('CkDes%sRmsSa' % nm, d['rms_Sa']); mac('CkDes%sRmsINp' % nm, d['rms_INp']); mac('CkDes%sRmsJ' % nm, d['rms_joint'])
mac('CkDesTfHaz', 100 * t_['uniform_to_hazard']['cost'], '%.1f'); mac('CkDesTfHazDir', 100 * t_['uniform_to_hazard']['cost_direct'], '%.1f')
mac('CkDesTfStr', 100 * t_['uniform_to_strong']['cost'], '%.1f'); mac('CkDesTfStrDir', 100 * t_['uniform_to_strong']['cost_direct'], '%.1f')
mac('CkDesTfSimRec', 100 * t_['simulated_to_recorded']['cost'], '%.1f'); mac('CkDesTfSimRecDir', 100 * t_['simulated_to_recorded']['cost_direct'], '%.1f')
mac('CkDesTfRecSim', 100 * t_['recorded_to_simulated']['cost'], '%.1f'); mac('CkDesTfRecSimDir', 100 * t_['recorded_to_simulated']['cost_direct'], '%.1f')
mac('CkDesNeff', commas(HZ['neff']['all'])); mac('CkDesNStrong', commas(S['n']))
assert H['rms_INp'] > H['rms_Sa'] and S['rms_INp'] < S['rms_Sa']                         # the statement of the text on I_Np

# ================================================================ response regime
B = R['regime']; LV = B['levels']
def rrow(lbl, b, glob=True):
    g_ = b.get('global_exponents'); sp = b.get('spearman_rms')
    return (' %s & %s & ' % (lbl, commas(b['n'])) + ' & '.join('%.2f' % x for x in b['w_joint']) + ' & %.3f & %.3f & %.0f & %s & %.3f & %.3f & ' % (b['rms']['Sa(T1)'], b['rms']['joint4'], 100 * b['red_joint4'],
            ('%.0f' % (100 * g_['red'])) if g_ else '---', b['rms']['vec2'], b['rms']['opt4']) + ' & '.join('%.2f' % x for x in b['inflation']) + ' & %s \\\\\n' % (('%.2f' % sp) if sp is not None else '---'))
body = ('\\begin{tabular}{@{}lrcccccccccccccc@{}}\n\\toprule\n & & \\multicolumn{4}{c}{Exponents of the optimal scalar} & \\multicolumn{6}{c}{RMS dispersion} & \\multicolumn{3}{c}{Inflation of $\\beta^2$} & \\\\\n'
        '\\cmidrule(lr){3-6}\\cmidrule(lr){7-12}\\cmidrule(lr){13-15}\nSubset & $N$ & $S_a(T_1)$ & PGA & PGV & CAV & $S_a(T_1)$ & Scalar & Red.\\ (\\%) & Whole-set exp.\\ (\\%) & Vector & Per dem. & PSDR & PFA & $V_E$ & Rank corr. \\\\\n\\midrule\n')
grp = lambda t: '\\multicolumn{16}{@{}l}{\\emph{%s}} \\\\\n' % t
body += grp('Shear building, simulated suite') + rrow('All records', B['all']) + rrow('Yielding ($\\mu>1$)', B['yield']) + rrow('Elastic ($\\mu\\le1$)', B['elastic']) + rrow('$\\mu>2$', B['mu2'])
body += '\\addlinespace\n' + grp('Shear building, recorded suite') + rrow('All components', B['recorded']['all']) + rrow('Yielding ($\\mu>1$)', B['recorded']['yield']) + rrow('Elastic ($\\mu\\le1$)', B['recorded']['elastic'])
body += '\\addlinespace\n' + grp('Steel frame, recorded components') + rrow('All components without collapse', B['frame']['all']) + rrow('Peak story drift above 1\\%', B['frame']['gt1']) + rrow('Peak story drift of 1\\% or less', B['frame']['le1'])
w('tab_regimejoint.tex', body + '\\bottomrule\n\\end{tabular}')
Y = B['yield']
mac('CkLevDyA', LV['drift_over_dy1'][0], '%.1f'); mac('CkLevDyB', LV['drift_over_dy1'][1], '%.1f'); mac('CkLevDyPct', 100 * LV['dy1'], '%.2f')
assert min(flat(LV['frac_yield_exceed'])) == 1.0                                         # every record that exceeds a level yields
mm = flat(LV['mu_median_at_level']); mac('CkLevMuMin', min(mm), '%.1f'); mac('CkLevMuMax', max(mm), '%.1f')
mac('CkRegNYield', commas(Y['n'])); mac('CkRegNMuTwo', commas(B['mu2']['n'])); mac('CkRegNElastic', commas(B['elastic']['n']))
for nm, v in zip(['Sa', 'PGA', 'PGV', 'CAV'], Y['w_joint']): mac('CkRegYW' + nm, v, '%.2f')
for nm, v in zip(['Sa', 'PGA', 'PGV', 'CAV'], B['mu2']['w_joint']): mac('CkRegMW' + nm, v, '%.2f')
for nm, v in zip(['Sa', 'PGA', 'PGV', 'CAV'], B['elastic']['w_joint']): mac('CkRegEW' + nm, v, '%.2f')
mac('CkRegYRmsSa', Y['rms']['Sa(T1)']); mac('CkRegYRmsJ', Y['rms']['joint4']); mac('CkRegYRed', 100 * Y['red_joint4'], '%.0f'); mac('CkRegYRedGlob', 100 * Y['global_exponents']['red'], '%.0f')
mac('CkRegERed', 100 * B['elastic']['red_joint4'], '%.0f'); mac('CkRegMRed', 100 * B['mu2']['red_joint4'], '%.0f'); mac('CkRegMRedGlob', 100 * B['mu2']['global_exponents']['red'], '%.0f')
mac('CkRegYCost', 100 * Y['global_exponents']['cost'], '%.1f'); mac('CkRegMCost', 100 * B['mu2']['global_exponents']['cost'], '%.1f'); mac('CkRegECost', 100 * B['elastic']['global_exponents']['cost'], '%.1f')
mac('CkRegYSpear', Y['spearman_rms'], '%.2f'); mac('CkRegMSpear', B['mu2']['spearman_rms'], '%.2f'); mac('CkRegESpear', B['elastic']['spearman_rms'], '%.2f'); mac('CkRegNIM', '%d' % len(Y['rms']))
mac('CkRegYInfPFA', Y['inflation'][1], '%.2f'); mac('CkRegMInfPFA', B['mu2']['inflation'][1], '%.2f')
mac('CkRegYPhiSa', Y['phi']['Sa(T1)'], '%.2f'); mac('CkRegYPhiINp', Y['phi']['INp'], '%.2f'); mac('CkRegYPhiSaavg', Y['phi']['Sa_avg'], '%.2f')
mac('CkRegRecYRed', 100 * B['recorded']['yield']['red_joint4'], '%.0f'); mac('CkRegRecERed', 100 * B['recorded']['elastic']['red_joint4'], '%.0f'); mac('CkRegRecYRedGlob', 100 * B['recorded']['yield']['global_exponents']['red'], '%.0f')
FG = B['frame']['gt1']; FL = B['frame']['le1']
mac('CkRegFrN', '%d' % FG['n']); mac('CkRegFrNev', '%d' % FG['n_events']); mac('CkRegFrRed', 100 * FG['red_joint4'], '%.0f'); mac('CkRegFrRedLo', 100 * FG['red_boot'][0], '%.0f'); mac('CkRegFrRedHi', 100 * FG['red_boot'][2], '%.0f')
mac('CkRegFrRedGlob', 100 * FG['global_exponents']['red'], '%.0f'); mac('CkRegFrRedGlobLo', 100 * FG['red_global_boot'][0], '%.0f'); mac('CkRegFrRedGlobHi', 100 * FG['red_global_boot'][2], '%.0f')
mac('CkRegFrLeRed', 100 * FL['red_joint4'], '%.0f'); mac('CkRegFrLeRedLo', 100 * FL['red_boot'][0], '%.0f'); mac('CkRegFrLeRedHi', 100 * FL['red_boot'][2], '%.0f'); mac('CkRegFrLeN', '%d' % FL['n'])
mac('CkRegFrInfPFA', FG['inflation'][1], '%.2f')
LS, LJ = B['local']['Sa(T1)'], B['local']['joint4']
mac('CkLocSaPool', LS[0]['pooled'], '%.2f'); mac('CkLocSaEl', LS[0]['elastic_sd'], '%.2f'); mac('CkLocSaA', LS[0]['at'][0]['sd'], '%.2f'); mac('CkLocSaB', LS[0]['at'][1]['sd'], '%.2f'); mac('CkLocSaMuTwo', LS[0]['mu2_sd'], '%.2f')
mac('CkLocJPool', LJ[0]['pooled'], '%.2f'); mac('CkLocJEl', LJ[0]['elastic_sd'], '%.2f'); mac('CkLocJA', LJ[0]['at'][0]['sd'], '%.2f'); mac('CkLocJB', LJ[0]['at'][1]['sd'], '%.2f')
mac('CkLocJPfaPool', LJ[1]['pooled'], '%.2f'); mac('CkLocJPfaA', LJ[1]['at'][0]['sd'], '%.2f'); mac('CkLocJPfaB', LJ[1]['at'][1]['sd'], '%.2f')
mac('CkLocJPfaMeanA', LJ[1]['at'][0]['mean'], '%+.2f'); mac('CkLocJPfaMeanB', LJ[1]['at'][1]['mean'], '%+.2f'); mac('CkLocSaPfaMeanA', LS[1]['at'][0]['mean'], '%+.2f'); mac('CkLocSaPfaMeanB', LS[1]['at'][1]['mean'], '%+.2f')
mac('CkLocJVePool', LJ[2]['pooled'], '%.2f'); mac('CkLocJVeA', LJ[2]['at'][0]['sd'], '%.2f'); mac('CkLocJVeB', LJ[2]['at'][1]['sd'], '%.2f')
mac('CkLocNMin', commas(min(a_['n'] for r_ in LS + LJ for a_ in r_['at']))); mac('CkLocNMax', commas(max(a_['n'] for r_ in LS + LJ for a_ in r_['at'])))

# ================================================================ demand-hazard test
ne = [e for row in HZ['neff']['exceed'] for e in row]
for k, sfx in enumerate(DS):
    for j, rp in enumerate('AB'): mac('CkBoot%s%s' % (sfx, rp), HZ['neff']['boot_sd'][k][j], '%.2f'); mac('CkNeff%s%s' % (sfx, rp), commas(HZ['neff']['exceed'][k][j]['neff'])); mac('CkNexc%s%s' % (sfx, rp), commas(HZ['neff']['exceed'][k][j]['n']))
mac('CkNeffMin', commas(min(e['neff'] for e in ne))); mac('CkNeffMax', commas(max(e['neff'] for e in ne))); mac('CkNexcMin', commas(min(e['n'] for e in ne))); mac('CkNexcMax', commas(max(e['n'] for e in ne)))
for run, nm in (('strong_100', 'Str'), ('uniform_100', 'Uni')):
    sh = {m: v['share_offset'] for m, v in HZ['split'][run].items()}; assert len(sh) == 9
    mac('CkOff%sLo' % nm, 100 * min(sh.values()), '%.0f'); mac('CkOff%sHi' % nm, 100 * max(sh.values()), '%.0f')
    for m, mn in (('Sa(T1)', 'Sa'), ('joint4', 'JB'), ('vec2', 'Vec'), ('opt4', 'Opt')): mac('CkOff%s%s' % (nm, mn), 100 * sh[m], '%.0f')
    assert abs(HZ['split'][run]['joint4']['rmse'] - R0['risk']['runs'][run]['joint4']['rmse']) < 1e-12
FS, FU = HZ['form']['strong'], HZ['form']['uniform']
ROWS = [('Sa(T1)', '$S_a(T_1)$', 'free'), ('PGA', 'PGA', 'free'), ('PGV', 'PGV', 'free'), ('CAV', 'CAV', 'free'), ('Sa_avg', '$S_{a,\\mathrm{avg}}$', 'free'), ('joint2', 'Joint scalar, two IMs', 'free'),
        ('joint4', 'Joint scalar, four IMs', 'free'), ('vec2', 'Two-component vector, four IMs', 'free'), ('opt4', 'Four IMs together', 'free'),
        ('opt4', 'Per-demand composite as a scalar', 'free_scalar'), ('opt4_mu2', 'Per-demand composite of the records with $\\mu>2$, as a scalar', 'free')]
def frow(F, m, lbl, key):
    ll = flat(F[m]['loglin']); ff = flat(F[m][key])
    return ' %s & ' % lbl + ' & '.join('%.2f / %.2f' % (a, b) for a, b in zip(ll, ff)) + ' & %.2f / %.2f \\\\\n' % (F[m]['rmse_loglin'], F[m]['rmse_' + key])
body = ('\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{PSDR} & \\multicolumn{2}{c}{PFA} & \\multicolumn{2}{c}{$V_E$} & \\\\\n'
        '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\nIntensity measure & 475 & 2475 & 475 & 2475 & 475 & 2475 & RMSE of $\\ln$ ratio \\\\\n\\midrule\n')
for F, ttl in ((FS, 'Fitted to the strong-motion subset (%s records)' % commas(FS['_npool'])), (FU, 'Fitted to the whole suite (%s records)' % commas(FU['_npool']))):
    body += '\\multicolumn{8}{@{}l}{\\emph{%s}} \\\\\n' % ttl + ''.join(frow(F, *r_) for r_ in ROWS) + ('\\addlinespace\n' if F is FS else '')
w('tab_formfree.tex', body + '\\bottomrule\n\\end{tabular}')
both = lambda m, key, ks: [x for F in (FS, FU) for k in ks for x in F[m][key][k]]
def mm_(name, vals, fmt='%.2f'): mac(name + 'Min', min(vals), fmt); mac(name + 'Max', max(vals), fmt)
mm_('CkFreeFour', both('opt4', 'free', (0, 1, 2))); mm_('CkFreeJBPSDR', both('joint4', 'free', (0,))); mm_('CkFreeJBPFA', both('joint4', 'free', (1,))); mm_('CkFreeJBVE', both('joint4', 'free', (2,)))
mm_('CkLogJBPFA', both('joint4', 'loglin', (1,))); mm_('CkFreeSaPFA', both('Sa(T1)', 'free', (1,))); mm_('CkFreeSaOther', both('Sa(T1)', 'free', (0, 2)))
mm_('CkFreeVecPSDR', both('vec2', 'free', (0,))); mm_('CkFreeVecPFA', both('vec2', 'free', (1,))); mm_('CkFreeVecVE', both('vec2', 'free', (2,)))
mm_('CkFreeScaPFA', both('opt4', 'free_scalar', (1,))); mm_('CkFreeScaPSDR', both('opt4', 'free_scalar', (0,))); mm_('CkFreeMuTwo', both('opt4_mu2', 'free', (0, 1, 2))); mm_('CkFreeMuTwoPFA', both('opt4_mu2', 'free', (1,)))
mm_('CkFreePGAPFA', both('PGA', 'free', (1,))); mac('CkFreePGAPFADev', 100 * max(abs(x - 1) for x in both('PGA', 'free', (1,))), '%.0f')
sc = ['Sa(T1)', 'PGA', 'PGV', 'CAV', 'Sa_avg', 'joint2', 'joint4']                    # the statements of Section R3.4 of the technical report
assert sorted(sc, key=lambda m: FS[m]['rmse_free'])[:2] == ['joint4', 'PGV'] and min(sc, key=lambda m: FU[m]['rmse_free']) == 'CAV'
assert all(F['vec2']['rmse_free'] < min(F[m]['rmse_free'] for m in sc) for F in (FS, FU)) and FS['vec2']['rmse_loglin'] < FS['vec2']['rmse_free']
assert min(both('PGA', 'free', (0, 2))) > 2 and min(both('joint4', 'free', (2,))) > 1 and min(both('Sa(T1)', 'free', (0, 2))) > 1.1 and max(both('joint4', 'free', (1,))) < 1
assert all(FU[m]['rmse_free'] > FU[m]['rmse_loglin'] for m in ('Sa(T1)', 'joint4')) and all(abs(FS[m]['rmse_free'] - FS[m]['rmse_loglin']) < 0.07 for m in ('Sa(T1)', 'joint4'))
pc = lambda v: 100 * (v - 1)
mac('CkFreeVecPFALoPct', pc(min(both('vec2', 'free', (1,)))), '%.0f'); mac('CkFreeVecPFAHiPct', pc(max(both('vec2', 'free', (1,)))), '%.0f')
mac('CkFreeVecVELoPct', pc(min(both('vec2', 'free', (2,)))), '%.0f'); mac('CkFreeVecVEHiPct', pc(max(both('vec2', 'free', (2,)))), '%.0f')
mac('CkFreeScaPFALoPct', -pc(max(both('opt4', 'free_scalar', (1,)))), '%.0f'); mac('CkFreeScaPFAHiPct', -pc(min(both('opt4', 'free_scalar', (1,)))), '%.0f')
mac('CkFreeJBPFALoPct', -pc(max(both('joint4', 'free', (1,)))), '%.0f'); mac('CkFreeJBPFAHiPct', -pc(min(both('joint4', 'free', (1,)))), '%.0f')
mac('CkFreeMuTwoDev', 100 * max(abs(x - 1) for x in both('opt4_mu2', 'free', (0, 1, 2))), '%.0f'); mac('CkFreeFourDev', 100 * max(abs(x - 1) for x in both('opt4', 'free', (0, 1, 2))), '%.0f')
mac('CkFreeSaPFADev', 100 * max(abs(x - 1) for x in both('Sa(T1)', 'free', (1,))), '%.0f'); mac('CkFreeJBPSDRDev', 100 * max(abs(x - 1) for x in both('joint4', 'free', (0,))), '%.0f')
for F, nm in ((FS, 'Str'), (FU, 'Uni')):
    for m, mn in (('Sa(T1)', 'Sa'), ('joint4', 'JB'), ('vec2', 'Vec'), ('opt4', 'Four'), ('PGV', 'PGV'), ('CAV', 'CAV')):
        mac('CkRmseFree%s%s' % (nm, mn), F[m]['rmse_free'], '%.2f'); mac('CkRmseLog%s%s' % (nm, mn), F[m]['rmse_loglin'], '%.2f')
# the log-linear estimates of the four IMs are those of Section R3.4 of the technical report (results.json)
assert abs(FU['opt4']['loglin'][1][1] - R0['pfaform']['all']['ratio'][1]) < 1e-9 and abs(FS['opt4']['loglin'][1][1] - R0['pfaform']['strong']['ratio'][1]) < 1e-9
# check of the index estimate with nearest neighbours (whole suite only: the strong-motion subset does not cover the weaker motions of the population)
kv = FU['vec2']['free_knn']; mac('CkKnnVecPSDR', rng_(kv[0]), '%s'); mac('CkKnnVecPFA', rng_(kv[1]), '%s'); mac('CkKnnVecVE', rng_(kv[2]), '%s')
iv = FU['vec2']['free']; mac('CkIdxVecPSDR', rng_(iv[0]), '%s'); mac('CkIdxVecPFA', rng_(iv[1]), '%s'); mac('CkIdxVecVE', rng_(iv[2]), '%s')
mac('CkKnnFour', rng_(flat(FU['opt4']['free_knn'])), '%s'); mac('CkIdxFour', rng_(flat(FU['opt4']['free'])), '%s')
dj = max(abs(a - b) for a, b in zip(flat(FU['joint4']['free_knn']), flat(FU['joint4']['free']))); assert dj < 0.035, dj; mac('CkKnnScalarDiff', '0.03')
BL = HZ['bilinear']
for lab, nm in (('uniform', 'Uni'), ('strong', 'Str')):
    for m, mn in (('Sa(T1)', 'Sa'), ('joint4', 'JB')): mac('CkBil%s%sLin' % (nm, mn), BL[lab][m + '_lin']['rmse'], '%.2f'); mac('CkBil%s%sBil' % (nm, mn), BL[lab][m + '_bil']['rmse'], '%.2f')

# ================================================================ larger candidate set
E = R['candidates']
def crow(lbl, c, n6):
    wj = c['w_joint']
    return ' %s & ' % lbl + ' & '.join(('%.2f' % wj[i]) if i is not None else '---' for i in n6) + ' & %.3f & %.3f & %.3f & ' % (c['rms_joint'], c['rms_vec2'], c['rms_opt']) + ' & '.join('%.2f' % x for x in c['inflation']) + ' \\\\\n'
body = ('\\begin{tabular}{@{}lcccccccccccc@{}}\n\\toprule\n & \\multicolumn{6}{c}{Exponents of the optimal scalar} & \\multicolumn{3}{c}{RMS dispersion} & \\multicolumn{3}{c}{Inflation of $\\beta^2$} \\\\\n'
        '\\cmidrule(lr){2-7}\\cmidrule(lr){8-10}\\cmidrule(l){11-13}\nCandidates & $S_a(T_1)$ & PGA & PGV & CAV & $S_a(T_2)$ & $S_a(2T_1)$ & Scalar & Vector & Per dem. & PSDR & PFA & $V_E$ \\\\\n\\midrule\n')
for key, ttl in (('simulated', 'Shear building, simulated suite'), ('recorded', 'Shear building, recorded suite'), ('frame', 'Steel frame, recorded components')):
    e = E[key]; body += '\\multicolumn{13}{@{}l}{\\emph{%s}} \\\\\n' % ttl
    body += crow('Four IMs', e['4'], [0, 1, 2, 3, None, None]) + crow('With $S_a(T_2)$', e['5_T2'], [0, 1, 2, 3, 4, None]) + crow('With $S_a(2T_1)$', e['5_2T1'], [0, 1, 2, 3, None, 4]) + crow('With both', e['6'], [0, 1, 2, 3, 4, 5])
    if key != 'frame': body += '\\addlinespace\n'
w('tab_cand.tex', body + '\\bottomrule\n\\end{tabular}')
for key, nm in (('simulated', 'Sim'), ('recorded', 'Rec'), ('frame', 'Fr')):
    e = E[key]; assert abs(e['T2_over_bldT2'] - 1) < 1e-9
    mac('CkCandRed' + nm, 100 * (1 - e['6']['rms_joint'] / e['4']['rms_joint']), '%.1f'); mac('CkCandInf' + nm, e['6']['inflation'][1], '%.2f'); mac('CkCandInfFour' + nm, e['4']['inflation'][1], '%.2f')
    mac('CkCandVec' + nm, 100 * (1 - e['6']['rms_vec2'] / e['6']['rms_joint']), '%.0f'); mac('CkCandVecFour' + nm, 100 * (1 - e['4']['rms_vec2'] / e['4']['rms_joint']), '%.0f')
    mac('CkCandPhiSa' + nm, e['phi6_Sa'], '%.2f'); mac('CkCandPhiINp' + nm, e['phi6_INp'], '%.2f'); mac('CkCandCond' + nm, e['6']['cond'], '%.0f'); mac('CkCandCondFour' + nm, e['4']['cond'], '%.0f')
    mac('CkCandRedSa' + nm, 100 * (1 - e['6']['rms_joint'] / e['6']['rms_Sa']), '%.0f')
mac('CkCandFrWTtwo', E['frame']['6']['w_joint'][4], '%.2f'); mac('CkCandSimWTtwo', E['simulated']['6']['w_joint'][4], '%.2f')
mac('CkCandSuffPFAFour', E['simulated']['4']['suff_joint'][1], '%.3f'); mac('CkCandSuffPFASix', E['simulated']['6']['suff_joint'][1], '%.3f')
o1, o3 = E['oos']['100'], E['oos']['30']
mac('CkCandOosHundred', 100 * (1 - o1['joint6'] / o1['joint4']), '%.1f'); mac('CkCandOosThirty', 100 * (1 - o3['joint6'] / o3['joint4']), '%.1f')
mac('CkCandPbeatHundred', 100 * o1['p_joint6_beats_joint4'], '%.0f'); mac('CkCandPbeatThirty', 100 * o3['p_joint6_beats_joint4'], '%.0f')
mac('CkCandOosJSix', o1['joint6']); mac('CkCandOosJFour', o1['joint4']); mac('CkCandOosVSix', o1['vec2_6']); mac('CkCandOosVFour', o1['vec2_4']); mac('CkCandOosOSix', o1['opt6']); mac('CkCandOosOFour', o1['opt4'])
assert o3['vec2_6'] > o3['vec2_4'] and o3['opt6'] > o3['opt4']                           # with 30 records the vector and the per-demand optima of six candidates are the worse

# ================================================================ weights from the sensitivity of the exceedance rate
W = R['weights']['uniform']; WH = R['weights']['hazard']; n = U['n']; fs = np.sqrt(n / (n - 2.0)); SC = R0['schemes']
body = '\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\nWeights $\\lambda_k$ & $S_a(T_1)$ & PGA & PGV & CAV & $\\beta_{\\mathrm{PSDR}}$ & $\\beta_{\\mathrm{PFA}}$ & $\\beta_{V_E}$ \\\\\n\\midrule\n'
for key, lbl in [('beta2', 'Equal'), ('r2', '$1/\\sigma_k^2$'), ('inflation', '$1/\\beta_{k,\\min}^2$')]:
    body += ' %s & ' % lbl + ' & '.join('%.2f' % v for v in SC[key]['w']) + ' & ' + ' & '.join('%.3f' % v for v in SC[key]['beta']) + ' \\\\\n'
body += ' $1/\\kappa_k^2$ (sensitivity of the exceedance rate) & ' + ' & '.join('%.2f' % v for v in W['risk']['w']) + ' & ' + ' & '.join('%.3f' % (fs * v) for v in W['risk']['beta']) + ' \\\\\n'
w('tab_schemes.tex', body + '\\bottomrule\n\\end{tabular}')
assert max(abs(fs * a - b) for a, b in zip(W['equal']['beta'], SC['beta2']['beta'])) < 1e-9 and max(abs(a - b) for a, b in zip(W['equal']['w'], SC['beta2']['w'])) < 1e-9
assert max(abs(fs * a - b) for a, b in zip(W['r2']['beta'], SC['r2']['beta'])) < 1e-6
for sfx, v in zip(DS, W['lam']): mac('CkWtLam' + sfx, v, '%.2f')
for sfx, v in zip(DS, W['r2']['lam']): mac('CkWtLamRsq' + sfx, v, '%.2f')
for sfx, v in zip(DS, WH['lam']): mac('CkWtLamHaz' + sfx, v, '%.2f')
for nm, v in zip(['Sa', 'PGA', 'PGV', 'CAV'], W['risk']['w']): mac('CkWtW' + nm, v, '%.2f')
for k, sfx in enumerate(DS):
    mac('CkWtB' + sfx, fs * W['risk']['beta'][k]); mac('CkWtBEq' + sfx, fs * W['equal']['beta'][k]); mac('CkWtKap' + sfx, W['equal']['kappa'][k], '%.2f')
    mac('CkWtAmpSa' + sfx, W['Sa']['amp'][k], '%.2f'); mac('CkWtAmpEq' + sfx, W['equal']['amp'][k], '%.2f'); mac('CkWtAmpRisk' + sfx, W['risk']['amp'][k], '%.2f')
assert all(2.9 < W[k_]['k'] < 3.05 for k_ in ('Sa', 'equal', 'risk')); mac('CkWtK', '3'); mac('CkWtSumSa', W['Sa']['sum_log_amp'], '%.2f'); mac('CkWtSumEq', W['equal']['sum_log_amp'], '%.2f'); mac('CkWtSumRisk', W['risk']['sum_log_amp'], '%.2f'); mac('CkWtSumDir', W['direct']['sum_log_amp'], '%.2f')
mac('CkWtLamDiff', max(abs(a - b) for a, b in zip(W['lam'], W['r2']['lam'])), '%.2f')

# ================================================================ collapse intensities against the properties of the recordings
CS = SU['collapse_scale']
CROW = [('Sa(T1)', '$S_a(T_1)$'), ('PGA', 'PGA'), ('PGV', 'PGV'), ('CAV', 'CAV'), ('Sa_avg', '$S_{a,\\mathrm{avg}}$, $0.2T_1$ to $2T_1$'), ('Sa_avgE', '$S_{a,\\mathrm{avg}}$, $0.2T_1$ to $3T_1$'), ('opt4', 'Optimal composite of the four IMs')]
body = ('\\begin{tabular}{@{}lcccccccccccc@{}}\n\\toprule\n & & \\multicolumn{6}{c}{Correlation of the recording means with} & \\multicolumn{4}{c}{Regression on $M$ and $\\ln R_{JB}$} & \\\\\n'
        '\\cmidrule(lr){3-8}\\cmidrule(lr){9-12}\nIntensity measure & $\\beta_c$ & $M$ & $\\ln R_{JB}$ & $\\ln V_{S30}$ & $\\ln D_{5\\text{--}95}$ & $\\ln SF$ & $\\ln IM_{\\mathrm{rec}}$ & Coefficient of $M$ & $R^2$ & $p$ & $\\beta_c$ given $M,R$ & $r$, earthquakes \\\\\n\\midrule\n')
for m, lbl in CROW:
    c = CS[m]; r_ = c['rec']
    body += (' %s & %.3f & ' % (lbl, c['beta']) + ' & '.join('%+.2f' % r_[k]['r'] for k in ('M', 'lnR', 'lnVs30', 'lnD595', 'lnSF', 'lnIMrec'))
             + ' & %+.2f (%+.2f, %+.2f) & %.2f & %s & %.3f & %+.2f \\\\\n' % (c['coef_M'], c['coef_M_boot'][0], c['coef_M_boot'][1], c['r2_MR'], ('%.3f' % c['p_perm_MR']) if c['p_perm_MR'] >= 0.001 else '$<$0.001', c['beta_given_MR'], c['event']['r']))
    if m == 'CAV': body += '\\midrule\n'
w('tab_collsuff.tex', body + '\\bottomrule\n\\end{tabular}')
mac('CkColNperm', commas(CS['Sa(T1)']['n_perm'])); mac('CkColRMVs', CS['_prop_corr']['M_lnVs30'], '%.2f'); assert CS['_prop_corr']['M_lnVs30'] > CS['_r_crit_22']
mac('CkColRcrit', CS['_r_crit_22'], '%.2f'); mac('CkColNrec', '%d' % CS['Sa(T1)']['n_rec']); mac('CkColNev', '%d' % CS['Sa(T1)']['event']['n'])
mac('CkColMmin', CS['_M_range'][0], '%.1f'); mac('CkColMmax', CS['_M_range'][1], '%.1f'); mac('CkColRmin', CS['_R_range'][0], '%.0f'); mac('CkColRmax', CS['_R_range'][1], '%.0f')
for m, nm in (('Sa(T1)', 'Sa'), ('PGA', 'PGA'), ('PGV', 'PGV'), ('CAV', 'CAV'), ('Sa_avg', 'Saavg'), ('Sa_avgE', 'SaavgE'), ('opt4', 'Opt')):
    c = CS[m]; mac('CkColRsq' + nm, 100 * c['r2_MR'], '%.0f'); mac('CkColRM' + nm, c['rec']['M']['r'], '%+.2f'); mac('CkColREv' + nm, c['event']['r'], '%+.2f'); mac('CkColCoefM' + nm, c['coef_M'], '%.2f')
    mac('CkColBgiven' + nm, c['beta_given_MR'], '%.2f'); mac('CkColRDur' + nm, c['rec']['lnD595']['r'], '%+.2f'); mac('CkColRVs' + nm, c['rec']['lnVs30']['r'], '%+.2f'); mac('CkColRSF' + nm, c['rec']['lnSF']['r'], '%+.2f')
    mac('CkColRrec' + nm, c['rec']['lnIMrec']['r'], '%+.2f'); mac('CkColCoefMLo' + nm, c['coef_M_boot'][0], '%.2f'); mac('CkColCoefMHi' + nm, c['coef_M_boot'][1], '%.2f')
eff3 = ('Sa_avg', 'Sa_avgE', 'opt4')
assert max(CS[m]['p_perm_MR'] for m in eff3) < 0.002 and max(CS[m]['event']['p'] for m in eff3) < 0.01 and max(CS[m]['event']['p_no_chichi'] for m in eff3) < 0.01
assert min(CS[m]['coef_M_boot'][0] for m in eff3) > 0 and min(CS[m]['p_perm_MR'] for m in ('Sa(T1)', 'PGA', 'PGV', 'CAV')) > 0.3
mac('CkColPbound', '0.002'); mac('CkColPevBound', '0.01'); mac('CkColPotherMin', np.floor(100 * min(CS[m]['p_perm_MR'] for m in ('Sa(T1)', 'PGA', 'PGV', 'CAV'))) / 100, '%.2f')        # rounded down: printed as a lower bound
mm_('CkColRsqEff', [100 * CS[m]['r2_MR'] for m in eff3], '%.0f'); mm_('CkColREvEff', [CS[m]['event']['r'] for m in eff3]); mm_('CkColREvNoChi', [CS[m]['event']['r_no_chichi'] for m in eff3]); mm_('CkColRMEff', [CS[m]['rec']['M']['r'] for m in eff3])
mm_('CkColRVsEff', [CS[m]['rec']['lnVs30']['r'] for m in eff3]); mm_('CkColRsqOther', [100 * CS[m]['r2_MR'] for m in ('Sa(T1)', 'PGA', 'PGV', 'CAV')], '%.0f')
assert all(abs(CS[m]['rec'][k]['r']) < CS['_r_crit_22'] for m in ('Sa(T1)',) for k in ('M', 'lnR', 'lnVs30', 'lnD595', 'lnSF', 'lnIMrec'))          # S_a(T_1): no correlation significant at the 5% level
assert all(CS[m]['rec']['lnD595']['p'] < 0.05 for m in ('PGA', 'PGV'))

# ================================================================ stiffness of the Rayleigh damping
G = R['damping']; gi, gc = G['initial'], G['committed']; rt = G['ratio']
mac('CkDmpN', commas(G['n'])); mac('CkDmpNYield', commas(rt['yield']['n'])); mac('CkDmpNMuFour', commas(rt['mu4']['n'])); mac('CkDmpNhi', commas(G['pfa_amp']['n_hi']))
for nm, key in (('Yield', 'yield'), ('MuTwo', 'mu2'), ('MuFour', 'mu4')):
    for k, sfx in enumerate(DS): mac('CkDmp%s%s' % (nm, sfx), 100 * (rt[key]['median'][k] - 1), '%.0f'); mac('CkDmp%sHi%s' % (nm, sfx), 100 * (rt[key]['p95'][k] - 1), '%.0f')
assert max(abs(rt['yield']['median'][k] - 1) for k in (1, 2)) < 0.005
assert max(abs(x - 1) for x in rt['elastic']['median'] + rt['elastic']['p05'] + rt['elastic']['p95']) < 1e-9 and max(abs(rt[key]['median'][2] - 1) for key in ('yield', 'mu2', 'mu4')) < 0.005
dw = max(abs(a - b) for a, b in zip(gi['w_joint'], gc['w_joint'])); dws = max(abs(a - b) for k in range(3) for a, b in zip(gi['w_sep'][k], gc['w_sep'][k])); assert max(dw, dws) < 0.01, (dw, dws); mac('CkDmpWbound', '0.01')
mac('CkDmpRedInit', 100 * gi['red_joint'], '%.1f'); mac('CkDmpRedComm', 100 * gc['red_joint'], '%.1f'); mac('CkDmpRmsSaInit', gi['rms_Sa']); mac('CkDmpRmsSaComm', gc['rms_Sa']); mac('CkDmpRmsJInit', gi['rms_joint']); mac('CkDmpRmsJComm', gc['rms_joint'])
mac('CkDmpInfInit', gi['inflation'][1], '%.2f'); mac('CkDmpInfComm', gc['inflation'][1], '%.2f'); mac('CkDmpAmpInit', G['pfa_amp']['initial']['hi'], '%.2f'); mac('CkDmpAmpComm', G['pfa_amp']['committed']['hi'], '%.2f')
mac('CkDmpFormInit', G['pfa_form']['initial']['resid_top'], '%+.2f'); mac('CkDmpFormComm', G['pfa_form']['committed']['resid_top'], '%+.2f'); assert G['cost_initial_exponents'] < 0.001

# ================================================================ write the macros
prev = set()
for f in glob.glob(os.path.join(TD, 'numbers*.tex')):
    if not f.endswith('numbers_checks.tex'): prev |= set(re.findall(r'\\newcommand\{\\(\w+)\}', open(f).read()))
clash = prev & set(MAC); assert not clash, clash
open(os.path.join(TD, 'numbers_checks.tex'), 'w').write('% Auto-generated by paper_tables_checks.py -- do not edit by hand.\n' + '\n'.join('\\newcommand{\\%s}{%s}' % kv for kv in sorted(MAC.items())) + '\n')
print('wrote', len(MAC), 'macros and 9 tables to', TD)
