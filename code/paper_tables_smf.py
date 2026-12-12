"""Macros (numbers_smf.tex) and table bodies for the second structure (4-story steel moment frame), from results_smf.json and
smf4_collapse_frame/results/port_checks.json. Run after paper_tables.py and paper_tables_rec.py.
Usage: python paper_tables_smf.py resultsdir texdir"""
import sys, os, json, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RD, TD = sys.argv[1], sys.argv[2]
R = json.load(open(os.path.join(RD, 'results_smf.json')))
PC = json.load(open(os.path.join(HERE, 'smf4_collapse_frame', 'results', 'port_checks.json')))
MAC = {}
def mac(name, val, fmt='%.3f'):
    assert name.isalpha() and name.startswith('Fx') and name not in MAC, name
    MAC[name] = (fmt % val) if not isinstance(val, str) else val
    if re.fullmatch(r'-0\.0*', MAC[name]): MAC[name] = MAC[name][1:]          # no negative zero
def commas(n): return '{:,}'.format(int(n)).replace(',', '{,}')
def w(name, body):
    body = re.sub(r'(?<![\w$\\{^.-])-(\d)', r'$-$\1', body)      # typeset negative numbers with a minus sign
    open(os.path.join(TD, name), 'w').write(body + '\n')
pct = lambda v: 100.0 * v
rmsf = lambda b: float(np.sqrt(np.mean(np.square(b))))
KIP, INCH, KMASS = 4.4482216, 0.0254, 175.126835                  # kN per kip, m per inch, tonnes per kip s^2/in
S = R['suite']; A = R['frame']; B = R['boot']['stats']; T = R['transfer']; E = R['oos_event']; U = R['subsets']; C = R['collapse']; CB = C['boot']['stats']; BO = R['both']
c2, c4 = A['case2'], A['case4']; SG = A['singles']; NM = A['named']; EX = A['existing']; rmsB = c4['joint']['rms']
assert BO['n_starts_agree'], 'the minimisations of the four-criterion objective from different starts do not agree'

# ------------------------------------------------------------------ the model and its port (smf4_collapse_frame/results/port_checks.json)
m = PC['models']['smf4b_model']; pub = PC['published']; po = m['pushover']
for nm, k in [('One', 0), ('Two', 1), ('Three', 2), ('Four', 3)]: mac('FxT' + nm, m['T'][k], '%.2f'); mac('FxTp' + nm, m['T'][k], '%.3f')
mac('FxTgrav', m['T_after_gravity'][0], '%.2f'); mac('FxMass', commas(round(m['mass'] * KMASS))); mac('FxMassKip', m['mass'], '%.3f'); mac('FxWeight', commas(round(m['weight_mass'] * KIP)))
mac('FxWeightKip', commas(round(m['weight_mass']))); mac('FxGravKip', '%.2f' % m['gravity_load']); mac('FxGrav', commas(round(m['gravity_load'] * KIP)))
mac('FxVmaxW', po['V_max_W'], '%.3f'); mac('FxVmax', commas(round(po['V_max'] * KIP))); mac('FxVmaxKip', po['V_max'], '%.0f'); mac('FxRoofPeak', pct(po['roof_at_peak']), '%.1f')
mac('FxRoofEighty', pct(po['roof_at_80']), '%.1f'); mac('FxRoofZero', pct(po['roof_at_zero']), '%.1f')
mac('FxOverLo', po['overstrength_W_gravity'], '%.2f'); mac('FxOverHi', po['overstrength_W_mass'], '%.2f')
mac('FxModeErr', '%.0e' % max(abs(a - b) for a, b in zip(m['mode1'], m['file_load_vector']))); assert max(abs(a - b) for a, b in zip(m['mode1'], m['file_load_vector'])) < 6e-6
mac('FxNnodes', '%d' % m['n_nodes']); mac('FxNhinges', '%d' % m['counts']['Spring_IMK']); mac('FxNpz', '%d' % m['counts']['Spring_PZ'])
mac('FxNframeEle', '%d' % (m['counts']['element ModElasticBeam2d'] + m['counts']['element elasticBeamColumn'] + m['counts']['element truss']))
mI = PC['models']['smf4b_I10_model']; mC = PC['models']['smf4cg_model']; mCI = PC['models']['smf4cg_I10_model']; mK = PC['models']['smf4b_col2_model']
mac('FxTIone', mI['T'][0], '%.2f'); mac('FxTCG', mC['T'][0], '%.2f'); mac('FxTCGIone', mCI['T'][0], '%.2f')
mac('FxTdiffB', pct(mI['T'][0] / pub['T1']['B'] - 1), '%.1f'); mac('FxTdiffCG', pct(mC['T'][0] / pub['T1']['CG'] - 1), '%.1f'); mac('FxTdiffBG', pct(mCI['T'][0] / pub['T1']['BG'] - 1), '%.1f')
mac('FxColVmaxW', mK['pushover']['V_max_W'], '%.3f'); mac('FxColRoofPeak', pct(mK['pushover']['roof_at_peak']), '%.1f'); mac('FxColRoofZero', pct(mK['pushover']['roof_at_zero']), '%.1f')
mac('FxCGVmaxW', mC['pushover']['V_max_W'], '%.3f'); mac('FxCGOverLo', mC['pushover']['overstrength_W_gravity'], '%.2f'); mac('FxCGOverHi', mC['pushover']['overstrength_W_mass'], '%.2f')
# The analysis sequence of the distributed file and the gravity loading (smf4_collapse_frame/results/gravity_sequence.json):
# 'once' is the loading of every analysis of the paper, 'twice' is what the sequence of commands of the file gives.
GS = json.load(open(os.path.join(HERE, 'smf4_collapse_frame', 'results', 'gravity_sequence.json')))['sequences']; g1, g2 = GS['once'], GS['twice']
assert abs(g1['sum_vertical_reactions_kip'] - m['gravity_load']) < 1e-6 * m['gravity_load'] and g1['pseudo_time_before_gravity'] == 0.0 and g2['pseudo_time_before_gravity'] == 1.0
assert abs(g1['pushover']['V_max_kip'] - po['V_max']) < 0.05 and abs(g1['T_after_gravity'][0] - m['T_after_gravity'][0]) < 1e-9 and g1['record']['status'] == g2['record']['status'] == 'ok'
for a_, b_, fmt in [(g1['pushover']['V_max_W'], po['V_max_W'], '%.3f'), (100 * g1['pushover']['roof_at_peak'], pct(po['roof_at_peak']), '%.1f'),
                    (100 * g1['pushover']['roof_at_80'], pct(po['roof_at_80']), '%.1f'), (100 * g1['pushover']['roof_at_zero'], pct(po['roof_at_zero']), '%.1f')]:
    assert fmt % a_ == fmt % b_, (a_, b_)                             # the run with the loads applied once is the pushover of the paper
mac('FxGravTwiceKip', commas(round(g2['sum_vertical_reactions_kip']))); mac('FxGravTwice', commas(round(g2['sum_vertical_reactions_kip'] * KIP))); mac('FxGravOnceKip', commas(round(g1['sum_vertical_reactions_kip'])))
mac('FxGravRatio', g2['sum_vertical_reactions_kip'] / g1['sum_vertical_reactions_kip'], '%.2f'); mac('FxTgravTwice', g2['T_after_gravity'][0], '%.2f')
mac('FxTwiceVmaxW', g2['pushover']['V_max_W'], '%.3f'); mac('FxTwiceVmaxDrop', pct(1 - g2['pushover']['V_max_kip'] / g1['pushover']['V_max_kip']), '%.0f')
mac('FxTwiceRoofPeak', pct(g2['pushover']['roof_at_peak']), '%.1f'); mac('FxTwiceRoofEighty', pct(g2['pushover']['roof_at_80']), '%.1f'); mac('FxTwiceRoofZero', pct(g2['pushover']['roof_at_zero']), '%.1f')
mac('FxSeqPkOnce', pct(max(g1['record']['peak_story_drift'])), '%.1f'); mac('FxSeqPkTwice', pct(max(g2['record']['peak_story_drift'])), '%.1f')
mac('FxSeqResOnce', pct(max(g1['record']['residual_story_drift'])), '%.1f'); mac('FxSeqResTwice', pct(max(g2['record']['residual_story_drift'])), '%.1f')
# What the gravity loads written in the file are. They are reproduced by 1.05 times the weight of each floor's mass plus 0.25 times
# a live load of 50 psf on the floors and 20 psf on the roof over half of the plan (140 ft by 100 ft), i.e. by the combination 1.05 D + 0.25 L
# of FEMA P695 (Section 6.1, Equation 6-1). The file does not state the live loads or the area: they are the assumptions of this check, and
# the macros report how closely they reproduce the loads of the file (floor_gravity of port_checks.json, written by port_summary.py).
PSF, FT2 = 0.04788026, 0.09290304                                     # kPa per psf, m^2 per ft^2
AREA, LIVE = 0.5 * 140.0 * 100.0, [50.0, 50.0, 50.0, 20.0]            # ft^2; psf at floors 2, 3, 4 and at the roof
fgrav = m['floor_gravity']; fpred = [1.05 * fm_ * m['g'] + 0.25 * L_ * AREA / 1000.0 for fm_, L_ in zip(m['floor_mass'], LIVE)]
fdiff = [abs(a_ - b_) for a_, b_ in zip(fpred, fgrav)]
assert abs(sum(fgrav) - m['gravity_load']) < 1e-9 * m['gravity_load'] and abs(sum(m['floor_mass']) - m['mass']) < 1e-9 * m['mass'] and abs(m['mass'] * m['g'] - m['weight_mass']) < 1e-9 * m['weight_mass']
assert fdiff.index(max(fdiff)) == 0 and max(fdiff[1:]) < 0.1 and abs(sum(fpred) - sum(fgrav)) < 0.0025 * sum(fgrav)     # floors 3, 4 and roof within 0.1 kip; the sum within 0.25%
mac('FxGravOverW', m['gravity_load'] / m['weight_mass'], '%.2f'); mac('FxGravTwiceOverW', g2['sum_vertical_reactions_kip'] / m['weight_mass'], '%.2f')
mac('FxGravFitPct', pct(abs(sum(fpred) - sum(fgrav)) / sum(fgrav)), '%.1f'); mac('FxGravFitMax', max(fdiff) * KIP, '%.0f'); mac('FxGravFitRest', max(fdiff[1:]) * KIP, '%.1f')
mac('FxLiveFloor', LIVE[0] * PSF, '%.1f'); mac('FxLiveRoof', LIVE[3] * PSF, '%.2f'); mac('FxTribArea', AREA * FT2, '%.0f')
# ---- Checks against runs of the original files in Tcl and against published values.
# (a) Runs of the original Tcl files in OpenSees 3.8.0 (Tcl) by O. F. Nemutlu on 2026-11-25, compared with the port by
#     smf4_collapse_frame/tcl_check/verify_tcl_runs.py (stored: tcl_check/verify_tcl_runs.json).
# (b) Values published for the bare four-story frame: Elkady and Lignos (2014), Tables III and IV; Elkady and Lignos (2015), Tables III and IV
#     (read in the papers on 2026-11-26): T1 = 1.51 s, overstrength 2.00 in the 2014 paper and 1.75 in the 2015 paper, median collapse
#     intensity 1.03 g with a record-to-record dispersion of 0.45 in terms of Sa(1.51 s, 5%).
# (c) The paper's collapse intensities at the published period (results/cap_at_published_period.json, from cap_at_published_period.py) and
#     the collapse search with the gravity sequence of the file (results/ida_gravity_twice.json, from ida_gravity_twice.py).
FD = os.path.join(HERE, 'smf4_collapse_frame')
TC = json.load(open(os.path.join(FD, 'tcl_check', 'verify_tcl_runs.json')))
def kipc(v): return '{:,.2f}'.format(v).replace(',', '{,}')
assert TC['periods_tcl'] == TC['periods_ref'] == [round(v, 3) for v in m['T'][:4]], (TC['periods_tcl'], m['T'][:4])
for mode_ in ('PO', 'EQ'):
    assert abs(TC[mode_ + '_as_distributed_gravity_ratio'] - 2.0) < 1e-5 and abs(TC[mode_ + '_gravity_once_gravity_ratio'] - 1.0) < 1e-5
    assert TC[mode_ + '_as_distributed_pseudo_time'] == [1.0, 1.1, 2.0] and TC[mode_ + '_gravity_once_pseudo_time'][1:] == [0.1, 1.0]
    for seq_ in ('as_distributed', 'gravity_once'): assert abs(TC['%s_%s_gravity_kip' % (mode_, seq_)] - TC['%s_%s_gravity_ref_kip' % (mode_, seq_)]) < 0.005
tpo = max(TC['PO_as_distributed']['maxdiff_pct_peak'], TC['PO_gravity_once']['maxdiff_pct_peak'])
teq = max(TC['EQ_%s' % s_]['story%d' % k_]['maxdiff_pct_peak'] for s_ in ('as_distributed', 'gravity_once') for k_ in range(1, 5))
assert tpo < 0.005 and teq < 0.001, (tpo, teq)                       # the text says: within 0.005% and 0.001%; stop if the agreement is lost
for s_ in ('as_distributed', 'gravity_once'):
    assert abs(TC['PO_' + s_]['peak_tcl'] - TC['PO_' + s_]['peak_ref']) < 0.01 and all(abs(TC['EQ_' + s_]['story%d' % k_]['peak_tcl'] - TC['EQ_' + s_]['story%d' % k_]['peak_ref']) < 5e-5 for k_ in range(1, 5))
mac('FxTclGravTwiceKip', kipc(TC['PO_as_distributed_gravity_kip'])); mac('FxTclGravOnceKip', kipc(TC['PO_gravity_once_gravity_kip']))
mac('FxTclPoTol', '0.005'); mac('FxTclEqTol', '0.001')
PUBJ = dict(T1=1.51, T1C=1.37, over2014=2.00, over2015=1.75, cap=1.03, beta=0.45)
assert PUBJ['T1'] == pub['T1']['B'] and PUBJ['T1C'] == pub['T1']['C'] and PUBJ['over2015'] == pub['overstrength']['B']      # journal papers and conference paper agree
mac('FxPubTone', PUBJ['T1'], '%.2f'); mac('FxPubToneC', PUBJ['T1C'], '%.2f'); mac('FxPubCap', PUBJ['cap'], '%.2f'); mac('FxPubCapBeta', PUBJ['beta'], '%.2f')
mac('FxPubOverA', PUBJ['over2014'], '%.2f'); mac('FxPubOverB', PUBJ['over2015'], '%.2f')
CP = json.load(open(os.path.join(FD, 'results', 'cap_at_published_period.json')))
assert CP['T_pub'] == PUBJ['T1'] and abs(CP['T1'] - m['T'][0]) < 1e-9 and len(CP['files']) == 44
capP = np.array(CP['cap_Tpub']); capO = np.array(CP['cap_T1'])
assert all(abs(q['cap'] - c_) < 1e-9 for q, c_ in zip(C['records'], capO)) and [q['file'] for q in C['records']] == CP['files']   # the paper's collapse intensities
mac('FxCapPubMed', float(np.median(capP)), '%.2f'); mac('FxCapPubGeo', float(np.exp(np.mean(np.log(capP)))), '%.2f'); mac('FxCapPubBeta', float(np.std(np.log(capP), ddof=1)), '%.2f')
mac('FxCapOwnMed', float(np.median(capO)), '%.2f'); mac('FxCapPubDiff', pct(1 - float(np.median(capP)) / PUBJ['cap']), '%.0f')
TW = json.load(open(os.path.join(FD, 'results', 'ida_gravity_twice.json')))
assert sorted(TW) == sorted(CP['files']) and all(v['c2'] for v in TW.values()), 'the search with the loads applied twice is incomplete'
rat = np.array([TW[f_]['c2'] / TW[f_]['c1'] for f_ in CP['files']])
assert all(abs(TW[f_]['c1'] - c_) < 1e-9 * c_ for f_, c_ in zip(CP['files'], capO))                    # the same starting results
assert all(abs(v['reactions_twice'] / v['reactions_once'] - 2.0) < 1e-6 for v in TW.values())
assert all(v['hi2'] / v['lo2'] <= 1.0601 for v in TW.values())
nrun = [x_ for v in TW.values() for x_ in v['runs'] if x_['seq'] == 'twice']
assert all(x_['status'] in ('ok', 'collapse') for x_ in nrun), 'a run of the search ended otherwise than by survival or by the drift rule'
capT = capP * rat
mac('FxTwRatioMed', float(np.median(rat)), '%.2f'); mac('FxTwRatioMin', float(rat.min()), '%.2f'); mac('FxTwRatioMax', float(rat.max()), '%.2f')
mac('FxCapPubTwice', float(np.median(capT)), '%.2f'); mac('FxCapPubTwiceBeta', float(np.std(np.log(capT), ddof=1)), '%.2f')
mac('FxCapPubTwiceDiff', pct(PUBJ['cap'] / float(np.median(capT)) - 1), '%.0f'); mac('FxTwRuns', '%d' % len(nrun)); mac('FxTwBracket', '6')
mac('FxTwFallbacks', '%d' % sum(1 for x_ in nrun if x_['status'] == 'ok' and x_['fallbacks'] > 0))
# Table (SI): checks of the port
def chk(q, a, b, c): return ' %s & %s & %s & %s \\\\\n' % (q, a, b, c)
body = '\\begin{tabular}{@{}p{0.34\\textwidth}p{0.2\\textwidth}p{0.24\\textwidth}p{0.14\\textwidth}@{}}\n\\toprule\nQuantity & Port & Reference & Difference \\\\\n\\midrule\n'
body += '\\multicolumn{4}{@{}l}{\\emph{Against the distributed file \\texttt{SMF4B.tcl}}} \\\\\n'
body += chk('Commands that create nodes; frame elements; hinge springs; panel-zone springs', '%d; %d; %d; %d' % (m['counts']['node'], int(MAC['FxNframeEle']), m['counts']['Spring_IMK'], m['counts']['Spring_PZ']), 'same numbers of commands', 'none')
body += chk('Mass (kip\\,s$^2$/in)', '%.4f' % m['mass'], '7.265 (printed by the file)', 'none')
body += chk('Gravity load (kip); sum of vertical reactions', '%.2f; %.2f' % (m['gravity_load'], m['reactions_sum']), '3236.450 (printed by the file)', 'none')
body += chk('First mode at the four floors, mass-normalized, before gravity', ', '.join('%.5f' % v for v in m['mode1']), ', '.join('%.5f' % v for v in m['file_load_vector']) + ' (lateral load vector stored in the file)', 'none to five digits')
body += '\\addlinespace\n\\multicolumn{4}{@{}l}{\\emph{Against runs of \\texttt{SMF4B.tcl} in OpenSees 3.8.0 (Tcl), given in the column Reference}} \\\\\n'
body += chk('Periods of modes 1 to 4 before gravity (s)', ', '.join('%.3f' % v for v in m['T'][:4]), ', '.join('%.3f' % v for v in TC['periods_tcl']), 'none to the digits the file prints')
body += chk('Sum of vertical reactions after the gravity steps, file as distributed (kip)', kipc(TC['PO_as_distributed_gravity_ref_kip']), kipc(TC['PO_as_distributed_gravity_kip']) + '; pseudo-time 1.1 to 2.0', 'none')
body += chk('The same with \\texttt{loadConst -time 0.0} after the static step', kipc(TC['PO_gravity_once_gravity_ref_kip']), kipc(TC['PO_gravity_once_gravity_kip']) + '; pseudo-time 0.1 to 1.0', 'none')
body += chk('Pushover, peak base shear (kip): file as distributed; loads applied once', '%.2f; %.2f' % (TC['PO_as_distributed']['peak_ref'], TC['PO_gravity_once']['peak_ref']), '%.2f; %.2f' % (TC['PO_as_distributed']['peak_tcl'], TC['PO_gravity_once']['peak_tcl']), '%.3f\\%% of the peak at most along the curve' % tpo)
for s_, lbl_ in (('as_distributed', 'Record \\texttt{NR94cnp}, unscaled, file as distributed: peak drift ratio of stories 1 to 4 (\\%)'), ('gravity_once', 'The same with the loads applied once')):
    body += chk(lbl_, ', '.join('%.2f' % TC['EQ_' + s_]['story%d' % k_]['peak_ref'] for k_ in range(1, 5)), ', '.join('%.2f' % TC['EQ_' + s_]['story%d' % k_]['peak_tcl'] for k_ in range(1, 5)),
                '%.4f\\%% of the peak at most over time' % max(TC['EQ_' + s_]['story%d' % k_]['maxdiff_pct_peak'] for k_ in range(1, 5)))
body += '\\addlinespace\n\\multicolumn{4}{@{}l}{\\emph{Against the values published for the four-story building \\citep{ElkadyLignos2014,ElkadyLignos2015,ElkadyLignos2015STESSA}}} \\\\\n'
body += chk('$T_1$ (s), file as distributed', '%.3f' % m['T'][0], '%.2f (bare), %.2f (composite beams)' % (pub['T1']['B'], pub['T1']['C']), 'in between')
body += chk('$T_1$ (s), beam stiffness factor 1.0', '%.3f' % mI['T'][0], '%.2f (bare)' % pub['T1']['B'], '%+.1f\\%%' % pct(mI['T'][0] / pub['T1']['B'] - 1))
body += chk('$T_1$ (s), file \\texttt{SMF4CG.tcl} with factor 1.0', '%.3f' % mCI['T'][0], '%.2f (bare with gravity framing)' % pub['T1']['BG'], '%+.1f\\%%' % pct(mCI['T'][0] / pub['T1']['BG'] - 1))
body += chk('$T_1$ (s), file \\texttt{SMF4CG.tcl} as distributed', '%.3f' % mC['T'][0], '%.2f (composite with gravity framing)' % pub['T1']['CG'], '%+.1f\\%%' % pct(mC['T'][0] / pub['T1']['CG'] - 1))
body += chk('Static overstrength, file as distributed', '%.2f--%.2f' % (po['overstrength_W_gravity'], po['overstrength_W_mass']), '%.2f (bare; %.2f in the 2014 paper)' % (pub['overstrength']['B'], PUBJ['over2014']), 'range contains the first')
body += chk('Static overstrength, \\texttt{SMF4CG.tcl} as distributed', '%.2f--%.2f' % (mC['pushover']['overstrength_W_gravity'], mC['pushover']['overstrength_W_mass']), '%.2f (composite with gravity framing)' % pub['overstrength']['CG'], 'range contains it')
body += chk('Collapse intensity of the 44 far-field components in terms of $S_a(%.2f\\,\\mathrm{s})$: median (g); dispersion' % PUBJ['T1'], '%s; %s' % (MAC['FxCapPubMed'], MAC['FxCapPubBeta']), '%.2f; %.2f (bare)' % (PUBJ['cap'], PUBJ['beta']), '$-$%s\\%% in the median' % MAC['FxCapPubDiff'])
assert po['overstrength_W_gravity'] < pub['overstrength']['B'] < po['overstrength_W_mass'] and mC['pushover']['overstrength_W_gravity'] < pub['overstrength']['CG'] < mC['pushover']['overstrength_W_mass']
w('tab_frameport.tex', body + '\\bottomrule\n\\end{tabular}')
# Table (SI): hinge properties as passed to the material
sec = {21.1: 'W21$\\times$57', 21.2: 'W21$\\times$73', 23.7: 'W24$\\times$62', 24.5: 'W24$\\times$103'}
def rng2(v, f): return (f % v[0]) if abs(v[1] - v[0]) < 0.5 * 10 ** (-int(f[-2])) else (f % v[0] + '--' + f % v[1])
def hrow(h, lbl): return ' %s & %s & %d & %s & %s & %s & %s & %s & %s & %s \\\\\n' % (lbl, sec[h['d']], h['n'], commas(round(h['My'][0] * KIP * INCH)), rng2(h['McMy'], '%.2f'), rng2(h['theta_p'], '%.3f'),
                                                                               rng2(h['theta_pc'], '%.2f'), rng2(h['theta_u'], '%.2f'), rng2(h['res'], '%.2f'), rng2(h['Lambda'], '%.2f'))
body = '\\begin{tabular}{@{}llcccccccc@{}}\n\\toprule\nMember & Section & Springs & $M_y$ (kN\\,m) & $M_c/M_y$ & $\\theta_p$ & $\\theta_{pc}$ & $\\theta_u$ & Residual & $\\Lambda$ \\\\\n\\midrule\n'
for h in m['hinges']: body += hrow(h, {'beam': ('Beams, floor %s and roof' % h['where'][0]) if h['where'][-1] == 5 else ('Beams, floors %s' % ' and '.join(str(x) for x in h['where'])), 'column': 'Columns, stories %s' % '--'.join(str(x) for x in (h['where'][0], h['where'][-1]))}[h['kind']])
body += '\\addlinespace\n\\multicolumn{10}{@{}l}{\\emph{Variant with the column relations for the column springs (not used for the results)}} \\\\\n'
for h in mK['hinges']:
    if h['kind'] == 'column': body += hrow(h, 'Columns, stories %s' % '--'.join(str(x) for x in (h['where'][0], h['where'][-1])))
w('tab_framehinges.tex', body + '\\bottomrule\n\\end{tabular}')

# ------------------------------------------------------------------ recorded-motion cloud on the frame
mac('FxNqual', commas(S['n_qualify'])); mac('FxNcompQual', commas(S['n_components_qualifying'])); mac('FxNsample', commas(S['n_sample'])); mac('FxNrun', commas(S['n_run'])); mac('FxN', commas(S['N']))
mac('FxNcollapse', '%d' % S['n_collapse']); mac('FxNnonconv', '%d' % S['n_nonconv']); mac('FxNexcl', '%d' % (S['n_run'] - S['N'])); mac('FxNeq', '%d' % S['n_events'])
mac('FxChiShare', pct(S['n_chichi'] / S['N']), '%.0f'); mac('FxNchiEq', '%d' % S['n_chichi_events']); mac('FxFlowMax', S['flow_max'], '%.2f')
mac('FxPSDRmed', S['psdr_pct'][0], '%.2f'); mac('FxPSDRnf', S['psdr_pct'][1], '%.2f'); mac('FxPSDRnn', S['psdr_pct'][2], '%.1f'); mac('FxPSDRmax', S['psdr_pct'][3], '%.1f')
mac('FxFracOne', pct(S['frac_1pct']), '%.0f'); mac('FxFracTwo', pct(S['frac_2pct']), '%.0f'); mac('FxNgtFour', '%d' % S['n_gt4pct'])
mac('FxMmed', S['M_q'][2], '%.1f'); mac('FxRmed', S['R_q'][2], '%.0f'); mac('FxSaMed', S['sa_pct'][1], '%.3f'); mac('FxSaMax', S['sa_pct'][3], '%.2f'); mac('FxPGAmax', S['pga_pct'][3], '%.2f')
mac('FxNfallback', '%d' % S['n_fallback_runs']); mac('FxCloudHours', S['wall_h'], '%.0f')
assert S['n_nonconv'] == 0 and S['n_fallback_runs'] == 0 and S['n_timelimit'] == 0 and S['n_error'] == 0, 'the text of Section R5 of the technical report says that no analysis failed or needed a repeated step'
for nm, j in [('Sa', 0), ('PGA', 1), ('PGV', 2), ('CAV', 3)]:
    mac('FxW' + nm, c4['w_joint'][j], '%.2f'); mac('FxW%sLo' % nm, B['w%d' % j]['p05'], '%.2f'); mac('FxW%sHi' % nm, B['w%d' % j]['p95'], '%.2f'); mac('FxWone' + nm, R['bldg1']['w_joint'][j], '%.2f')
rms_opt = rmsf(c4['beta_min'])
mac('FxRmsSa', SG['Sa(T1)']['rms']); mac('FxRmsJB', rmsB); mac('FxRmsVec', c4['vec2']['rms']); mac('FxRmsOpt', rms_opt); mac('FxRmsJA', c2['joint']['rms'])
for nm, key in [('RedJB', 'red_joint4'), ('RedVec', 'red_vec2'), ('RedOpt', 'red_opt4')]:
    mac('Fx' + nm, pct(B[key]['est']), '%.0f'); mac('Fx%sLo' % nm, pct(B[key]['p05']), '%.0f'); mac('Fx%sHi' % nm, pct(B[key]['p95']), '%.0f')
for key, nm in [('Sa(T1)', 'Sa'), ('PGA', 'PGA'), ('PGV', 'PGV'), ('CAV', 'CAV'), ('Sa_avg', 'Saavg')]:
    mac('FxPhi' + nm, SG[key]['phi'], '%.2f'); mac('FxPhi%sLo' % nm, B['phi_' + key]['p05'], '%.2f'); mac('FxPhi%sHi' % nm, B['phi_' + key]['p95'], '%.2f')
for key, nm in [('Cordova', 'Cord'), ('INp', 'INp'), ('Fajfar', 'Faj')]:
    mac('FxPhi' + nm, NM[key]['phi'], '%.2f'); mac('FxOwn' + nm, NM[key]['phi_own'], '%.2f'); mac('FxPhi%sLo' % nm, B['phi_' + key]['p05'], '%.2f'); mac('FxPhi%sHi' % nm, B['phi_' + key]['p95'], '%.2f')
mac('FxOwnSavg', NM['Sa_avg']['phi_own'], '%.2f'); mac('FxPhiCCA', EX['CCA']['phi'], '%.2f'); mac('FxPhiPCA', EX['PCA']['phi'], '%.2f'); mac('FxPhiPLS', EX['PLS']['phi'], '%.2f')
mac('FxPhiVec', c4['vec2']['phi'], '%.2f'); mac('FxPhiOpt', (rms_opt / rmsB) ** 2, '%.2f'); mac('FxBootReps', commas(R['boot']['reps']))
mac('FxPJBbetter', pct(R['boot']['p_joint4_beats_Sa']), '%.0f'); mac('FxPINpBetter', pct(R['boot']['p_INp_beats_Sa']), '%.0f'); mac('FxPSaavgBetter', pct(R['boot']['p_Saavg_beats_Sa']), '%.0f')
for d, k in [('PSDR', 0), ('PFA', 1), ('VE', 2)]:
    mac('FxBetaSa' + d, SG['Sa(T1)']['beta'][k]); mac('FxBetaJB' + d, c4['joint']['beta'][k]); mac('FxBetaMin' + d, c4['beta_min'][k]); mac('FxSuffJB' + d, c4['joint']['suff'][k], '%.2f')
t = T['b1_to_frame']; tr = T['frame_to_b1']
mac('FxTrCost', pct(t['joint4']['phi'] - 1), '%.1f'); mac('FxTrCostLo', pct(B['phi_b1']['p05'] - 1), '%.1f'); mac('FxTrCostHi', pct(B['phi_b1']['p95'] - 1), '%.1f'); mac('FxTrRms', t['joint4']['rms'])
mac('FxTrCostRev', pct(tr['joint4']['phi'] - 1), '%.1f'); mac('FxTrRed', pct(1 - t['joint4']['rms'] / SG['Sa(T1)']['rms']), '%.0f')
er = E['rms']; mac('FxEvSa', er['Sa(T1)']['med']); mac('FxEvJB', er['joint4']['med']); mac('FxEvJBone', er['joint4_b1']['med']); mac('FxEvVec', er['vec2']['med']); mac('FxEvOpt', er['opt4']['med'])
mac('FxEvRed', pct(E['red_j4'][1]), '%.0f'); mac('FxEvRedLo', pct(E['red_j4'][0]), '%.0f'); mac('FxEvRedHi', pct(E['red_j4'][2]), '%.0f'); mac('FxEvReps', '%d' % E['reps'])
mac('FxEvPJB', pct(E['pbeat']['j4_vs_Sa']), '%.0f'); mac('FxEvRedOne', pct(E['red_j4b1'][1]), '%.0f'); mac('FxEvPJBone', pct(E['pbeat']['j4b1_vs_Sa']), '%.0f'); mac('FxEvNmin', '%d' % E['n_min'])
for key, nm in [('noChiChi', 'NoChi'), ('drift_le4', 'LeFour')]:
    u = U[key]; mac('Fx%sN' % nm, commas(u['n'])); mac('Fx%sNeq' % nm, '%d' % u['n_events']); mac('Fx%sRmsSa' % nm, u['singles']['Sa(T1)']['rms']); mac('Fx%sRmsJB' % nm, u['case4']['joint']['rms'])
    mac('Fx%sRed' % nm, pct(1 - u['case4']['joint']['rms'] / u['singles']['Sa(T1)']['rms']), '%.0f'); mac('Fx%sCost' % nm, pct(u['all_weights']['joint4']['phi'] - 1), '%.1f')
assert U['drift_le4']['n'] == S['N'] - S['n_gt4pct']
if 'inelastic' in U and 'elastic' in U:
    mac('FxNinel', commas(U['inelastic']['n'])); mac('FxNel', commas(U['elastic']['n'])); mac('FxWPGVinel', U['inelastic']['case4']['w_joint'][2], '%.2f'); mac('FxWPGVel', U['elastic']['case4']['w_joint'][2], '%.2f')
    mac('FxRedInel', pct(1 - U['inelastic']['case4']['joint']['rms'] / U['inelastic']['singles']['Sa(T1)']['rms']), '%.0f'); mac('FxRedEl', pct(1 - U['elastic']['case4']['joint']['rms'] / U['elastic']['singles']['Sa(T1)']['rms']), '%.0f')

# ------------------------------------------------------------------ collapse (incremental dynamic analysis)
CS = C['singles']; CN = C['named']; CT = C['sets']; CL = C['loo']
mac('FxNida', '%d' % C['n']); mac('FxNidaRec', '%d' % C['n_recordings']); mac('FxNidaRuns', commas(C['n_runs'])); mac('FxIdaFallbacks', '%d' % C['fallbacks']); mac('FxIdaOther', '%d' % C['n_other_status'])
mac('FxIdaBracket', pct(C['bracket_max'] - 1), '%.0f'); mac('FxCapMed', C['median_cap'], '%.2f'); mac('FxCapMin', C['cap_q'][0], '%.2f'); mac('FxCapMax', C['cap_q'][4], '%.2f')
mac('FxScaleMin', C['scale_q'][0], '%.1f'); mac('FxScaleMed', C['scale_q'][1], '%.1f'); mac('FxScaleMax', C['scale_q'][2], '%.1f'); mac('FxIdaHours', C['wall_h'], '%.1f')
for key, nm in [('Sa(T1)', 'Sa'), ('PGA', 'PGA'), ('PGV', 'PGV'), ('CAV', 'CAV'), ('Sa_avg', 'Saavg'), ('Sa(2T1)', 'SaTwo')]:
    mac('FxBc' + nm, CS[key], '%.2f'); mac('FxBc%sLo' % nm, CB['b_' + key]['p05'], '%.2f'); mac('FxBc%sHi' % nm, CB['b_' + key]['p95'], '%.2f'); mac('FxPhic' + nm, C['phi'][key], '%.2f'); mac('FxBcLoo' + nm, CL[key], '%.2f')
for key, nm in [('Cordova', 'Cord'), ('INp', 'INp'), ('Fajfar', 'Faj')]:
    mac('FxBc' + nm, CN[key]['beta'], '%.2f'); mac('FxPhic' + nm, CN[key]['phi'], '%.2f'); mac('FxOwnc' + nm, CN[key]['phi_own'], '%.2f'); mac('FxBcLoo' + nm, CL[key], '%.2f')
for key, nm in [('Cordova', 'Cord'), ('INp', 'INp'), ('Fajfar', 'Faj'), ('Sa_avg', 'Savg')]: mac('FxBcLooFam' + nm, CL['fam_' + key], '%.2f')
mac('FxOwncSavg', CN['Sa_avg']['phi_own'], '%.2f')
for key, nm in [('2', 'Two'), ('4', 'Four'), ('5', 'Five')]:
    mac('FxBcOpt' + nm, CT[key]['beta'], '%.2f'); mac('FxBcOpt%sLoo' % nm, CL['opt' + key], '%.2f'); mac('FxBcOpt%sLo' % nm, CB['b_opt' + key]['p05'], '%.2f'); mac('FxBcOpt%sHi' % nm, CB['b_opt' + key]['p95'], '%.2f')
for nm, j in [('Sa', 0), ('PGA', 1), ('PGV', 2), ('CAV', 3)]: mac('FxWc' + nm, CT['4']['w'][j], '%.2f'); mac('FxWc%sLo' % nm, CB['w%d' % j]['p05'], '%.2f'); mac('FxWc%sHi' % nm, CB['w%d' % j]['p95'], '%.2f')
mac('FxRedC', pct(CB['red4']['est']), '%.0f'); mac('FxRedCLo', pct(CB['red4']['p05']), '%.0f'); mac('FxRedCHi', pct(CB['red4']['p95']), '%.0f')
mac('FxRedCpgv', pct(CB['red4_pgv']['est']), '%.0f'); mac('FxRedCpgvLo', pct(CB['red4_pgv']['p05']), '%.0f'); mac('FxRedCpgvHi', pct(CB['red4_pgv']['p95']), '%.0f')
mac('FxRedCLoo', pct(1 - CL['opt4'] / CL['Sa(T1)']), '%.0f'); mac('FxRedCLooPGV', pct(1 - CL['opt4'] / CL['PGV']), '%.0f')
LP = C['loo_paired']; mac('FxLooPFourCord', pct(LP['opt4_vs_Cordova']), '%.0f'); mac('FxLooPFiveCord', pct(LP['opt5_vs_Cordova']), '%.0f'); mac('FxLooPFourSa', pct(LP['opt4_vs_Sa']), '%.0f')
mac('FxLooPFourPGV', pct(LP['opt4_vs_PGV']), '%.0f'); mac('FxLooPCordSa', pct(LP['Cordova_vs_Sa']), '%.0f'); mac('FxLooPCordPGV', pct(LP['Cordova_vs_PGV']), '%.0f'); mac('FxLooReps', commas(LP['reps'])); mac('FxLooPFamINpCord', pct(LP['famINp_vs_Cordova']), '%.0f')
mac('FxPcPGVbetter', pct(C['boot']['p_pgv_beats_sa']), '%.0f'); mac('FxPcSaavgBetter', pct(C['boot']['p_saavg_beats_sa']), '%.0f'); mac('FxPcSaavgBeatsOpt', pct(C['boot']['p_saavg_beats_opt4']), '%.0f')
mac('FxCollBootReps', commas(C['boot']['reps'])); mac('FxCheckDw', '$10^{-6}$'); assert C['check']['max_dw'] < 1e-6 and abs(C['regression']['resid_sd'] - CT['4']['beta']) < 1e-9
assert max(abs(a - b) for a, b in zip(C['regression']['w_from_regression'], CT['4']['w'])) < 1e-9
mac('FxAltRatio', C['alt10']['median_ratio'], '%.2f'); mac('FxAltMin', C['alt10']['min_ratio'], '%.2f'); mac('FxAltBcSa', C['alt10']['beta_Sa'], '%.3f'); mac('FxBcSaThree', CS['Sa(T1)'], '%.3f')
mac('FxDriftStableMed', C['drift_last_stable_q'][1], '%.1f'); mac('FxDriftStableMax', C['drift_last_stable_q'][2], '%.1f')

# ------------------------------------------------------------------ collapse: average spectral acceleration over 0.2 T1 to 3 T1, and candidate sets that reach 3 T1
XT = C['ext3']; CX = C['setsx']; LPX = C['loo_paired_ext']; UT = XT['usable']; K3 = R['cloud3']; assert K3['sa_check'] < 1e-9
for key, nm in [('Sa_avgE', 'SaavgE'), ('Sa_avgL3', 'SaavgLThree'), ('Sa_avgE2', 'SaavgETwo')]:
    mac('FxBc' + nm, CS[key], '%.2f'); mac('FxBc%sLo' % nm, CB['b_' + key]['p05'], '%.2f'); mac('FxBc%sHi' % nm, CB['b_' + key]['p95'], '%.2f'); mac('FxPhic' + nm, C['phi'][key], '%.2f'); mac('FxBcLoo' + nm, CL[key], '%.2f')
mac('FxSaavgENper', '%d' % XT['n_periods']); mac('FxSaavgEShare', pct(XT['share_beyond_T1']), '%.0f'); mac('FxSaavgLThreeShare', pct(XT['share_beyond_T1_log3']), '%.0f'); mac('FxSaavgShare', pct(XT['share_beyond_T1_log2']), '%.0f')
mac('FxLooPFourSaavgE', pct(LPX['opt4_vs_SavgE']), '%.0f'); mac('FxLooPFiveSaavgE', pct(LPX['opt5_vs_SavgE']), '%.0f'); mac('FxLooPCordSaavgE', pct(LPX['Cordova_vs_SavgE']), '%.0f')
mac('FxLooPXMaxSaavgE', pct(max(LPX['x' + k + '_vs_SavgE'] for k in ('s3', 's5', '4t', '6', 'l3'))), '%.0f'); mac('FxLooPXFourESaavgE', pct(LPX['x4E_vs_SavgE']), '%.0f')
mac('FxPcSaavgEBeatsOpt', pct(C['boot']['p_saavgE_beats_opt4']), '%.0f'); mac('FxPcSaavgEBeatsFive', pct(C['boot']['p_saavgE_beats_opt5']), '%.0f'); mac('FxPcSaavgEBeatsCord', pct(C['boot']['p_saavgE_beats_Cordova']), '%.0f')
XK = ['s3', 's5', '4t', '6', 'l3']                                    # candidate sets with spectral ordinates up to 3 T1
mac('FxBcXMin', min(CX[k]['beta'] for k in XK), '%.2f'); mac('FxBcXMax', max(CX[k]['beta'] for k in XK), '%.2f'); mac('FxBcXLooMin', min(CL['x' + k] for k in XK), '%.2f'); mac('FxBcXLooMax', max(CL['x' + k] for k in XK), '%.2f')
mac('FxBcXFourE', CX['4E']['beta'], '%.2f'); mac('FxBcXFourELoo', CL['x4E'], '%.2f'); mac('FxWcFourESavg', CX['4E']['w'][4], '%.2f'); mac('FxWcFourEOther', max(abs(v) for v in CX['4E']['w'][:4]), '%.2f')
mac('FxBcXEd', CX['Ed']['beta'], '%.2f'); mac('FxBcXEdLoo', CL['xEd'], '%.2f'); mac('FxWcEdDur', CX['Ed']['w'][1], '%.2f'); mac('FxBcXEThree', CX['E3']['beta'], '%.2f'); mac('FxBcXEThreeLoo', CL['xE3'], '%.2f')
mac('FxNidaRecUse', '%d' % XT['n_rec_usable']); mac('FxNidaUse', '%d' % XT['n_comp_usable']); mac('FxNidaRecAbove', '%d' % (C['n_recordings'] - XT['n_rec_usable'])); mac('FxFlowLimThree', XT['flow_limit'], '%.2f')
mac('FxFlowAboveLo', min(XT['flow_above']), '%.2f'); mac('FxFlowAboveHi', max(XT['flow_above']), '%.2f'); mac('FxPerThree', 3 * C['T1'], '%.1f'); mac('FxPerUseMin', 1 / max(XT['flow_above']), '%.1f')
mac('FxBcSaavgEUse', UT['singles']['Sa_avgE'], '%.2f'); mac('FxBcOptFourUse', UT['sets']['4'], '%.2f'); mac('FxBcOptFiveUse', UT['sets']['5'], '%.2f'); mac('FxBcCordUse', UT['Cordova'], '%.2f')
# the same averages as IMs for the three cloud demands of the frame
mac('FxCloudRmsSaavgE', K3['all']['SavgE']['rms']); mac('FxCloudPhiSaavgE', K3['all']['SavgE']['phi'], '%.2f'); mac('FxCloudRmsSaavgLThree', K3['all']['SavgL3']['rms']); mac('FxCloudPhiSaavgLThree', K3['all']['SavgL3']['phi'], '%.2f')
mac('FxCloudRmsSaavg', NM['Sa_avg']['rms']); mac('FxCloudNUse', '%d' % K3['n_usable']); mac('FxCloudRmsSaavgEUse', K3['usable']['SavgE']['rms']); mac('FxCloudRmsSaavgUse', K3['usable']['Savg']['rms'])

# ------------------------------------------------------------------ demand criteria and collapse criterion together
D_, K_, J_ = BO['demand_opt'], BO['collapse_opt'], BO['joint4']
mac('FxPhicDem', D_['phi_c'], '%.2f'); mac('FxBcDem', D_['beta_c'], '%.2f'); mac('FxPhidCol', K_['phi_d'], '%.2f'); mac('FxRmsdCol', K_['rms_d']); mac('FxRedDemCol', pct(1 - K_['rms_d'] / SG['Sa(T1)']['rms']), '%.0f')
mac('FxRmsFourSa', BO['SaT1']['rms4']); mac('FxRmsFourDem', D_['rms4']); mac('FxRmsFourCol', K_['rms4']); mac('FxRmsFourJ', J_['rms4']); mac('FxBcJ', J_['beta_c'], '%.2f'); mac('FxRmsdJ', J_['rms_d'])
mac('FxPhidJ', J_['phi_d'], '%.2f'); mac('FxPhicJ', J_['phi_c'], '%.2f'); mac('FxRedFourJ', pct(1 - J_['rms4'] / BO['SaT1']['rms4']), '%.0f')
for nm, j in [('Sa', 0), ('PGA', 1), ('PGV', 2), ('CAV', 3)]: mac('FxWj' + nm, J_['w'][j], '%.2f')

# ------------------------------------------------------------------ helpers for the tables
# The table that combined the demands and collapse is replaced in the paper by tab_summary.tex (paper_tables_summary.py)
# for the demands and by tab_framecollapse.tex, below, for collapse.
grp = lambda t_, n=8: '\\multicolumn{%d}{@{}l}{\\emph{%s}} \\\\\n' % (n, t_)
b4c = CT['4']['beta']
assert abs(D_['rms_d'] - rmsB) < 2e-4 and abs(D_['phi_d'] - 1) < 1e-9 and abs(K_['phi_c'] - 1) < 1e-9

# ------------------------------------------------------------------ Table (SI): cloud on the frame, with intervals and sufficiency
def iv(key): return '%.2f--%.2f' % (B[key]['p05'], B[key]['p95'])
def prow(lbl, r, ci, own=None, beta=None):
    b = r['beta'] if beta is None else beta; rm = rmsf(b)
    return ' %s & %.3f & %.3f & %.3f & %.3f & %.2f & %s & %s & %.2f & %.2f & %.2f \\\\\n' % (lbl, *b, rm, (rm / rmsB) ** 2, ci, ('%.2f' % own) if own is not None else '---', *r['suff'])
body = ('\\begin{tabular}{@{}lcccccccccc@{}}\n\\toprule\n & \\multicolumn{4}{c}{Dispersion $\\beta$} & \\multicolumn{2}{c}{$\\varphi$} & & \\multicolumn{3}{c}{$R^2$ of residual on $(M,\\ln R_{JB})$} \\\\\n'
        '\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(l){9-11}\nIntensity measure & PSDR & PFA & $V_E$ & RMS & & 5--95\\% & $\\varphi_{\\mathrm{own}}$ & PSDR & PFA & $V_E$ \\\\\n\\midrule\n')
body += grp('Single IMs', 11)
for key, lbl in [('Sa(T1)', '$S_a(T_1)$'), ('PGA', 'PGA'), ('PGV', 'PGV'), ('CAV', 'CAV')]: body += prow(lbl, SG[key], iv('phi_' + key))
body += '\\addlinespace\n' + grp('Composites with fixed exponents from the literature', 11)
for key, lbl in [('Cordova', '$S^{*}$'), ('INp', '$I_{N_p}$'), ('Sa_avg', '$S_{a,\\mathrm{avg}}$ over $0.2T_1$ to $2T_1$'), ('Fajfar', '$I_F$')]: body += prow(lbl, NM[key], iv('phi_' + key), NM[key]['phi_own'])
body += '\\addlinespace\n' + grp('Composites of the four IMs from multivariate statistics', 11)
for key, lbl in [('PCA', 'First principal component'), ('PLS', 'Partial least squares, one component'), ('CCA', 'Canonical correlation, first variate')]: body += prow(lbl, EX[key], iv('phi_' + key))
body += '\\addlinespace\n' + grp('Present formulation, equal weights', 11)
body += prow('Joint scalar, two IMs', c2['joint'], iv('phi_joint2')) + prow('Joint scalar, four IMs', c4['joint'], '---')
body += prow('Joint scalar, four IMs, exponents of the eight-story building', t['joint4'], iv('phi_b1')) + prow('Two-component vector, four IMs', c4['vec2'], iv('phi_vec2'))
body += prow('Per-criterion optimum, four IMs', c4['opt'], iv('phi_opt4'), beta=c4['beta_min'])
w('tab_frameperf.tex', body + '\\bottomrule\n\\end{tabular}')

# ------------------------------------------------------------------ Table (paper): collapse dispersions, in sample, left-out recordings, intervals
def crow(lbl, b, key_b, loo, phi, own=None):
    return ' %s & %.3f & %.2f--%.2f & %.3f & %.2f & %s \\\\\n' % (lbl, b, CB[key_b]['p05'], CB[key_b]['p95'], loo, phi, ('%.2f' % own) if own is not None else '---')
body = ('\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{Dispersion of collapse capacity $\\beta_c$} & & \\\\\n\\cmidrule(lr){2-4}\n'
        'Intensity measure & All components & 5--95\\% & Left-out recordings & $\\varphi_c$ & $\\varphi_{c,\\mathrm{own}}$ \\\\\n\\midrule\n')
body += grp('Single IMs', 6)
for key, lbl in [('Sa(T1)', '$S_a(T_1)$'), ('PGA', 'PGA'), ('PGV', 'PGV'), ('CAV', 'CAV'), ('Sa(2T1)', '$S_a(2T_1)$')]: body += crow(lbl, CS[key], 'b_' + key, CL[key], C['phi'][key])
body += '\\addlinespace\n' + grp('Composites with fixed exponents from the literature', 6)
for key, lbl in [('Cordova', '$S^{*}$'), ('INp', '$I_{N_p}$'), ('Sa_avg', '$S_{a,\\mathrm{avg}}$ over $0.2T_1$ to $2T_1$'), ('Fajfar', '$I_F$')]:
    body += crow(lbl, CN[key]['beta'], 'b_' + key, CL[key], CN[key]['phi'], CN[key]['phi_own'])
    if key == 'Sa_avg': body += crow('$S_{a,\\mathrm{avg}}$ over $0.2T_1$ to $3T_1$', CS['Sa_avgE'], 'b_Sa_avgE', CL['Sa_avgE'], C['phi']['Sa_avgE'])      # Eads et al. (2015); no own-family factor
body += '\\addlinespace\n' + grp('Optimal composites of the candidates listed', 6)
for key, lbl in [('2', '$S_a(T_1)$, PGA'), ('4', '$S_a(T_1)$, PGA, PGV, CAV'), ('5', '$S_a(T_1)$, PGA, PGV, CAV, $S_a(2T_1)$')]: body += crow(lbl, CT[key]['beta'], 'b_opt' + key, CL['opt' + key], C['phi_sets'][key])
w('tab_framecollapse.tex', body + '\\bottomrule\n\\end{tabular}')

# ------------------------------------------------------------------ Table (SI): average spectral acceleration by range and spacing; candidate sets that reach 3 T1
def xrow(lbl, b, key_b, loo, phi): return ' %s & %.3f & %.2f--%.2f & %.3f & %.2f \\\\\n' % (lbl, b, CB[key_b]['p05'], CB[key_b]['p95'], loo, phi)
body = ('\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{Dispersion of collapse capacity $\\beta_c$} & \\\\\n\\cmidrule(lr){2-4}\n'
        'Intensity measure & All components & 5--95\\% & Left-out recordings & $\\varphi_c$ \\\\\n\\midrule\n')
body += grp('$S_{a,\\mathrm{avg}}$, by range and spacing of the periods', 5)
for key, lbl in [('Sa_avg', '$0.2T_1$ to $2T_1$, ten logarithmically spaced periods'), ('Sa_avgE2', '$0.2T_1$ to $2T_1$, spacing of 0.01~s'),
                 ('Sa_avgL3', '$0.2T_1$ to $3T_1$, ten logarithmically spaced periods'), ('Sa_avgE', '$0.2T_1$ to $3T_1$, spacing of 0.01~s')]:
    body += xrow(lbl, CS[key], 'b_' + key, CL[key], C['phi'][key])
body += '\\addlinespace\n' + grp('Optimal composites of the candidates listed', 5)
for key, lbl in [('s3', '$S_a$ at $T_1$, $2T_1$, $3T_1$'), ('s5', '$S_a$ at $T_1$, $1.5T_1$, $2T_1$, $2.5T_1$, $3T_1$'), ('l3', '$S_a$ at ten logarithmically spaced periods, $0.2T_1$ to $3T_1$'),
                 ('4t', '$S_a(T_1)$, PGA, PGV, CAV, $S_a(3T_1)$'), ('6', '$S_a(T_1)$, PGA, PGV, CAV, $S_a(2T_1)$, $S_a(3T_1)$'),
                 ('4E', '$S_a(T_1)$, PGA, PGV, CAV, $S_{a,\\mathrm{avg}}$ over $0.2T_1$ to $3T_1$'), ('Ed', '$S_{a,\\mathrm{avg}}$ over $0.2T_1$ to $3T_1$, $t_D$')]:
    body += xrow(lbl, CX[key]['beta'], 'b_x' + key, CL['x' + key], C['phi_setsx'][key])
w('tab_framecollapse3.tex', body + '\\bottomrule\n\\end{tabular}')

# ------------------------------------------------------------------ Table (SI): exponents and the four dispersions
def erow(lbl, r): return ' %s & %.2f & %.2f & %.2f & %.2f & %.3f & %.3f & %.3f & %.3f & %.3f & %.3f \\\\\n' % (lbl, *r['w'], *r['beta_d'], r['rms_d'], r['beta_c'], r['rms4'])
body = ('\\begin{tabular}{@{}lcccccccccc@{}}\n\\toprule\n & \\multicolumn{4}{c}{Exponents} & \\multicolumn{4}{c}{Demands} & Collapse & All four \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n'
        'Composite & $S_a(T_1)$ & PGA & PGV & CAV & $\\beta_{\\mathrm{PSDR}}$ & $\\beta_{\\mathrm{PFA}}$ & $\\beta_{V_E}$ & RMS & $\\beta_c$ & RMS \\\\\n\\midrule\n')
body += erow('$S_a(T_1)$', BO['SaT1']) + erow('PGV', BO['PGV']) + '\\addlinespace\n'
for k, lbl in enumerate(['Optimal for PSDR', 'Optimal for PFA', 'Optimal for $V_E$']): body += erow(lbl, BO['sep'][k])
body += erow('Optimal for the three demands', D_) + erow('Optimal for collapse', K_) + erow('Optimal for the four criteria together', J_)
w('tab_frameexp.tex', body + '\\bottomrule\n\\end{tabular}')

# ------------------------------------------------------------------ Table (SI): far-field components and their collapse intensities
ev = {'NORTHR': 'Northridge', 'DUZCE': 'Duzce', 'HECTOR': 'Hector Mine', 'IMPVALL': 'Imperial Valley', 'KOBE': 'Kobe', 'KOCAELI': 'Kocaeli', 'LANDERS': 'Landers', 'LOMAP': 'Loma Prieta',
      'MANJIL': 'Manjil', 'SUPERST': 'Superstition Hills', 'CAPEMEND': 'Cape Mendocino', 'CHICHI': 'Chi-Chi', 'SFERN': 'San Fernando', 'FRIULI': 'Friuli'}
rows = C['records']; half = (len(rows) + 1) // 2
def cell(q): return '%d & %s & \\texttt{%s} & %.3f & %.2f & %.1f' % (q['rsn'], ev[q['event']], q['file'].split('_', 1)[1].replace('.AT2', '').replace('_', '\\_'), q['sa1'], q['cap'], q['scale'])
body = ('\\begin{tabular}{@{}rllccc@{\\hspace{1.5em}}rllccc@{}}\n\\toprule\nRSN & Earthquake & Component & $S_a(T_1)$ (g) & Collapse (g) & Factor & RSN & Earthquake & Component & $S_a(T_1)$ (g) & Collapse (g) & Factor \\\\\n\\midrule\n')
for i in range(half): body += ' ' + cell(rows[i]) + ' & ' + (cell(rows[i + half]) if i + half < len(rows) else ' & & & & & ') + ' \\\\\n'
w('tab_frameida.tex', body + '\\bottomrule\n\\end{tabular}')

# ------------------------------------------------------------------ write macros (no clash with the other macro files)
old = set()
for fn in ('numbers.tex', 'numbers_rec.tex'): old |= set(re.findall(r'\\newcommand\{\\([A-Za-z]+)\}', open(os.path.join(TD, fn)).read()))
assert not (old & set(MAC)), old & set(MAC)
with open(os.path.join(TD, 'numbers_smf.tex'), 'w') as f:
    for k in sorted(MAC): f.write('\\newcommand{\\%s}{%s}\n' % (k, MAC[k]))
print('%d macros written to numbers_smf.tex; tables: tab_frameport, tab_framehinges, tab_frameperf, tab_framecollapse, tab_framecollapse3, tab_frameexp, tab_frameida' % len(MAC))
