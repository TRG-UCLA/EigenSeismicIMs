"""Macros (numbers_rotd.tex) and table bodies for the definition of the horizontal component, from results_rotd.json.
Run after paper_tables_rec.py and paper_tables_smf.py. Usage: python paper_tables_rotd.py resultsdir texdir"""
import sys, os, json, re, math
import numpy as np
RD, TD = sys.argv[1], sys.argv[2]
R = json.load(open(os.path.join(RD, 'results_rotd.json')))
assert not R['meta']['fast'], 'results_rotd.json was made in fast mode'
MAC = {}
def mac(name, val, fmt='%.3f'):
    assert name.isalpha() and name.startswith('Rd') and name not in MAC, name
    MAC[name] = (fmt % val) if not isinstance(val, str) else val
def commas(n): return '{:,}'.format(int(n)).replace(',', '{,}')
def w(name, body):
    body = re.sub(r'(?<![\w$\\{^.-])-(\d)', r'$-$\1', body)      # typeset negative numbers with a minus sign
    open(os.path.join(TD, name), 'w').write(body + '\n')
pct = lambda v: 100.0 * v
DEFS = (('comp', 'Comp'), ('rotd50', 'Rot'), ('gm', 'Gm'))
IMN = (('Sa(T1)', 'Sa'), ('PGA', 'PGA'), ('PGV', 'PGV'), ('CAV', 'CAV'), ('Sa_avg', 'Saavg'))

def suite(tag, o):
    d = o['defs']; b = o['boot']['stats']; pr = o['pairing']; ev = o['oos_event']; dv = o['dev']['rotd50']; T = 'Rd' + tag
    mac(T + 'N', commas(o['N'])); mac(T + 'Nrec', commas(o['n_records'])); mac(T + 'Neq', '%d' % o['n_events']); mac(T + 'NrecAll', commas(pr['n'] + pr['n_nofile']))
    mac(T + 'Nnofile', '%d' % pr['n_nofile']); mac(T + 'Nunequal', '%d' % pr['n_unequal']); mac(T + 'LenDiffMax', pct(pr['max_len_diff_rel']), '%.0f')
    mac(T + 'TruncCAV', pct(pr['trunc_max']['cav']), '%.1f'); mac(T + 'TruncSa', pct(pr['trunc_max']['sa']), '%.1f'); mac(T + 'TruncDur', pct(pr['trunc_max']['d595']), '%.1f')
    assert pr['trunc_max']['pga'] < 1e-9 and pr['trunc_max']['pgv'] < 1e-9                   # the text says that PGA and PGV are unchanged
    mac(T + 'Naz', commas(pr['n_az'])); mac(T + 'North', commas(pr['n_orth'])); mac(T + 'Nnotorth', '%d' % pr['n_notorth']); mac(T + 'Ncode', '%d' % pr['n_code'])
    mac(T + 'GmN', commas(pr['gm_n'])); mac(T + 'GmLtTwoShare', pct(pr['gm_lt2'] / pr['gm_n']), '%.0f'); mac(T + 'GmLtOneShare', pct(pr['gm_lt1'] / pr['gm_n']), '%.0f')
    mac(T + 'GmMax', pct(pr['gm_max']), '%.1f'); mac(T + 'TabDevMed', pct(pr['rd50_dev_med']), '%.0f')
    mac(T + 'RotOverGm', pct(pr['rotd50_over_gm_T1'][1] - 1), '%.1f'); mac(T + 'RotHundred', pct(pr['rotd100_over_rotd50_T1'][1] - 1), '%.0f')
    for dd, nm in DEFS:
        r = d[dd]['rows']
        mac(T + 'RmsSa' + nm, r['Sa(T1)']['rms']); mac(T + 'PsdrSa' + nm, r['Sa(T1)']['beta'][0]); mac(T + 'RmsJ' + nm, r['joint4']['rms']); mac(T + 'PsdrJ' + nm, r['joint4']['beta'][0])
        mac(T + 'RmsVec' + nm, r['vec2']['rms']); mac(T + 'RmsOpt' + nm, r['opt4']['rms'])
        mac(T + 'Red' + nm, pct(d[dd]['red4']), '%.0f'); mac(T + 'Red%sLo' % nm, pct(b[dd + '_red4']['p05']), '%.0f'); mac(T + 'Red%sHi' % nm, pct(b[dd + '_red4']['p95']), '%.0f')
        mac(T + 'PhiSa' + nm, r['Sa(T1)']['phi'], '%.2f'); mac(T + 'PhiSaavg' + nm, r['Sa_avg']['phi'], '%.2f')
        for j, im in enumerate(('Sa', 'PGA', 'PGV', 'CAV')): mac(T + 'W' + im + nm, d[dd]['w4'][j], '%.2f')
        e = ev['defs'][dd]; mac(T + 'EvRed' + nm, pct(e['red_j4'][1]), '%.0f'); mac(T + 'EvRed%sLo' % nm, pct(e['red_j4'][0]), '%.0f'); mac(T + 'EvRed%sHi' % nm, pct(e['red_j4'][2]), '%.0f')
        mac(T + 'EvPJ' + nm, pct(e['p_j4_beats_Sa']), '%.0f')
    mac(T + 'DRed', pct(b['rotd50_dred4']['est']), '%.0f'); mac(T + 'DRedLo', pct(b['rotd50_dred4']['p05']), '%.0f'); mac(T + 'DRedHi', pct(b['rotd50_dred4']['p95']), '%.0f')
    mac(T + 'IncJ', pct(b['rotd50_ratio_j4']['est'] - 1), '%.0f'); mac(T + 'IncSa', pct(b['rotd50_ratio_Sa']['est'] - 1), '%.0f')
    inc = lambda k: pct(d['rotd50']['rows'][k]['rms'] / d['comp']['rows'][k]['rms'] - 1)
    mac(T + 'IncPGA', inc('PGA'), '%.0f'); mac(T + 'IncVec', inc('vec2'), '%.0f'); mac(T + 'IncOpt', inc('opt4'), '%.0f'); mac(T + 'NrecBoth', commas(pr['n']))
    assert inc('PGA') < inc('Sa(T1)') < inc('joint4') < inc('vec2') < inc('opt4')        # the text: the more efficient the IM, the larger its relative loss
    for im, nm in IMN: mac(T + 'Sd' + nm, dv['sd'][im], '%.2f'); mac(T + 'Mean' + nm, dv['mean'][im], '%.2f')
    mac(T + 'SdJ', dv['sd_joint4_comp_w'], '%.2f'); mac(T + 'MeanJ', dv['mean_joint4_comp_w'], '%.2f')
    cc = np.array(dv['corr'])[np.triu_indices(4, 1)]; mac(T + 'DevCorrMin', cc.min(), '%.2f'); mac(T + 'DevCorrMax', cc.max(), '%.2f')
    mac(T + 'EvReps', '%d' % ev['reps']); mac(T + 'BootReps', commas(o['boot']['reps']))
    # the applied-component values of this subset must agree, as printed, with those quoted elsewhere in the paper for all components
    pa = o['paper_all']; assert MAC[T + 'RedComp'] == '%.0f' % pct(pa['red4']) and MAC[T + 'RmsJComp'] == '%.3f' % pa['rms_j4'], (tag, MAC[T + 'RedComp'], pa)
    assert all(MAC[T + 'W%sComp' % im] == '%.2f' % pa['w4'][j] for j, im in enumerate(('Sa', 'PGA', 'PGV', 'CAV')))
    return max(o['transfer'].values())

tr = max(suite('Sh', R['shear']), suite('Fr', R['frame']))
mac('RdTrCostMax', math.ceil(pct(tr - 1) * 10 - 1e-9) / 10.0, '%.1f')            # upper bound, in percent of the objective
assert MAC['RdShEvReps'] == MAC['RdFrEvReps'] and MAC['RdShBootReps'] == MAC['RdFrBootReps']
mac('RdEvReps', MAC['RdShEvReps']); mac('RdBootReps', MAC['RdShBootReps'])
assert all(R[k]['boot']['p_joint4_beats_Sa'][d] == 1.0 for k in ('shear', 'frame') for d, _ in DEFS)       # "in every bootstrap sample"
assert R['shear']['boot']['p_red_smaller']['rotd50'] == 1.0; mac('RdFrPRedSmaller', pct(R['frame']['boot']['p_red_smaller']['rotd50']), '%.0f')

# ------------------------------------------------------------------ collapse
K = R['collapse']; kb = K['boot']['stats']; kp = K['pairing']
mac('RdCoN', '%d' % K['n']); mac('RdCoNrec', '%d' % K['n_recordings']); mac('RdCoBootReps', commas(K['boot']['reps'])); mac('RdCoNunequal', '%d' % kp['n_unequal'])
mac('RdCoGmMax', pct(kp['gm_max']), '%.1f')
for dd, nm in DEFS:
    o = K['defs'][dd]
    mac('RdCoBcSa' + nm, o['singles']['Sa(T1)']); mac('RdCoBcPGV' + nm, o['singles']['PGV']); mac('RdCoBcSaavg' + nm, o['singles']['Sa_avg']); mac('RdCoBcOpt' + nm, o['sets']['4']['beta'])
    mac('RdCoBcCord' + nm, o['named']['Cordova']['beta']); mac('RdCoBcFaj' + nm, o['named']['Fajfar']['beta'])
    mac('RdCoPhiSa' + nm, o['phi']['Sa(T1)'], '%.2f'); mac('RdCoPhiSaavg' + nm, o['phi']['Sa_avg'], '%.2f'); mac('RdCoPhiCord' + nm, o['named']['Cordova']['phi'], '%.2f'); mac('RdCoPhiFaj' + nm, o['named']['Fajfar']['phi'], '%.2f')
    for j, im in enumerate(('Sa', 'PGA', 'PGV', 'CAV')): mac('RdCoW' + im + nm, o['sets']['4']['w'][j], '%.2f')
for key, nm in (('rotd50_ratio_opt4', 'RatioOpt'), ('rotd50_ratio_Sa', 'RatioSa')):
    mac('RdCo' + nm, kb[key]['est'], '%.2f'); mac('RdCo%sLo' % nm, kb[key]['p05'], '%.2f'); mac('RdCo%sHi' % nm, kb[key]['p95'], '%.2f')
assert kb['rotd50_ratio_opt4']['p05'] < 1 < kb['rotd50_ratio_opt4']['p95'] and kb['rotd50_ratio_Sa']['p05'] < 1 < kb['rotd50_ratio_Sa']['p95']    # "within the sampling intervals"
mac('RdCoSdSa', K['dev']['rotd50']['sd']['Sa(T1)'], '%.2f')

# ------------------------------------------------------------------ write macros (no clash with the other macro files)
old = set()
for fn in ('numbers.tex', 'numbers_rec.tex', 'numbers_smf.tex'): old |= set(re.findall(r'\\newcommand\{\\([A-Za-z]+)\}', open(os.path.join(TD, fn)).read()))
assert not (old & set(MAC)), sorted(old & set(MAC))
with open(os.path.join(TD, 'numbers_rotd.tex'), 'w') as f:
    for k in sorted(MAC): f.write('\\newcommand{\\%s}{%s}\n' % (k, MAC[k]))

# ------------------------------------------------------------------ table: dispersions for the three definitions
ROWS = [('Sa(T1)', '$S_a(T_1)$'), ('PGA', 'PGA'), ('PGV', 'PGV'), ('CAV', 'CAV'), ('Sa_avg', '$S_{a,\\mathrm{avg}}$ over $0.2T_1$ to $2T_1$'), ('Cordova', '$S^{*}=S_a(T_1)^{0.5}\\,S_a(2T_1)^{0.5}$'),
        ('INp', '$I_{N_p}=S_a(T_1)\\,N_p^{0.4}$'), ('Fajfar', '$I_F=\\mathrm{PGV}\\,t_D^{0.25}$'), ('joint2', 'Joint scalar, two IMs'), ('joint4', 'Joint scalar, four IMs'),
        ('vec2', 'Two-component vector, four IMs'), ('opt4', 'Per-criterion optimum, four IMs')]
body = ('\\begin{tabular}{@{}l*{6}{>{\\centering\\arraybackslash}p{1.25cm}}@{}}\n\\toprule\n & \\multicolumn{2}{c}{Applied component} & \\multicolumn{2}{c}{RotD50} & \\multicolumn{2}{c}{Geometric mean} \\\\\n'
        '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\nIntensity measure & RMS & $\\varphi$ & RMS & $\\varphi$ & RMS & $\\varphi$ \\\\\n\\midrule\n')
for n, (key, lbl) in enumerate((('shear', 'Shear building, \\RdShN{} components of \\RdShNrec{} recordings'), ('frame', 'Steel frame, \\RdFrN{} recordings, one component of each'))):
    o = R[key]; d = o['defs']; b = o['boot']['stats']; ev = o['oos_event']['defs']
    body += ('\\addlinespace\n' if n else '') + '\\multicolumn{7}{@{}l}{\\emph{%s}} \\\\\n' % lbl
    for rk, rl in ROWS:
        body += ' %s & ' % rl + ' & '.join('%.3f & %.2f' % (d[dd]['rows'][rk]['rms'], d[dd]['rows'][rk]['phi']) for dd, _ in DEFS) + ' \\\\\n'
    body += (' Reduction of the joint scalar (four IMs) relative to $S_a(T_1)$, \\% & ' +
             ' & '.join('\\multicolumn{2}{c}{%.0f (%.0f--%.0f)}' % (pct(d[dd]['red4']), pct(b[dd + '_red4']['p05']), pct(b[dd + '_red4']['p95'])) for dd, _ in DEFS) + ' \\\\\n')
    body += (' The same for earthquakes left out of the fit, \\% & ' +
             ' & '.join('\\multicolumn{2}{c}{%.0f (%.0f--%.0f)}' % tuple(pct(ev[dd]['red_j4'][q]) for q in (1, 0, 2)) for dd, _ in DEFS) + ' \\\\\n')
w('tab_compdef.tex', body + '\\bottomrule\n\\end{tabular}')

# ------------------------------------------------------------------ table: collapse capacity for the three definitions
CR = [('s', 'Sa(T1)', '$S_a(T_1)$'), ('s', 'PGA', 'PGA'), ('s', 'PGV', 'PGV'), ('s', 'CAV', 'CAV'), ('s', 'Sa_avg', '$S_{a,\\mathrm{avg}}$ over $0.2T_1$ to $2T_1$'),
      ('n', 'Cordova', '$S^{*}=S_a(T_1)^{0.5}\\,S_a(2T_1)^{0.5}$'), ('n', 'Fajfar', '$I_F=\\mathrm{PGV}\\,t_D^{0.25}$'), ('o', '4', 'Optimal composite of the four IMs')]
body = ('\\begin{tabular}{@{}l*{6}{>{\\centering\\arraybackslash}p{1.6cm}}@{}}\n\\toprule\n & \\multicolumn{2}{c}{Applied component} & \\multicolumn{2}{c}{RotD50} & \\multicolumn{2}{c}{Geometric mean} \\\\\n'
        '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\nIntensity measure & $\\beta_c$ & $\\varphi_c$ & $\\beta_c$ & $\\varphi_c$ & $\\beta_c$ & $\\varphi_c$ \\\\\n\\midrule\n')
def cval(o, kind, key):
    if kind == 's': return o['singles'][key], o['phi'][key]
    if kind == 'n': return o['named'][key]['beta'], o['named'][key]['phi']
    return o['sets'][key]['beta'], 1.0
for kind, key, lbl in CR:
    body += ' %s & ' % lbl + ' & '.join('%.3f & %.2f' % cval(K['defs'][dd], kind, key) for dd, _ in DEFS) + ' \\\\\n'
body += ' \\quad its exponents on $S_a(T_1)$, PGA, PGV, CAV & ' + ' & '.join('\\multicolumn{2}{c}{%s}' % ', '.join('%.2f' % x for x in K['defs'][dd]['sets']['4']['w']) for dd, _ in DEFS) + ' \\\\\n'
w('tab_compcollapse.tex', body + '\\bottomrule\n\\end{tabular}')

# ------------------------------------------------------------------ table: deviations of the applied component from RotD50
ds, df = R['shear']['dev']['rotd50'], R['frame']['dev']['rotd50']; cr = np.array(ds['corr']); cf = np.array(df['corr'])
body = ('\\begin{tabular}{@{}lcccccccccc@{}}\n\\toprule\n & \\multicolumn{5}{c}{Shear building suite} & \\multicolumn{5}{c}{Steel frame suite} \\\\\n\\cmidrule(lr){2-6}\\cmidrule(l){7-11}\n'
        ' & & & \\multicolumn{3}{c}{Correlation with} & & & \\multicolumn{3}{c}{Correlation with} \\\\\n\\cmidrule(lr){4-6}\\cmidrule(l){9-11}\n'
        'Intensity measure & Mean & St.\\ dev. & $S_a(T_1)$ & PGA & PGV & Mean & St.\\ dev. & $S_a(T_1)$ & PGA & PGV \\\\\n\\midrule\n')
for j, (im, lbl) in enumerate((('Sa(T1)', '$S_a(T_1)$'), ('PGA', 'PGA'), ('PGV', 'PGV'), ('CAV', 'CAV'))):
    cs = lambda c: ' & '.join(('%.2f' % c[j, q]) if q < j else '' for q in range(3))
    body += ' %s & %.3f & %.3f & %s & %.3f & %.3f & %s \\\\\n' % (lbl, ds['mean'][im], ds['sd'][im], cs(cr), df['mean'][im], df['sd'][im], cs(cf))
body += ' $S_{a,\\mathrm{avg}}$ over $0.2T_1$ to $2T_1$ & %.3f & %.3f & & & & %.3f & %.3f & & & \\\\\n' % (ds['mean']['Sa_avg'], ds['sd']['Sa_avg'], df['mean']['Sa_avg'], df['sd']['Sa_avg'])
body += ' Joint scalar, four IMs & %.3f & %.3f & & & & %.3f & %.3f & & & \\\\\n' % (ds['mean_joint4_comp_w'], ds['sd_joint4_comp_w'], df['mean_joint4_comp_w'], df['sd_joint4_comp_w'])
w('tab_compdev.tex', body + '\\bottomrule\n\\end{tabular}')
print('%d macros written to numbers_rotd.tex; tables: tab_compdef, tab_compcollapse, tab_compdev' % len(MAC))
