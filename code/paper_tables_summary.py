"""Table of the paper that sets the three data sets side by side (tab_summary.tex): the eight-story shear building under the
simulated suite and under the recorded suite, and the four-story steel frame under recorded motions. For each intensity
measure: RMS dispersion over the three demands, optimality factor relative to the four-IM scalar optimum of the same data
set, and the factor within the IM's own family. All numbers are read from results_rec.json and results_smf.json; nothing is
computed here except the RMS of stored dispersions.
Run after paper_tables.py, paper_tables_rec.py and paper_tables_smf.py.
Usage: python paper_tables_summary.py resultsdir texdir"""
import sys, os, json, re
import numpy as np
RD, TD = sys.argv[1], sys.argv[2]
R = json.load(open(os.path.join(RD, 'results_rec.json')))
F = json.load(open(os.path.join(RD, 'results_smf.json')))
rmsf = lambda b: float(np.sqrt(np.mean(np.square(b))))
SIM, REC, FRM = R['synthetic'], R['recorded'], F['frame']            # the three data sets, in the order of the columns
SETS = [SIM, REC, FRM]
J4 = [d['case4']['joint']['rms'] for d in SETS]                      # RMS dispersion of the four-IM scalar optimum of each
for d, j in zip(SETS, J4): assert abs(j - rmsf(d['case4']['joint']['beta'])) < 5e-7
# exponents taken from another data set: recorded -> simulated, simulated -> recorded, shear building (recorded suite) -> frame
OTHER = [R['transfer']['rec_to_syn']['joint4'], R['transfer']['syn_to_rec']['joint4'], F['transfer']['b1_to_frame']['joint4']]

def cells(rms, phi, own=None):
    return ' & '.join(['%.3f' % v for v in rms] + ['%.2f' % v for v in phi] + [('%.2f' % v) if v is not None else '---' for v in (own or [None] * 3)])
def row(lbl, getter, own=False):
    r = [getter(d) for d in SETS]
    for x, j in zip(r, J4): assert abs(x['phi'] - (x['rms'] / j) ** 2) < 5e-4, (lbl, x['phi'], (x['rms'] / j) ** 2)   # the stored factor is the ratio of objectives
    return ' %s & %s \\\\\n' % (lbl, cells([x['rms'] for x in r], [x['phi'] for x in r], [x['phi_own'] for x in r] if own else None))
grp = lambda t: '\\multicolumn{10}{@{}l}{\\emph{%s}} \\\\\n' % t

body = ('\\begin{tabular}{@{}lccccccccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{RMS dispersion} & \\multicolumn{3}{c}{Optimality factor $\\varphi$} & \\multicolumn{3}{c}{$\\varphi_{\\mathrm{own}}$} \\\\\n'
        '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}\n'
        'Intensity measure & Sim. & Rec. & Frame & Sim. & Rec. & Frame & Sim. & Rec. & Frame \\\\\n\\midrule\n')
body += grp('Single IMs')
for key, lbl in [('Sa(T1)', '$S_a(T_1)$'), ('PGA', 'PGA'), ('PGV', 'PGV'), ('CAV', 'CAV')]:
    body += row(lbl, lambda d, k=key: d['singles'][k])
body += '\\addlinespace\n' + grp('Composites with fixed exponents from the literature')
# The sources of these four are cited in the caption of the table: a superscript reference number after a formula would read as an exponent.
for key, lbl in [('Cordova', '$S^{*}=S_a(T_1)^{0.5}\\,S_a(2T_1)^{0.5}$'), ('INp', '$I_{N_p}=S_a(T_1)\\,N_p^{0.4}$'),
                 ('Sa_avg', '$S_{a,\\mathrm{avg}}$ over $0.2T_1$ to $2T_1$'), ('Fajfar', '$I_F=\\mathrm{PGV}\\,t_D^{0.25}$')]:
    body += row(lbl, lambda d, k=key: d['named'][k], own=True)
body += '\\addlinespace\n' + grp('Composites of the four IMs from multivariate statistics')
for key, lbl in [('PCA', 'First principal component'), ('PLS', 'Partial least squares, one component'), ('CCA', 'Canonical correlation, first variate'), ('CCA2', 'Canonical correlation, two variates')]:
    body += row(lbl, lambda d, k=key: d['existing'][k])
body += '\\addlinespace\n' + grp('Present formulation, equal weights')
body += row('Joint scalar, two IMs', lambda d: d['case2']['joint'])
body += ' Joint scalar, four IMs & %s \\\\\n' % cells(J4, [1.0] * 3)
body += ' Joint scalar, four IMs, transferred exponents & %s \\\\\n' % cells([o['rms'] for o in OTHER], [o['phi'] for o in OTHER])
for o, j in zip(OTHER, J4): assert abs(o['phi'] - (o['rms'] / j) ** 2) < 5e-4
body += row('Two-component vector, four IMs', lambda d: d['case4']['vec2'])
opt = [rmsf(d['case4']['beta_min']) for d in SETS]
body += ' Per-criterion optimum, four IMs & %s \\\\\n' % cells(opt, [(o / j) ** 2 for o, j in zip(opt, J4)])
body = re.sub(r'(?<![\w$\\{^.-])-(\d)', r'$-$\1', body)
open(os.path.join(TD, 'tab_summary.tex'), 'w').write(body + '\\bottomrule\n\\end{tabular}\n')
print('tab_summary.tex written; RMS of the optimal scalar: simulated %.4f, recorded %.4f, frame %.4f' % tuple(J4))
