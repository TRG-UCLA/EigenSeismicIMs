#!/usr/bin/env python3
"""Compare runs of the original SMF4B model in OpenSees (Tcl) with the OpenSeesPy translation used in the paper.

    python compare_with_port.py                      (run it in the folder where the four OpenSees runs were made)
    python compare_with_port.py <folder of the runs> <folder reference_port>

Needs Python 3 with numpy; matplotlib is used for a figure if it is installed.
It reads the files that the four check scripts write,
    EigenPeriod.out
    Results_<PO|EQ>_<as_distributed|gravity_once>/ResultsSubFolder/{Time, Support1..6, SDR1..4_MF}.out
    Results_.../EigenAnalysis/EigenVectorsMode1.out
compares them with the same files written by the translation (folder reference_port), prints a report, and writes
    comparison_report.txt, comparison.png (if matplotlib is available) and send_back_to_ET.zip (the small files needed, not the
    column-force files)."""
import sys, os, zipfile, datetime
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
REF = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(HERE, 'reference_port')
CASES = [('PO', 'as_distributed'), ('EQ', 'as_distributed'), ('PO', 'gravity_once'), ('EQ', 'gravity_once')]
H = [180.0, 156.0, 156.0, 156.0]            # story heights, in
NPRE = 11                                   # recorded steps before the pushover or the earthquake: 1 static step + 10 gravity steps
NOMINAL = 3236.4535                         # sum of the gravity loads in the file, kip
PERIODS_PORT = [1.4320, 0.4486, 0.2341, 0.1371]
out = []

def say(s=''):
    print(s); out.append(s)

def table(path, ncol=None):
    """Numeric table from a recorder file; lines that are incomplete (a run stopped while writing) are skipped."""
    rows = []
    with open(path, errors='replace') as fh:
        for line in fh:
            try: rows.append([float(x) for x in line.split()])
            except ValueError: continue
    if not rows: return np.zeros((0, ncol or 1))
    n = ncol or max(set(len(r) for r in rows), key=[len(r) for r in rows].count)
    return np.array([r for r in rows if len(r) == n])

def case_dir(root, mode, seq): return os.path.join(root, 'Results_%s_%s' % (mode, seq))

def load_case(root, mode, seq):
    d = os.path.join(case_dir(root, mode, seq), 'ResultsSubFolder')
    need = ['Time.out'] + ['Support%d.out' % k for k in range(1, 7)] + ['SDR%d_MF.out' % k for k in range(1, 5)]
    miss = [f for f in need if not os.path.isfile(os.path.join(d, f))]
    if miss: return None, miss
    T = table(os.path.join(d, 'Time.out'), 2); S = [table(os.path.join(d, 'Support%d.out' % k), 3) for k in range(1, 7)]
    D = [table(os.path.join(d, 'SDR%d_MF.out' % k), 1) for k in range(1, 5)]
    n = min([len(T)] + [len(x) for x in S] + [len(x) for x in D])
    if n <= NPRE: return None, ['fewer than %d recorded steps' % (NPRE + 1)]
    c = dict(n=n, time=T[:n, 0], Rx=np.sum([x[:n, 0] for x in S], axis=0), Ry=np.sum([x[:n, 1] for x in S], axis=0), Ry_each=np.array([x[:n, 1] for x in S]),
             Rx_each=np.array([x[:n, 0] for x in S]), sdr=np.array([x[:n, 0] for x in D]))
    c['roof'] = (c['sdr'] * np.array(H)[:, None]).sum(0) / sum(H)
    ev = os.path.join(case_dir(root, mode, seq), 'EigenAnalysis', 'EigenVectorsMode1.out')
    c['phi'] = table(ev)[0] if os.path.isfile(ev) and len(table(ev)) else None
    return c, []

def pct(a, b): return 100.0 * (a - b) / b if b else float('nan')

def pushover_curve(c):
    x = c['roof'][NPRE:]; v = -c['Rx'][NPRE:]
    keep = np.concatenate(([True], np.diff(x) > 0))             # roof drift must increase; drop repeated values
    x, v = x[keep], v[keep]
    m = x <= 0.1000001
    return x[m], v[m]

def po_summary(x, v):
    i = int(np.argmax(v)); vp = v[i]; s = dict(peak=vp, x_peak=x[i], x_end=x[-1])
    post = np.where((np.arange(len(v)) > i) & (v <= 0.8 * vp))[0]; s['x_80'] = x[post[0]] if len(post) else float('nan')
    zero = np.where((np.arange(len(v)) > i) & (v <= 0.0))[0]; s['x_0'] = x[zero[0]] if len(zero) else float('nan')
    return s

say('Comparison of OpenSees (Tcl) runs of SMF4B with the OpenSeesPy translation')
say('made %s' % datetime.datetime.now().strftime('%Y-%m-%d %H:%M'))
say('runs read from      : %s' % RUN)
say('translation outputs : %s' % REF)
flags = []; fig_data = {}; found = 0

# ---------------------------------------------------------------- periods
say(); say('1. Periods before gravity (s), file EigenPeriod.out (the file rounds to 0.001 s)')
pf = os.path.join(RUN, 'EigenPeriod.out')
if os.path.isfile(pf):
    tp = table(pf, 1)[:, 0]
    say('   mode   OpenSees   translation   difference')
    for k in range(min(4, len(tp))):
        d = tp[k] - round(PERIODS_PORT[k], 3)
        say('   %d      %.3f      %.3f         %+.3f' % (k + 1, tp[k], round(PERIODS_PORT[k], 3), d))
        if abs(d) > 0.0011: flags.append('period of mode %d differs by %+.3f s' % (k + 1, d))
else:
    say('   EigenPeriod.out not found in %s' % RUN); flags.append('EigenPeriod.out missing')

# ---------------------------------------------------------------- the four cases
for mode, seq in CASES:
    name = '%s, %s' % ('pushover' if mode == 'PO' else 'earthquake NR94cnp x 1.0', seq.replace('_', ' '))
    say(); say('%s  [folder Results_%s_%s]' % (name, mode, seq))
    r, missr = load_case(REF, mode, seq)
    if r is None: say('   translation outputs missing: %s' % missr); continue
    c, miss = load_case(RUN, mode, seq)
    if c is None:
        say('   not found or incomplete: %s' % ', '.join(miss)); continue
    found += 1
    # gravity
    g_c = c['Ry'][NPRE - 1]; g_r = r['Ry'][NPRE - 1]
    say('   gravity: sum of vertical reactions after the 10 gravity steps: OpenSees %.2f kip, translation %.2f kip  (specified loads: %.2f kip; ratio %.3f)'
        % (g_c, g_r, NOMINAL, g_c / NOMINAL))
    if abs(pct(g_c, g_r)) > 0.05: flags.append('%s: gravity reaction differs by %+.2f%%' % (name, pct(g_c, g_r)))
    say('   vertical reaction at each support after gravity (kip): OpenSees %s' % ' '.join('%.1f' % v for v in c['Ry_each'][:, NPRE - 1]))
    say('                                                      translation %s' % ' '.join('%.1f' % v for v in r['Ry_each'][:, NPRE - 1]))
    if c['phi'] is not None and r['phi'] is not None and len(c['phi']) == len(r['phi']):
        sgn = 1.0 if float(np.dot(c['phi'], r['phi'])) >= 0 else -1.0
        say('   first mode at the four floors: OpenSees %s | translation %s' % (' '.join('%.5f' % (sgn * v) for v in c['phi']), ' '.join('%.5f' % v for v in r['phi'])))
        if np.max(np.abs(sgn * c['phi'] - r['phi'])) > 2e-5: flags.append('%s: first-mode shape differs' % name)
    if mode == 'PO':
        xc, vc = pushover_curve(c); xr, vr = pushover_curve(r); sc = po_summary(xc, vc); sr = po_summary(xr, vr)
        say('   steps recorded: OpenSees %d, translation %d; roof drift reached: %.2f%% and %.2f%%' % (c['n'], r['n'], 100 * c['roof'].max(), 100 * r['roof'].max()))
        say('                                   OpenSees     translation   difference')
        say('   peak base shear (kip)           %9.2f    %9.2f     %+.2f%%' % (sc['peak'], sr['peak'], pct(sc['peak'], sr['peak'])))
        say('   roof drift at the peak (%%)      %9.3f    %9.3f     %+.3f' % (100 * sc['x_peak'], 100 * sr['x_peak'], 100 * (sc['x_peak'] - sr['x_peak'])))
        say('   roof drift at 80%% of peak (%%)   %9.3f    %9.3f     %+.3f' % (100 * sc['x_80'], 100 * sr['x_80'], 100 * (sc['x_80'] - sr['x_80'])))
        say('   roof drift at zero shear (%%)    %9.3f    %9.3f     %+.3f' % (100 * sc['x_0'], 100 * sr['x_0'], 100 * (sc['x_0'] - sr['x_0'])))
        hi = min(xc[-1], xr[-1], 0.10); xg = np.linspace(0.0005, hi, 800); dv = np.interp(xg, xc, vc) - np.interp(xg, xr, vr); j = int(np.argmax(np.abs(dv)))
        say('   largest difference in base shear at equal roof drift, 0.05%% to %.1f%%: %+.3f kip at %.2f%% roof drift = %.3f%% of the peak'
            % (100 * hi, dv[j], 100 * xg[j], 100 * abs(dv[j]) / sr['peak']))
        say('   base shear (kip) at roof drifts of 0.5, 1, 2, 3, 4, 6 and 8%:')
        pts = [p for p in (0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08) if p <= hi]
        say('      OpenSees    ' + ' '.join('%8.2f' % np.interp(p, xc, vc) for p in pts))
        say('      translation ' + ' '.join('%8.2f' % np.interp(p, xr, vr) for p in pts))
        if hi < 0.0999: flags.append('%s: the run reached only %.1f%% roof drift' % (name, 100 * hi))
        if 100 * abs(dv[j]) / sr['peak'] > 0.5: flags.append('%s: base shear differs by up to %.2f%% of the peak' % (name, 100 * abs(dv[j]) / sr['peak']))
        fig_data[(mode, seq)] = (xc, vc, xr, vr)
    else:
        tc = c['time'][NPRE:]; tr = r['time'][NPRE:]; t_hi = min(tc[-1], tr[-1])
        say('   steps recorded: OpenSees %d, translation %d; end time %.3f s and %.3f s' % (c['n'], r['n'], tc[-1], tr[-1]))
        say('   story   peak drift ratio (%)                     largest difference over time   drift at the end (%)')
        say('           OpenSees   translation   difference     (% of the peak)                 OpenSees   translation')
        worst = 0.0
        for k in range(4):
            a = c['sdr'][k, NPRE:]; b = r['sdr'][k, NPRE:]; m = tr <= t_hi + 1e-9
            ai = np.interp(tr[m], tc, a); pa = np.max(np.abs(a[tc <= t_hi + 1e-9])); pb = np.max(np.abs(b[m])); dmax = np.max(np.abs(ai - b[m])) / pb
            worst = max(worst, abs(pct(pa, pb)))
            say('   %d       %8.4f   %8.4f      %+6.2f%%        %6.2f                         %+8.4f   %+8.4f' % (k + 1, 100 * pa, 100 * pb, pct(pa, pb), 100 * dmax, 100 * ai[-1], 100 * b[m][-1]))
        vc_ = np.max(np.abs(c['Rx'][NPRE:][tc <= t_hi + 1e-9])); vr_ = np.max(np.abs(r['Rx'][NPRE:][tr <= t_hi + 1e-9]))
        say('   peak base shear (kip): OpenSees %.2f, translation %.2f (%+.2f%%)' % (vc_, vr_, pct(vc_, vr_)))
        if abs(tc[-1] - tr[-1]) > 0.011: flags.append('%s: the runs end at different times (%.2f s and %.2f s)' % (name, tc[-1], tr[-1]))
        if worst > 2.0: flags.append('%s: peak story drift differs by up to %.1f%%' % (name, worst))
        fig_data[(mode, seq)] = (tc, 100 * c['sdr'][:, NPRE:], tr, 100 * r['sdr'][:, NPRE:])

# ---------------------------------------------------------------- verdict
say(); say('Summary')
if found == 0:
    say('   No run was found. Run this script in the folder that contains the Results_... folders, or give that folder as the first argument.')
elif not flags:
    say('   %d of 4 runs read. Nothing exceeds the guide values (0.001 s in the periods, 0.5%% of the peak base shear, 2%% in peak story drift).' % found)
else:
    say('   %d of 4 runs read. To look at:' % found)
    for fl in flags: say('   - ' + fl)
say('   Whatever the result, please send send_back_to_ET.zip (and the four log files if they are not in it).')

with open(os.path.join(RUN, 'comparison_report.txt'), 'w') as fh: fh.write('\n'.join(out) + '\n')

# ---------------------------------------------------------------- figure
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    if fig_data:
        fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
        for j, seq in enumerate(('as_distributed', 'gravity_once')):
            a = ax[0, j]; a.set_title('Pushover, %s' % seq.replace('_', ' '), fontsize=10)
            if ('PO', seq) in fig_data:
                xc, vc, xr, vr = fig_data[('PO', seq)]
                a.plot(100 * xr, vr, color='#1f77b4', lw=2.4, label='OpenSeesPy translation'); a.plot(100 * xc, vc, color='#d62728', lw=1.0, ls='--', label='OpenSees (Tcl)')
                a.legend(frameon=False, fontsize=9)
            a.set_xlabel('Roof drift ratio (%)'); a.set_ylabel('Base shear (kip)'); a.grid(alpha=0.3)
            a = ax[1, j]; a.set_title('Earthquake NR94cnp x 1.0, %s: story 2' % seq.replace('_', ' '), fontsize=10)
            if ('EQ', seq) in fig_data:
                tc, dc, tr, dr = fig_data[('EQ', seq)]
                a.plot(tr, dr[1], color='#1f77b4', lw=2.0, label='OpenSeesPy translation'); a.plot(tc, dc[1], color='#d62728', lw=0.8, ls='--', label='OpenSees (Tcl)')
                a.legend(frameon=False, fontsize=9)
            a.set_xlabel('Time (s)'); a.set_ylabel('Story drift ratio (%)'); a.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(RUN, 'comparison.png'), dpi=140)
        print('figure written: comparison.png')
except Exception as e:                                           # the figure is optional
    print('no figure (%s)' % e)

# ---------------------------------------------------------------- zip to send back
keep = ['Time.out'] + ['Support%d.out' % k for k in range(1, 7)] + ['SDR%d_MF.out' % k for k in range(1, 5)]
zpath = os.path.join(RUN, 'send_back_to_ET.zip')
with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
    for fn in ['EigenPeriod.out', 'comparison_report.txt', 'comparison.png']:
        if os.path.isfile(os.path.join(RUN, fn)): z.write(os.path.join(RUN, fn), fn)
    for fn in sorted(os.listdir(RUN)):
        if fn.lower().startswith('log_') and os.path.isfile(os.path.join(RUN, fn)): z.write(os.path.join(RUN, fn), fn)
    for mode, seq in CASES:
        d = case_dir(RUN, mode, seq)
        for fn in keep:
            p = os.path.join(d, 'ResultsSubFolder', fn)
            if os.path.isfile(p): z.write(p, os.path.join('Results_%s_%s' % (mode, seq), 'ResultsSubFolder', fn))
        for k in range(1, 5):
            p = os.path.join(d, 'EigenAnalysis', 'EigenVectorsMode%d.out' % k)
            if os.path.isfile(p): z.write(p, os.path.join('Results_%s_%s' % (mode, seq), 'EigenAnalysis', 'EigenVectorsMode%d.out' % k))
print('written: comparison_report.txt and send_back_to_ET.zip (%.1f MB)' % (os.path.getsize(zpath) / 1e6))
