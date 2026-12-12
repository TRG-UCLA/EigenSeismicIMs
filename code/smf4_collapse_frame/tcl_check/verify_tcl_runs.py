"""Check of the runs of the original Tcl files in OpenSees 3.8.0 (Tcl) that O. F. Nemutlu made on 2026-11-25 with the check package
(built by make_package.py) against the output of the OpenSeesPy translation for the same four runs (folder reference_port of the
package, written by make_reference.py). Written independently of the comparison script inside the package. Reads text files only;
runs nothing.
usage: python3 -I verify_tcl_runs.py <folder with the recorder files of the Tcl runs> <reference_port of the package> [<out.json>]
The stored output of this script is verify_tcl_runs.json (read by code/paper_tables_smf.py)."""
import sys, os, hashlib, json
import numpy as np

TCL, REF = sys.argv[1], sys.argv[2]
CASES = [('PO', 'as_distributed'), ('PO', 'gravity_once'), ('EQ', 'as_distributed'), ('EQ', 'gravity_once')]
FILES = ['Time.out'] + ['Support%d.out' % k for k in range(1, 7)] + ['SDR%d_MF.out' % k for k in range(1, 5)]
H = np.array([180.0, 156.0, 156.0, 156.0]); NPRE = 11; NOMINAL = 3236.4535
res = {}

def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def lines(p): return open(p, 'rb').read().split(b'\n')
def tab(p):
    rows = []
    for ln in open(p, errors='replace'):
        try: r = [float(x) for x in ln.split()]
        except ValueError: continue
        if r: rows.append(r)
    n = max(set(map(len, rows)), key=list(map(len, rows)).count)
    return np.array([r for r in rows if len(r) == n])

print('1. Are the returned files copies of the reference files? (byte comparison, file by file)')
for mode, seq in CASES:
    d = 'Results_%s_%s/ResultsSubFolder' % (mode, seq); same = 0; info = []
    for f in FILES:
        a, b = os.path.join(TCL, d, f), os.path.join(REF, d, f)
        la, lb = lines(a), lines(b); ident = sha(a) == sha(b); same += ident
        ndiff = sum(1 for x, y in zip(la, lb) if x != y) if len(la) == len(lb) else None
        info.append((f, os.path.getsize(a), os.path.getsize(b), len(la) - 1, len(lb) - 1, ident, ndiff))
    print('   %s %-15s: %d of %d files byte-identical to the reference' % (mode, seq, same, len(FILES)))
    for f, sa, sb, na, nb, ident, ndiff in info:
        print('      %-13s bytes %7d / %7d   lines %5d / %5d   %s' % (f, sa, sb, na, nb, 'IDENTICAL' if ident else ('differs in %s lines' % ndiff if ndiff is not None else 'different length')))
    res['%s_%s_identical_files' % (mode, seq)] = same
    ev = [(k, os.path.getsize(os.path.join(TCL, 'Results_%s_%s/EigenAnalysis/EigenVectorsMode%d.out' % (mode, seq, k)))) for k in range(1, 5)]
    evr = [(k, os.path.getsize(p) if os.path.isfile(p) else None) for k in range(1, 5) for p in [os.path.join(REF, 'Results_%s_%s/EigenAnalysis/EigenVectorsMode%d.out' % (mode, seq, k))]]
    print('      EigenVectorsMode1-4.out bytes: returned %s | reference %s' % ([s for _, s in ev], [s for _, s in evr]))

def load(root, mode, seq):
    d = os.path.join(root, 'Results_%s_%s' % (mode, seq), 'ResultsSubFolder')
    T = tab(os.path.join(d, 'Time.out')); S = [tab(os.path.join(d, 'Support%d.out' % k)) for k in range(1, 7)]; D = [tab(os.path.join(d, 'SDR%d_MF.out' % k)) for k in range(1, 5)]
    n = min([len(T)] + [len(x) for x in S] + [len(x) for x in D])
    return dict(n=n, t=T[:n, 0], Rx=np.array([x[:n, 0] for x in S]), Ry=np.array([x[:n, 1] for x in S]), sdr=np.array([x[:n, 0] for x in D]),
                nrows=[len(T)] + [len(x) for x in S] + [len(x) for x in D])

print(); print('2. Gravity in the returned (Tcl) files: pseudo-time and sum of vertical reactions in the 11 lines written before the lateral analysis')
for mode, seq in CASES:
    c = load(TCL, mode, seq); r = load(REF, mode, seq)
    ry = c['Ry'].sum(0)[:NPRE]; t = c['t'][:NPRE]
    print('   %s %-15s pseudo-time: %s' % (mode, seq, ' '.join('%g' % v for v in t)))
    print('   %s %-15s sum Ry / %.4f kip: %s' % ('', '', NOMINAL, ' '.join('%.4f' % (v / NOMINAL) for v in ry)))
    print('      after gravity: Tcl %.3f kip, reference %.3f kip, ratio to the loads written in the file %.5f; rows per file (Tcl) %s' % (ry[-1], r['Ry'].sum(0)[NPRE - 1], ry[-1] / NOMINAL, sorted(set(c['nrows']))))
    res['%s_%s_gravity_kip' % (mode, seq)] = float(ry[-1]); res['%s_%s_gravity_ratio' % (mode, seq)] = float(ry[-1] / NOMINAL)
    res['%s_%s_pseudo_time' % (mode, seq)] = [float(t[0]), float(t[1]), float(t[-1])]; res['%s_%s_gravity_ref_kip' % (mode, seq)] = float(r['Ry'].sum(0)[NPRE - 1])

print(); print('3. Periods: EigenPeriod.out returned %s | reference %s' % (open(os.path.join(TCL, 'EigenPeriod.out')).read().split(), open(os.path.join(REF, 'EigenPeriod.out')).read().split()))
res['periods_tcl'] = [float(x) for x in open(os.path.join(TCL, 'EigenPeriod.out')).read().split()]; res['periods_ref'] = [float(x) for x in open(os.path.join(REF, 'EigenPeriod.out')).read().split()]

print(); print('4. Pushover (own implementation: base shear = -sum of horizontal reactions; roof drift = height-weighted mean of the story drifts)')
for seq in ('as_distributed', 'gravity_once'):
    cur = {}
    for nm, root in (('tcl', TCL), ('ref', REF)):
        c = load(root, 'PO', seq); x = (c['sdr'] * H[:, None]).sum(0)[NPRE:] / H.sum(); v = -c['Rx'].sum(0)[NPRE:]
        mono = np.concatenate(([True], x[1:] > np.maximum.accumulate(x)[:-1]))     # strictly increasing roof drift
        cur[nm] = (x[mono], v[mono], c['n'], x.max())
    (xt, vt, nt, mt), (xr, vr, nr, mr) = cur['tcl'], cur['ref']
    hi = min(xt[-1], xr[-1], 0.10); xg = np.linspace(0.0005, hi, 4000); dv = np.interp(xg, xt, vt) - np.interp(xg, xr, vr); j = int(np.argmax(np.abs(dv)))
    it, ir = int(np.argmax(vt)), int(np.argmax(vr))
    def x_at(x, v, i, level):
        k = np.where((np.arange(len(v)) > i) & (v <= level))[0]; return x[k[0]] if len(k) else float('nan')
    print('   %-15s steps %d / %d; max roof drift %.3f%% / %.3f%%' % (seq, nt, nr, 100 * mt, 100 * mr))
    print('      peak base shear %.3f / %.3f kip (%.4f%%); at roof drift %.4f%% / %.4f%%' % (vt[it], vr[ir], 100 * (vt[it] / vr[ir] - 1), 100 * xt[it], 100 * xr[ir]))
    print('      roof drift at 80%% of the peak %.3f%% / %.3f%%; at zero base shear %.3f%% / %.3f%%' % (100 * x_at(xt, vt, it, 0.8 * vt[it]), 100 * x_at(xr, vr, ir, 0.8 * vr[ir]), 100 * x_at(xt, vt, it, 0.0), 100 * x_at(xr, vr, ir, 0.0)))
    print('      largest difference in base shear at equal roof drift (0.05%% to %.1f%%, 4000 points): %+.4f kip at %.2f%% = %.4f%% of the peak; rms %.4f kip' % (100 * hi, dv[j], 100 * xg[j], 100 * abs(dv[j]) / vr[ir], float(np.sqrt(np.mean(dv ** 2)))))
    res['PO_%s' % seq] = dict(peak_tcl=float(vt[it]), peak_ref=float(vr[ir]), maxdiff_kip=float(abs(dv[j])), maxdiff_pct_peak=float(100 * abs(dv[j]) / vr[ir]), at_roof_pct=float(100 * xg[j]),
                              x80_tcl=float(100 * x_at(xt, vt, it, 0.8 * vt[it])), x0_tcl=float(100 * x_at(xt, vt, it, 0.0)), xpeak_tcl=float(100 * xt[it]))

print(); print('5. Earthquake (row by row; both have the same number of rows)')
for seq in ('as_distributed', 'gravity_once'):
    c = load(TCL, 'EQ', seq); r = load(REF, 'EQ', seq)
    assert c['n'] == r['n'], (c['n'], r['n'])
    dt_ = np.max(np.abs(c['t'] - r['t'])); print('   %-15s rows %d; end time %.3f / %.3f s; largest difference in the time column %.2e' % (seq, c['n'], c['t'][-1], r['t'][-1], dt_))
    out = {}
    for k in range(4):
        a, b = c['sdr'][k, NPRE:], r['sdr'][k, NPRE:]; pk = np.max(np.abs(b)); d = np.max(np.abs(a - b)); nd = int(np.sum(a != b))
        print('      story %d: peak drift %.4f%% / %.4f%%; end %.4f%% / %.4f%%; largest difference over time %.2e (%.5f%% of the peak); rows that differ %d of %d'
              % (k + 1, 100 * np.max(np.abs(a)), 100 * pk, 100 * a[-1], 100 * b[-1], d, 100 * d / pk, nd, len(a)))
        out['story%d' % (k + 1)] = dict(peak_tcl=float(100 * np.max(np.abs(a))), peak_ref=float(100 * pk), end_tcl=float(100 * a[-1]), maxdiff_pct_peak=float(100 * d / pk), rows_differ=nd)
    vx, vr_ = c['Rx'].sum(0)[NPRE:], r['Rx'].sum(0)[NPRE:]; d = np.max(np.abs(vx - vr_))
    print('      base shear: peak %.3f / %.3f kip; largest difference over time %.4f kip (%.5f%% of the peak)' % (np.max(np.abs(vx)), np.max(np.abs(vr_)), d, 100 * d / np.max(np.abs(vr_))))
    dry = np.max(np.abs(c['Ry'] - r['Ry'])); print('      vertical reactions, all six supports: largest difference over time %.4f kip' % dry)
    out['base_shear_peak_tcl'] = float(np.max(np.abs(vx))); out['base_shear_maxdiff_kip'] = float(d); res['EQ_%s' % seq] = out

json.dump(res, open(sys.argv[3], 'w'), indent=1) if len(sys.argv) > 3 else None
