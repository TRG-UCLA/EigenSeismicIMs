"""Collapse intensities of the 44 far-field components (the paper's incremental dynamic analysis, gravity loads applied once)
expressed as Sa(T, 5%) at the first-mode period published for the bare four-story frame (1.51 s; Elkady and Lignos 2014, 2015,
Table III) instead of the model's own period. The scale factor at collapse is unchanged; only the ordinate that it multiplies
changes. Reads stored results and the record files; runs no structural analysis.
usage: python3 cap_at_published_period.py <results_smf.json> <folder that holds NGA####/*.AT2> <out.json>"""
import sys, os, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gmio
from ida import sa_exact
RES, REC, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
recs = json.load(open(RES))['collapse']['records']
T1, TPUB = 1.432048512512361, 1.51
rows = []
for q in recs:
    p = glob.glob(os.path.join(REC, 'NGA%04d' % q['rsn'], q['file']))
    assert len(p) == 1, (q['file'], p)
    acc, dt, flag = gmio.read_at2(p[0])
    s1 = sa_exact(acc, dt, T1); s2 = sa_exact(acc, dt, TPUB)
    assert abs(s1 / q['sa1'] - 1) < 2e-3, (q['file'], s1, q['sa1'])
    rows.append((q['file'], q['cap'], q['scale'], s1, s2, q['scale'] * s2))
cap1 = np.array([r[1] for r in rows]); cap2 = np.array([r[5] for r in rows]); ratio = np.array([r[4] / r[3] for r in rows])
def stats(c): return np.median(c), float(np.exp(np.mean(np.log(c)))), float(np.std(np.log(c), ddof=1)), float(np.std(np.log(c), ddof=0))
for nm, c in (('Sa(T1 = 1.432 s), as in the paper', cap1), ('Sa(1.51 s), the period published for the bare model', cap2)):
    med, gm, b1, b0 = stats(c)
    print('%-52s counted median %.3f g   geometric mean %.3f g   log-std %.3f (n-1) / %.3f (n)   min %.2f max %.2f' % (nm, med, gm, b1, b0, c.min(), c.max()))
print('ratio Sa(1.51)/Sa(1.432) of the unscaled components: median %.3f, range %.3f to %.3f' % (np.median(ratio), ratio.min(), ratio.max()))
print('published (Elkady and Lignos 2014, 2015, Table IV, 4-story bare model): 1.030 g, beta_RTR 0.45')
json.dump(dict(T1=T1, T_pub=TPUB, cap_T1=cap1.tolist(), cap_Tpub=cap2.tolist(), files=[r[0] for r in rows]), open(OUT, 'w'), indent=1)
