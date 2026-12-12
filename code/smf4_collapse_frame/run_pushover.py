"""Pushover of one or more ported models to a given roof drift ratio; results go to results/pushover_4b_4cg.json
(or to the file named in the environment variable PO_OUT).
usage: python run_pushover.py 0.10 smf4b_model smf4cg_model"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, importlib, time, json
sys.path.insert(0, HERE)
import openseespy.opensees as ops
import smf_procs as P, smf_run as R
out = {}
for name in sys.argv[2:]:
    M = importlib.import_module(name)
    f = R.prepare(M)
    t0 = time.time()
    po = f.pushover(drift_max=float(sys.argv[1]), dincr=0.005, every=40)
    W = f.mass * M.INPUT['g']
    vmax = max(po, key=lambda r: r[1])
    print('%s: T1 %.3f s, seismic weight %.0f kip (mass x g), gravity load %.0f kip, %d points, %d step repairs, %.0f s' % (name, f.T[0], W, f.W, len(po), f.po_fails, time.time() - t0))
    print('   peak base shear %.1f kip = %.3f W at roof drift %.2f%%; last point roof drift %.2f%%, V = %.1f kip (%.0f%% of peak)' % (
        vmax[1], vmax[1] / W, 100 * vmax[0], 100 * po[-1][0], po[-1][1], 100 * po[-1][1] / vmax[1]))
    for rd in (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10):
        r = min(po, key=lambda q: abs(q[0] - rd))
        print('   roof drift %5.2f%%  V/W %.3f  story drifts %% %s' % (100 * r[0], r[1] / W, ' '.join('%5.2f' % (100 * d) for d in r[2])))
    out[name] = dict(T=f.T, W=W, po=po)
json.dump(out, open(os.environ.get('PO_OUT', os.path.join(HERE, 'results', 'pushover_4b_4cg.json')), 'w'))
