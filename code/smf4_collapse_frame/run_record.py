"""Response history analysis of a ported model for one PEER .AT2 record at one or more scale factors.
usage: python run_record.py smf4b_model <file.AT2> 1.0 1.5 2.0"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, importlib, time, json, os
sys.path.insert(0, HERE)
import numpy as np
import openseespy.opensees as ops
import smf_procs as P, smf_run as R, gmio
name, path = sys.argv[1], sys.argv[2]
M = importlib.import_module(name)
acc, dt, flag = gmio.read_at2(path)
for sc in [float(x) for x in sys.argv[3:]]:
    f = R.prepare(M)
    r = f.dynamic(acc, dt, scale=sc)
    print('%s %s x%.2f: %-13s t %.1f/%.1f s  PSDR %s max %.4f  roof %.4f  PFA %.2f g  VE %.1f in/s  resid max %s  fallbacks %d  wall %.1f s' % (
        name, os.path.basename(path), sc, r['status'], r['t'], r['t_gm'] + 10, ' '.join('%.4f' % x for x in r['psdr']), r['psdr_max'], r['roof'], r['pfa_max'], r['VE'],
        '%.4f' % np.nanmax(r['resid']) if r['status'] == 'ok' else 'n/a', r['fallbacks'], r['wall']), flush=True)
