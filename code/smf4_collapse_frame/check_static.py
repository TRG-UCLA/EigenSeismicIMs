"""Periods, mass and gravity equilibrium of one or more ported models.
usage: python check_static.py smf4b_model [smf4cg_model ...]"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, importlib
sys.path.insert(0, HERE)
import openseespy.opensees as ops
import smf_procs as P, smf_run as R
for name in sys.argv[1:]:
    M = importlib.import_module(name)
    f = R.Frame(M).build()
    T = f.eigen(4); phi0 = list(f.phi[0])
    ok = f.gravity()
    T2 = f.eigen(4)
    print('%-18s nodes %d ele %d | mass %.4f | T before gravity %s | after %s | gravity ok %d, sum Rv %.2f of %.2f, sum Rh %.1e, max drift %.1e' % (
        name, len(ops.getNodeTags()), len(ops.getEleTags()), f.mass, ' '.join('%.3f' % t for t in T), ' '.join('%.3f' % t for t in T2), ok, sum(f.Rv), f.W, sum(f.Rh),
        max(abs(d) for d in f.drifts())))
    print('   mode 1 before gravity at floors (roof = 1): %s | lateral load pattern stored in the original file: %s' % (' '.join('%.4f' % (x / phi0[-1]) for x in phi0),
          ' '.join('%.4f' % (p[1] / M.PUSHOVER_LOADS[0][1]) for p in reversed(M.PUSHOVER_LOADS))))
