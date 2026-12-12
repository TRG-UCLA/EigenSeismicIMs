"""First-mode shape of the port (mass-normalised) against the lateral load vector stored in the original SMF4B.tcl,
which is the mass-normalised first mode computed by the authors. usage: python check_modeshape.py"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, importlib, math
sys.path.insert(0, HERE)
import openseespy.opensees as ops
import smf_procs as P, smf_run as R, smf4b_model as M
f = R.Frame(M).build(); f.eigen(4)
fm = [sum(ops.nodeMass(n)[0] for n in ops.getNodeTags() if ops.nodeMass(n)[0] > 1e-6 and abs(ops.nodeCoord(n)[1] - y) < 1.0) for y in (180.0, 336.0, 492.0, 648.0)]
print('floor masses', ['%.4f' % m for m in fm])
file = [abs(p[1]) for p in reversed(M.PUSHOVER_LOADS)]
print('file pattern        ', ['%.5f' % v for v in file], ' phi^T M phi = %.5f' % sum(m * v * v for m, v in zip(fm, file)))
phi = [abs(ops.nodeEigenvector(n, 1, 1)) for n in M.MF_FLOOR_NODES]
s = math.sqrt(sum(m * v * v for m, v in zip(fm, phi)))
print('port, before gravity', ['%.5f' % (v / s) for v in phi], ' raw phi^T M phi = %.5f' % (s * s))
f.gravity(); f.eigen(4)
phi = [abs(ops.nodeEigenvector(n, 1, 1)) for n in M.MF_FLOOR_NODES]
s = math.sqrt(sum(m * v * v for m, v in zip(fm, phi)))
print('port, after gravity ', ['%.5f' % (v / s) for v in phi])
