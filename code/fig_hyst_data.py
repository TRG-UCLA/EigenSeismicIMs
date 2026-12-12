"""One strong record through the OpenSees model, recording first-story shear and drift for the model figure."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import openseespy.opensees as ops
import gm_sim as gs
from osmodel import MDOFLU
import tempfile
FD = os.path.join(tempfile.gettempdir(), 'h_d.out'); FF = os.path.join(tempfile.gettempdir(), 'h_f.out')
OUT = sys.argv[1]
b = MDOFLU('C1H', 8)
rng = np.random.default_rng(11)
MAG, RJB, E1 = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
acc = gs.simulate_batch(np.array([MAG]), np.array([RJB]), np.array([80.]), np.array([.04]), np.array([E1]), np.zeros(1), rng)[0] * 0.01
n = b.n; b.build()
w = np.sqrt(np.array(ops.eigen(3)))
ops.rayleigh(b.zeta * 2 * w[0] * w[2] / (w[0] + w[2]), 0.0, 2 * b.zeta / (w[0] + w[2]), 0.0)
ops.timeSeries('Path', 1, '-dt', gs.DT, '-values', *acc.tolist()); ops.pattern('UniformExcitation', 1, 1, '-accel', 1)
ops.recorder('Element', '-file', FD, '-ele', 1, 4, 'deformation'); ops.recorder('Element', '-file', FF, '-ele', 1, 4, 'force')
ops.constraints('Plain'); ops.numberer('Plain'); ops.system('BandGeneral'); ops.test('NormDispIncr', 1e-8, 30); ops.algorithm('Newton')
ops.integrator('Newmark', 0.5, 0.25); ops.analysis('Transient')
ok = ops.analyze(len(acc), gs.DT); ops.wipe()
d = np.loadtxt(FD); f = np.loadtxt(FF)
print("ok", ok, "shapes", d.shape, f.shape, "max drift %% story1 %.2f" % (100 * np.abs(d[:, 0]).max() / b.h))
np.savez(OUT, mag=MAG, rjb=RJB, d=d, f=f, acc=acc, dt=gs.DT, dy=b.dy, Sy=b.Sy, e2=b.e2, alpha=b.p['alpha'], h=b.h, W=b.n * b.m * 9.8)
