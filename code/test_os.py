import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from osmodel import *
import gm_sim as gs
for ht in ('C1H', 'S1H'):
    b = MDOFLU(ht, 8)
    print(ht, "T0 (HAZUS) = %.3f s; OpenSees periods:" % b.T0, np.round(b.periods(), 3), "| story yield drift (%%): %s | Vy/W = %.4f | e2/dy = %.1f" % (
        np.round(100 * b.dy / b.h, 3), b.Sy[0] / (b.n * b.m * 9.8), b.e2[0] / b.dy[0]))
b = MDOFLU('C1H', 8)
rng = np.random.default_rng(3); n = 12
M = np.array([6.0, 6.5, 7.0, 7.5, 7.8, 7.0, 6.5, 7.2, 7.9, 6.8, 7.4, 6.2]); R = np.array([30., 20, 15, 10, 8, 40, 5, 25, 15, 10, 5, 12])
acc = gs.simulate_batch(M, R, np.full(n, 80.), np.full(n, .04), np.zeros(n), np.zeros(n), rng) * 0.01   # m/s^2
print("record length", acc.shape)
t0 = time.time(); out = [b.run(acc[i], gs.DT, tag='t%d' % i) for i in range(n)]; t1 = time.time()
print("OpenSees: %.2f s per record (nt=%d)" % ((t1 - t0) / n, acc.shape[1]))
for i, o in enumerate(out):
    print("M%.1f R%2.0f  ok=%d PSDR=%.3f%% mu=%.2f PFA=%.3fg VE=%.1f cm/s resid=%.3f%%" % (M[i], R[i], o['ok'], 100 * o['psdr'], o['mu'], o['pfa_max'] / 9.81, 100 * np.sqrt(2 * o['EI']), 100 * o['resid']))
# cross-check against the independent explicit integrator in the elastic range (scale motion down so nothing yields)
sb = gs.ShearBuilding(ns=8, T1=b.T0, Cy=50.0, alpha=0.03, xi=b.zeta, h=b.h * 100, taper=0.0)
small = acc[:4] * 1e-3
o_np = sb.run(small * 100.0)   # cm/s^2
for i in range(4):
    o = b.run(small[i], gs.DT, tag='e%d' % i)
    print("elastic check %d: PSDR OpenSees %.4e vs explicit %.4e (ratio %.4f) | PFA %.4e vs %.4e m/s2 (ratio %.4f) | EI ratio %.4f" % (
        i, o['psdr'], o_np['psdr'][i], o['psdr'] / o_np['psdr'][i], o['pfa_max'], o_np['pfa'][i] / 100, o['pfa_max'] / (o_np['pfa'][i] / 100), o['EI'] / (o_np['EI'][i] / 1e4)))
