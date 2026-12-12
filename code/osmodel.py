"""MDOF-LU nonlinear shear-building model (HAZUS-based; Lu et al. 2014; NHERI SimCenter 'MDOF-LU'),
re-implemented in OpenSeesPy from SimCenterBackendApplications (createSAM/MDOF-LU and performSIMULATION/openSees).
Units: N, m, kg, s."""
import os, tempfile, numpy as np
import openseespy.opensees as ops

# HAZUS high-code rows used here (id type minStory maxStory | Props[0..9] | damage x4 | T1 T2 hos damp),
# copied from SimCenterBackendApplications/modules/createSAM/MDOF-LU/data/HazusData.txt
HAZUS_HIGH = {
    'C1H': dict(Ay=0.098, eta=0.180809, C=1000, gamma=0.5, eta_soft=-0.001, alpha=3.0, beta=1.0, a_k=0.4, omega=0.2,
                damage=(0.0025, 0.005, 0.015, 0.04), T1=0.120833, T2=0.33333, hos=3.05, damp=0.07),
    'S1H': dict(Ay=0.098, eta=0.181032, C=1000, gamma=1.0, eta_soft=-0.001, alpha=3.0, beta=1.0, a_k=0.0, omega=0.2,
                damage=(0.003, 0.006, 0.015, 0.04), T1=0.17, T2=0.33333, hos=3.66, damp=0.05),
}

def alpha1(n):
    return 1.0 if n <= 1 else 0.09117 / n ** 3 - 0.3037 / n ** 2 + 0.402 / n + 0.8106

def lam(n):
    return 0.4053 * n * n + 0.405 * n + 0.1869

class MDOFLU:
    def __init__(self, htype='C1H', nstory=8, area=1.0, g=9.8):
        p = HAZUS_HIGH[htype]; self.p = p; self.htype = htype; self.n = n = nstory
        self.h = p['hos']; self.zeta = p['damp']
        self.m = area * 1000.0
        self.T0 = n * p['T1']
        self.K0 = 4 * np.pi ** 2 * lam(n) * self.m / self.T0 ** 2
        i = np.arange(n)
        r = 1.0 - (i + 1) * i / (n * (n + 1.0))
        self.Sy = p['Ay'] * alpha1(n) * self.m * g * n * r
        self.dy = self.Sy / self.K0
        self.e2 = self.Sy / self.K0 + (p['alpha'] - 1) * self.Sy / p['eta'] / self.K0
        self.e3 = np.where(self.e2 >= 1.0, 10 * self.e2, 1.0)

    def build(self):
        p = self.p; n = self.n
        ops.wipe(); ops.model('basic', '-ndm', 1, '-ndf', 1)
        ops.node(1, 0.0); ops.fix(1, 1)
        for i in range(n):
            ops.node(i + 2, 0.0, '-mass', self.m)
            Sy, a = self.Sy[i], p['alpha']
            ops.uniaxialMaterial('Hysteretic', i + 1, Sy, self.dy[i], a * Sy, self.e2[i], a * Sy, self.e3[i],
                                 -p['beta'] * Sy, -p['beta'] * self.dy[i], -p['beta'] * a * Sy, -p['beta'] * self.e2[i],
                                 -p['beta'] * a * Sy, -self.e3[i], p['gamma'], p['gamma'], 0.0, 0.0, p['a_k'])
            ops.element('zeroLength', i + 1, i + 1, i + 2, '-mat', i + 1, '-dir', 1, '-doRayleigh', 1)

    def periods(self, k=3):
        self.build(); lamb = ops.eigen(k)
        T = 2 * np.pi / np.sqrt(np.array(lamb)); ops.wipe(); return T

    def run(self, acc, dt, tmpdir=None, tag='x', modes=(1, 3), damp='initial'):
        """acc: ground acceleration (m/s^2). Returns dict with peak demands; ok flag for convergence.
        damp: stiffness to which the stiffness-proportional part of the Rayleigh damping is attached: 'initial' (the paper) or
        'committed' (tangent stiffness at the last converged step; used only by damping_check.py)."""
        if tmpdir is None: tmpdir = '/dev/shm' if os.path.isdir('/dev/shm') else tempfile.gettempdir()
        n = self.n; self.build()
        lamb = np.array(ops.eigen(max(modes))); w = np.sqrt(lamb)
        wi, wj = w[modes[0] - 1], w[modes[1] - 1]
        a0, a1 = self.zeta * 2 * wi * wj / (wi + wj), 2 * self.zeta / (wi + wj)
        if damp == 'initial': ops.rayleigh(a0, 0.0, a1, 0.0)
        elif damp == 'committed': ops.rayleigh(a0, 0.0, 0.0, a1)
        else: raise ValueError(damp)
        ops.timeSeries('Path', 1, '-dt', dt, '-values', *acc.tolist())
        ops.pattern('UniformExcitation', 1, 1, '-accel', 1)
        fd = os.path.join(tmpdir, 'd_%s.out' % tag); fa = os.path.join(tmpdir, 'a_%s.out' % tag); fv = os.path.join(tmpdir, 'v_%s.out' % tag)
        ops.recorder('EnvelopeElement', '-file', fd, '-ele', *range(1, n + 1), 'deformation')
        ops.recorder('EnvelopeNode', '-file', fa, '-timeSeries', 1, '-node', *range(2, n + 2), '-dof', 1, 'accel')
        ops.recorder('Node', '-file', fv, '-precision', 8, '-node', *range(2, n + 2), '-dof', 1, 'vel')
        ops.constraints('Plain'); ops.numberer('Plain'); ops.system('BandGeneral')
        ops.test('NormDispIncr', 1e-8, 30); ops.algorithm('Newton'); ops.integrator('Newmark', 0.5, 0.25); ops.analysis('Transient')
        nsteps = len(acc); ok = ops.analyze(nsteps, dt)
        if ok != 0:                                   # fall back: finish the record with smaller steps and a more robust algorithm
            t_end = nsteps * dt
            ops.algorithm('NewtonLineSearch'); ops.test('NormDispIncr', 1e-7, 200)
            while ops.getTime() < t_end - 1e-9:
                if ops.analyze(1, dt / 10.0) != 0:
                    ops.algorithm('ModifiedNewton', '-initial')
                    if ops.analyze(1, dt / 50.0) != 0: break
                    ops.algorithm('NewtonLineSearch')
            ok = 0 if ops.getTime() >= t_end - 1e-6 else 1
        resid = np.array([abs(ops.nodeDisp(i + 2, 1) - (ops.nodeDisp(i + 1, 1) if i > 0 else 0.0)) for i in range(n)])
        ops.wipe()
        d = np.loadtxt(fd)[2]; a = np.loadtxt(fa)[2]
        v = np.fromfile(fv, sep=' ').reshape(-1, n)
        nv = min(len(v), nsteps - 1)          # recorder row k is the state at t=(k+1)dt, where the input is acc[k+1]
        EI = -np.sum(acc[1:nv + 1, None] * v[:nv] * self.m) * dt / (n * self.m) if ok == 0 else np.nan
        for f in (fd, fa, fv):
            try: os.remove(f)
            except OSError: pass
        return dict(ok=ok, drift=d / self.h, pfa=a, psdr=d.max() / self.h, pfa_max=a.max(), EI=EI, mu=(d / self.dy).max(), resid=resid.max() / self.h)
