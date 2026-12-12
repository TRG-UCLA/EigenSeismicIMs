"""Drivers for the OpenSeesPy port of the Elkady-Lignos archetype frames: eigenvalue, gravity, pushover and dynamic analysis.
The sequence and the settings follow the original Tcl file (eigenvalues before gravity; gravity in 10 load steps; Rayleigh
damping from modes I and J assigned by regions; Newmark average acceleration with KrylovNewton and the EnergyIncr test)."""
import math, time
import numpy as np
import openseespy.opensees as ops
import smf_procs as P

SUPPORTS = [110, 120, 130, 140, 150, 160]

class Frame:
    def __init__(self, M, quiet=True):
        self.M = M; self.I = M.INPUT
        self.floors = M.MF_FLOOR_NODES; self.egf = M.EGF_FLOOR_NODES
        self.h = [self.I['Floor2'] - self.I['Floor1']] + [self.I['Floor%d' % (k + 1)] - self.I['Floor%d' % k] for k in range(2, self.I['NStory'] + 1)]
        self.H = self.I['HBuilding']
        self.mass = None
    def build(self):
        self.M.build(ops, P)
        m = 0.0
        for n in ops.getNodeTags():
            mm = ops.nodeMass(n)
            if mm and mm[0] > 1e-6: m += mm[0]
        self.mass = m
        self.h_arr = np.array(self.h)
        ys = [self.I['Floor%d' % k] for k in range(2, self.I['NStory'] + 2)]
        self.floor_mass = np.array([sum(ops.nodeMass(n)[0] for n in ops.getNodeTags() if ops.nodeMass(n)[0] > 1e-6 and abs(ops.nodeCoord(n)[1] - y) < 1.0) for y in ys])
        return self
    def eigen(self, n=4):
        ops.wipeAnalysis(); ops.constraints('Plain')
        lam = ops.eigen(n)
        self.w = [math.sqrt(x) for x in lam]; self.T = [2 * math.pi / w for w in self.w]
        self.phi = [[ops.nodeEigenvector(nd, k + 1, 1) for nd in self.floors] for k in range(n)]
        return self.T
    def gravity(self):
        ops.timeSeries('Linear', 100); ops.pattern('Plain', 100, 100)
        for nd, fx, fy, mz in self.M.GRAVITY_LOADS: ops.load(nd, fx, fy, mz)
        ops.wipeAnalysis(); ops.constraints('Plain'); ops.numberer('RCM'); ops.system('BandGeneral')
        ops.test('NormDispIncr', 1.0e-5, 60); ops.algorithm('Newton'); ops.integrator('LoadControl', 0.1); ops.analysis('Static')
        ok = ops.analyze(10)
        ops.loadConst('-time', 0.0)
        ops.reactions()
        self.Rv = [ops.nodeReaction(n, 2) for n in SUPPORTS]; self.Rh = [ops.nodeReaction(n, 1) for n in SUPPORTS]
        self.W = -sum(g[2] for g in self.M.GRAVITY_LOADS)
        return ok
    def drifts(self):
        d = [ops.nodeDisp(n, 1) for n in self.floors]
        return [(d[0]) / self.h[0]] + [(d[k] - d[k - 1]) / self.h[k] for k in range(1, len(d))]
    def base_shear(self):
        ops.reactions(); return -sum(ops.nodeReaction(n, 1) for n in SUPPORTS)
    def pushover(self, drift_max=0.10, dincr=0.005, every=20):
        ops.timeSeries('Linear', 222); ops.pattern('Plain', 222, 222)
        for nd, fx, fy, mz in self.M.PUSHOVER_LOADS: ops.load(nd, fx, fy, mz)
        c = self.M.PUSHOVER_CTRL_NODE
        ops.wipeAnalysis(); ops.constraints('Plain'); ops.numberer('RCM'); ops.system('UmfPack')
        ops.test('EnergyIncr', 1.0e-8, 6, 0); ops.algorithm('Newton'); ops.integrator('DisplacementControl', c, 1, dincr); ops.analysis('Static')
        out = [(0.0, 0.0, [0.0] * len(self.floors))]; n = int(drift_max * self.H / dincr); fails = 0
        for i in range(n):
            ok = ops.analyze(1)
            if ok != 0:
                for tol, it, alg, frac in [(1e-6, 50, 'Newton', 0.1), (1e-6, 200, 'KrylovNewton', 0.1), (1e-5, 500, 'KrylovNewton', 0.05), (1e-4, 1000, 'KrylovNewton', 0.01),
                                           (1e-3, 1000, 'NewtonLineSearch', 0.01)]:
                    ops.test('EnergyIncr', tol, it, 0); ops.algorithm(alg); ops.integrator('DisplacementControl', c, 1, dincr * frac)
                    ok = 0
                    for _ in range(int(round(1 / frac))):
                        ok = ops.analyze(1)
                        if ok != 0: break
                    if ok == 0: break
                fails += 1
                ops.test('EnergyIncr', 1.0e-8, 6, 0); ops.algorithm('Newton'); ops.integrator('DisplacementControl', c, 1, dincr)
                if ok != 0: break
            if (i + 1) % every == 0 or i == n - 1:
                out.append((ops.nodeDisp(c, 1) / self.H, self.base_shear(), self.drifts()))
        self.po_fails = fails
        return out
    def damping(self, zeta=0.02, i=1, j=3):
        n = self.I['n']; wi, wj = self.w[i - 1], self.w[j - 1]
        a0 = zeta * 2.0 * wi * wj / (wi + wj); a1 = zeta * 2.0 / (wi + wj); a1_mod = a1 * (1.0 + n) / n
        ops.region(1, '-ele', *self.M.REGION_ELASTIC_ELEMENTS, '-rayleigh', 0.0, 0.0, a1_mod, 0.0)
        ops.region(2, '-node', *self.M.REGION_MASS_NODES, '-rayleigh', a0, 0.0, 0.0, 0.0)
        ops.region(3, '-eleRange', *self.M.REGION_SPRING_RANGE, '-rayleigh', 0.0, 0.0, a1_mod / 10, 0.0)
        self.ray = (a0, a1, a1_mod)

    def dynamic(self, acc_g, dt, scale=1.0, zeta=0.02, sdr_collapse=0.15, t_free=10.0, dt_analysis=None, max_wall=600.0):
        """Response history analysis after gravity; port of the EQ branch of the model file and of DynamicAnalysisCollapseSolverX.
        acc_g: ground acceleration in g at spacing dt. Analysis step dt/2 as in the original unless dt_analysis is given.
        Collapse: any story drift of the moment frame or of the gravity frame beyond sdr_collapse (0.15 in the original call).
        If no fallback restores convergence the run stops with status 'not converged' (the original instead continues with a
        fixed number of iterations and accepts the unconverged steps)."""
        I = self.I; g = I['g']
        self.damping(zeta, I['DampModeI'], I['DampModeJ'])
        acc = np.asarray(acc_g, float) * scale
        ops.timeSeries('Path', 200, '-dt', dt, '-values', *acc.tolist(), '-factor', g)
        ops.pattern('UniformExcitation', 200, 1, '-accel', 200)
        dta = dt_analysis or 0.5 * dt
        t_gm = dt * len(acc); t_end = t_gm + t_free; nsteps = int(round(t_end / dta))
        tt = dt * np.arange(len(acc))
        ag = lambda t: float(np.interp(t, tt, acc, right=0.0))
        def base():
            ops.test('EnergyIncr', 1.0e-3, 100, 0); ops.algorithm('KrylovNewton'); ops.integrator('Newmark', 0.50, 0.25)
        ops.wipeAnalysis(); ops.constraints('Plain'); ops.numberer('RCM'); ops.system('UmfPack'); base(); ops.analysis('Transient')
        nf = len(self.floors); fm = self.floor_mass
        pk = np.zeros(nf); pk_egf = np.zeros(nf); pfa = np.zeros(nf); EI = 0.0; roof = 0.0
        status = 'ok'; fallbacks = 0; t0 = time.time(); t_now = 0.0; v_prev = np.zeros(nf); a_prev = 0.0
        ladder = [(1.0e-3, 100, ('KrylovNewton',), 0.5), (1.0e-2, 100, ('KrylovNewton',), 1.0), (1.0e-2, 200, ('KrylovNewton', '-initial'), 0.5),
                  (1.0e-2, 200, ('KrylovNewton',), 0.2), (1.0e-2, 100, ('KrylovNewton', '-initial'), 0.1), (1.0e-2, 100, ('KrylovNewton',), 0.02),
                  (1.0e-2, 500, ('NewtonLineSearch',), 0.02), (1.0e-1, 500, ('KrylovNewton', '-initial'), 0.02)]
        for i in range(nsteps):
            ok = ops.analyze(1, dta)
            if ok != 0:
                fallbacks += 1
                for tol, it, alg, frac in ladder:                       # complete this step with smaller steps and looser settings
                    ops.test('EnergyIncr', tol, it, 0); ops.algorithm(*alg)
                    target = (i + 1) * dta; ok = 0
                    while ops.getTime() < target - 1e-12 and ok == 0:
                        ok = ops.analyze(1, min(frac * dta, target - ops.getTime()))
                    if ok == 0: break
                base()
            d = np.array([ops.nodeDisp(n, 1) for n in self.floors]); e = np.array([ops.nodeDisp(n, 1) for n in self.egf])
            sdr = np.abs(np.diff(np.concatenate(([0.0], d))) / self.h_arr); sdr_e = np.abs(np.diff(np.concatenate(([0.0], e))) / self.h_arr)
            pk = np.maximum(pk, sdr); pk_egf = np.maximum(pk_egf, sdr_e); roof = max(roof, abs(d[-1]) / self.H)
            if ok != 0:
                status = 'not converged'; break
            t_now = ops.getTime(); a_now = ag(t_now)
            v = np.array([ops.nodeVel(n, 1) for n in self.floors])
            EI += -0.5 * dta * g * (a_prev * float(fm @ v_prev) + a_now * float(fm @ v))        # relative input energy, kip-in
            v_prev, a_prev = v, a_now
            pfa = np.maximum(pfa, np.abs(np.array([ops.nodeAccel(n, 1) for n in self.floors]) / g + a_now))
            if max(sdr.max(), sdr_e.max()) > sdr_collapse:
                status = 'collapse'; break
            if time.time() - t0 > max_wall:
                status = 'time limit'; break
        resid = sdr * np.sign(np.diff(np.concatenate(([0.0], d)))) if status == 'ok' else np.full(nf, np.nan)
        return dict(status=status, t=ops.getTime(), t_gm=t_gm, psdr=pk.tolist(), psdr_max=float(pk.max()), psdr_egf_max=float(pk_egf.max()), roof=roof,
                    pfa=pfa.tolist(), pfa_max=float(pfa.max()), EI=EI, VE=math.sqrt(2.0 * max(EI, 0.0) / self.mass), resid=np.abs(resid).tolist(),
                    fallbacks=fallbacks, wall=time.time() - t0, dta=dta, scale=scale)

def prepare(M, n_eig=4):
    f = Frame(M).build(); f.eigen(n_eig); ok = f.gravity()
    if ok != 0: raise RuntimeError('gravity analysis failed')
    return f
