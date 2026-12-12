"""Synthetic ground motions (stochastic point-source method) and nonlinear MDOF response.
Units: cm, s. All routines are vectorised across records."""
import numpy as np

G = 981.0
DT = 0.005

# ---------------------------------------------------------------- ground motion
_FA = np.array([0.01, 0.09, 0.16, 0.51, 0.84, 1.25, 2.26, 3.17, 6.05, 16.6, 61.2])
_AA = np.array([1.00, 1.10, 1.18, 1.42, 1.58, 1.74, 2.06, 2.25, 2.58, 3.13, 4.00])

def site_amp(f):
    """Generic rock crustal amplification (Boore & Joyner 1997 style table)."""
    return np.exp(np.interp(np.log(np.clip(f, 0.01, 61.2)), np.log(_FA), np.log(_AA)))

def corner_freq(M, dsig, beta=3.5):
    M0 = 10.0 ** (1.5 * M + 16.05)
    return 4.9e6 * beta * (dsig / M0) ** (1.0 / 3.0)

def eff_dist(M, Rjb):
    h = 10.0 ** (-0.05 + 0.15 * M)          # finite-fault pseudo-depth
    return np.sqrt(Rjb ** 2 + h ** 2)

def fas(f, M, Reff, dsig, kappa, beta=3.5, rho=2.8):
    """Fourier acceleration spectrum (cm/s). f:(nf,), others broadcastable (nrec,1)."""
    M0 = 10.0 ** (1.5 * M + 16.05)
    fc = corner_freq(M, dsig, beta)
    C = 0.55 * 0.707 * 2.0 / (4 * np.pi * rho * (beta * 1e5) ** 3 * 1e5)
    src = C * M0 * (2 * np.pi * f) ** 2 / (1.0 + (f / fc) ** 2)
    Z = np.where(Reff <= 40.0, 1.0 / Reff, (1.0 / 40.0) * np.sqrt(40.0 / Reff))
    Q = 180.0 * np.maximum(f, 0.1) ** 0.45
    path = Z * np.exp(-np.pi * f * Reff / (Q * beta))
    site = site_amp(f) * np.exp(-np.pi * kappa * f)
    fsafe = np.maximum(f, 1e-6)
    lowcut = 1.0 / np.sqrt(1.0 + (0.05 / fsafe) ** 8)
    return src * path * site * lowcut

def durations(M, Rjb, dsig, dfac=1.0):
    Reff = eff_dist(M, Rjb)
    Tgm = (1.0 / corner_freq(M, dsig) + 0.05 * Reff) * dfac
    return Tgm

KNOT_F = np.geomspace(0.05, 40.0, 18)

def gp_cholesky(sig, L):
    """Spectral-shape random field over ln f: exponential covariance, std sig, correlation length L."""
    lf = np.log(KNOT_F)
    C = sig ** 2 * np.exp(-np.abs(lf[:, None] - lf[None, :]) / L)
    return np.linalg.cholesky(C + 1e-12 * np.eye(len(lf)))

def _interp_matrix(f):
    lf = np.log(np.clip(f, KNOT_F[0], KNOT_F[-1])); lk = np.log(KNOT_F)
    j = np.clip(np.searchsorted(lk, lf) - 1, 0, len(lk) - 2)
    w = (lf - lk[j]) / (lk[j + 1] - lk[j])
    W = np.zeros((len(f), len(lk)))
    W[np.arange(len(f)), j] = 1 - w; W[np.arange(len(f)), j + 1] = w
    return W

def simulate_batch(M, Rjb, dsig, kappa, e1, e2, rng, dt=DT, dfac=None, gk=None):
    """Return acc (nrec, nt) in cm/s^2."""
    nrec = len(M)
    Reff = eff_dist(M, Rjb)
    Tgm = durations(M, Rjb, dsig, 1.0 if dfac is None else dfac)
    teta = 2.0 * Tgm
    nt = int(np.ceil((1.3 * teta.max() + 6.0) / dt))
    nt += nt % 2
    t = np.arange(nt) * dt
    eps, eta = 0.2, 0.05
    b = -eps * np.log(eta) / (1.0 + eps * (np.log(eps) - 1.0))
    c = b / eps
    a = (np.e / eps) ** b
    tt = t[None, :] / teta[:, None]
    w = a * tt ** b * np.exp(-c * tt)
    w *= np.clip((1.3 - tt) / 0.1, 0.0, 1.0)            # smooth cut-off beyond 1.2-1.3 t_eta
    x = rng.standard_normal((nrec, nt)) * w
    X = np.fft.rfft(x, axis=1)
    f = np.fft.rfftfreq(nt, dt)
    X /= np.sqrt(np.mean(np.abs(X) ** 2, axis=1, keepdims=True))
    A = fas(f[None, :], M[:, None], Reff[:, None], dsig[:, None], kappa[:, None])
    lf = np.log10(np.clip(f, 0.1, 30.0))
    A = A * np.exp(e1[:, None] + e2[:, None] * lf[None, :])   # random site term (level + tilt)
    if gk is not None:
        A = A * np.exp(gk @ _interp_matrix(f).T)              # random spectral-shape field
    acc = np.fft.irfft(X * A / dt, n=nt, axis=1)
    return acc

# ---------------------------------------------------------------- intensity measures
def sdof_coeffs(T, xi, dt):
    w = 2 * np.pi / np.asarray(T, float)
    wd = w * np.sqrt(1 - xi ** 2)
    e = np.exp(-xi * w * dt); s = np.sin(wd * dt); c = np.cos(wd * dt)
    k = w ** 2
    r = xi / np.sqrt(1 - xi ** 2)
    A = e * (r * s + c)
    B = e * s / wd
    C = (1 / k) * (2 * xi / (w * dt) + e * (((1 - 2 * xi ** 2) / (wd * dt) - r) * s - (1 + 2 * xi / (w * dt)) * c))
    D = (1 / k) * (1 - 2 * xi / (w * dt) + e * (((2 * xi ** 2 - 1) / (wd * dt)) * s + (2 * xi / (w * dt)) * c))
    Ap = -e * (w / np.sqrt(1 - xi ** 2)) * s
    Bp = e * (c - r * s)
    Cp = (1 / k) * (-1 / dt + e * ((w / np.sqrt(1 - xi ** 2) + r / dt) * s + c / dt))
    Dp = (1 / (k * dt)) * (1 - e * (r * s + c))
    return A, B, C, D, Ap, Bp, Cp, Dp, k

def response_spectrum(acc, T, xi=0.05, dt=DT):
    """Pseudo-spectral acceleration (cm/s^2), exact piecewise-linear recursion. acc:(nrec,nt)."""
    A, B, C, D, Ap, Bp, Cp, Dp, k = sdof_coeffs(T, xi, dt)
    nrec, nt = acc.shape
    u = np.zeros((nrec, len(k))); v = np.zeros_like(u); umax = np.zeros_like(u)
    p = -acc
    for i in range(nt - 1):
        p0 = p[:, i, None]; p1 = p[:, i + 1, None]
        un = A * u + B * v + C * p0 + D * p1
        v = Ap * u + Bp * v + Cp * p0 + Dp * p1
        u = un
        np.maximum(umax, np.abs(u), out=umax)
    return umax * k

def basic_ims(acc, dt=DT):
    pga = np.abs(acc).max(axis=1)
    vel = np.cumsum(acc, axis=1) * dt
    pgv = np.abs(vel).max(axis=1)
    cav = np.abs(acc).sum(axis=1) * dt
    e = np.cumsum(acc ** 2, axis=1) * dt
    ia = np.pi / (2 * G) * e[:, -1]
    en = e / e[:, -1:]
    t5 = (en < 0.05).sum(axis=1) * dt
    t95 = (en < 0.95).sum(axis=1) * dt
    return pga, pgv, cav, ia, t95 - t5

# ---------------------------------------------------------------- structure
class ShearBuilding:
    def __init__(self, ns=8, T1=1.0, Cy=0.15, alpha=0.03, xi=0.05, h=350.0, taper=0.5):
        self.ns, self.h, self.alpha = ns, h, alpha
        m = np.ones(ns)
        kk = 1.0 - taper * np.arange(ns) / (ns - 1)
        K = self._K(kk)
        w2 = np.linalg.eigvalsh(K)                      # unit masses
        scale = (2 * np.pi / T1) ** 2 / w2[0]
        self.k = kk * scale
        self.m = m
        self.K = self._K(self.k)
        w2, phi = np.linalg.eigh(self.K)
        self.w = np.sqrt(w2); self.T = 2 * np.pi / self.w; self.phi = phi
        hi = np.arange(1, ns + 1) * h
        fpat = m * hi / np.sum(m * hi)
        psi = np.cumsum(fpat[::-1])[::-1]
        self.Vy = Cy * G * m.sum() * psi
        self.dy = self.Vy / self.k
        w1, w3 = self.w[0], self.w[2]
        a0 = 2 * xi * w1 * w3 / (w1 + w3); a1 = 2 * xi / (w1 + w3)
        self.C = a0 * np.diag(m) + a1 * self.K
        g1 = phi[:, 0]
        self.Gamma = (g1 @ m) / (g1 @ (m * g1))
        self.modal_mass_ratio = (g1 @ m) ** 2 / (g1 @ (m * g1)) / m.sum()

    def _K(self, k):
        ns = len(k); K = np.zeros((ns, ns))
        for i in range(ns):
            K[i, i] += k[i]
            if i + 1 < ns:
                K[i, i] += k[i + 1]; K[i, i + 1] -= k[i + 1]; K[i + 1, i] -= k[i + 1]
        return K

    def run(self, acc, dt=DT):
        """Explicit central difference, bilinear story springs. Returns dict of peak demands."""
        nrec, nt = acc.shape
        ns, m, k, al = self.ns, self.m, self.k, self.alpha
        Mm = np.diag(m)
        Linv = np.linalg.inv(Mm / dt ** 2 + self.C / (2 * dt))
        Bm = Mm / dt ** 2 - self.C / (2 * dt)
        ke = (1 - al) * k; Fye = (1 - al) * self.Vy
        u = np.zeros((nrec, ns)); up = np.zeros_like(u); dp = np.zeros_like(u)
        dmax = np.zeros_like(u); amax = np.zeros_like(u)
        EI = np.zeros(nrec); EH = np.zeros(nrec)
        delta = np.zeros_like(u); fe_prev = np.zeros_like(u)
        LT = Linv.T; BT = Bm.T
        c2 = 2 * m / dt ** 2
        for n in range(nt):
            delta[:, 0] = u[:, 0]; delta[:, 1:] = u[:, 1:] - u[:, :-1]
            fe = np.clip(ke * (delta - dp), -Fye, Fye)
            dp_new = delta - fe / ke
            EH += np.sum(0.5 * (fe + fe_prev) * (dp_new - dp), axis=1)   # plastic work
            dp = dp_new; fe_prev = fe
            fs = al * k * delta + fe
            fn = fs.copy(); fn[:, :-1] -= fs[:, 1:]
            ag = acc[:, n, None]
            un = (-m * ag - fn + c2 * u - up @ BT) @ LT
            v = (un - up) / (2 * dt)
            aabs = (un - 2 * u + up) / dt ** 2 + ag
            np.maximum(dmax, np.abs(delta), out=dmax)
            np.maximum(amax, np.abs(aabs), out=amax)
            EI += -(ag[:, 0]) * (v @ m) * dt
            up = u; u = un
        return dict(psdr=dmax.max(axis=1) / self.h, drift_by_story=dmax / self.h,
                    pfa=amax.max(axis=1), pfa_by_floor=amax,
                    EI=EI / m.sum(), EH=EH / m.sum(),
                    mu=(dmax / self.dy).max(axis=1), resid=np.abs(dp).max(axis=1) / self.h)
