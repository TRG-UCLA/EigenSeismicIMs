"""Collapse capacity as a criterion for composite intensity measures (Section 2.6 of the paper, Proposition 6).
Y holds, for each record, the logarithms of the candidate IMs at the scale that causes collapse; p holds the degree of
homogeneity of each IM under amplitude scaling (1 for peak and spectral values and CAV, 2 for Arias intensity, 0 for durations)."""
import numpy as np

def collapse_cov(Y):
    return np.atleast_2d(np.cov(np.asarray(Y, float).T))

def beta_c(a, Sc, p):
    """Dispersion of the collapse capacity of the composite with exponents a, per unit degree of homogeneity."""
    a = np.asarray(a, float); p = np.asarray(p, float)
    return float(np.sqrt(a @ Sc @ a) / abs(p @ a))

def collapse_optimum(Sc, p):
    """Exponents that minimise beta_c, normalised to unit degree of homogeneity, and the minimum beta_c."""
    p = np.asarray(p, float); w = np.linalg.solve(Sc, p); q = float(p @ w)
    return w / q, float(1.0 / np.sqrt(q))

def collapse_eigen(Sc, p):
    """The same optimum from the rank-one generalised eigenproblem (p p^T) v = nu Sc v; returns (nu_1, exponents)."""
    from scipy.linalg import eigh
    p = np.asarray(p, float); nu, V = eigh(np.outer(p, p), Sc); v = V[:, -1]
    return float(nu[-1]), v / float(p @ v)

def collapse_direct(Sc, p, x0=None):
    """Direct numerical minimisation of beta_c over exponents of unit degree (independent check). Needs p[0] != 0."""
    from scipy.optimize import minimize
    p = np.asarray(p, float); n = len(p)
    full = lambda u: np.concatenate([[(1.0 - p[1:] @ u) / p[0]], u])
    f = lambda u: full(u) @ Sc @ full(u)
    r = minimize(f, np.zeros(n - 1) if x0 is None else x0, method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-14, maxiter=20000, maxfev=20000))
    return full(r.x), float(np.sqrt(r.fun))
