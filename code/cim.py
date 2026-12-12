"""cim.py -- composite intensity measures by generalised eigen-decomposition (core routines).

Notation (as in the paper): x = ln(IM vector) (n,), d_k = ln(demand k), S = cov(x), c_k = cov(x, d_k),
composite z = a'x.  J(a) = sum_k lam_k beta_k(a)^2 is minimised by the leading eigenvector of  N a = nu S a,
N = sum_k lam_k c_k c_k'.
"""
import numpy as np
from scipy.linalg import eigh
from scipy import stats

def ols(z, d):
    """Cloud regression d = alpha + kappa z + eps. Returns alpha, kappa, beta (ddof=2), R2."""
    zc = z - z.mean(); dc = d - d.mean()
    kappa = (zc @ dc) / (zc @ zc); alpha = d.mean() - kappa * z.mean()
    e = dc - kappa * zc
    return alpha, kappa, np.sqrt(e @ e / (len(d) - 2)), 1 - (e @ e) / (dc @ dc)

def ols_multi(Z, d):
    X = np.column_stack([np.ones(len(d)), Z])
    b, *_ = np.linalg.lstsq(X, d, rcond=None)
    e = d - X @ b
    return b, np.sqrt(e @ e / (len(d) - X.shape[1])), 1 - (e @ e) / np.sum((d - d.mean()) ** 2), e

def moments(X, D):
    Xc = X - X.mean(0); Dc = D - D.mean(0); n = len(X)
    return Xc.T @ Xc / (n - 1), Dc.T @ Xc / (n - 1), Dc.var(0, ddof=1)      # S, C (rows c_k), s2

def unit_var(a, S):
    return a / np.sqrt(a @ S @ a)

def separate_optima(S, C):
    """Rows: efficiency-optimal weights a_k* = S^-1 c_k, scaled to unit-variance composites."""
    A = np.linalg.solve(S, C.T).T
    return np.array([unit_var(a, S) for a in A])

def joint_eigen(S, C, lam):
    """Generalised eigenproblem (sum_k lam_k c_k c_k') a = nu S a. Returns eigenvalues (descending) and
    S-orthonormal eigenvectors (columns), signed to correlate positively with the demands."""
    Nm = (C.T * lam) @ C
    nu, V = eigh(Nm, S)
    o = np.argsort(-nu); nu = nu[o]; V = V[:, o]
    for j in range(V.shape[1]):
        V[:, j] = unit_var(V[:, j], S)
        if V[:, j] @ C.sum(0) < 0: V[:, j] *= -1
    return nu, V

def reduced_eigen(S, C, lam):
    """m x m form: (Lambda_e G) gamma = nu gamma, with G = A S A' and Lambda_e = diag(lam_k e_k), e_k = c_k'S^-1 c_k."""
    A = separate_optima(S, C); Gm = A @ S @ A.T
    e = np.einsum('ki,ki->k', np.linalg.solve(S, C.T).T, C)
    w, U = np.linalg.eig(np.diag(lam * e) @ Gm)
    o = np.argsort(-w.real); w = w.real[o]; U = U.real[:, o]
    a = unit_var(A.T @ U[:, 0], S)
    if a @ C.sum(0) < 0: a = -a
    return w, a, A, Gm, e

def dispersions(z, D):
    return np.array([ols(z, D[:, k])[2] for k in range(D.shape[1])])

def resid_r2(e, M, lnR):
    """Share of residual variance explained by magnitude and log-distance (effect-size measure of insufficiency)."""
    Xs = np.column_stack([np.ones(len(e)), M, lnR]); b = np.linalg.lstsq(Xs, e, rcond=None)[0]
    return 1 - np.sum((e - Xs @ b) ** 2) / np.sum((e - e.mean()) ** 2)

def suff_pvalues(e, M, lnR):
    return stats.linregress(M, e).pvalue, stats.linregress(lnR, e).pvalue

def baker_jayaram(T1, T2):
    """Baker & Jayaram (2008) correlation of spectral-acceleration residuals at two periods."""
    Tmin, Tmax = min(T1, T2), max(T1, T2)
    C1 = 1 - np.cos(np.pi / 2 - 0.366 * np.log(Tmax / max(Tmin, 0.109)))
    C2 = 1 - 0.105 * (1 - 1 / (1 + np.exp(100 * Tmax - 5))) * ((Tmax - Tmin) / (Tmax - 0.0099)) if Tmax < 0.2 else 0.0
    C3 = C2 if Tmax < 0.109 else C1
    C4 = C1 + 0.5 * (np.sqrt(C3) - C3) * (1 + np.cos(np.pi * Tmin / 0.109))
    if Tmax < 0.109: return C2
    if Tmin > 0.109: return C1
    if Tmax < 0.2: return min(C2, C4)
    return C4
