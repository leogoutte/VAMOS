"""Fock-space reference solutions (numpy/scipy only): truncated operators, a dense-rho Lindblad integrator for the same (H, c_ops)
as vamos (time-dependent terms included), partial traces and Wigner functions of density matrices."""
from math import factorial

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

from .operators import Operator, jumps, terms


def operator_matrix(op, dims):
    """Sparse matrix of a polynomial operator on the truncated Fock space dims (mode 0 = first tensor factor)."""
    ops = []
    for m, n in enumerate(dims):
        a = sp.diags(np.sqrt(np.arange(1, n)), 1, format="csr")
        ops.append(sp.kron(sp.kron(sp.identity(int(np.prod(dims[:m]))), a), sp.identity(int(np.prod(dims[m + 1:]))), "csr"))
    D = int(np.prod(dims))
    out = sp.csr_matrix((D, D), dtype=complex)
    for word, c in Operator.lift(op).terms.items():
        term = c * sp.identity(D, complex, "csr")
        for m, dag in word:
            term = term @ (ops[m].conj().T if dag else ops[m])
        out = out + term
    return out.tocsr()


def ket(state, dims):
    """Fock-space ket of a superposition of coherent states (vamos.states.InitialState with amps)."""
    if state.amps is None:
        raise ValueError("the exact reference needs a superposition of coherent states (vamos.states)")
    psi = 0
    for u, betas in state.amps:
        v = np.ones(1)
        for b, n in zip(betas, dims):
            k = np.arange(n)
            v = np.kron(v, np.exp(-abs(b) ** 2 / 2) * b ** k / np.sqrt([float(factorial(int(j))) for j in k]))
        psi = psi + u * v
    return psi / np.linalg.norm(psi)


def _coefficient(f, t):
    return 1.0 if f is None else complex(f(t))


def mesolve(H, psi0, tlist, c_ops=None, e_ops=None, dims=None, rtol=1e-8, atol=1e-10, progress=False):
    """Dense-rho Lindblad evolution, d rho/dt = K rho + (K rho)^dag + sum_k L_k rho L_k^dag with K = -i H - sum_k L_k^dag L_k / 2.
    H, c_ops: as for vamos; psi0: InitialState, ket or density matrix; e_ops: list or dict of Operators or callables f(t, rho).
    Returns (expect, final rho) with expect a list (or dict) of arrays over tlist."""
    hs = [(operator_matrix(h, dims), f) for h, f in terms(H)]
    Ls = [[(operator_matrix(l, dims), f) for l, f in L] for L in jumps(c_ops)]
    LdL = [[(La, Lb.conj().T @ La, fa, fb) for La, fa in L for Lb, fb in L] for L in Ls]
    D = int(np.prod(dims))
    rho = psi0 if isinstance(psi0, np.ndarray) else ket(psi0, dims)
    rho = np.outer(rho, rho.conj()) if rho.ndim == 1 else np.asarray(rho, complex)
    names, ops = (list(e_ops), list(e_ops.values())) if isinstance(e_ops, dict) else (None, list(e_ops or []))
    mats = [operator_matrix(o, dims) if isinstance(o, Operator) else o for o in ops]

    def measure(t, r):
        return [np.trace((m @ r)) if sp.issparse(m) else m(t, r) for m in mats]

    def rhs(t, y):
        r = y.reshape(D, D)
        K = sum(-1j * _coefficient(f, t) * h for h, f in hs)
        for terms_ in LdL:
            for _, BA, fa, fb in terms_:
                K = K - 0.5 * _coefficient(fa, t) * np.conj(_coefficient(fb, t)) * BA
        Kr = K @ r
        out = Kr + Kr.conj().T
        for L in Ls:
            Lt = sum(_coefficient(f, t) * l for l, f in L)
            out += Lt @ (Lt @ r).conj().T
        return out.ravel()

    tlist = np.asarray(tlist, float)
    vals = [measure(tlist[0], rho)]
    y = rho.ravel()
    for k, (t0, t1) in enumerate(zip(tlist[:-1], tlist[1:])):
        y = solve_ivp(rhs, (t0, t1), y, method="DOP853", t_eval=[t1], rtol=rtol, atol=atol).y[:, -1]
        r = y.reshape(D, D)
        y = (0.5 * (r + r.conj().T)).ravel()
        vals.append(measure(t1, y.reshape(D, D)))
        if progress and (k + 1) % max(1, len(tlist) // 20) == 0:
            print(f"  exact t = {t1:g}", flush=True)
    ex = [np.array([v[j] for v in vals]) for j in range(len(mats))]
    ex = [e.real if np.iscomplexobj(e) and np.abs(e.imag).max() < 1e-10 * max(1.0, np.abs(e).max()) else e for e in ex]
    return (dict(zip(names, ex)) if names is not None else ex), y.reshape(D, D)


def parity(dims, modes=None):
    """Sparse diagonal exp(i pi sum_{j in modes} n_j) (default: all modes), usable as an e_op of mesolve."""
    n = np.indices(dims).reshape(len(dims), -1)
    modes = range(len(dims)) if modes is None else np.atleast_1d(modes)
    return sp.diags((-1.0) ** n[list(modes)].sum(0)).tocsr()


def reduce(rho, dims, keep):
    """Partial trace keeping the modes `keep` (in that order)."""
    M = len(dims)
    keep = list(np.atleast_1d(keep))
    r = np.einsum(rho.reshape(list(dims) * 2), list(range(M)) + [M + k if k in keep else k for k in range(M)],
                  keep + [M + k for k in keep])
    dk = int(np.prod([dims[k] for k in keep]))
    return r.reshape(dk, dk)


def wigner(rho, q, p):
    """Wigner function of a single-mode density matrix on the grid, W[i_p, i_q], with a = (q + i p)/sqrt(2) and int dq dp W = 1
    (iterative Laguerre recursion)."""
    N = rho.shape[0]
    X, P = np.meshgrid(q, p)
    A = (X + 1j * P) / np.sqrt(2)
    Wl = [np.exp(-2 * abs(A) ** 2) / np.pi]
    W = np.real(rho[0, 0]) * np.real(Wl[0])
    for n in range(1, N):
        Wl.append(2 * A * Wl[n - 1] / np.sqrt(n))
        W = W + 2 * np.real(rho[0, n] * Wl[n])
    for m in range(1, N):
        temp = Wl[m].copy()
        Wl[m] = (2 * np.conj(A) * temp - np.sqrt(m) * Wl[m - 1]) / np.sqrt(m)
        W = W + np.real(rho[m, m] * Wl[m])
        for n in range(m + 1, N):
            temp2 = (2 * A * Wl[n - 1] - np.sqrt(m) * temp) / np.sqrt(n)
            temp, Wl[n] = Wl[n].copy(), temp2
            W = W + 2 * np.real(rho[m, n] * Wl[n])
    return W
