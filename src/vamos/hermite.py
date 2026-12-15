"""Multidimensional Hermite polynomials H(I; b, Q) = d^I exp(b.h + h.Q.h / 2) at h = 0, by the recurrence
H((r, I)) = b_r H(I) + sum_s Q_{r, I_s} H(I \\ s), evaluated level by level (|I| = 0, 1, ...) with gathers.

A program is built once from the index lists omega_nu of the generator's monomials. Contracting with the coefficients l_nu gives
G = sum_nu l_nu H(omega_nu) and, with derivs, its gradient and Hessian in b (dH(I)/db_j = n_j(I) H(I \\ j)). The coefficients are
an argument at run time, so time-dependent generators reuse one program.
"""
from collections import Counter

import jax.numpy as jnp
import numpy as np


def remove(I, j):
    i = I.index(j)
    return I[:i] + I[i + 1:]


class HermiteProgram:
    def __init__(self, lists, dim, derivs=True):
        """lists: sorted index tuples (one per monomial) over range(dim); derivs: also the b-gradient and b-Hessian."""
        rows = []  # (derivative key, monomial, multiplicity, node)
        for m, om in enumerate(lists):
            rows.append(((), m, 1, om))
            for j, nj in Counter(om).items() if derivs else ():
                r1 = remove(om, j)
                rows.append(((j,), m, nj, r1))
                for k, nk in Counter(r1).items():
                    rows.append(((j, k), m, nj * nk, remove(r1, k)))
        need, stack = set(), [I for *_, I in rows] + [()]
        while stack:
            I = stack.pop()
            if I not in need:
                need.add(I)
                stack += [I[1:]] + [remove(I[1:], j) for j in set(I[1:])] if I else []
        self.nodes = sorted(need, key=lambda I: (len(I), I))
        index = {I: n for n, I in enumerate(self.nodes)}
        self.levels = []
        for n in range(1, len(self.nodes[-1]) + 1):
            lvl = [I for I in self.nodes if len(I) == n]
            tms = [[(m, I[0], index[remove(I[1:], j)]) for j, m in Counter(I[1:]).items()] for I in lvl]
            R = max(map(len, tms))
            pad = lambda k: np.array([[t[k] for t in ts] + [0] * (R - len(ts)) for ts in tms], int).reshape(len(lvl), R)  # noqa: E731
            js = np.array([list(Counter(I[1:])) + [0] * (R - len(set(I[1:]))) for I in lvl], int).reshape(len(lvl), R)
            self.levels.append((np.array([I[0] for I in lvl]), np.array([index[I[1:]] for I in lvl]),
                                pad(0).astype(float), pad(1), js, pad(2)))
        self.dim, self.derivs, self.n_mon = dim, derivs, len(lists)
        table = lambda key_len: [r for r in rows if len(r[0]) == key_len]  # noqa: E731
        arr = lambda rs, f: np.array([f(r) for r in rs], int)  # noqa: E731
        r0, r1, r2 = table(0), table(1), table(2)
        self.c0 = (arr(r0, lambda r: index[r[3]]), arr(r0, lambda r: r[1]), np.array([r[2] for r in r0], float))
        self.g = (arr(r1, lambda r: r[0][0]), arr(r1, lambda r: index[r[3]]), arr(r1, lambda r: r[1]),
                  np.array([r[2] for r in r1], float))
        self.h = (arr(r2, lambda r: r[0][0]), arr(r2, lambda r: r[0][1]), arr(r2, lambda r: index[r[3]]),
                  arr(r2, lambda r: r[1]), np.array([r[2] for r in r2], float))

    def values(self, b, Q):
        """All nodes H(I); Q is the matrix or a function (i, j) -> Q_ij of static index arrays."""
        q = Q if callable(Q) else (lambda i, j: Q[i, j])
        H = jnp.ones(1, b.dtype)
        for first, rest, m, qi, qj, idx in self.levels:
            H = jnp.concatenate([H, b[first] * H[rest] + jnp.sum(m * q(qi, qj) * H[idx], 1)])
        return H

    def weights(self, coef):
        """Per-entry weights of the contractions for the monomial coefficients coef (n_mon,): computed once per evaluation."""
        w0 = self.c0[2] * coef[self.c0[1]]
        if not self.derivs:
            return (w0,)
        return w0, self.g[3] * coef[self.g[2]], self.h[4] * coef[self.h[3]]

    def contract(self, H, w):
        """G, and with derivs its gradient (dim,) and its Hessian entries at the static positions (self.h[0], self.h[1])."""
        G = jnp.sum(w[0] * H[self.c0[0]])
        if not self.derivs:
            return G
        j, n = self.g[0], self.g[1]
        return G, jnp.zeros(self.dim, H.dtype).at[j].add(w[1] * H[n]), w[2] * H[self.h[2]]
