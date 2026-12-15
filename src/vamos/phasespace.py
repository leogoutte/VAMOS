"""Lindblad master equation -> Wigner-space differential operator (Bopp correspondence, hbar = 1).

Phase space is xi = (q_1, p_1, ..., q_M, p_M) with a_j = (q_j + i p_j) / sqrt(2). A differential operator is a dict
{(xpow, dpow): coefficient} meaning coefficient * xi^xpow d^dpow, derivatives acting first (normal ordered).
"""
from collections import defaultdict
from math import comb, factorial

import jax.numpy as jnp
import numpy as np

from .operators import Operator, jumps, terms


def _commute(dpow, xpow):
    """d^dpow xi^xpow = sum_f f xi^x' d^d'."""
    out = [((), (), 1)]
    for n, m in zip(dpow, xpow):
        one = [(m - k, n - k, comb(n, k) * factorial(m) // factorial(m - k)) for k in range(min(n, m) + 1)]
        out = [(x + (a,), d + (b,), f * g) for x, d, f in out for a, b, g in one]
    return out


def compose(A, B):
    """Product A B of two normal-ordered differential operators."""
    out = defaultdict(complex)
    for (xa, da), ca in A.items():
        for (xb, db), cb in B.items():
            for x, dd, f in _commute(da, xb):
                out[(tuple(np.add(xa, x)), tuple(np.add(dd, db)))] += ca * cb * f
    return dict(out)


def _add(*ops):
    out = defaultdict(complex)
    for c, op in ops:
        for k, v in op.items():
            out[k] += c * v
    return dict(out)


def _bopp(mode, dag, left, d):
    """a rho -> (alpha + d_alpha*/2), rho a -> (alpha - d_alpha*/2), a^dag rho -> (alpha* - d_alpha/2), rho a^dag -> (alpha* + d_alpha/2)."""
    e = lambda i: tuple(int(k == i) for k in range(d))  # noqa: E731
    z, q, p, s = (0,) * d, 2 * mode, 2 * mode + 1, 1 / np.sqrt(2)
    conj = -1 if dag else 1
    sgn = (1 if left else -1) * conj
    return {(e(q), z): s, (e(p), z): 1j * conj * s, (z, e(q)): 0.5 * sgn * s, (z, e(p)): 0.5j * sgn * conj * s}


def bopp(op, M, left=True):
    """Differential operator of O rho (left) or rho O (right) acting on the Wigner function."""
    d = 2 * M
    out = []
    for w, c in Operator.lift(op).terms.items():
        acc = {((0,) * d, (0,) * d): 1.0}
        for mode, dag in (w if left else reversed(w)):
            acc = compose(acc, _bopp(mode, dag, left, d))
        out.append((c, acc))
    return _add(*out)


def weyl(op, M):
    """Weyl symbol of an operator as {xpow: complex coefficient} (left Bopp operator applied to 1)."""
    return {x: c for (x, dp), c in bopp(op, M).items() if not any(dp) and abs(c) > 1e-14}


def adjoint(gen):
    """L2 adjoint, (xi^I d^J)^dag = (-d)^J xi^I, normal ordered."""
    out = defaultdict(complex)
    for (x, dd), c in gen.items():
        for xx, d2, f in _commute(dd, x):
            out[(xx, d2)] += (-1) ** sum(dd) * c * f
    return dict(out)


def index_list(key):
    """(xpow, dpow) -> sorted multiset of source indices: coordinates 0..d-1 (insertions), d..2d-1 (derivatives)."""
    x, dp = key
    d = len(x)
    return tuple(i for i, n in enumerate(x) for _ in range(n)) + tuple(d + i for i, n in enumerate(dp) for _ in range(n))


class Generator:
    """Real Wigner generator L_W(t) = sum_nu l_nu(t) xi^I_nu d^J_nu with l(t) = static + sum_p f_p(t) pieces[p].

    keys: monomials (xpow, dpow); lists: their index multisets; static (n,), pieces (P, n), funcs: P real functions of t."""

    def __init__(self, keys, static, pieces=(), funcs=(), M=None):
        self.keys, self.funcs = list(keys), list(funcs)
        self.static = np.asarray(static, float)
        self.pieces = np.asarray(pieces, float).reshape(len(self.funcs), len(self.keys))
        self.M = M if M is not None else len(self.keys[0][0]) // 2
        self.lists = [index_list(k) for k in self.keys]

    @property
    def is_static(self):
        return not self.funcs

    def coefficients(self, t=0.0):
        """l(t) as a JAX array (t may be traced)."""
        c = jnp.asarray(self.static)
        for f, p in zip(self.funcs, self.pieces):
            c = c + jnp.real(f(t)) * p
        return c

    def at(self, t=0.0):
        """{key: coefficient} at time t (numpy)."""
        c = np.asarray(self.coefficients(t))
        return {k: v for k, v in zip(self.keys, c) if v != 0}

    def monomials(self, t=0.0):
        """[(coefficient, X indices, D indices)] at time t."""
        d = 2 * self.M
        return [(v, tuple(i for i in I if i < d), tuple(i - d for i in I if i >= d))
                for v, I in zip(np.asarray(self.coefficients(t)), self.lists) if v != 0]


def lindblad(H, c_ops=None, M=None, tol=1e-12):
    """Generator of d rho/dt = -i[H(t), rho] + sum_k D[L_k(t)] rho. H and every L_k are Operators or QuTiP-style lists
    [O0, [O1, f1], ...]; D[sum_a g_a L_a] = sum_ab g_a g_b* D_ab with D_ab rho = L_a rho L_b^dag - {L_b^dag L_a, rho}/2."""
    from .operators import n_modes
    hs, cs = terms(H if H is not None else 0), jumps(c_ops)
    M = M or max(1, n_modes([op for op, _ in hs], [op for L in cs for op, _ in L]))
    pieces = [(_add((-1j, bopp(h, M, True)), (1j, bopp(h, M, False))), f) for h, f in hs]
    for L in cs:
        for La, fa in L:
            for Lb, fb in L:
                LbLa = Lb.dag() * La
                D = _add((1, compose(bopp(La, M, True), bopp(Lb.dag(), M, False))),
                         (-0.5, bopp(LbLa, M, True)), (-0.5, bopp(LbLa, M, False)))
                pieces.append((D, _product(fa, fb)))
    static = _add(*[(1, G) for G, f in pieces if f is None])
    timed = [(G, f) for G, f in pieces if f is not None]
    keys = sorted({k for k, v in static.items() if abs(v) > tol} | {k for G, _ in timed for k, v in G.items() if abs(v) > tol})
    if not keys:
        keys = [((0,) * 2 * M, (0,) * 2 * M)]
    vec = lambda G: np.array([G.get(k, 0.0) for k in keys])  # noqa: E731
    s = vec(static)
    rows, funcs = [], []
    for G, f in timed:
        g = vec(G)
        for part, sign, fn in ((g.real, 1.0, jnp.real), (g.imag, -1.0, jnp.imag)):
            if np.abs(part).max() > tol:
                rows.append(sign * part)
                funcs.append(lambda t, f=f, fn=fn: fn(f(t)))
    # the imaginary parts must cancel (Hermitian H, Lindblad form); check at a generic time
    t0 = 0.37
    imag = s.imag + sum((np.asarray(np.imag(f(t0) * vec(G))) for G, f in timed), np.zeros(len(keys)))
    if np.abs(imag).max() > 1e-8 * max(1.0, np.abs(s).max()):
        raise ValueError("the Wigner generator is not real: is H Hermitian, and are the time-dependent terms paired with "
                         "their conjugates?")
    return Generator(keys, s.real, rows, funcs, M)


def _product(fa, fb):
    if fa is None and fb is None:
        return None
    one = lambda t: 1.0  # noqa: E731
    fa, fb = fa or one, fb or one
    return lambda t: fa(t) * jnp.conj(fb(t))


def gram_tensor(gen, pairs=None):
    """Sparse bilinear map l -> coefficients of L^dag L: (keys of L^dag L, (i, j, k, value)) with
    (L^dag L)_k = sum value l_i l_j over the entries; pairs restricts (i, j) (default: all)."""
    pairs = pairs if pairs is not None else [(i, j) for i in range(len(gen.keys)) for j in range(len(gen.keys))]
    acc = defaultdict(float)
    for i, j in pairs:
        for k, v in compose(adjoint({gen.keys[i]: 1.0}), {gen.keys[j]: 1.0}).items():
            if v != 0:
                acc[(i, j, k)] += v.real
    keys = sorted({k for _, _, k in acc})
    index = {k: n for n, k in enumerate(keys)}
    I, J, K = (np.array(v, int) for v in zip(*[(i, j, index[k]) for i, j, k in acc])) if acc else (np.zeros(0, int),) * 3
    return keys, (I, J, K, np.array(list(acc.values())))
