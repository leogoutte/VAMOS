"""Multi-Gaussian states and their observables, all in closed form.

For W = sum_k Re[c_k N(xi; z_k, A_k)] and a polynomial operator O with Weyl symbol O_W(xi), <O> = int W O_W is a sum of Gaussian
moments continued to complex centres, E_k[xi^I] = H(I; z_k, A_k) (hermite.py).
"""
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from .hermite import HermiteProgram
from .operators import Operator
from .phasespace import index_list, weyl


@lru_cache(maxsize=256)
def _expect_fn(key, M):
    sym = weyl(Operator(dict(key)), M)
    if not sym:
        return lambda c, z, A: 0.0
    keys = list(sym)
    prog = HermiteProgram([index_list((x, (0,) * 2 * M)) for x in keys], 4 * M, derivs=False)
    index = {L: n for n, L in enumerate(prog.nodes)}
    nodes = np.array([index[index_list((x, (0,) * 2 * M))] for x in keys])
    coef = np.array([sym[x] for x in keys])
    one = jax.vmap(lambda z, A: prog.values(z, A)[nodes] @ coef)

    @jax.jit
    def f(c, z, A):
        return 0.5 * (jnp.sum(c * one(z, A)) + jnp.sum(c.conj() * one(z.conj(), A)))
    return f


def expect_fn(op, M):
    """Jitted (c, z, A) -> <op> for a polynomial operator on M modes."""
    return _expect_fn(tuple(sorted(Operator.lift(op).terms.items())), M)


def _gauss(v, C):
    """N(v; 0, C) for complex v (..., k) and real C (..., k, k)."""
    q = np.einsum("...i,...ij,...j->...", v, np.linalg.inv(C), v)
    return np.exp(-0.5 * q) / np.sqrt(np.linalg.det(2 * np.pi * C))


def _coords(modes):
    return [i for m in modes for i in (2 * m, 2 * m + 1)]


class State:
    """Multi-Gaussian Wigner function W = sum_k Re[c_k N(xi; z_k, A_k)] (c: (K,), z: (K, 2M) complex, A: (K, 2M, 2M))."""

    def __init__(self, c, z, A):
        self.c, self.z, self.A = np.asarray(c, complex), np.asarray(z, complex), np.asarray(A, float)
        self.M = self.z.shape[1] // 2

    @classmethod
    def from_params(cls, ans, eta):
        return cls(*(np.asarray(x) for x in ans.components(jnp.asarray(eta))))

    @classmethod
    def concat(cls, states):
        return cls(*(np.concatenate([getattr(s, k) for s in states]) for k in ("c", "z", "A")))

    def __len__(self):
        return len(self.c)

    def __repr__(self):
        return f"State(M={self.M}, {len(self)} Gaussians, trace={self.trace():.6f})"

    def trace(self):
        return float(np.sum(self.c.real))

    def expect(self, op):
        """<op> for a polynomial operator op (vamos Operator); complex unless op is Hermitian."""
        v = complex(expect_fn(op, self.M)(self.c, self.z, self.A))
        return v.real if abs(v.imag) <= 1e-12 * max(1.0, abs(v)) else v

    def reduce(self, modes):
        """Marginal on the given modes (partial trace)."""
        ix = _coords(np.atleast_1d(modes))
        return State(self.c, self.z[:, ix], self.A[:, ix][:, :, ix])

    def overlap(self, other):
        """Tr(rho_self rho_other) = (2 pi)^M int W_self W_other."""
        C = self.A[:, None] + other.A[None]
        s = 0.0
        for zo, co in ((other.z, other.c), (other.z.conj(), other.c.conj())):
            s = s + np.sum(self.c[:, None] * co[None] * _gauss(self.z[:, None] - zo[None], C))
        return float(0.5 * np.real(s)) * (2 * np.pi) ** self.M

    def purity(self):
        return self.overlap(self)

    def parity(self, modes=None):
        """<exp(i pi sum_{j in modes} n_j)> = pi^k W_modes(0) (default: all modes)."""
        s = self if modes is None else self.reduce(modes)
        Ai = np.linalg.inv(s.A)
        q = np.einsum("ki,kij,kj->k", s.z, Ai, s.z)
        _, logdet = np.linalg.slogdet(s.A)
        return float(np.sum(np.real(s.c * np.exp(-0.5 * q - s.M * np.log(2) - 0.5 * logdet))))

    def wigner(self, q, p, mode=0):
        """Reduced single-mode Wigner function on the grid, W[i_p, i_q], normalized to int dq dp = 1."""
        s = self.reduce([mode])
        X = np.stack(np.meshgrid(q, p, indexing="ij"), -1)[None] - s.z[:, None, None]
        e = np.einsum("kabi,kij,kabj->kab", X, np.linalg.inv(s.A), X)
        return np.real(np.einsum("k,kab->ab", s.c / (2 * np.pi * np.sqrt(np.linalg.det(s.A))), np.exp(-0.5 * e))).T


# ---------------------------------------------------------------- observables for e_ops (callables of (t, state))

def parity(modes=None):
    """e_op: parity of the given modes (default: all)."""
    return lambda t, state: state.parity(modes)


def wigner(q, p, mode=0):
    """e_op: reduced single-mode Wigner function on the grid at every saved time."""
    return lambda t, state: state.wigner(q, p, mode)
