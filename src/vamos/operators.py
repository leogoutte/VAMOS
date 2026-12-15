"""Polynomials in bosonic ladder operators, and the QuTiP-style list format for time dependence.

    a, b = destroy(0), destroy(1)
    H = g2 * (a.dag() ** 2 * b + a ** 2 * b.dag())
    H_t = [H, [b.dag(), f], [b, lambda t: jnp.conj(f(t))]]   # H(t) = H + f(t) b^dag + f*(t) b

Coefficient functions are called inside JIT-compiled code with a JAX scalar t: write them with jax.numpy.
"""
from collections import defaultdict
from numbers import Number

import numpy as np


class Operator:
    """Polynomial in a_j, a_j^dag stored as {word: coefficient}, word = ((mode, dagger), ...) in operator order."""

    __array_ufunc__ = None  # numpy scalars defer to Operator.__rmul__

    def __init__(self, terms=None):
        self.terms = {w: complex(c) for w, c in dict(terms or {}).items() if c != 0}

    @staticmethod
    def lift(x):
        return x if isinstance(x, Operator) else Operator({(): complex(x)})

    def __add__(self, other):
        out = defaultdict(complex, self.terms)
        for w, c in Operator.lift(other).terms.items():
            out[w] += c
        return Operator(out)

    __radd__ = __add__

    def __neg__(self):
        return Operator({w: -c for w, c in self.terms.items()})

    def __sub__(self, other):
        return self + (-Operator.lift(other))

    def __rsub__(self, other):
        return Operator.lift(other) - self

    def __mul__(self, other):
        out = defaultdict(complex)
        for w1, c1 in self.terms.items():
            for w2, c2 in Operator.lift(other).terms.items():
                out[w1 + w2] += c1 * c2
        return Operator(out)

    def __rmul__(self, other):
        return Operator.lift(other) * self

    def __truediv__(self, x):
        return self * (1 / x)

    def __pow__(self, n):
        out = Operator.lift(1)
        for _ in range(n):
            out = out * self
        return out

    def dag(self):
        return Operator({tuple((m, 1 - s) for m, s in reversed(w)): np.conj(c) for w, c in self.terms.items()})

    @property
    def n_modes(self):
        return 1 + max((m for w in self.terms for m, _ in w), default=-1)

    def __repr__(self):
        name = lambda m, s: f"a{m}" + "'" * s  # noqa: E731
        words = [f"({c:.4g})" + "".join("*" + name(m, s) for m, s in w) for w, c in self.terms.items()]
        return "Operator(" + (" + ".join(words) or "0") + ")"


def destroy(mode):
    """Annihilation operator a_mode."""
    return Operator({((mode, 0),): 1.0})


def create(mode):
    return destroy(mode).dag()


def num(mode):
    return create(mode) * destroy(mode)


def identity():
    return Operator.lift(1.0)


def _is_coefficient(f):
    return callable(f) or isinstance(f, Number)


def terms(spec):
    """Operator or QuTiP-style list [O0, [O1, f1], ...] -> [(Operator, f or None)]; constant coefficients are folded in."""
    if isinstance(spec, (Operator, Number)):
        return [(Operator.lift(spec), None)]
    if len(spec) == 2 and isinstance(spec[0], Operator) and _is_coefficient(spec[1]) and not isinstance(spec[1], Operator):
        spec = [spec]
    out = []
    for item in spec:
        if isinstance(item, (Operator, Number)):
            out.append((Operator.lift(item), None))
        else:
            op, f = item
            out.append((op * f, None) if isinstance(f, Number) else (Operator.lift(op), f))
    return out


def jumps(c_ops):
    """List of collapse operators, each an Operator, [L, f] (L(t) = f(t) L) or a list of such terms (their sum)."""
    if c_ops is None:
        return []
    if isinstance(c_ops, Operator):
        c_ops = [c_ops]
    return [terms(L) for L in c_ops]


def n_modes(*specs):
    """Largest mode index + 1 over operator specs (Operators, term lists, lists of them)."""
    def walk(x):
        if isinstance(x, Operator):
            yield x.n_modes
        elif isinstance(x, (list, tuple)):
            for y in x:
                yield from walk(y)
    return max([0] + [m for s in specs for m in walk(s)])
