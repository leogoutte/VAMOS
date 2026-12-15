"""The analytic geometric tensor T, gradient V and norms against automatic differentiation and phase-space quadrature."""
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import random_params

import vamos
from vamos import analytic, autodiff
from vamos.ansatz import Ansatz
from vamos.phasespace import gram_tensor, index_list, lindblad

CASES = [  # model, symmetry, chart, odd sector, complex weights
    ("kerr", [-1, -1], "squeeze", False, False),
    ("kerr", None, "squeeze", False, True),
    ("cat2", [-1, -1, 1, 1], "squeeze", False, True),
    ("cat2", None, "full", False, False),
    ("cat2", [-1, -1, 1, 1], "full", True, True),
]


@pytest.mark.parametrize("model,sym,cov,odd,complex_weights", CASES)
@pytest.mark.parametrize("pairwise", [True, False])
def test_analytic_equals_autodiff(model, sym, cov, odd, complex_weights, pairwise, request):
    H, c_ops = request.getfixturevalue(model)
    gen = lindblad(H, c_ops)
    ans = Ansatz(gen.M, 3, cov, sym, odd, complex_weights)
    eta, coef = random_params(ans), gen.coefficients()
    TA, VA = analytic.make_tv(ans, gen.lists)(eta, coef)
    TD, VD = autodiff.make_tv(ans, gen.lists, pairwise)(eta, coef)
    assert np.max(abs(TA - TD)) < 1e-13 * np.max(abs(TA))
    assert np.max(abs(VA - VD)) < 1e-13 * np.max(abs(VA))


def test_against_phase_space_grid(kerr):
    """One mode: T, V, ||L W||^2 and ||W||^2 from finite-difference tangents and FFT derivatives on a grid."""
    gen = lindblad(*kerr)
    ans = Ansatz(1, 2, "squeeze", [-1, -1])
    eta = np.asarray(random_params(ans, 1))
    h, n = 0.125, 192
    x = -12 + h * np.arange(n)
    X = np.stack(np.meshgrid(x, x, indexing="ij"))
    k = 2j * np.pi * np.fft.fftfreq(n, h)

    def W(e):
        c, z, A = (np.asarray(v) for v in ans.components(jnp.asarray(e)))
        D = X[None] - z[:, :, None, None]
        q = np.einsum("kiab,kij,kjab->kab", D, np.linalg.inv(A), D)
        return np.real(np.einsum("k,kab->ab", c / (2 * np.pi * np.sqrt(np.linalg.det(A))), np.exp(-0.5 * q)))

    def apply(f):
        F, out = np.fft.fft2(f), 0
        for (xp, dp), c in gen.at().items():
            out = out + c * X[0] ** xp[0] * X[1] ** xp[1] * np.real(np.fft.ifft2(F * k[:, None] ** dp[0] * k[None] ** dp[1]))
        return out

    eps, E = 2e-4, np.eye(ans.size)
    G = np.array([(W(eta - 2 * eps * e) - 8 * W(eta - eps * e) + 8 * W(eta + eps * e) - W(eta + 2 * eps * e)) / (12 * eps)
                  for e in E]).reshape(ans.size, -1)
    T, V = analytic.make_tv(ans, gen.lists)(jnp.asarray(eta), gen.coefficients())
    w = 2 * np.pi * h ** 2
    LW = apply(W(eta))
    assert np.max(abs(T - w * G @ G.T)) < 1e-10
    assert np.max(abs(V - w * G @ LW.ravel())) < 1e-10
    assert abs(analytic.make_gen_norm(ans, gen)(jnp.asarray(eta), gen.coefficients()) - w * np.sum(LW ** 2)) < 1e-10
    assert abs(analytic.make_purity(ans)(jnp.asarray(eta)) - w * np.sum(W(eta) ** 2)) < 1e-12


def test_gen_norm_factorizes_over_modes():
    """Squeeze chart: ||L W||^2 with only the overlapping monomial pairs expanded equals the full <W, L^dag L W>."""
    H, c_ops = vamos.models.kerr_lattice((3,), U=0.1, Delta=0.1, G=0.2 + 0.2j, J=0.2, eta=0.0, periodic=False)
    gen = lindblad(H, c_ops)
    ans = Ansatz(gen.M, 3, "squeeze", -np.ones(2 * gen.M))
    eta, coef = random_params(ans, 2), gen.coefficients()
    keys, (I, J, K, val) = gram_tensor(gen)
    full = analytic.make_norm(ans, [index_list(k) for k in keys])(eta, jnp.zeros(len(keys)).at[K].add(val * coef[I] * coef[J]))
    assert abs(analytic.make_gen_norm(ans, gen)(eta, coef) / full - 1) < 1e-12


def test_time_dependent_coefficients_are_linear(cat2):
    """T and V of a time-dependent generator equal those of the generator frozen at t."""
    b = vamos.destroy(1)
    f = lambda t: 0.4 * jnp.exp(1j * t)  # noqa: E731
    H, c_ops = cat2
    gen = lindblad([H, [b.dag(), f], [b, lambda t: jnp.conj(f(t))]], c_ops)
    ans = Ansatz(2, 2, "full", [-1, -1, 1, 1])
    eta = random_params(ans, 3)
    T1, V1 = analytic.make_tv(ans, gen.lists)(eta, gen.coefficients(0.8))
    frozen = lindblad(H + complex(f(0.8)) * b.dag() + complex(np.conj(f(0.8))) * b, c_ops)
    T2, V2 = analytic.make_tv(ans, frozen.lists)(eta, frozen.coefficients())
    assert np.max(abs(T1 - T2)) < 1e-13 * np.max(abs(T2)) and np.max(abs(V1 - V2)) < 1e-12 * np.max(abs(V2))
