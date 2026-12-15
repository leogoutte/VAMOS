import numpy as np
import pytest

import vamos
from vamos.phasespace import lindblad, weyl


def test_operator_algebra():
    a, b = vamos.destroy(0), vamos.destroy(1)
    H = 2 * a.dag() * b + (1 - 1j) * a ** 2
    assert (H.dag()).terms == {((1, 1), (0, 0)): 2, ((0, 1), (0, 1)): 1 + 1j}
    assert (H - H).terms == {}
    assert (np.sqrt(2.0) * a).terms == (a * np.sqrt(2.0)).terms == {((0, 0),): np.sqrt(2)}
    assert H.n_modes == 2


def test_list_format():
    a = vamos.destroy(0)
    f = lambda t: 0.5 * t  # noqa: E731
    assert len(vamos.operators.terms([a, [a.dag(), f]])) == 2
    assert vamos.operators.terms([a, f])[0][1] is f
    assert vamos.operators.terms([a, 2.0])[0][0].terms == {((0, 0),): 2}
    cs = vamos.operators.jumps([a, [a, f], [a, [a.dag(), f]]])
    assert [len(L) for L in cs] == [1, 1, 2]


def test_generator_matches_tosca_appendix():
    """Single-photon loss and Kerr generators (Tosca et al., App. B)."""
    a = vamos.destroy(0)
    assert lindblad(0 * a, [a]).at() == pytest.approx(
        {((0, 0), (0, 0)): 1, ((1, 0), (1, 0)): 0.5, ((0, 1), (0, 1)): 0.5, ((0, 0), (2, 0)): 0.25, ((0, 0), (0, 2)): 0.25})
    ref = {((3, 0), (0, 1)): 0.5, ((2, 1), (1, 0)): -0.5, ((1, 2), (0, 1)): 0.5, ((0, 3), (1, 0)): -0.5,
           ((1, 0), (0, 1)): -1, ((0, 1), (1, 0)): 1, ((0, 1), (3, 0)): 0.125, ((1, 0), (0, 3)): -0.125,
           ((1, 0), (2, 1)): -0.125, ((0, 1), (1, 2)): 0.125}
    assert lindblad(0.5 * a.dag() ** 2 * a ** 2).at() == pytest.approx(ref)


def test_time_dependent_generator_equals_frozen_one():
    """H(t) = H0 + f(t) b^dag + f*(t) b and L(t) = a^2 + g(t) a: l(t) equals the generator of the operators frozen at t."""
    a, b = vamos.destroy(0), vamos.destroy(1)
    f = lambda t: 0.3 * np.exp(2j * t)  # noqa: E731
    g = lambda t: 0.2 - 0.1j * t  # noqa: E731
    H0 = a.dag() ** 2 * b + a ** 2 * b.dag()
    gen = lindblad([H0, [b.dag(), f], [b, lambda t: np.conj(f(t))]], [[a ** 2, [a, g]], b], 2)
    for t in (0.0, 0.7):
        frozen = lindblad(H0 + f(t) * b.dag() + np.conj(f(t)) * b, [a ** 2 + g(t) * a, b], 2).at()
        got = gen.at(t)
        assert max(abs(got.get(k, 0) - frozen.get(k, 0)) for k in set(got) | set(frozen)) < 1e-12


def test_non_hermitian_hamiltonian_is_rejected():
    a = vamos.destroy(0)
    with pytest.raises(ValueError):
        lindblad([0 * a, [a, lambda t: 1.0 + 0 * t]])


def test_weyl_symbols():
    a = vamos.destroy(0)
    w = weyl(a.dag() * a, 1)
    assert w == pytest.approx({(2, 0): 0.5, (0, 2): 0.5, (0, 0): -0.5})
    assert weyl(a, 1) == pytest.approx({(1, 0): 1 / np.sqrt(2), (0, 1): 1j / np.sqrt(2)})
