"""Initial states and closed-form observables against Fock-space values."""
import numpy as np
import pytest

import vamos
from vamos import exact
from vamos.observables import State
from vamos.states import sector_groups


def state_and_rho(psi, dims):
    c, z, A = zip(*psi.terms)
    v = exact.ket(psi, dims)
    return State(c, z, A), np.outer(v, v.conj())


@pytest.mark.parametrize("parity", [1, -1])
def test_cat_observables(parity):
    psi = vamos.cat(1.3 + 0.4j, parity)
    s, rho = state_and_rho(psi, [40])
    a = vamos.destroy(0)
    for op in (a, a.dag() * a, a ** 2, a.dag() ** 2 * a ** 2):
        assert abs(s.expect(op) - np.trace(exact.operator_matrix(op, [40]) @ rho)) < 1e-10
    assert abs(s.trace() - 1) < 1e-12 and abs(s.parity() - parity) < 1e-10 and abs(s.purity() - 1) < 1e-10
    q = np.linspace(-4, 4, 41)
    assert np.max(abs(s.wigner(q, q) - exact.wigner(rho, q, q))) < 1e-10


def test_two_mode_superposition():
    dims = [25, 20]
    s, rho = state_and_rho(vamos.superposition([(1.0, [1.0, 0.5j]), (1j, [-1.0, 0.3])]), dims)
    a, b = vamos.destroy(0), vamos.destroy(1)
    for op in (b, a ** 2 * b.dag(), a.dag() * a * b.dag() * b):
        assert abs(s.expect(op) - np.trace(exact.operator_matrix(op, dims) @ rho)) < 1e-10
    assert abs(s.parity([0]) - np.trace(exact.parity(dims, [0]) @ rho).real) < 1e-10
    q = np.linspace(-4, 4, 21)
    assert np.max(abs(s.wigner(q, q, mode=1) - exact.wigner(exact.reduce(rho, dims, [1]), q, q))) < 1e-10


def test_sector_groups_of_a_cat():
    """Even cat, symmetry a -> -a: one lobe group (both lobes) and one real fringe group; the odd sector is empty."""
    S = np.array([-1.0, -1.0])
    psi = vamos.cat(2.0, 1)
    even, odd = sector_groups(psi.terms, S, 1), sector_groups(psi.terms, S, -1)
    assert len(even) == 2 and not odd
    assert sum(2 * w.real for w, _, _ in even) == pytest.approx(1.0)  # two images per group carry the trace
