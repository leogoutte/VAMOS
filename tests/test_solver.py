"""Equations of motion, the integrator and end-to-end runs of vamos against exact solutions."""
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import random_params
from scipy.integrate import solve_ivp

import vamos
from vamos import adaptive, analytic, exact
from vamos.ansatz import Ansatz
from vamos.integrate import dopri5, make_rhs
from vamos.phasespace import lindblad


def driven_oscillator(kappa=1.0, delta=0.5, eps=1.0):
    """H = delta n + eps (a + a^dag), loss kappa: from the vacuum, the coherent state alpha_ss (1 - e^{-(kappa/2 + i delta) t})."""
    a = vamos.destroy(0)
    rate = kappa / 2 + 1j * delta
    return delta * a.dag() * a + eps * (a + a.dag()), [np.sqrt(kappa) * a], lambda t: -1j * eps / rate * (1 - np.exp(-rate * t))


def test_rhs_of_a_coherent_state_under_loss():
    """mu_dot = -mu / 2 at fixed covariance and weight."""
    a = vamos.destroy(0)
    gen = lindblad(0 * a, [a])
    ans = Ansatz(1, 1, "full", complex_weights=False)
    eta = jnp.array([1.0, 0.8, -0.4, 0.0, 0.0, 1 / np.sqrt(2), 0.0, 1 / np.sqrt(2)])
    rhs = make_rhs(analytic.make_tv(ans, gen.lists), gen.coefficients, lam=1e-12, reg="tikhonov")
    assert np.allclose(rhs(0.0, eta), [0, -0.4, 0.2, 0, 0, 0, 0, 0], atol=1e-9)


def test_dopri5_against_scipy(kerr):
    gen = lindblad(*kerr)
    ans = Ansatz(1, 2, "squeeze", [-1, -1])
    rhs = make_rhs(analytic.make_tv(ans, gen.lists), gen.coefficients, lam=1e-4)
    eta, ts = random_params(ans), np.linspace(0, 0.2, 5)
    ref = solve_ivp(lambda t, y: np.asarray(rhs(t, jnp.asarray(y))), (0, 0.2), np.asarray(eta), "DOP853", t_eval=ts,
                    rtol=1e-12, atol=1e-14).y.T
    ys, _, status, _ = dopri5(rhs, 1e-10, 1e-12)(eta, jnp.asarray(ts), 0.0)
    assert int(status) == 0 and np.max(abs(ys - ref)) < 1e-8


def test_driven_oscillator_is_exact_with_one_gaussian():
    H, c_ops, alpha = driven_oscillator()
    t = np.linspace(0, 4, 21)
    a = vamos.destroy(0)
    res = vamos.vamos(H, vamos.vacuum(), t, c_ops, e_ops=[a], n_gaussians=1, jitter=0.0, lam=1e-12)
    assert res.stats["status"] == 0 and np.max(abs(res.expect[0] - alpha(t))) < 1e-7
    assert np.nanmax(res.residual) < 1e-5 and np.allclose(res.norm, 1)


def test_adaptive_basis_drops_unneeded_gaussians():
    """The quickstart: with adaptive=True the three empty Gaussians of N_G = 4 are removed."""
    H, c_ops, alpha = driven_oscillator()
    t = np.linspace(0, 4, 41)
    a = vamos.destroy(0)
    res = vamos.vamos(H, vamos.vacuum(), t, c_ops, e_ops=[a], n_gaussians=4, adaptive=True)
    assert res.log[0, 1] == 4 and res.log[-1, 1] == 1 and np.max(abs(res.expect[0] - alpha(t))) < 1e-2


@pytest.mark.parametrize("model,sym,cov,odd,complex_weights", [("kerr", [-1, -1], "squeeze", False, False),
                                                               ("cat2", [-1, -1, 1, 1], "full", True, True)])
def test_insertion_gain_is_the_residual_drop(model, sym, cov, odd, complex_weights, request):
    """The closed-form gain of a zero-weight group equals the drop of r^2 when it is appended (negligible regularization), and
    refining the best candidates lowers the residual further."""
    gen = lindblad(*request.getfixturevalue(model))
    fam = adaptive.Family(Ansatz(gen.M, 2, cov, sym, odd, complex_weights), gen, vamos.Options(lam=1e-13, regularization="tikhonov"))
    e = adaptive._regauge(fam, np.asarray(random_params(fam[2][0])))[1]
    rows = np.array(random_params(fam[3][0], seed=1)).reshape(3, -1)
    rows[:, :fam.base.nw] = 0.0
    r = lambda eta: float(fam[len(eta) // fam.n_g][1](0.0, jnp.asarray(eta))[0])  # noqa: E731
    drop = [r(e.ravel()) ** 2 - r(np.concatenate([e, x[None]]).ravel()) ** 2 for x in rows]
    state, gains, _ = adaptive._make_schur(fam, 2)
    assert np.asarray(gains(jnp.asarray(rows), state(0.0, jnp.asarray(e.ravel())))) == pytest.approx(drop, rel=1e-5)
    r0 = r(e.ravel())
    for refine in (0, 2):
        new, r1, _ = adaptive.spawn(fam, 0.0, e.ravel(), np.random.default_rng(0), k=8, refine=refine)
        assert len(new) == 3 * fam.n_g and r1 <= r0
        r0 = r1


def test_adaptive_basis_grows_for_a_cat():
    H, c_ops = vamos.models.single_mode_cat(2.0)
    t = np.linspace(0, 2, 21)
    res = vamos.vamos(H, vamos.vacuum(), t, c_ops, e_ops=[vamos.num(0)], n_gaussians=2, symmetry=[0],
                      adaptive=dict(max_gaussians=16))
    ref, _ = exact.mesolve(H, vamos.vacuum(), t, c_ops, [vamos.num(0)], dims=[30])
    assert res.log[:, 1].max() > 2 and np.max(abs(res.expect[0] - ref[0])) < 0.05


def test_single_mode_cat_against_exact():
    t = np.linspace(0, 4, 41)
    H, c_ops = vamos.models.single_mode_cat(2.0)
    e_ops = {"n": vamos.num(0), "a2": vamos.destroy(0) ** 2}
    res = vamos.vamos(H, vamos.vacuum(), t, c_ops, e_ops=e_ops, n_gaussians=16, symmetry=[0])
    ref, _ = exact.mesolve(H, vamos.vacuum(), t, c_ops, e_ops, dims=[30])
    assert res.stats["status"] == 0 and np.max(res.error) < 1.0
    assert np.max(abs(res.expect["n"] - ref["n"])) < 2e-2 and np.max(abs(res.expect["a2"] - ref["a2"])) < 2e-2


def test_two_sectors_and_save_load(tmp_path):
    """A coherent state occupies both parity sectors of the cat: both are evolved and summed. Result round trip."""
    H, c_ops = vamos.models.single_mode_cat(1.0)
    t = np.linspace(0, 1, 6)
    res = vamos.vamos(H, vamos.coherent(1.0), t, c_ops, e_ops=[vamos.destroy(0)], n_gaussians=6, symmetry=[0])
    assert {b["sector"] for b in res.branches} == {"even", "odd"}
    ref, _ = exact.mesolve(H, vamos.coherent(1.0), t, c_ops, [vamos.destroy(0)], dims=[25])
    assert np.max(abs(res.expect[0] - ref[0])) < 2e-2
    res.save(tmp_path / "r.npz")
    back = vamos.Result.load(tmp_path / "r.npz")
    assert np.allclose(back.expect[0], res.expect[0]) and abs(back.states[-1].trace() - 1) < 1e-10


def test_time_dependent_drive_against_exact():
    """A Kerr oscillator under a chirped drive f(t) a^dag + h.c. (complex coefficient functions)."""
    a = vamos.destroy(0)
    f = lambda t: 0.5 * jnp.exp(0.8j * t)  # noqa: E731
    H = [0.1 * a.dag() ** 2 * a ** 2, [a.dag(), f], [a, lambda t: jnp.conj(f(t))]]
    t = np.linspace(0, 3, 16)
    res = vamos.vamos(H, vamos.vacuum(), t, [a], e_ops=[a.dag() * a], n_gaussians=8)
    ref, _ = exact.mesolve(H, vamos.vacuum(), t, [a], [a.dag() * a], dims=[20])
    assert np.max(abs(res.expect[0] - ref[0])) < 1e-3


def test_drive_switched_on_at_an_output_time():
    """H = (a + a^dag) theta(t - 1) with loss: <a> = -2i (1 - e^{-(t - 1)/2}) for t > 1, without a stall at the jump."""
    a = vamos.destroy(0)
    t = np.linspace(0, 3, 7)
    on = lambda s: jnp.where(s > 1.0, 1.0, 0.0)  # noqa: E731
    res = vamos.vamos([0 * a, [a + a.dag(), on]], vamos.vacuum(), t, [a], e_ops=[a], n_gaussians=1, jitter=0.0, lam=1e-12,
                      rtol=1e-10, atol=1e-12)
    assert res.stats["status"] == 0 and np.max(abs(res.expect[0] - np.where(t > 1, -2j * (1 - np.exp(-(t - 1) / 2)), 0))) < 1e-7


@pytest.mark.parametrize("kwargs", [dict(method="rk4"), dict(adaptive=dict(tolerance=0.1))])
def test_unknown_options_are_rejected(kwargs):
    a = vamos.destroy(0)
    with pytest.raises(TypeError):
        vamos.vamos(0 * a, vamos.vacuum(), [0, 1], [a], n_gaussians=1, **kwargs)
