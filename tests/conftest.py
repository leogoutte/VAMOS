import jax.numpy as jnp
import numpy as np
import pytest

import vamos


@pytest.fixture
def kerr():
    """Kerr parametric oscillator with one- and two-photon loss (one mode)."""
    a = vamos.destroy(0)
    H = 0.1 * a.dag() ** 2 * a ** 2 + (0.15 + 0.15j) * a.dag() ** 2 + (0.15 - 0.15j) * a ** 2 - 0.1 * a.dag() * a
    return H, [a, np.sqrt(0.3) * a ** 2]


@pytest.fixture
def cat2():
    """Two-mode cat with every term (memory Kerr included)."""
    return vamos.models.two_mode_cat(2.0, Ka=0.1)


def random_params(ans, seed=0):
    """Generic parameters: real and imaginary centres, covariances and weight phases away from special values."""
    rng = np.random.default_rng(seed)
    eta = ans.random(rng, alpha=(-1, 1), beta=(-0.5, 0.5), cov=(0, 0.3)).reshape(ans.G, ans.n_g)
    if ans.nw == 2:
        eta[:, 1] = rng.uniform(-0.7, 0.7, ans.G)
    return jnp.asarray(eta.ravel())
