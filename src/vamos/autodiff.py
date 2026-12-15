"""Reference evaluator following Tosca et al. (PRX 16, 031077): generalized Gaussian moments from the generating function
Z[J, J~] by Taylor-mode AD (jax.experimental.jet), then T and V by AD over the parameters, V = grad_theta Psi(theta, theta') and
T = d_theta d_theta' Omega(theta, theta'). Used to validate the analytic evaluator and to compare costs; same call signature.
"""
import warnings
from collections import Counter, defaultdict
from itertools import combinations
from math import factorial

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.jet import jet

from .analytic import _inv2
from .ansatz import Ansatz
# tracing gradients casts complex cotangents of real parameters to real: harmless
warnings.filterwarnings("ignore", category=np.exceptions.ComplexWarning, module="jax")


def polarization(lists):
    """Mixed partials as combinations of n-th directional derivatives (polarization identity): sparse directions over the sources,
    as sorted ((index, count), ...) tuples, and per-monomial weights (n_mon, n_dir, 5) of the orders 0..4."""
    acc = defaultdict(float)
    for m, I in enumerate(lists):
        n = len(I)
        for k in range(1, n + 1):
            for S in combinations(range(n), k):
                acc[(m, tuple(sorted(Counter(I[r] for r in S).items())), n)] += (-1) ** (n - k) / factorial(n)
        if n == 0:
            acc[(m, (), 0)] += 1.0
    dirs = sorted({v for _, v, _ in acc})
    index = {v: i for i, v in enumerate(dirs)}
    W = np.zeros((len(lists), len(dirs), 5))
    for (m, v, n), c in acc.items():
        W[m, index[v], n] += c
    return dirs, W


def make_tv(ans, lists, pairwise=True):
    """Jitted (eta, coef) -> (T, V). pairwise=False differentiates the whole double sum, T = jacfwd(grad(Omega)) ~ N_G^3; the default
    forms T pair of groups by pair of groups (~ N_G^2). With block-diagonal covariances (ans.blocks) the Gaussians are handled as
    per-mode 2x2 blocks and each polarization direction's jet runs only through the modes it moves (Z factorizes over modes)."""
    d = ans.d
    dirs, Wm = polarization(lists)
    if ans.blocks:
        def inv_pref(S):
            Sinv, det = _inv2(S)
            return Sinv, jnp.exp(-0.5 * jnp.sum(jnp.log(det)))
        touched = [sorted({i % d // 2 for i, _ in v}) for v in dirs]
        k = max(1, max(map(len, touched)))
        dmodes = np.array([m + [0] * (k - len(m)) for m in touched])
        dvecs = np.zeros((len(dirs), k, 4))
        for r, v in enumerate(dirs):
            for i, c in v:
                dvecs[r, touched[r].index(i % d // 2), 2 * (i // d) + i % 2] = c
    else:
        inv_pref = lambda S: (jnp.linalg.inv(S), 1 / jnp.sqrt(jnp.linalg.det(S)))  # noqa: E731
        dense_dirs = np.zeros((len(dirs), 2 * d))
        for r, v in enumerate(dirs):
            for i, c in v:
                dense_dirs[r, i] = c

    def moments(z, A, w, B, W):
        """sum_nu l_nu <<xi^I d^J>> for unit-weight complex Gaussians N(z, A), N(w, B); W: (n_dir, 5) weights."""
        Sinv, pref = inv_pref(A + B)
        if ans.blocks:
            zm, z0 = z.reshape(-1, 2), (w - z).reshape(-1, 2)
            E0 = -0.5 * jnp.einsum("mi,mij,mj->", z0, Sinv, z0)

            def term(m, x):
                J, zeta = x[:2], z0[m] - A[m] @ x[:2] - x[2:]
                return 0.5 * J @ A[m] @ J + J @ zm[m] - 0.5 * zeta @ Sinv[m] @ zeta + 0.5 * z0[m] @ Sinv[m] @ z0[m]

            def taylor(ms, xs):
                f0, fs = jet(lambda t: pref * jnp.exp(E0 + jnp.sum(jax.vmap(term)(ms, t * xs))), (0.0,), ((1.0, 0.0, 0.0, 0.0),))
                return jnp.stack([f0] + fs)

            return jnp.sum(W * jax.vmap(taylor)(jnp.asarray(dmodes), jnp.asarray(dvecs)))

        def Z(y):
            J, Jt = y[:d], y[d:]
            zeta = w - z - A @ J - Jt
            return pref * jnp.exp(0.5 * J @ A @ J + J @ z - 0.5 * zeta @ Sinv @ zeta)

        def taylor(v):
            f0, fs = jet(lambda t: Z(t * v), (0.0,), ((1.0, 0.0, 0.0, 0.0),))
            return jnp.stack([f0] + fs)

        return jnp.sum(W * jax.vmap(taylor)(jnp.asarray(dense_dirs)))

    def overlap(z, A, w, B):
        Sinv, pref = inv_pref(A + B)
        dz = z - w
        if ans.blocks:
            return pref * jnp.exp(-0.5 * jnp.einsum("mi,mij,mj->", dz.reshape(-1, 2), Sinv, dz.reshape(-1, 2)))
        return pref * jnp.exp(-0.5 * dz @ Sinv @ dz)

    def pairsum(f):
        def F(e1, e2, *args):
            g = jax.vmap(jax.vmap(lambda z1, A1, z2, A2: f(z1, A1, z2, A2, *args), (None, None, 0, 0)), (0, 0, None, None))
            c1, z1, A1 = ans.components(e1, ans.blocks)
            c2, z2, A2 = ans.components(e2, ans.blocks)
            return 0.5 * jnp.real(c1 @ g(z1, A1, z2, A2) @ c2 + c1 @ g(z1, A1, z2.conj(), A2) @ c2.conj())
        return F

    Psi, Omega = pairsum(moments), pairsum(overlap)
    T = pair_tensor(ans, overlap) if pairwise else (lambda eta: jax.jacfwd(jax.grad(Omega, 0), 1)(eta, eta))

    @jax.jit
    def tv(eta, coef):
        W = jnp.tensordot(jnp.asarray(coef, float), Wm, 1)
        return T(eta), jax.grad(Psi, 0)(eta, eta, W)

    return tv


def pair_tensor(ans, f):
    """T = d_theta d_theta' Omega one pair of groups at a time: block (g, h) of T comes from the pair terms of groups g and h alone, so
    G^2 small Hessians (~ N_G^2) replace forward tangents of all parameters through the whole double sum (~ N_G^3)."""
    one = Ansatz(ans.M, 1, ans.cov, ans.S[1] if ans.g > 1 else None, ans.odd, ans.nw == 2)
    S, chi = jnp.asarray(ans.S), jnp.asarray(ans.chi)
    grid = jax.vmap(jax.vmap(f, (None, None, 0, 0)), (0, 0, None, None))

    def comps(e, shift):
        w, al, be, cp = one.unpack(e)
        c = w[0, 0] + shift + (1j * w[0, 1] if ans.nw == 2 else 0)
        z = S * (al[0] + 1j * be[0])
        if ans.blocks:
            Sm = S.reshape(ans.g, ans.M, 2)
            return c * chi, z, Sm[..., :, None] * one.cov_blocks(cp)[0][0][None] * Sm[..., None, :]
        Sig = one.covariance(cp)[0][0]
        return c * chi, z, S[:, :, None] * Sig[None] * S[:, None, :]

    def omega(e1, e2, shift):
        (c1, z1, A1), (c2, z2, A2) = comps(e1, shift), comps(e2, shift)
        return 0.5 * jnp.real(c1 @ grid(z1, A1, z2, A2) @ c2 + c1 @ grid(z1, A1, z2.conj(), A2) @ c2.conj())

    block = jax.vmap(jax.jacfwd(jax.grad(omega, 0), 1), (0, 0, None))
    gi, gj = ans.pairs()

    def T(eta):
        e = eta.reshape(ans.G, ans.n_g)
        shift = 0.0 if ans.odd else 1.0 / ans.K - e[:, 0].mean()
        return ans.project(ans.symmetric(block(e[gi], e[gj], shift)), jnp.zeros((ans.G, ans.n_g)))[0]

    return T
