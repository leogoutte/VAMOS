"""Multi-Gaussian Wigner ansatz W = sum_k Re[c_k N(xi; z_k, Sigma_k)] with symmetry-paired components.

The parameters are grouped: group g carries (w, alpha, beta, covariance chart) and spawns one component per symmetry image S
(diagonal +-1 on phase space): z = S (alpha + i beta), Sigma = S Sigma_g S, c = chi_S c_g, with chi = -1 on the reflection in the
odd sector. Weights are real or complex (complex_weights). In the even sector Re c is normalized, Re c_g = w_g - mean(w) + 1/K,
so that tr rho = 1; the odd sector is traceless and its weights are free.
Covariance charts (per group):
  full:    Sigma = F^T F with F upper triangular (any covariance)
  squeeze: per-mode pure squeezed vacuum, Sigma_m = exp(-2X)/2, X = [[x, y], [y, -x]] (Cartesian, regular at X = 0)
Primitive coordinates per component: [Re c, (Im c), alpha (d), beta (d), Sigma_ij for (i, j) in cov_idx].
"""
from math import factorial

import jax.numpy as jnp
import numpy as np


class Ansatz:
    def __init__(self, M, n_groups, cov="full", sym=None, odd=False, complex_weights=True, blocks=True):
        """blocks=False makes the evaluators use dense d x d covariance algebra for the squeeze chart (cost comparisons only)."""
        if cov not in ("full", "squeeze"):
            raise ValueError(f"unknown covariance chart {cov!r}")
        self.M, self.d, self.G, self.cov, self.nw = M, 2 * M, n_groups, cov, 1 + bool(complex_weights)
        self.S = np.array([np.ones(2 * M)] + ([np.asarray(sym, float)] if sym is not None else []), dtype=float)
        self.g = len(self.S)
        self.chi = np.array([1.0, -1.0] if odd else [1.0] * self.g)
        if odd and self.g < 2:
            raise ValueError("the odd sector needs a symmetry")
        self.K = self.G * self.g
        self.chol = cov == "full"
        self.blocks = blocks and not self.chol
        if self.chol:
            self.cov_idx = [(i, j) for i in range(self.d) for j in range(i, self.d)]
        else:
            self._pidx = np.array([[2 * m, 2 * m + 1] for m in range(M)])
            self.cov_idx = [(2 * m + i, 2 * m + j) for m in range(M) for i, j in ((0, 0), (0, 1), (1, 1))]
        self.n_cov_par = len(self.cov_idx) if self.chol else 2 * M
        self.ci, self.cj = (np.array(v) for v in zip(*self.cov_idx))
        self.n_p = self.nw + 2 * self.d + len(self.cov_idx)
        self.n_g = self.nw + 2 * self.d + self.n_cov_par
        self.size = self.G * self.n_g

    @property
    def odd(self):
        return self.chi[-1] < 0

    def resized(self, n_groups):
        return Ansatz(self.M, n_groups, self.cov, self.S[1] if self.g > 1 else None, self.odd, self.nw == 2, self.blocks)

    def unpack(self, eta):
        e, d, o = eta.reshape(self.G, self.n_g), self.d, self.nw
        return e[:, :o], e[:, o:o + d], e[:, o + d:o + 2 * d], e[:, o + 2 * d:]

    # ------------------------------------------------------------------ covariance charts

    def covariance(self, cp):
        """Sigma (G, d, d) and dSigma/dparam (G, n_cov_par, d, d)."""
        if self.chol:
            return self._cholesky(cp)
        Sig, D = self.cov_blocks(cp)
        m, j, a, b = np.ix_(range(self.M), range(D.shape[2]), range(2), range(2))
        dS = jnp.zeros((self.G, self.n_cov_par, self.d, self.d)).at[:, self._pidx[m, j], 2 * m + a, 2 * m + b].set(D)
        return self.dense(Sig), dS

    def dense(self, B):
        """Per-mode blocks (..., M, 2, 2) -> block-diagonal matrices (..., d, d)."""
        k = np.arange(self.d)
        return jnp.where(k[:, None] // 2 == k // 2, B[..., k[:, None] // 2, k[:, None] % 2, k % 2], 0.0)

    def dcov(self, cp):
        """dSigma_ij/dparam at the entries cov_idx: (G, n_cov_par, len(cov_idx))."""
        if not self.blocks:
            return self.covariance(cp)[1][:, :, self.ci, self.cj]
        _, D = self.cov_blocks(cp)
        m, j, k = np.ix_(range(self.M), range(D.shape[2]), range(3))
        return jnp.zeros((self.G, self.n_cov_par, len(self.cov_idx))).at[:, self._pidx[m, j], 3 * m + k].set(
            D[..., [0, 0, 1], [0, 1, 1]])

    def cov_blocks(self, cp):
        """Squeeze chart: Sigma_m (G, M, 2, 2) and dSigma_m / d(j-th parameter of mode m) (G, M, 2, 2, 2)."""
        x, y = cp[:, 0::2], cp[:, 1::2]
        u = x ** 2 + y ** 2
        small = u < 1e-2
        us = jnp.where(small, 1.0, u)
        ru = jnp.sqrt(us)
        a = [2.0 ** (2 * k + 1) / factorial(2 * k + 1) for k in range(8)]
        series = lambda cs: sum(c * u ** k for k, c in enumerate(cs))  # noqa: E731
        f = jnp.where(small, series(a), jnp.sinh(2 * ru) / ru)
        df = jnp.where(small, series([k * c for k, c in enumerate(a)][1:]), (jnp.cosh(2 * ru) - jnp.sinh(2 * ru) / (2 * ru)) / us)
        ch = jnp.where(small, series([4.0 ** k / factorial(2 * k) for k in range(8)]), jnp.cosh(2 * ru))
        blk = lambda a, b, e: jnp.stack([jnp.stack([a, b], -1), jnp.stack([b, e], -1)], -2)  # noqa: E731
        ders = [blk(x * f - x * df * x - f / 2, -x * df * y, x * f + x * df * x + f / 2),
                blk(y * f - y * df * x, -y * df * y - f / 2, y * f + y * df * x)]
        return 0.5 * blk(ch - f * x, -f * y, ch + f * x), jnp.stack(ders, 2)

    def _cholesky(self, cp):
        F = jnp.zeros((self.G, self.d, self.d)).at[:, self.ci, self.cj].set(cp)
        E = np.zeros((len(self.cov_idx), self.d, self.d))
        E[np.arange(len(self.cov_idx)), self.ci, self.cj] = 1
        FtE = jnp.einsum("gki,nkj->gnij", F, E)
        return jnp.einsum("gki,gkj->gij", F, F), FtE + FtE.swapaxes(-1, -2)

    def chart(self, Sigma):
        """Chart parameters (n_cov_par,) of a covariance matrix (d, d): any covariance in the full chart, block-diagonal pure-state
        covariances in the squeeze chart."""
        Sigma = np.asarray(Sigma, float)
        if self.chol:
            return np.linalg.cholesky(Sigma).T[self.ci, self.cj]
        out = np.zeros(self.n_cov_par)
        for m in range(self.M):
            B = Sigma[2 * m:2 * m + 2, 2 * m:2 * m + 2]
            if abs(np.linalg.det(2 * B) - 1) > 1e-10:
                raise ValueError("the squeeze chart holds pure-state covariances only (det 2 Sigma_m = 1)")
            w, U = np.linalg.eigh(2 * B)
            X = -0.5 * (U * np.log(w)) @ U.T
            out[2 * m:2 * m + 2] = X[0, 0], X[0, 1]
        return out

    # ------------------------------------------------------------------ components and Jacobian

    def weights(self, w):
        """Group weights c_g (G,) from the leading weight columns of eta.reshape(G, n_g)."""
        c = w[:, 0] if self.odd else w[:, 0] - jnp.mean(w[:, 0]) + 1.0 / self.K
        return c + 1j * w[:, 1] if self.nw == 2 else c

    def components(self, eta, blocks=False):
        """Weights (K,), complex centres (K, d), covariances (K, d, d), or with blocks (block charts) their per-mode blocks
        (K, M, 2, 2); component index = g * n_sym + s."""
        w, al, be, cp = self.unpack(eta)
        c = self.weights(w)
        S = jnp.asarray(self.S)
        z = (S[None] * (al + 1j * be)[:, None]).reshape(self.K, self.d)
        if blocks:
            Sm = S.reshape(self.g, self.M, 2)
            A = Sm[None, :, :, :, None] * self.cov_blocks(cp)[0][:, None] * Sm[None, :, :, None, :]
        else:
            A = S[None, :, :, None] * self.covariance(cp)[0][:, None] * S[None, :, None, :]
        return (c[:, None] * self.chi).ravel(), z, A.reshape(self.K, *A.shape[2:])

    def jacobian(self, eta):
        """d(primitive coordinates of component (g, s)) / d(group parameters, weights unprojected): (G, n_sym, n_p, n_g)."""
        d, o = self.d, self.nw
        S = jnp.asarray(self.S)
        idx, iw = np.arange(d), np.arange(o)
        J = jnp.zeros((self.G, self.g, self.n_p, self.n_g)).at[:, :, iw, iw].set(self.chi[:, None])
        J = J.at[:, :, o + idx, o + idx].set(jnp.broadcast_to(S, (self.G, self.g, d)))
        J = J.at[:, :, o + d + idx, o + d + idx].set(jnp.broadcast_to(S, (self.G, self.g, d)))
        dcov = self.dcov(self.unpack(eta)[3]).swapaxes(1, 2)
        sgn = S[:, self.ci] * S[:, self.cj]
        return J.at[:, :, o + 2 * d:, o + 2 * d:].set(sgn[None, :, :, None] * dcov[:, None])

    def jacobian_at(self, eta, rows):
        """jacobian(eta)[:, :, rows[x], x] for every chart coordinate x, rows (n_g, k) primitive indices: (G, n_sym, n_g, k). Block
        charts build only these entries (O(M) per group); the others gather them from the dense Jacobian."""
        x = np.broadcast_to(np.arange(self.n_g)[:, None], rows.shape)
        if not self.blocks:
            return self.jacobian(eta)[:, :, rows, x]
        nc, S = self.nw + 2 * self.d, jnp.asarray(self.S)
        diag = jnp.concatenate([jnp.broadcast_to(jnp.asarray(self.chi)[:, None], (self.g, self.nw)), S, S], 1)
        lin = jnp.where((x < nc) & (rows == x), diag[:, np.minimum(x, nc - 1)], 0.0)
        pm, pj = np.zeros(self.n_cov_par, int), np.zeros(self.n_cov_par, int)
        for m in range(self.M):
            pm[self._pidx[m]], pj[self._pidx[m]] = m, np.arange(self._pidx.shape[1])
        j, c = np.clip(x - nc, 0, None), np.clip(rows - nc, 0, None)
        ok = (x >= nc) & (rows >= nc) & (c // 3 == pm[j])
        D = self.cov_blocks(self.unpack(eta)[3])[1][:, pm[j], pj[j], np.array([0, 0, 1])[c % 3], np.array([0, 1, 1])[c % 3]]
        sgn = (S[:, self.ci] * S[:, self.cj])[:, c]
        return lin[None] + jnp.where(ok, sgn[None] * D[:, None], 0.0)

    # ------------------------------------------------------------------ assembly helpers

    def pairs(self):
        """Group pairs g <= h: T is symmetric, so their blocks determine it."""
        return np.triu_indices(self.G)

    def symmetric(self, blocks):
        """T (G, n_g, G, n_g) from the blocks (n_pairs, n_g, n_g) of the pairs g <= h."""
        i, j = self.pairs()
        T = jnp.zeros((self.G, self.G, self.n_g, self.n_g), blocks.dtype)
        return T.at[j, i].set(blocks.swapaxes(1, 2)).at[i, j].set(blocks).transpose(0, 2, 1, 3)

    def project(self, T, V):
        """Pull (T, V) of shapes (G, n_g, G, n_g), (G, n_g) back through the weight normalization; flatten."""
        if self.odd:
            return T.reshape(self.size, self.size), V.ravel()
        T = T.at[:, 0].add(-T[:, 0].mean(0))
        T = T.at[:, :, :, 0].add(-T[:, :, :, 0].mean(2, keepdims=True))
        return T.reshape(self.size, self.size), V.at[:, 0].add(-V[:, 0].mean()).ravel()

    # ------------------------------------------------------------------ parameter tables

    def random(self, rng, alpha=(0.0, 1e-3), beta=(1e-5, 1e-3), cov=(0.0, 1e-4)):
        """Equal weights 1/K, centres and chart parameters uniform in the given ranges; Cholesky charts start at F = I/sqrt(2).
        With the default ranges this is the near-vacuum start W_init,0 of Tosca et al."""
        G, d = self.G, self.d
        al, be, cp = rng.uniform(*alpha, (G, d)), rng.uniform(*beta, (G, d)), rng.uniform(*cov, (G, self.n_cov_par))
        if self.chol:
            cp = cp + (np.eye(d) * np.sqrt(0.5))[self.ci, self.cj]
        w = np.zeros((G, self.nw))
        w[:, 0] = 1.0 / self.K
        return np.concatenate([w, al, be, cp], 1).ravel()
