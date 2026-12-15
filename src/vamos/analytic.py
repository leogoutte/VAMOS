"""Closed-form geometric tensor T and Liouvillian gradient V of the multi-Gaussian ansatz.

Every phase-space integral is a pair overlap K = exp(-delta.P.delta/2) / sqrt(det(A + B)) times a multidimensional Hermite
polynomial (hermite.py). With sources y = (tau, v) for coordinate insertions and derivatives and a left-centre shift s,
Z/K = exp(-u.s - s.P.s/2) exp((b + Q_ys s).y + y.Q.y/2), so every Liouvillian monomial needs H(omega; b + Q_ys s, Q) and its
first two s-derivatives, which are lower-order H's. All evaluators take the generator coefficients l (Generator.coefficients)
as a run-time argument.
"""

import jax
import jax.numpy as jnp
import numpy as np

from .ansatz import Ansatz
from .hermite import HermiteProgram
from .phasespace import gram_tensor, index_list


def _overlap(z, A, w, B):
    """P = (A + B)^-1, u = P (z - w) and the pair overlap K of two unit-weight complex Gaussians."""
    Sinv = jnp.linalg.inv(A + B)
    P = 0.5 * (Sinv + Sinv.T)
    u = P @ (z - w)
    return P, u, jnp.exp(-0.5 * (z - w) @ u) / jnp.sqrt(jnp.linalg.det(A + B))


def _sources(A, B, w, P, u):
    """Linear and quadratic source terms (b, Q) of the inner generating function, sources y = (tau, v)."""
    AP = A @ P
    return jnp.concatenate([w + B @ u, -u]), jnp.block([[AP @ B, -AP], [-AP.T, -P]])


def _inv2(S):
    """Inverse and determinant of symmetric 2x2 blocks (..., 2, 2)."""
    a, b, c = S[..., 0, 0], S[..., 0, 1], S[..., 1, 1]
    det = a * c - b * b
    return jnp.stack([jnp.stack([c, -b], -1), jnp.stack([-b, a], -1)], -2) / det[..., None, None], det


def _pairsum(ans, pair, nodes):
    """(eta, *args) -> 0.5 Re sum_kl [pair(G_k, G_l) + pair(G_k, conj G_l)], rows in batches of ~2^24 / (K nodes)."""
    row = jax.vmap(pair, (None, None, None, 0, 0, 0, None))
    batch = int(np.clip(2 ** 24 // (ans.K * max(nodes, 1)), 1, ans.K))

    @jax.jit
    def f(eta, args):
        c, z, A = ans.components(eta)
        one = lambda x: jnp.sum(row(*x, c, z, A, args) + row(*x, c.conj(), z.conj(), A, args))  # noqa: E731
        return 0.5 * jnp.real(jnp.sum(jax.lax.map(one, (c, z, A), batch_size=batch)))

    return f


def make_norm(ans, lists):
    """(eta, coef) -> <W, O W> for the operator O = sum_nu coef_nu xi^I d^J with index lists `lists`, in the units of T and V
    ((2 pi)^M int W O W)."""
    prog = HermiteProgram(lists, 2 * ans.d, derivs=False)

    def pair(ca, z, A, cb, w, B, wts):
        P, u, K = _overlap(z, A, w, B)
        return ca * cb * K * prog.contract(prog.values(*_sources(A, B, w, P, u)), wts)

    f = _pairsum(ans, pair, len(prog.nodes))
    return lambda eta, coef: f(eta, prog.weights(jnp.asarray(coef, float)))


def make_purity(ans):
    """eta -> ||W||^2 = (2 pi)^M int W^2 = Tr rho^2."""
    f = make_norm(ans, [()])
    return lambda eta: f(eta, jnp.ones(1))


def make_gen_norm(ans, gen):
    """(eta, coef) -> ||L W||^2 = <W, L^dag L W> for the generator `gen` with coefficients coef. With block-diagonal covariances every
    Gaussian factorizes over modes, so two monomials on disjoint modes give int (m_i G_k)(m_j G_l) = K mu_i nu_j: only overlapping
    pairs are expanded into monomials of L^dag L, O(M) of them for a local generator instead of O(M^2)."""
    n = len(gen.keys)
    if ans.cov != "squeeze":
        keys, (I, J, Kk, val) = gram_tensor(gen)
        f = make_norm(ans, [index_list(k) for k in keys])
        return lambda eta, coef: f(eta, jnp.zeros(len(keys)).at[Kk].add(val * coef[I] * coef[J]))
    supp = [{(i % ans.d) // 2 for i in index_list(k)} for k in gen.keys]
    pairs = [(i, j) for i in range(n) for j in range(n) if supp[i] & supp[j]]
    I, J = map(np.array, zip(*pairs))
    over_keys, (oi, oj, ok, ov) = gram_tensor(gen, pairs)
    d2 = 2 * ans.d
    single = HermiteProgram(gen.lists, d2, derivs=False)
    prog = HermiteProgram([index_list(k) for k in over_keys], d2, derivs=False)
    index = {L: m for m, L in enumerate(single.nodes)}
    idx = np.array([index[L] for L in gen.lists])

    def pair(ca, z, A, cb, w, B, args):
        cm, wts = args
        P, u, K = _overlap(z, A, w, B)
        b, Q = _sources(A, B, w, P, u)
        nu, mu = single.values(b, Q)[idx], single.values(*_sources(B, A, z, P, -u))[idx]
        O = cm[I] * cm[J]
        return ca * cb * K * ((cm @ mu) * (cm @ nu) + prog.contract(prog.values(b, Q), wts) - mu[I] @ (O * nu[J]))

    f = _pairsum(ans, pair, len(prog.nodes) + 2 * len(single.nodes))

    def norm(eta, coef):
        coef = jnp.asarray(coef, float)
        oc = jnp.zeros(len(over_keys)).at[ok].add(ov * coef[oi] * coef[oj])
        return f(eta, (coef, prog.weights(oc)))

    return norm


def make_tv(ans, lists):
    """Jitted (eta, coef) -> (T, V) in the ansatz chart coordinates, for the generator with monomial index lists `lists` and
    coefficients coef. T is symmetric: only the blocks of the group pairs g <= h are formed, each directly in chart coordinates (the
    primitive coordinates are gathered from the complex ones, and the chart Jacobian is applied through its sparsity pattern). With
    block-diagonal covariances (ans.blocks) a pair costs O(M) for its quantities, O(M^2) for its T block and O(M) for V."""
    d, ci, cj, M, o = ans.d, ans.ci, ans.cj, ans.M, ans.nw
    s = np.where(ci == cj, 0.5, 1.0)
    prog = HermiteProgram(lists, 2 * d)
    hj, hk = prog.h[0], prog.h[1]
    # primitive coordinate -> complex coordinate (c, mu, Sigma_ij), and whether it carries the factor +-i (Im c, beta)
    src = np.r_[np.zeros(o, int), 1 + np.arange(d), 1 + np.arange(d), 1 + d + np.arange(len(ci))]
    im = np.r_[[False, True][:o], np.zeros(d, bool), np.ones(d, bool), np.zeros(len(ci), bool)]
    # chart Jacobian: chart coordinate x moves the primitive coordinates pat[x] (padded where mask is False)
    one = Ansatz(M, 1, ans.cov, None, False, ans.nw == 2, ans.blocks)  # the same for every group and image
    e0 = one.random(np.random.default_rng(0), alpha=(-1, 1), beta=(-0.5, 0.5), cov=(0.1, 0.5))
    nz = (np.abs(np.asarray(one.jacobian(jnp.asarray(e0)))) > 0).any((0, 1))
    k = nz.sum(0).max()
    pat = np.array([np.r_[np.flatnonzero(col), -np.ones(k - col.sum(), int)] for col in nz.T])
    mask, pat = pat >= 0, np.maximum(pat, 0)
    # images of the identity component suffice when the generator commutes with the symmetry
    sym = ans.g > 1 and all(np.prod(ans.S[1:, [i % d for i in L]], 1).min() > 0 for L in lists)
    rows = ans.g if sym else 1

    if ans.blocks:
        mode, loc = np.arange(d) // 2, np.arange(d) % 2
        dense = lambda B: jnp.where(mode[:, None] == mode, B[mode[:, None], loc[:, None], loc], 0.0)  # noqa: E731
        mq, rq = np.arange(2 * d) % d // 2, 2 * (np.arange(2 * d) // d) + np.arange(2 * d) % 2  # mode, row of its (tau, v) block

        def setup(z, A, w, B):
            Pb, det = _inv2(A + B)
            dl = (z - w).reshape(M, 2)
            u = jnp.einsum("mij,mj->mi", Pb, dl)
            K = jnp.exp(-0.5 * jnp.sum(dl * u) - 0.5 * jnp.sum(jnp.log(det)))
            AP, BP = A @ Pb, B @ Pb
            Q4 = jnp.concatenate([jnp.concatenate([AP @ B, -AP], -1), jnp.concatenate([-AP.swapaxes(1, 2), -Pb], -1)], -2)
            b = jnp.concatenate([w + jnp.einsum("mij,mj->mi", B, u).ravel(), -u.ravel()])
            Qm = jnp.concatenate([BP, -Pb], 1)  # rows of Q_ys of mode m: (M, 4, 2)

            def cov(G1, G2):
                """P, Q_ys^T grad G and Q_ys^T hess(G) Q_ys at cov_idx, mode by mode (Q_ys has no entries between modes)."""
                Hm = jnp.zeros((M, 4, 4), G2.dtype).at[mq[hj], rq[hj], rq[hk]].add(jnp.where(mq[hj] == mq[hk], G2, 0.0))
                g1 = jnp.einsum("mki,mk->mi", Qm, G1.reshape(2, M, 2).swapaxes(0, 1).reshape(M, 4)).ravel()
                ix = (slice(None), [0, 0, 1], [0, 1, 1])
                return Pb[ix].ravel(), g1, jnp.einsum("mki,mkl,mlj->mij", Qm, Hm, Qm)[ix].ravel()

            return dense(Pb), u.ravel(), K, b, lambda i, j: jnp.where(mq[i] == mq[j], Q4[mq[i], rq[i], rq[j]], 0.0), cov
    else:
        def setup(z, A, w, B):
            P, u, K = _overlap(z, A, w, B)
            Qys = jnp.concatenate([B @ P, -P])

            def cov(G1, G2):
                W = jnp.zeros((2 * d, d), G2.dtype).at[hj].add(G2[:, None] * Qys[hk])
                return P[ci, cj], Qys.T @ G1, jnp.sum(Qys[:, ci] * W[:, cj], 0)

            return (P, u, K, *_sources(A, B, w, P, u), cov)

    def tkernel(ca, z, A, cb, w, B):
        P, u, K = setup(z, A, w, B)[:3]
        ui, uj, Pij = u[ci], u[cj], P[ci, cj]
        H2c = (ui * uj - Pij) * s
        H3c = (-u[:, None] * (ui * uj)[None] + P[:, ci] * uj + P[:, cj] * ui + Pij * u[:, None]) * s
        c = lambda a: a[:, None]  # noqa: E731
        H4c = ((c(ui * uj) - c(Pij)) * (ui * uj - Pij)[None]
               - P[ci[:, None], ci] * c(uj) * uj - P[ci[:, None], cj] * c(uj) * ui
               - P[cj[:, None], ci] * c(ui) * uj - P[cj[:, None], cj] * c(ui) * ui
               + P[ci[:, None], ci] * P[cj[:, None], cj] + P[ci[:, None], cj] * P[cj[:, None], ci]) * np.outer(s, s)
        return K * jnp.block([[jnp.ones((1, 1)), cb * u[None], cb * H2c[None]],
                              [-ca * u[:, None], -ca * cb * (jnp.outer(u, u) - P), ca * cb * H3c],
                              [ca * H2c[:, None], -ca * cb * H3c.T, ca * cb * H4c]])

    def vkernel(ca, z, A, cb, w, B, wts):
        _, u, K, b, Q, cov = setup(z, A, w, B)
        G0, G1, G2 = prog.contract(prog.values(b, Q), wts)
        Pc, g1, g2 = cov(G1, G2)
        E2 = (u[ci] * u[cj] - Pc) * G0 - u[ci] * g1[cj] - g1[ci] * u[cj] + g2
        return K * jnp.concatenate([cb * G0[None], ca * cb * (-u * G0 + g1), ca * cb * s * E2])

    def real(Fp, Fm):
        """Direct and conjugate branches in complex coordinates -> primitive real coordinates."""
        if Fp.ndim == 1:
            F = (Fp + Fm)[src]
        else:
            F = jnp.where(im, 1j * (Fp - Fm)[src][:, src], (Fp + Fm)[src][:, src])
        return 0.5 * rows * jnp.where(im[:, None] if Fp.ndim > 1 else im, -F.imag, F.real)

    def tpair(ca, z, A, Ja, cb, w, B, Jb):
        Tr = real(tkernel(ca, z, A, cb, w, B), tkernel(ca, z, A, cb.conj(), w.conj(), B))
        TJ = jnp.sum(Tr[:, pat] * Jb, -1)
        return jnp.einsum("xk,xky->xy", Ja, TJ[pat])

    def vpair(ca, z, A, cb, w, B, wts):
        return real(vkernel(ca, z, A, cb, w, B, wts), vkernel(ca, z, A, cb.conj(), w.conj(), B, wts))

    inner = lambda f, n: jax.vmap(jax.vmap(f, (None,) * n + (0,) * n), (0,) * n + (None,) * n)  # noqa: E731
    tgroups = jax.vmap(lambda *a: inner(tpair, 4)(*a).sum((0, 1)))
    vgrid = jax.vmap(jax.vmap(vpair, (None,) * 3 + (0,) * 3 + (None,)), (0,) * 3 + (None,) * 4)
    gi, gj = ans.pairs()

    @jax.jit
    def tv(eta, coef):
        c, z, A = ans.components(eta, ans.blocks)
        Jv = ans.jacobian_at(eta, pat) * mask
        G, g = ans.G, ans.g
        grp = lambda x: x.reshape(G, g, *x.shape[1:])  # noqa: E731
        left = lambda x: grp(x)[:, ::rows]  # noqa: E731
        cg, zg, Ag = grp(c), grp(z), grp(A)
        cl, zl, Al, Jl = left(c), left(z), left(A), Jv[:, ::rows]
        T = ans.symmetric(tgroups(cl[gi], zl[gi], Al[gi], Jl[gi], cg[gj], zg[gj], Ag[gj], Jv[gj]))
        wts = prog.weights(jnp.asarray(coef, float))
        Vp = vgrid(cl.reshape(-1), zl.reshape(-1, d), Al.reshape(-1, *A.shape[1:]), c, z, A, wts).sum(1)
        V = jnp.einsum("gsxk,gsxk->gx", Jl, Vp.reshape(Jl.shape[:2] + (-1,))[:, :, pat])
        return ans.project(T, V)

    return tv
