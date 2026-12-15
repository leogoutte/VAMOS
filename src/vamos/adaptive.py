"""Adaptive number of Gaussians (Sec. VI). After every segment: remove groups that the others absorb to within drop_tol ||W||
(least-squares refit of their weights, trace kept, else of all their parameters), then add zero-weight groups while the McLachlan
residual r exceeds tol ||L W|| and abs_tol ||W||. A zero-weight group leaves W unchanged, so candidates (weight-sampled parents
shifted by a few standard deviations) are ranked by the part 2 V.x - x.T.x of ||L W||^2 they capture.

    vamos(H, psi0, tlist, c_ops, n_gaussians=2, adaptive=True)                     # the settings of the article (DEFAULTS)
    vamos(H, psi0, tlist, c_ops, n_gaussians=2, adaptive=dict(max_gaussians=32))   # some of them changed
"""
import time
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from . import analytic
from .ansatz import Ansatz
from .integrate import dopri5, make_residual, make_rhs
from .states import initial_parameters

DEFAULTS = dict(
    tol=0.1,             # add Gaussians while r > tol ||L W|| ...
    abs_tol=0.02,        # ... and r > abs_tol ||W||
    drop_tol=0.01,       # remove a group if the others absorb it to within drop_tol ||W|| (0: never)
    max_gaussians=64,    # upper limit of N_G
    segment=2,           # output intervals between basis updates
    max_add=2,           # groups added per update
    min_age=1.0,         # groups younger than this (time units) are not removed
    compress_every=5,    # try removing groups every compress_every updates
    candidates=64,       # zero-weight candidates ranked per added group
    shift=1.5,           # candidate offset from its parent, in standard deviations
    refit_iters=2000,    # L-BFGS iterations of the refit after a removal
)


class Family:
    """Compiled (ansatz, rhs, residual, captured norm, solver, group Gram matrix) for every number of groups G (kept for G +- 1)."""

    def __init__(self, base, gen, opts):
        self.base, self.gen, self.opts, self.cache, self.n_g = base, gen, opts, {}, base.n_g

    def __getitem__(self, G):
        for old in [k for k in self.cache if abs((k[1] if isinstance(k, tuple) else k) - G) > 1]:
            del self.cache[old]
        if G not in self.cache:
            o, gen = self.opts, self.gen
            ans = self.base.resized(G)
            tv = analytic.make_tv(ans, gen.lists)
            rhs = make_rhs(tv, gen.coefficients, o.lam, o.regularization)
            res = make_residual(ans, gen, tv, rhs)
            gain = jax.jit(lambda t, e: (lambda T, V, x: 2 * V @ x - x @ T @ x)(*tv(e, gen.coefficients(t)), rhs(t, e)))
            solver = dopri5(rhs, o.rtol, o.atol, o.max_steps)
            self.cache[G] = ans, res, gain, solver, _make_gram(ans)
        return self.cache[G]


def _pair_grid():
    pair = lambda z, A, w, B: analytic._overlap(z, A, w, B)[2]  # noqa: E731
    return jax.vmap(jax.vmap(pair, (None, None, 0, 0)), (0, 0, None, None))


def _make_gram(ans):
    """eta -> (P, Q, c): <F_g, F_h> and <F_g, conj F_h> of the group functions F_g = sum_s chi_s N_gs, and the group weights."""
    grid, chi = _pair_grid(), np.tile(ans.chi, ans.G)

    @jax.jit
    def gram(eta):
        c, z, A = ans.components(eta)
        fold = lambda K: (chi[:, None] * K * chi[None]).reshape(ans.G, ans.g, ans.G, ans.g).sum((1, 3))  # noqa: E731
        return fold(grid(z, A, z, A)), fold(grid(z, A, z.conj(), A)), c.reshape(ans.G, ans.g)[:, 0] * ans.chi[0]
    return gram


def _overlap_sum(a1, a2):
    """(eta1, eta2) -> <W(eta1), W(eta2)>."""
    grid = _pair_grid()

    def S(e1, e2):
        c1, z1, A1 = a1.components(e1)
        c2, z2, A2 = a2.components(e2)
        return 0.5 * jnp.real(c1 @ grid(z1, A1, z2, A2) @ c2 + c1 @ grid(z1, A1, z2.conj(), A2) @ c2.conj())
    return S


def norm_w(fam, eta):
    """||W|| from the group Gram matrix (units of the residual)."""
    P, Q, c = (np.asarray(v) for v in fam[len(eta) // fam.n_g][4](jnp.asarray(eta)))
    return np.sqrt(max(0.5 * np.real(c @ P @ c + c @ Q @ np.conj(c)), 0.0))


def refit(fam, eta, guess, iters):
    """Minimize ||W(eta') - W(eta)||^2 / ||W(eta)||^2 over all parameters of the basis with one group less, from `guess`."""
    G = len(eta) // fam.n_g
    key = ("dist", G)
    if key not in fam.cache:
        small, big = fam[G - 1][0], fam[G][0]
        S11, S12, S22 = _overlap_sum(small, small), _overlap_sum(small, big), _overlap_sum(big, big)
        fam.cache[key] = jax.jit(jax.value_and_grad(lambda e1, e2: (S11(e1, e1) - 2 * S12(e1, e2) + S22(e2, e2)) / S22(e2, e2)))
    vg, e2 = fam.cache[key], jnp.asarray(eta)
    fun = lambda x: tuple(np.asarray(v, float) for v in vg(jnp.asarray(x), e2))  # noqa: E731
    with warnings.catch_warnings():  # tracing the gradient casts complex cotangents of real parameters to real: harmless
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        sol = minimize(fun, np.asarray(guess, float), jac=True, method="L-BFGS-B", options=dict(maxiter=iters))
    return sol.x, float(sol.fun)


def compress(fam, eta, drop_tol, movable, max_drop=4, iters=200):
    """Remove up to max_drop of the `movable` groups, each only if the others absorb it to within drop_tol ||W||. Returns the
    parameters and the boolean mask of the groups kept."""
    kept = np.ones(len(movable), bool)
    while (~kept).sum() < max_drop:
        G = len(eta) // fam.n_g
        if G < 2:
            break
        ans, gram = fam[G][0], fam[G][4]
        P, Q, c = (np.asarray(v) for v in gram(jnp.asarray(eta)))
        alphas = [1.0, 1j][:ans.nw]
        nb = len(alphas)
        Gm = np.block([[0.5 * np.real(a * b * P + a * np.conj(b) * Q) for b in alphas] for a in alphas])
        x = np.concatenate([c.real, c.imag][:nb])
        e = np.concatenate([np.full(G, ans.chi.sum()), np.zeros(G)][:nb * G])
        W2 = x @ Gm @ x
        best, err, fit = None, np.inf, None
        for k in np.flatnonzero(movable[kept]):  # project W on the span of the other groups (robust to exact duplicates)
            rest = np.setdiff1d(np.arange(nb * G), [k + j * G for j in range(nb)])
            Gr = np.linalg.pinv(Gm[np.ix_(rest, rest)], rcond=1e-12, hermitian=True)
            b = Gm[rest] @ x
            xr = Gr @ b
            if ans.chi.sum() != 0:  # keep the trace
                v = Gr @ e[rest]
                xr = xr + v * (e @ x - e[rest] @ xr) / (e[rest] @ v)
            e2 = W2 - 2 * b @ xr + xr @ Gm[np.ix_(rest, rest)] @ xr
            if e2 < err:
                best, err, fit = k, e2, xr
        if best is None:
            break
        tab = np.array(eta).reshape(G, ans.n_g)
        tab = tab[np.setdiff1d(np.arange(G), [best])]
        tab[:, :nb] = fit.reshape(nb, G - 1).T
        if err > drop_tol ** 2 * W2:  # reweighting is not enough: refit all parameters of the remaining groups
            new, val = refit(fam, eta, tab.ravel(), iters)
            if val > drop_tol ** 2:
                break
            tab = new.reshape(G - 1, ans.n_g)
        eta = tab.ravel()
        kept[np.flatnonzero(kept)[best]] = False
    return eta, kept


def _regauge(fam, eta):
    """Stored weights = normalized weights (even sector), so adding or removing a zero-weight group leaves the others unchanged."""
    G = len(eta) // fam.n_g
    ans = fam[G][0]
    e = np.array(eta).reshape(G, ans.n_g)
    if not ans.odd:
        e[:, 0] = np.asarray(ans.weights(jnp.asarray(e))).real
    return ans, e


def spawn(fam, t, eta, rng, k=64, shift=1.5):
    """Best of k zero-weight candidates; returns the enlarged parameters with r and ||L W|| at time t."""
    ans, e = _regauge(fam, eta)
    G, o, d = ans.G, ans.nw, ans.d
    c, _, A = (np.asarray(x) for x in ans.components(jnp.asarray(e.ravel())))
    c, A = c.reshape(G, ans.g)[:, 0], A.reshape(G, ans.g, d, d)[:, 0]
    par = rng.choice(G, k, p=np.abs(c) / np.abs(c).sum())
    new = e[par].copy()
    new[:, :o] = 0.0
    new[:, o:o + d] += shift * np.einsum("kij,kj->ki", np.linalg.cholesky(A[par]), rng.normal(size=(k, d)))
    cands = np.concatenate([np.broadcast_to(e, (k, G, ans.n_g)), new[:, None]], 1).reshape(k, -1)
    gain = np.array([float(fam[G + 1][2](t, jnp.asarray(x))) for x in cands])
    best = cands[int(np.nanargmax(gain))]
    r, _, lw = fam[G + 1][1](t, jnp.asarray(best))
    return best, float(r), float(lw)


def vamos_adaptive(gen, branch, S, tlist, e_ops, n_gaussians, opts, settings):
    """vamos with an adaptive basis (one symmetry sector); called by vamos(..., adaptive=True or a dict of settings)."""
    from .solver import Result, evaluate
    unknown = set(settings) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"unknown adaptive settings {sorted(unknown)}: see vamos.adaptive.DEFAULTS")
    cfg = DEFAULTS | dict(settings)
    chi, groups = branch
    g = 1 if S is None else 2
    base = Ansatz(gen.M, max(1, n_gaussians // g), opts.covariance, S, chi < 0, opts.complex_weights)
    fam = Family(base, gen, opts)
    rng = np.random.default_rng(opts.seed)
    y = initial_parameters(base, groups, rng, opts.spread, opts.jitter, False)[0]
    n = len(tlist) - 1
    seg = max(1, min(int(cfg["segment"]), n))
    G, t0, steps, status = base.G, time.perf_counter(), 0, 0
    age = np.zeros(G)
    traj, rw, log = [(fam[G][0], y)], [fam[G][1](tlist[0], jnp.asarray(y))], []
    k = 0
    while k < n:
        ans, res, _, solver, _ = fam[G]
        ts = tlist[k:min(k + seg, n) + 1]
        out, s, st, _ = solver(jnp.asarray(y), jnp.asarray(ts), 0.0)
        out, steps = np.asarray(out), steps + int(s)
        if st or not np.isfinite(out).all() or time.perf_counter() - t0 > opts.timeout:
            status = int(st) or -1
            break
        traj += [(ans, x) for x in out[1:]]
        rw += [res(t, jnp.asarray(x)) for t, x in zip(ts[1:], out[1:])]
        y, age, k = out[-1], age + ts[-1] - ts[0], k + len(ts) - 1
        n_drop = 0
        if cfg["drop_tol"] and G > 1 and (k // seg) % cfg["compress_every"] == 0:
            y, kept = compress(fam, y, cfg["drop_tol"], age > cfg["min_age"], iters=cfg["refit_iters"])
            age, n_drop, G = age[kept], int((~kept).sum()), int(kept.sum())
        r, _, lw = (float(v) for v in fam[G][1](tlist[k], jnp.asarray(y)))
        w = norm_w(fam, y)
        n_add = 0
        while n_add < cfg["max_add"] and r > cfg["tol"] * lw and r > cfg["abs_tol"] * w and g * G < cfg["max_gaussians"]:
            y, r, lw = spawn(fam, tlist[k], y, rng, cfg["candidates"], cfg["shift"])
            G, age, n_add = G + 1, np.append(age, 0.0), n_add + 1
        log.append((tlist[k], g * G, r, lw, w, n_add, n_drop))
        if opts.progress:
            print(f"  t = {tlist[k]:g}  N_G = {g * G} (+{n_add} -{n_drop})  r/|LW| = {r / lw:.3f}  r/|W| = {r / w:.3f}  "
                  f"steps = {steps}  wall = {time.perf_counter() - t0:.0f} s", flush=True)
    nan = np.full_like(traj[0][1], np.nan)
    traj += [(traj[-1][0], nan)] * (len(tlist) - len(traj))
    rw = np.array([np.asarray(v, float) for v in rw] + [(np.nan,) * 3] * (len(tlist) - len(rw)))
    result = Result(tlist, [dict(segments=traj, sector="odd" if chi < 0 else "even")],
                    stats=dict(wall=time.perf_counter() - t0, compile=0.0, steps=steps, status=status),
                    residual=rw[:, 0], norm=rw[:, 1],
                    log=np.array(log, float).reshape(-1, 7))
    result.expect = evaluate(e_ops, tlist, result.states)
    return result
