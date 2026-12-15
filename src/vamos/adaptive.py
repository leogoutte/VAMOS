"""Adaptive number of Gaussians (Sec. VI), driven by the McLachlan residual r. After every segment, with
eps_max = max(tol ||L W||, abs_tol ||W||):
- r < eps_min ||W||: remove one group, the one whose reduced state has the smallest residual r', among those that the others
  absorb to within drop_tol ||W|| (refit of their weights, trace kept, else of all their parameters), and only if r' <= eps_max;
- r > eps_max: append the zero-weight group that lowers the residual most (at most max_add per segment);
- otherwise keep N_G (eps_min < abs_tol leaves this band).
A zero-weight group changes neither W nor the other tangents, so the drop of r^2 it brings is a closed-form Schur complement in
its centre and covariance (_make_schur): candidates, weight-sampled parents shifted by a few standard deviations, are ranked by
it and the best are refined by L-BFGS on its exact gradient. A removal also needs the jump bound: r' measures the rate at which
error enters, not the jump ||W' - W||, and it vanishes on any stationary state. The jumps are logged and added to Result.error.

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
from .hermite import HermiteProgram
from .integrate import dopri5, make_residual, make_rhs
from .states import initial_parameters

DEFAULTS = dict(
    tol=0.05,            # add Gaussians while r > eps_max = max(tol ||L W||, abs_tol ||W||) ...
    abs_tol=0.01,        # ... (abs_tol is a rate, in the time units of H)
    eps_min=0.005,       # remove one group per segment while r < eps_min ||W|| (0: never; else below abs_tol) ...
    drop_tol=0.01,       # ... one that the others absorb to within drop_tol ||W||
    max_gaussians=64,    # upper limit of N_G
    segment=2,           # output intervals between basis updates
    max_add=2,           # groups added per update
    min_age=1.0,         # groups younger than this (time units) are not removed
    candidates=256,      # zero-weight candidates ranked per added group
    refine=4,            # the best candidates refined by L-BFGS
    shift=1.5,           # candidate offset from its parent, in standard deviations
    refit_iters=2000,    # L-BFGS iterations of the refit after a removal
)


class Family:
    """Compiled (ansatz, residual, solver, group Gram matrix, (T, V), velocity) for every number of groups G (kept for G +- 1)."""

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
            self.cache[G] = (ans, make_residual(ans, gen, tv, rhs), dopri5(rhs, o.rtol, o.atol, o.max_steps), _make_gram(ans),
                             tv, rhs)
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


def _absorb(fam, eta, movable):
    """Removal candidates (err, k, eta') for each `movable` group k, sorted by err = ||W' - W||^2 / ||W||^2: W projected on the
    span of the other groups (least-squares refit of their weights, trace kept; robust to exact duplicates)."""
    G = len(eta) // fam.n_g
    ans, gram = fam[G][0], fam[G][3]
    P, Q, c = (np.asarray(v) for v in gram(jnp.asarray(eta)))
    alphas = [1.0, 1j][:ans.nw]
    nb = len(alphas)
    Gm = np.block([[0.5 * np.real(a * b * P + a * np.conj(b) * Q) for b in alphas] for a in alphas])
    x = np.concatenate([c.real, c.imag][:nb])
    e = np.concatenate([np.full(G, ans.chi.sum()), np.zeros(G)])[:nb * G]
    W2 = x @ Gm @ x
    cands = []
    for k in np.flatnonzero(movable):
        rest = np.setdiff1d(np.arange(nb * G), [k + j * G for j in range(nb)])
        Gr = np.linalg.pinv(Gm[np.ix_(rest, rest)], rcond=1e-12, hermitian=True)
        b = Gm[rest] @ x
        xr = Gr @ b
        if ans.chi.sum() != 0:  # keep the trace: shift along G_rest^+ e
            v = Gr @ e[rest]
            xr = xr + v * (e @ x - e[rest] @ xr) / (e[rest] @ v)
        tab = np.array(eta).reshape(G, ans.n_g)[np.setdiff1d(np.arange(G), [k])]
        tab[:, :nb] = xr.reshape(nb, G - 1).T
        cands.append(((W2 - 2 * b @ xr + xr @ Gm[np.ix_(rest, rest)] @ xr) / W2, k, tab.ravel()))
    return sorted(cands, key=lambda cand: cand[0])


def remove(fam, t, eta, drop_tol, movable, accept, iters, max_refits=1):
    """Of the `movable` groups that the others absorb to within drop_tol ||W|| (weight refit, else, while none is found, up to
    max_refits refits of all parameters in order of the weight-refit distance), remove the one whose reduced state has the
    smallest residual r' at time t, provided accept(r', ||W'||, ||L W'||). Returns (r', ||W'||, ||L W'||, k, eta',
    ||W' - W|| / ||W||) or None."""
    G, best, refits = len(eta) // fam.n_g, None, 0
    for err, k, tab in _absorb(fam, eta, movable):
        if not err <= drop_tol ** 2:
            if best is not None or refits == max_refits:
                break
            tab, err = refit(fam, eta, tab, iters)
            refits += 1
            if not err <= drop_tol ** 2:
                break
        r, w, lw = (float(v) for v in fam[G - 1][1](t, jnp.asarray(tab)))
        if accept(r, w, lw) and (best is None or r < best[0]):
            best = (r, w, lw, k, tab, np.sqrt(max(err, 0.0)))
    return best


def _regauge(fam, eta):
    """Stored weights = normalized weights (even sector), so adding or removing a zero-weight group leaves the others unchanged."""
    G = len(eta) // fam.n_g
    ans = fam[G][0]
    e = np.array(eta).reshape(G, ans.n_g)
    if not ans.odd:
        e[:, 0] = np.asarray(ans.weights(jnp.asarray(e))).real
    return ans, e


def _make_schur(fam, G):
    """(state(t, eta), gains(rows, state), value_and_grad(row, state)): the drop u.S^-1.u of r^2 when the group `row` (one group's
    parameters) is appended at zero weight to the state eta of G groups. Such a group leaves W and the other tangents unchanged
    and adds only its weight directions g_p (Re F~ - mean_h Re F_h, and Re iF~ with complex weights), so the regularized
    least-squares problem for the velocity gains one bordered block. With b_jp = <d_j W, g_p>, x the old velocity and H its
    regularized normal matrix, u = <g, L W> - b.x is the overlap of g with the old residual L W - W_dot and S = <g, g> - b.H^-1.b
    its norm outside the old tangent space. The candidate meets the K old components once, O(K) pairs instead of the O(K^2) of
    T at G + 1, and the gain is differentiable in its centre and covariance."""
    ans, one, o = fam[G][0], fam.base.resized(1), fam.opts
    tv, rhs = fam[G][4:6]
    prog = HermiteProgram(fam.gen.lists, 2 * ans.d, derivs=False)

    def kernel(z, A, w, B, wts):  # <N(z, A), L N(w, B)>
        P, u, K = analytic._overlap(z, A, w, B)
        return K * prog.contract(prog.values(*analytic._sources(A, B, w, P, u)), wts)
    overlap, gen_grid = _pair_grid(), jax.vmap(jax.vmap(kernel, (None, None, 0, 0, None)), (0, 0, None, None, None))

    def ip(C1, C2, wts=None):  # <Re f1, Re f2>, or <Re f1, L Re f2> with the generator weights wts; f = sum_k c_k N(z_k, A_k)
        (c1, z1, A1), (c2, z2, A2) = C1, C2
        grid = overlap if wts is None else lambda *a: gen_grid(*a, wts)
        return 0.5 * jnp.real(c1 @ grid(z1, A1, z2, A2) @ c2 + c1 @ grid(z1, A1, z2.conj(), A2) @ c2.conj())

    def tangent(eta, C):  # b_j = <d_j W, Re f>
        return jax.grad(lambda e: ip(ans.components(e), C))(eta)

    def regularize(H):  # the normal matrix of make_rhs: T + lam I (Tikhonov) or T + lam (diag T + lam) (Jacobi)
        return H + o.lam * (jnp.diag(jnp.diag(H) + o.lam) if o.regularization == "jacobi" else jnp.eye(len(H)))

    @jax.jit
    def state(t, eta):
        coef = fam.gen.coefficients(t)
        T, _ = tv(eta, coef)
        W, wts = ans.components(eta), prog.weights(jnp.asarray(coef, float))
        fixed = [] if ans.odd else [(jnp.tile(jnp.asarray(ans.chi, complex), G) / G, *W[1:])]  # mean_h F_h
        return dict(eta=eta, W=W, wts=wts, x=rhs(t, eta), C=jnp.linalg.cholesky(regularize(T)), fixed=fixed,
                    v=[ip(f, W, wts) for f in fixed], b=[tangent(eta, f) for f in fixed], s=[ip(f, f) for f in fixed])

    def gain(row, st):
        _, zt, At = one.components(row)
        chi = jnp.asarray(ans.chi, complex)
        new = [(a * chi, zt, At) for a in (1.0, 1j)[:ans.nw]]  # Re F~, Re iF~
        f = st["fixed"] + new
        v = jnp.stack(st["v"] + [ip(g, st["W"], st["wts"]) for g in new])
        B = jnp.stack(st["b"] + [tangent(st["eta"], g) for g in new], 1)
        s = jnp.array([[st["s"][0] if i == j == 0 and st["fixed"] else ip(a, b) for j, b in enumerate(f)] for i, a in enumerate(f)])
        P = np.eye(len(f))[len(f) - ans.nw:]
        if st["fixed"]:
            P[0, 0] = -1.0  # g_1 = Re F~ - mean_h Re F_h
        v, B, s = P @ v, B @ P.T, regularize(P @ s @ P.T)
        u = v - B.T @ st["x"]
        S = s - B.T @ jax.scipy.linalg.cho_solve((st["C"], True), B)
        return u @ jnp.linalg.solve(S, u)
    return state, jax.jit(jax.vmap(gain, (0, None))), jax.jit(jax.value_and_grad(gain))


def spawn(fam, t, eta, rng, k=256, shift=1.5, refine=4, iters=50):
    """Best of k zero-weight candidates, ranked by the closed-form gain of _make_schur, the best `refine` of them first improved
    by L-BFGS over their centre and covariance. Returns the enlarged parameters with r and ||L W|| at time t."""
    ans, e = _regauge(fam, eta)
    G, o, d = ans.G, ans.nw, ans.d
    c, _, A = (np.asarray(x) for x in ans.components(jnp.asarray(e.ravel())))
    c, A = c.reshape(G, ans.g)[:, 0], A.reshape(G, ans.g, d, d)[:, 0]
    par = rng.choice(G, k, p=np.abs(c) / np.abs(c).sum())
    new = e[par].copy()
    new[:, :o] = 0.0
    new[:, o:o + d] += shift * np.einsum("kij,kj->ki", np.linalg.cholesky(A[par]), rng.normal(size=(k, d)))
    key = ("schur", G)
    if key not in fam.cache:
        fam.cache[key] = _make_schur(fam, G)
    state, gains, value_grad = fam.cache[key]
    st = state(t, jnp.asarray(e.ravel()))
    with warnings.catch_warnings():  # as in refit
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        gain = np.array(gains(jnp.asarray(new), st))
        for i in np.argsort(np.where(np.isfinite(gain), -gain, np.inf))[:refine]:
            def fun(p, i=i):
                g, dg = value_grad(jnp.asarray(np.r_[new[i, :o], p]), st)
                return -float(g), -np.asarray(dg)[o:]
            sol = minimize(fun, new[i, o:], jac=True, method="L-BFGS-B", options=dict(maxiter=iters))
            if np.isfinite(sol.fun) and -sol.fun > gain[i]:
                new[i, o:], gain[i] = sol.x, -sol.fun
    best = np.concatenate([e, new[int(np.nanargmax(gain))][None]]).ravel()
    r, _, lw = fam[G + 1][1](t, jnp.asarray(best))
    return best, float(r), float(lw)


def vamos_adaptive(gen, branch, S, tlist, e_ops, n_gaussians, opts, settings):
    """vamos with an adaptive basis (one symmetry sector); called by vamos(..., adaptive=True or a dict of settings)."""
    from .solver import Result, evaluate
    unknown = set(settings) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"unknown adaptive settings {sorted(unknown)}: see vamos.adaptive.DEFAULTS")
    cfg = DEFAULTS | dict(settings)
    if cfg["eps_min"] and not cfg["eps_min"] < cfg["abs_tol"]:
        raise ValueError("eps_min must lie below abs_tol, or removals would trigger insertions")
    eps_max = lambda w, lw: max(cfg["tol"] * lw, cfg["abs_tol"] * w)  # noqa: E731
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
        ans, res, solver = fam[G][:3]
        ts = tlist[k:min(k + seg, n) + 1]
        out, s, st, _ = solver(jnp.asarray(y), jnp.asarray(ts), 0.0)
        out, steps = np.asarray(out), steps + int(s)
        if st or not np.isfinite(out).all() or time.perf_counter() - t0 > opts.timeout:
            status = int(st) or -1
            break
        traj += [(ans, x) for x in out[1:]]
        rw += [res(t, jnp.asarray(x)) for t, x in zip(ts[1:], out[1:])]
        y, age, k = out[-1], age + ts[-1] - ts[0], k + len(ts) - 1
        r, w, lw = (float(v) for v in rw[-1])
        n_drop, jump = 0, 0.0
        if cfg["eps_min"] and G > 1 and r < cfg["eps_min"] * w:
            out = remove(fam, tlist[k], y, cfg["drop_tol"], age > cfg["min_age"], lambda r, w, lw: r <= eps_max(w, lw),
                         cfg["refit_iters"])
            if out is not None:
                r, w, lw, kk, y, jump = out
                age, n_drop, G = np.delete(age, kk), 1, G - 1
        n_add = 0
        while n_add < cfg["max_add"] and r > eps_max(w, lw) and g * G < cfg["max_gaussians"]:
            y, r, lw = spawn(fam, tlist[k], y, rng, cfg["candidates"], cfg["shift"], cfg["refine"])
            G, age, n_add = G + 1, np.append(age, 0.0), n_add + 1
        log.append((tlist[k], g * G, r, lw, w, n_add, n_drop, jump))
        if opts.progress:
            print(f"  t = {tlist[k]:g}  N_G = {g * G} (+{n_add} -{n_drop})  r/|LW| = {r / lw:.3f}  r/|W| = {r / w:.3f}  "
                  f"steps = {steps}  wall = {time.perf_counter() - t0:.0f} s", flush=True)
    nan = np.full_like(traj[0][1], np.nan)
    traj += [(traj[-1][0], nan)] * (len(tlist) - len(traj))
    rw = np.array([np.asarray(v, float) for v in rw] + [(np.nan,) * 3] * (len(tlist) - len(rw)))
    result = Result(tlist, [dict(segments=traj, sector="odd" if chi < 0 else "even")],
                    stats=dict(wall=time.perf_counter() - t0, compile=0.0, steps=steps, status=status),
                    residual=rw[:, 0], norm=rw[:, 1],
                    log=np.array(log, float).reshape(-1, 8))
    result.expect = evaluate(e_ops, tlist, result.states)
    return result
