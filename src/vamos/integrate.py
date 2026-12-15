"""Regularized Dirac-Frenkel equations (T + lam) theta_dot = V, the McLachlan residual, and their time integration by a
JIT-compiled adaptive 5th-order Dormand-Prince method (RMS error norm, integral step-size controller, no restarts between output
times). Stage times are kept strictly inside each output interval, so coefficients may jump at output times (e.g. a drive switched
on).
"""
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_factor, cho_solve

from . import analytic


def make_rhs(tv, coefficients, lam=1e-6, reg="jacobi", frozen=None):
    """(t, eta) -> theta_dot = (T + lam)^-1 V(t), with V linear in the generator coefficients coefficients(t).
    reg="tikhonov" solves (T + lam I) x = V; "jacobi" does the same in coordinates scaled to unit diag(T) (invariant under
    rescaling single parameters). frozen: static boolean mask of coordinates kept fixed (zero velocity)."""
    if reg not in ("tikhonov", "jacobi"):
        raise ValueError(f"unknown regularization {reg!r}")
    keep = None if frozen is None or not np.any(frozen) else jnp.asarray(~np.asarray(frozen, bool))

    @jax.jit
    def rhs(t, eta):
        T, V = tv(eta, coefficients(t))
        if keep is not None:
            T, V = jnp.where(keep[:, None] & keep[None, :], T, jnp.diag((~keep).astype(T.dtype))), jnp.where(keep, V, 0.0)
        D = jnp.ones_like(V) if reg == "tikhonov" else jnp.sqrt(jnp.diag(T) + lam)
        T, V = T / jnp.outer(D, D), V / D
        return cho_solve(cho_factor(T + lam * jnp.eye(T.shape[0])), V) / D

    return rhs


def make_residual(ans, gen, tv, rhs):
    """Jitted (t, eta) -> (r, ||W||, ||L W||): McLachlan residual r = ||L W - W_dot|| of the update rhs takes (regularization and
    frozen coordinates included), the L2 norm of W and that of L W, in the units of T and V (||W||^2 = Tr rho^2)."""
    lw2, w2 = analytic.make_gen_norm(ans, gen), analytic.make_purity(ans)

    @jax.jit
    def f(t, eta):
        coef = gen.coefficients(t)
        T, V = tv(eta, coef)
        x = rhs(t, eta)
        LW2 = lw2(eta, coef)
        return jnp.sqrt(jnp.maximum(LW2 - 2 * V @ x + x @ T @ x, 0.0)), jnp.sqrt(w2(eta)), jnp.sqrt(LW2)
    return f


_C = np.array([0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1])
_A = [[], [1 / 5], [3 / 40, 9 / 40], [44 / 45, -56 / 15, 32 / 9], [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
      [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
      [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84]]
_E = np.array([35 / 384 - 5179 / 57600, 0, 500 / 1113 - 7571 / 16695, 125 / 192 - 393 / 640, -2187 / 6784 + 92097 / 339200,
               11 / 84 - 187 / 2100, -1 / 40])


def dopri5(rhs, rtol=1e-8, atol=1e-10, max_steps=10 ** 5):
    """Jitted (y0, ts, h0) -> (y at ts, steps, status, h): status 1 once max_steps (attempted steps) is exceeded, the step size
    collapses or the state is no longer finite; h is the step to continue with (h0 <= 0: automatic initial step)."""
    def norm(x, y0, y1):
        return jnp.sqrt(jnp.mean((x / (atol + rtol * jnp.maximum(jnp.abs(y0), jnp.abs(y1)))) ** 2))

    def interval(carry, ab):
        t0, t1 = ab
        eps = 1e-12 * (t1 - t0)
        f = lambda t, y: rhs(jnp.clip(t, t0 + eps, t1 - eps), y)  # noqa: E731

        def first_step(y, h):
            """Hairer's initial step when h <= 0, and the first stage at t0."""
            k0 = f(t0, y)

            def auto(_):
                d0, d1 = norm(y, y, y), norm(k0, y, y)
                h1 = jnp.minimum(jnp.where((d0 < 1e-5) | (d1 < 1e-5), 1e-6, 0.01 * d0 / d1), t1 - t0)
                d2 = norm(f(t0 + h1, y + h1 * k0) - k0, y, y) / h1
                h2 = jnp.where(jnp.maximum(d1, d2) <= 1e-15, jnp.maximum(1e-6, h1 * 1e-3), (0.01 / jnp.maximum(d1, d2)) ** 0.2)
                return jnp.asarray(jnp.minimum(100 * h1, h2), float)

            return jax.lax.cond(h > 0, lambda _: jnp.asarray(h, float), auto, None), k0

        def body(c):
            t, y, k1, h, steps, status = c
            hs = jnp.minimum(h, t1 - t)
            ks = [k1]
            for i in range(1, 7):
                ks.append(f(t + _C[i] * hs, y + hs * sum(a * k for a, k in zip(_A[i], ks) if a != 0)))
            y1 = y + hs * sum(a * k for a, k in zip(_A[6], ks) if a != 0)
            err = norm(hs * sum(e * k for e, k in zip(_E, ks) if e != 0), y, y1)
            ok = (err <= 1.0) & jnp.isfinite(err) & jnp.all(jnp.isfinite(y1))
            fac = jnp.where(jnp.isfinite(err), jnp.clip(0.9 * jnp.maximum(err, 1e-10) ** -0.2, 0.2, 10.0), 0.2)
            fac = jnp.where(ok, fac, jnp.minimum(fac, 1.0))
            last = hs >= t1 - t
            hn = jnp.where(ok & last & (hs < h), jnp.maximum(h, hs * fac), hs * fac)
            t = jnp.where(ok, jnp.where(last, t1, t + hs), t)
            steps = steps + 1
            bad = (steps >= max_steps) | (hn < 1e-13 * jnp.maximum(1.0, jnp.abs(t))) | ~jnp.all(jnp.isfinite(y))
            return (t, jnp.where(ok, y1, y), jnp.where(ok, ks[6], k1), hn, steps, jnp.where(bad, 1, status))

        y, h, steps, status = carry
        h, k0 = first_step(y, h)
        t, y, _, h, steps, status = jax.lax.while_loop(lambda c: (c[0] < t1) & (c[5] == 0), body,
                                                       (t0, y, k0, h, steps, status))
        return (y, h, steps, status), jnp.where(status == 0, y, jnp.nan)

    def solve(y0, ts, h0):
        (_, h, steps, status), ys = jax.lax.scan(interval, (y0, h0, 0, 0), jnp.stack([ts[:-1], ts[1:]], 1))
        return jnp.concatenate([y0[None], ys]), steps, status, h

    return jax.jit(solve)


def evolve(rhs, y0, tlist, rtol=1e-8, atol=1e-10, max_steps=10 ** 5, segment=10, timeout=np.inf, progress=False):
    """Integrate y' = rhs(t, y) and return (y at tlist (NaN after a failure), info). The output intervals are processed `segment`
    at a time (one compiled call each; max_steps applies per call), which bounds the work lost to a failure and lets `timeout`
    (seconds) and `progress` take effect. info: wall and compile time [s], steps, status (0 done, 1 integrator failure or stall,
    -1 timeout)."""
    tlist = np.asarray(tlist, float)
    n = len(tlist) - 1
    segment = max(1, min(segment, n)) if n else 1
    solver = dopri5(rhs, rtol, atol, max_steps)
    ys = np.full((len(tlist), len(y0)), np.nan)
    ys[0] = np.asarray(y0, float)
    steps, h, status = 0, 0.0, 0
    t0 = time.perf_counter()
    compiled = solver.lower(jnp.asarray(ys[0]), jnp.asarray(tlist[:segment + 1]), 0.0).compile() if n else None
    compile_time, t1 = time.perf_counter() - t0, time.perf_counter()
    k = 0
    while k < n:
        ts = tlist[k:min(k + segment, n) + 1]
        call = compiled if len(ts) == segment + 1 else solver
        out, s, st, h = jax.block_until_ready(call(jnp.asarray(ys[k]), jnp.asarray(ts), float(h)))
        ys[k + 1:k + len(ts)] = np.asarray(out)[1:]
        steps, status, k = steps + int(s), int(st), k + len(ts) - 1
        if progress:
            print(f"  t = {tlist[k]:g}  steps = {steps}  wall = {time.perf_counter() - t1:.1f} s", flush=True)
        if status:
            ys[k + 1:] = np.nan
            break
        if k < n and time.perf_counter() - t1 > timeout:
            status = -1
            break
    return ys, dict(wall=time.perf_counter() - t1, compile=compile_time, steps=steps, status=status)
