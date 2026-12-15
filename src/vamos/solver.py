"""vamos: the Variational Analytic Multi-gaussian Open quantum system Solver."""
import json
from dataclasses import dataclass, fields
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from . import analytic
from .ansatz import Ansatz
from .integrate import evolve, make_residual, make_rhs
from .observables import State
from .operators import Operator, n_modes
from .phasespace import lindblad
from .states import InitialState, initial_parameters, sector_groups, symmetry_vector


@dataclass
class Options:
    """Numerical options of vamos, passed to it as keyword arguments. The defaults are those of the article's cat simulations.

    Ansatz
      symmetry          None, 'parity' (all modes), a list of modes whose (q, p) flip, or a +-1 vector: Gaussians come in mirror
                        pairs, and each parity sector is evolved separately
      sector            'auto' (the sectors the initial state occupies), 'even' or 'odd'
      covariance        'full' (any covariance) or 'squeeze' (per-mode pure squeezed vacuum, the chart of Tosca et al.)
      complex_weights   complex weights c_k (needed for interference fringes that move); False: real weights
      spread            the initial state is placed exactly; the other Gaussians start with zero weight, their centres drawn
                        around it with this standard deviation
      jitter            scale of the small random offsets of the start (0: exact start)
      seed              random seed of the start
      freeze_symmetric  keep fixed the coordinates along which a self-conjugate group (a cat fringe) is even, as the exact flow does
    Equations of motion
      regularization    'jacobi' (Tikhonov in coordinates scaled to unit diag T) or 'tikhonov'; lam its strength
      evaluator         'analytic' or 'ad' (automatic differentiation, as in Tosca et al.; for validation)
    Integration (adaptive Dormand-Prince)
      rtol, atol        error tolerances
      max_steps         step limit per compiled segment
      segment           output intervals per compiled call (progress and timeout act between segments)
      residual          also compute the McLachlan residual r(t) = ||L W - W_dot|| and ||W(t)||
      progress          print the time reached after every segment
      timeout           wall-time limit in seconds"""
    symmetry: object = None
    sector: str = "auto"
    covariance: str = "full"
    complex_weights: bool = True
    spread: float = 1.0
    jitter: float = 1.0
    seed: int = 1
    freeze_symmetric: bool = True
    regularization: str = "jacobi"
    lam: float = 1e-6
    evaluator: str = "analytic"
    rtol: float = 1e-8
    atol: float = 1e-10
    max_steps: int = 10 ** 5
    segment: int = 10
    residual: bool = True
    progress: bool = False
    timeout: float = np.inf


class Result:
    """Output of vamos.

    times; expect: list (or dict, as e_ops) of arrays over times; states: State at every time (lazy); stats: wall and compile
    time [s], steps, status (0 done, 1 integrator failure or stall, -1 timeout); residual, norm: McLachlan residual r(t) and ||W(t)||
    (the units of Tr rho^2); error: int_0^t r / ||W(t)||, plus the jumps ||W' - W|| / ||W|| of adaptive removals, a reference-free
    convergence indicator; branches: per sector the Ansatz and the parameter trajectory (params, shape (len(times), ansatz.size));
    log: the adaptive basis log, one row (t, N_G, r, ||L W||, ||W||, added, removed, jump) per basis update."""

    def __init__(self, times, branches, expect=None, stats=None, residual=None, norm=None, log=None):
        self.times, self.branches = np.asarray(times), branches
        self.expect, self.stats, self.residual, self.norm, self.log = expect, stats or {}, residual, norm, log

    @property
    def params(self):
        return self.branches[0]["params"] if len(self.branches) == 1 else [b["params"] for b in self.branches]

    @property
    def ansatz(self):
        return self.branches[0]["ansatz"] if len(self.branches) == 1 else [b["ansatz"] for b in self.branches]

    @property
    def error(self):
        if self.residual is None:
            return None
        r, t = self.residual, self.times
        err = np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) * np.diff(t))]) / self.norm
        if self.log is not None and self.log.shape[1] > 7:  # adaptive runs: add the jumps of the removals made up to each time
            err = err + np.array([self.log[self.log[:, 0] <= s, 7].sum() for s in t])
        return err

    def state(self, k):
        parts = []
        for b in self.branches:
            seg = b["segments"][k] if "segments" in b else None
            ans, eta = (seg if seg is not None else (b["ansatz"], b["params"][k]))
            if not np.isfinite(eta).all():
                return None
            parts.append(State.from_params(ans, eta))
        return parts[0] if len(parts) == 1 else State.concat(parts)

    @property
    def states(self):
        return _Lazy(self)

    def save(self, path):
        """Write times, expectation values, statistics, residual and the parameter trajectories to an .npz file."""
        out = dict(times=self.times, stats=json.dumps(self.stats), n_branches=len(self.branches))
        if self.residual is not None:
            out.update(residual=self.residual, norm=self.norm)
        if self.log is not None:
            out["log"] = self.log
        if isinstance(self.expect, dict):
            out.update({f"expect:{k}": np.asarray(v) for k, v in self.expect.items()})
        elif self.expect is not None:
            out.update({f"expect#{i}": np.asarray(v) for i, v in enumerate(self.expect)})
        for i, b in enumerate(self.branches):
            if "segments" in b:  # adaptive: per-time parameter vectors of varying size
                out[f"b{i}_sizes"] = np.array([a.G for a, _ in b["segments"]])
                out[f"b{i}_flat"] = np.concatenate([e for _, e in b["segments"]])
            else:
                out[f"b{i}_params"] = b["params"]
            out[f"b{i}_ansatz"] = json.dumps(_spec(b["ansatz"] if "ansatz" in b else b["segments"][0][0]))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **out)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        branches = []
        for i in range(int(d["n_branches"])):
            ans = _from_spec(json.loads(str(d[f"b{i}_ansatz"])))
            if f"b{i}_params" in d:
                branches.append(dict(ansatz=ans, params=d[f"b{i}_params"]))
            else:
                sizes, flat = d[f"b{i}_sizes"], d[f"b{i}_flat"]
                cuts = np.cumsum([0] + [int(G) * ans.n_g for G in sizes])
                branches.append(dict(segments=[(ans.resized(int(G)), flat[a:b]) for G, a, b in zip(sizes, cuts[:-1], cuts[1:])]))
        keys = [k for k in d.files if k.startswith("expect")]
        expect = ({k[7:]: d[k] for k in keys} if any(k.startswith("expect:") for k in keys)
                  else [d[f"expect#{i}"] for i in range(len(keys))])
        return cls(d["times"], branches, expect, json.loads(str(d["stats"])), d["residual"] if "residual" in d else None,
                   d["norm"] if "norm" in d else None, d["log"] if "log" in d else None)


class _Lazy:
    def __init__(self, res):
        self.res = res

    def __len__(self):
        return len(self.res.times)

    def __getitem__(self, k):
        if isinstance(k, slice):
            return [self.res.state(i) for i in range(*k.indices(len(self)))]
        return self.res.state(k % len(self))

    def __iter__(self):
        return (self.res.state(k) for k in range(len(self)))


def _spec(ans):
    return dict(M=ans.M, G=ans.G, cov=ans.cov, sym=None if ans.g == 1 else ans.S[1].tolist(), odd=bool(ans.odd),
                complex_weights=ans.nw == 2)


def _from_spec(s):
    return Ansatz(s["M"], s["G"], s["cov"], s["sym"], s["odd"], s["complex_weights"])


def _evaluator(name):
    if name == "analytic":
        return analytic.make_tv
    if name == "ad":
        from . import autodiff
        return autodiff.make_tv
    raise ValueError(f"unknown evaluator {name!r}")


def evaluate(e_ops, times, states):
    """Expectation values of e_ops (list or dict of Operators or callables f(t, State)) at the given states (None: NaN)."""
    if e_ops is None:
        return None
    names, ops = (list(e_ops), list(e_ops.values())) if isinstance(e_ops, dict) else (None, list(e_ops))
    out = []
    for op in ops:
        vals = []
        for t, s in zip(times, states):
            if s is None:
                vals.append(None)
            elif isinstance(op, Operator):
                vals.append(s.expect(op))
            else:
                vals.append(op(t, s))
        ref = next((np.asarray(v) for v in vals if v is not None), np.zeros(()))
        vals = [np.full(ref.shape, np.nan) if v is None else np.asarray(v) for v in vals]
        arr = np.array(vals)
        out.append(arr.real if np.iscomplexobj(arr) and np.nanmax(np.abs(arr.imag), initial=0) < 1e-12 else arr)
    return dict(zip(names, out)) if names is not None else out


def vamos(H, psi0, tlist, c_ops=None, e_ops=None, n_gaussians=16, adaptive=False, **options):
    """Evolve psi0 under d rho/dt = -i[H, rho] + sum_k D[L_k] rho with a variational Wigner function of n_gaussians Gaussians and
    evaluate e_ops at tlist (the conventions of QuTiP's mesolve).

    H            Operator (polynomial in vamos.destroy(j), vamos.create(j)) or a list [H0, [H1, f1], ...] for H0 + f1(t) H1 + ...
    psi0         InitialState (vamos.vacuum, coherent, cat, superposition) or a State (e.g. result.states[-1])
    tlist        output times; time-dependent coefficients may jump only at these times
    c_ops        collapse operators: Operators, [L, f] for f(t) L, or lists of terms [L0, [L1, f1], ...] for L0 + f1(t) L1
    e_ops        list or dict of Operators (exact Gaussian moments) and callables f(t, State) (e.g. vamos.observables.parity())
    n_gaussians  number of Gaussians; with adaptive, the number to start from
    adaptive     False: fixed n_gaussians. True: Gaussians are added while the McLachlan residual exceeds a tolerance and removed one
                 at a time while it is small and the others absorb them (the settings of the article). A dict changes some of
                 vamos.adaptive.DEFAULTS.
    options      numerical options, see vamos.Options
    Coefficient functions f(t) run inside JIT-compiled code: write them with jax.numpy. Returns a Result."""
    unknown = set(options) - {f.name for f in fields(Options)}
    if unknown:
        raise TypeError(f"unknown options {sorted(unknown)}: see vamos.Options")
    opts = Options(**options)
    if not isinstance(psi0, InitialState):
        psi0 = InitialState.from_state(psi0)
    M = max(psi0.M, n_modes(H, c_ops, list(e_ops.values()) if isinstance(e_ops, dict) else e_ops))
    if psi0.M != M:
        raise ValueError(f"psi0 has {psi0.M} modes, the model {M}")
    gen = lindblad(H, c_ops, M)
    tlist = np.asarray(tlist, float)
    S = symmetry_vector(opts.symmetry, M)
    sectors = [1] if S is None else {"even": [1], "odd": [-1], "auto": [1, -1]}[opts.sector]
    branches = [(chi, grp) for chi in sectors if (grp := sector_groups(psi0.terms, S, chi)) or len(sectors) == 1]
    if adaptive:
        from .adaptive import vamos_adaptive
        if len(branches) != 1:
            raise ValueError("the adaptive basis needs a state in one symmetry sector")
        return vamos_adaptive(gen, branches[0], S, tlist, e_ops, n_gaussians, opts, {} if adaptive is True else adaptive)
    g = 1 if S is None else 2
    if n_gaussians % g:
        raise ValueError(f"n_gaussians must be a multiple of {g} with a symmetry")
    rng = np.random.default_rng(opts.seed)
    out, stats, res2, w2 = [], dict(wall=0.0, compile=0.0, steps=0, status=0), 0.0, 0.0
    for chi, groups in branches:
        ans = Ansatz(M, n_gaussians // g, opts.covariance, S, chi < 0, opts.complex_weights)
        eta0, frozen = initial_parameters(ans, groups, rng, opts.spread, opts.jitter, opts.freeze_symmetric)
        tv = _evaluator(opts.evaluator)(ans, gen.lists)
        rhs = make_rhs(tv, gen.coefficients, opts.lam, opts.regularization, frozen)
        ys, info = evolve(rhs, eta0, tlist, opts.rtol, opts.atol, opts.max_steps, opts.segment, opts.timeout, opts.progress)
        if opts.residual:
            f = make_residual(ans, gen, tv, rhs)
            rw = np.array([f(t, jnp.asarray(y)) if np.isfinite(y).all() else (np.nan,) * 3 for t, y in zip(tlist, ys)], float)
            res2, w2 = res2 + rw[:, 0] ** 2, w2 + rw[:, 1] ** 2
        stats = dict(wall=stats["wall"] + info["wall"], compile=stats["compile"] + info["compile"], steps=stats["steps"] + info["steps"],
                     status=stats["status"] or info["status"])
        out.append(dict(ansatz=ans, params=ys, sector="odd" if chi < 0 else "even"))
    result = Result(tlist, out, stats=stats, residual=np.sqrt(res2) if opts.residual else None,
                    norm=np.sqrt(w2) if opts.residual else None)
    result.expect = evaluate(e_ops, tlist, result.states)
    return result
