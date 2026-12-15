"""Fig. 1: cost of one evaluation of (T, V) for a chain of M parametric Kerr oscillators (U = 0.1, Delta = 0.1, G = 0.2 + 0.2i,
J = 0.2 per bond, gamma = 1, open chain; squeeze chart, global parity) with three evaluators: analytic, pairwise AD (per pair of
Gaussian groups, per-mode covariance blocks) and dense AD (whole double sum, dense covariance algebra).
(a) wall time and (b) memory of the compiled call versus N_G at fixed M; (c) memory versus M at N_G = 16 (compiled, not run), with the
dense Fock-space density matrix (cutoff 12 per mode); (d) relative difference of AD and analytic T (filled) and V (open) versus the
number of real parameters. Memory is XLA's estimate for the compiled call (arguments, outputs and temporaries).

  python figures/fig1_cost.py                 # M = 4, N_G up to 128, M up to 1024 in (c)
  python figures/fig1_cost.py --modes 10      # another M in (a), (b) and (d)
  python figures/fig1_cost.py --quick         # N_G up to 32, M up to 64 (~2 min)
"""
import time

import jax
import matplotlib.pyplot as plt
import numpy as np
from common import BLUE, GREY, RED, Cache, label, ng_axis, parser, save

import vamos
from vamos import analytic, autodiff
from vamos.ansatz import Ansatz
from vamos.phasespace import lindblad

LEVELS = {"analytic": (BLUE, "o", "-", "analytic"), "ad": (RED, "s", "-", "AD"), "ad_dense": (RED, "v", "--", "AD full sum, dense")}
NFOCK = 12


def evaluator(level, M, ng):
    H, c_ops = vamos.models.kerr_lattice((M,), U=0.1, Delta=0.1, G=0.2 + 0.2j, J=0.2, eta=0.0, periodic=False)
    gen = lindblad(H, c_ops)
    ans = Ansatz(M, ng // 2, "squeeze", -np.ones(2 * M), blocks=level != "ad_dense")
    tv = analytic.make_tv(ans, gen.lists) if level == "analytic" else jax.jit(autodiff.make_tv(ans, gen.lists, level == "ad"))
    eta = ans.random(np.random.default_rng(0), alpha=(-1, 1), beta=(-0.5, 0.5), cov=(0, 0.3))
    return tv, eta, gen.coefficients(), ans.size


def memory(tv, *args):
    m = tv.lower(*args).compile().memory_analysis()
    return m.temp_size_in_bytes + m.argument_size_in_bytes + m.output_size_in_bytes


def measure(level, M, ng, run=True, reps=5):
    tv, eta, coef, n_p = evaluator(level, M, ng)
    out = dict(memory=memory(tv, eta, coef), n_params=n_p)
    if run:
        jax.block_until_ready(tv(eta, coef))
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            jax.block_until_ready(tv(eta, coef))
            ts.append(time.perf_counter() - t0)
        out["time"] = min(ts)
    return out


def errors(M, ng):
    tv, eta, coef, _ = evaluator("analytic", M, ng)
    TA, VA = (np.asarray(x) for x in tv(eta, coef))
    out = {}
    for level in ("ad", "ad_dense"):
        tv, eta, coef, _ = evaluator(level, M, ng)
        T, V = (np.asarray(x) for x in tv(eta, coef))
        out[level] = (np.abs(T - TA).max() / np.abs(TA).max(), np.abs(V - VA).max() / np.abs(VA).max())
    return out


def main():
    ap = parser(__doc__)
    ap.add_argument("--modes", type=int, default=4, help="M of panels (a), (b) and (d)")
    args = ap.parse_args()
    cache, M = Cache(args), args.modes
    ngs = (4, 8, 16, 32) if args.quick else (4, 8, 16, 32, 64, 128)
    dense_max = 32 if args.quick else 64
    Ms = (2, 4, 8, 16, 32, 64) if args.quick else (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)

    def sweep():
        out = {}
        for level in LEVELS:
            rows = [measure(level, M, g) for g in ngs if level != "ad_dense" or g <= dense_max]
            out |= {f"{level}_ng": np.array([g for g in ngs if level != "ad_dense" or g <= dense_max]),
                    f"{level}_time": np.array([r["time"] for r in rows]), f"{level}_mem": np.array([r["memory"] for r in rows])}
            ms = [m for m in Ms if level == "analytic" or m <= (64 if level == "ad" else 16)]
            out |= {f"{level}_M": np.array(ms), f"{level}_mem_M": np.array([measure(level, m, 16, run=False)["memory"] for m in ms])}
        err = [errors(M, g) for g in ngs if g <= dense_max]
        out |= {"err_np": np.array([evaluator("analytic", M, g)[3] for g in ngs if g <= dense_max])}
        out |= {f"err_{lv}": np.array([e[lv] for e in err]) for lv in ("ad", "ad_dense")}
        return out

    d = cache(f"cost_M{M}" + "_quick" * args.quick, sweep)
    if d is None:
        return
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.8), layout="constrained")
    for level, (c, mk, ls, lab) in LEVELS.items():
        kw = dict(color=c, marker=mk, ls=ls, mfc=c if ls == "-" else "none", label=lab)
        axs[0].loglog(d[f"{level}_ng"], d[f"{level}_time"], **kw)
        axs[1].loglog(d[f"{level}_ng"], d[f"{level}_mem"] / 2 ** 30, **kw)
        axs[2].loglog(d[f"{level}_M"], d[f"{level}_mem_M"] / 2 ** 30, **kw)
        if level != "analytic":
            for j, fill in ((0, c), (1, "none")):
                axs[3].loglog(d["err_np"], d[f"err_{level}"][:, j], marker=mk, ls="none", color=c, mfc=fill)
    m = np.arange(1, 11)
    axs[2].loglog(m, 16 * float(NFOCK) ** (2 * m) / 2 ** 30, "k--", label=rf"Fock, $N={NFOCK}$")
    axs[2].set_ylim(top=1e3)
    for ax in axs[:2]:
        ng_axis(ax, ngs)
    axs[0].set_ylabel("time per gradient [s]")
    axs[1].set_ylabel("memory [GB]")
    axs[2].set(ylabel="memory [GB]")
    ng_axis(axs[2], Ms[::2], r"$M$")
    axs[3].set(xlabel=r"$n_p$", ylabel=r"$|X_\mathrm{AD} - X_\mathrm{an}| / |X_\mathrm{an}|$")
    axs[3].xaxis.set_minor_formatter(plt.NullFormatter())
    axs[0].legend()
    axs[2].legend(handles=axs[2].get_lines()[-1:], loc="upper left")
    axs[3].axhline(np.finfo(float).eps, color=GREY, lw=0.6, ls=":")
    for ax, s in zip(axs, "abcd"):
        label(ax, f"({s})")
    save(fig, f"fig1_cost_M{M}" + "_quick" * args.quick)


if __name__ == "__main__":
    main()
