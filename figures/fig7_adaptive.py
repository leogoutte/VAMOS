"""Fig. 7: adaptive N_G for the stabilization of the single-mode and the two-mode cat from the vacuum (nbar = 2; two-mode: g2 = 1,
kappa_b = 4 (kappa_b/g2 = 4), K_b = 1, chi = 0.5; kappa_a = kappa_phi = 0.01), with the residual-driven basis of
vamos.adaptive.DEFAULTS: Gaussians are added while r > eps_max = max(tol ||L W||, abs_tol ||W||) and one is removed per update
while r < eps_min ||W||. (a) N_G(t) and the intermode correlation -C(t) (right axis); (b) r/||W|| with eps_max/||W|| (dotted) and
eps_min (dashed); (c) absolute error of <a^dag a> (dashed) and of the memory parity (solid); (d) fixed-N_G runs: relative errors
and time-averaged r/||W|| versus N_G.

  python figures/fig7_adaptive.py           # refit with 2000 iterations, fixed N_G = 4, 8, 16, 32
  python figures/fig7_adaptive.py --quick   # refit with 200 iterations, fixed N_G = 4, 8, 16 (~15 min on a laptop CPU)
"""
import matplotlib.pyplot as plt
import numpy as np
from common import BLUE, GREEN, RED, Cache, label, ng_axis, parser, rel_error, save
from fig4_two_mode_cat import correlation, operators

from vamos import exact, models, num, vacuum, vamos
from vamos.adaptive import DEFAULTS
from vamos.observables import parity

NBAR, T = 2.0, np.linspace(0, 20, 201)
MODELS = {"single": (models.single_mode_cat(NBAR), [28]), "two": (models.two_mode_cat(NBAR, *models.REGIMES["iii"]), [28, 8])}
COLOURS = {"single": RED, "two": BLUE}


def e_ops(M):
    return (operators() if M == 2 else {"na": num(0)}) | {"P": parity([0])}


def runs(cache, quick):
    out = {}
    for key, ((H, c_ops), dims) in MODELS.items():
        M, ops, it = len(dims), e_ops(len(dims)), 200 if quick else 2000
        exact_ops = {k: v for k, v in ops.items() if k != "P"} | {"P": exact.parity(dims, [0])}

        def run(ng, **kw):
            return vamos(H, vacuum(M), T, c_ops, e_ops=ops, n_gaussians=ng, symmetry=[0], **kw)

        out[key] = dict(
            exact=cache(f"adaptive_{key}_exact", lambda: exact.mesolve(H, vacuum(M), T, c_ops, exact_ops, dims=dims)[0]),
            adaptive=cache(f"adaptive_{key}_residual_refit{it}", lambda: run(2, adaptive=dict(refit_iters=it))),
            fixed={ng: cache(f"adaptive_{key}_ng{ng}", lambda ng=ng: run(ng)) for ng in ((4, 8, 16) if quick else (4, 8, 16, 32))})
    return out


def main():
    args = parser(__doc__).parse_args()
    d = runs(Cache(args), args.quick)
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 3.6), layout="constrained")
    axs = axs.ravel()
    cax = axs[0].twinx()
    for key, lab in (("single", "single-mode"), ("two", "two-mode")):
        c, r, ref = COLOURS[key], d[key]["adaptive"], d[key]["exact"]
        if r is not None:
            t, ng, res, LW, W = r.log[:, :5].T
            axs[0].step(t, ng, where="post", color=c, label=lab)
            axs[1].semilogy(t, res / W, color=c)
            axs[1].semilogy(t, np.maximum(DEFAULTS["tol"] * LW, DEFAULTS["abs_tol"] * W) / W, ":", color=c)
            axs[1].axhline(DEFAULTS["eps_min"], color="grey", ls="--")
            if ref is not None:
                axs[2].semilogy(T, np.abs(r.expect["na"] - ref["na"]), "--", color=c)
                axs[2].semilogy(T, np.abs(r.expect["P"] - ref["P"]), color=c)
        if key == "two":
            if r is not None:
                cax.semilogy(T, -correlation(r.expect), color=GREEN, label=r"$-C$, VMG")
            if ref is not None:
                cax.semilogy(T, -correlation(ref), "--", color=GREEN, label=r"$-C$, exact")
        fixed = {k: v for k, v in d[key]["fixed"].items() if v is not None}
        x = sorted(fixed)
        if ref is not None and x:
            for name, mk, ls, f in (("na", "o", "--", lambda e: e["na"]), ("P", "^", "-", lambda e: e["P"]),
                                    ("C", "D", "-.", correlation)):
                if name != "C" or key == "two":
                    axs[3].loglog(x, [rel_error(f(fixed[g].expect), f(ref)) for g in x], marker=mk, ls=ls, color=c)
        axs[3].loglog(x, [np.nanmean(fixed[g].residual / fixed[g].norm) for g in x], marker="s", ls=":", color=c)
    line = lambda lab, **kw: plt.Line2D([], [], label=lab, **kw)  # noqa: E731
    fig.legend(handles=[line("single-mode", color=RED), line("two-mode", color=BLUE), line(r"$\epsilon_\max/\|W\|$", color="k", ls=":"),
                        line(r"$\epsilon_\min/\|W\|$", color="grey", ls="--"),
                        line(r"$-C$, exact", color=GREEN, ls="--"), line(r"$-C$, VMG", color=GREEN)], loc="outside right upper")
    fig.legend(handles=[line(lab, color="k", marker=mk, ls=ls) for mk, ls, lab in
                        (("o", "--", r"$X = \langle a^\dagger a\rangle$"), ("^", "-", r"$X = \langle\hat\Pi_a\rangle$"),
                         ("D", "-.", "$X = C$"), ("s", ":", r"$\langle r/\|W\|\rangle_t$"))], loc="outside right lower")
    cax.set_ylabel(r"$-C$", color=GREEN)
    cax.spines["right"].set_visible(True)
    axs[0].set(xlabel=r"$\kappa_2 t$", ylabel=r"$N_G$")
    axs[1].set(xlabel=r"$\kappa_2 t$", ylabel=r"$r/\|W\|$")
    axs[2].set(xlabel=r"$\kappa_2 t$", ylabel=r"$|\Delta X|$")
    axs[3].set(ylabel=r"$\max_t|\Delta X| / \max_t|X|$")
    ng_axis(axs[3], (4, 8, 16) if args.quick else (4, 8, 16, 32))
    for ax, s in zip(axs, "abcd"):
        label(ax, f"({s})")
    save(fig, "fig7_adaptive" + "_quick" * args.quick)


if __name__ == "__main__":
    main()
