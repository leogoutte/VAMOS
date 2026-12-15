"""Fig. 3: stabilization of the single-mode cat (eps_2 = i nbar kappa_2, nbar = 10, kappa_a = kappa_phi = 0.01) from the vacuum.
(a) <a^dag a> and (b) parity at several N_G against the exact Fock solution (N_a = 50); (c) relative error of both and the
time-averaged residual r/||W|| versus N_G.

  python figures/fig3_single_mode_cat.py           # N_G = 8, 32, 128 (N_G = 128: tens of minutes on a laptop CPU)
  python figures/fig3_single_mode_cat.py --quick   # N_G = 8, 16, 32 (~2 min)
"""
import matplotlib.pyplot as plt
import numpy as np
from common import BLUE, Cache, label, ng_axis, parser, rel_error, save, shades

from vamos import exact, models, num, vacuum, vamos
from vamos.observables import parity

NBAR, DIMS = 10.0, [50]
T = np.linspace(0, 20, 201)
NGS, QUICK = (8, 32, 128), (8, 16, 32)


def runs(cache, ngs):
    H, c_ops = models.single_mode_cat(NBAR)
    ref = cache("single_cat_exact", lambda: exact.mesolve(H, vacuum(), T, c_ops, {"n": num(0), "P": exact.parity(DIMS)}, dims=DIMS)[0])
    vmg = {ng: cache(f"single_cat_ng{ng}", lambda ng=ng: vamos(H, vacuum(), T, c_ops, e_ops={"n": num(0), "P": parity()},
                                                               n_gaussians=ng, symmetry=[0]))
           for ng in ngs}
    return ref, {k: v for k, v in vmg.items() if v is not None}


def main():
    args = parser(__doc__).parse_args()
    ngs = QUICK if args.quick else NGS
    ref, vmg = runs(Cache(args), ngs)
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.0), layout="constrained")
    inset = axs[0].inset_axes([0.4, 0.15, 0.55, 0.55])
    cols = dict(zip(ngs, shades("Blues", len(ngs))))
    for ng, r in vmg.items():
        for ax in (axs[0], inset):
            ax.plot(r.times, r.expect["n"], color=cols[ng], label=rf"$N_G={ng}$")
        axs[1].plot(r.times, r.expect["P"], color=cols[ng])
    if ref is not None:
        for ax, k in ((axs[0], "n"), (inset, "n"), (axs[1], "P")):
            ax.plot(T, ref[k], "k--", lw=0.8, label="exact")
    inset.set_xlim(0, 2)
    axs[0].set(xlabel=r"$\kappa_2 t$", ylabel=r"$\langle a^\dagger a\rangle$")
    axs[1].set(xlabel=r"$\kappa_2 t$", ylabel=r"$\langle\hat\Pi\rangle$")
    axs[1].legend(*inset.get_legend_handles_labels())
    x = sorted(vmg)
    if ref is not None and x:
        axs[2].loglog(x, [rel_error(vmg[g].expect["n"], ref["n"]) for g in x], "o-", color=BLUE, label=r"$\langle a^\dagger a\rangle$")
        axs[2].loglog(x, [rel_error(vmg[g].expect["P"], ref["P"]) for g in x], "^-", color=BLUE, mfc="none",
                      label=r"$\langle\hat\Pi\rangle$")
    axs[2].loglog(x, [np.nanmean(vmg[g].residual / vmg[g].norm) for g in x], "kD--", ms=3, lw=0.8, label=r"$\langle r/\|W\|\rangle_t$")
    axs[2].set(ylabel=r"$\max_t|\Delta X| / \max_t|X|$")
    ng_axis(axs[2], ngs)
    axs[2].legend()
    for ax, s in zip(axs, "abc"):
        label(ax, f"({s})")
    save(fig, "fig3_single_mode_cat" + "_quick" * args.quick)


if __name__ == "__main__":
    main()
