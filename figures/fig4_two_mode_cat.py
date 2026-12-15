"""Fig. 4: stabilization of the two-mode (memory + buffer) cat from the vacuum: nbar = 10, g2 = 0.6, kappa_b = 1.44
(kappa_b/g2 = 2.4, nonadiabatic), K_b = 1, chi = 0.5, kappa_a = kappa_phi = 0.01, in units of kappa_2 = 4 g2^2/kappa_b.
(a) memory and buffer populations and (b) memory parity at several N_G, against the exact Fock solution (N_a = 60, N_b = 20) and the
single-mode cat of the same kappa_2; (c) intermode correlation C = -2 Im(<a^2 b^dag> - <a^2><b^dag>); (d) relative errors and the
time-averaged residual r/||W|| versus N_G.

  python figures/fig4_two_mode_cat.py           # N_G = 16 ... 256: hours on a CPU (the exact solution alone ~1 h), GPU recommended
  python figures/fig4_two_mode_cat.py --quick   # nbar = 4 (N_a = 30, N_b = 10), N_G = 32, 64 (~15 min; smaller N_G stall here)
"""
import matplotlib.pyplot as plt
import numpy as np
from common import BLUE, GREY, Cache, label, ng_axis, parser, rel_error, save, shades

from vamos import destroy, exact, models, num, vacuum, vamos
from vamos.observables import parity

T = np.linspace(0, 20, 201)
FULL = dict(nbar=10.0, dims=[60, 20], ngs=(16, 32, 64, 128, 256))
QUICK = dict(nbar=4.0, dims=[30, 10], ngs=(32, 64))


def operators():
    a, b = destroy(0), destroy(1)
    return {"na": num(0), "nb": num(1), "a2bd": a ** 2 * b.dag(), "a2": a ** 2, "bd": b.dag()}


def correlation(d):
    return -2 * np.imag(d["a2bd"] - d["a2"] * d["bd"])


def runs(cache, nbar, dims, ngs):
    H, c_ops = models.two_mode_cat(nbar)
    tag = f"two_cat_n{nbar:g}"
    ref = cache(f"{tag}_exact", lambda: exact.mesolve(H, vacuum(2), T, c_ops, operators() | {"P": exact.parity(dims, [0])}, dims=dims,
                                                      progress=True)[0])
    H1, c1 = models.single_mode_cat(nbar)
    single = cache(f"{tag}_single_exact", lambda: exact.mesolve(H1, vacuum(), T, c1, {"na": num(0), "P": exact.parity([50])},
                                                                dims=[50])[0])
    vmg = {ng: cache(f"{tag}_ng{ng}", lambda ng=ng: vamos(H, vacuum(2), T, c_ops, e_ops=operators() | {"P": parity([0])}, n_gaussians=ng,
                                                          symmetry=[0]))
           for ng in ngs}
    return ref, single, {k: v for k, v in vmg.items() if v is not None}


def main():
    args = parser(__doc__).parse_args()
    p = QUICK if args.quick else FULL
    ref, single, vmg = runs(Cache(args), **p)
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 3.6), layout="constrained")
    axs = axs.ravel()
    inset = axs[1].inset_axes([0.5, 0.5, 0.45, 0.4])
    blues, oranges = (dict(zip(p["ngs"], shades(c, len(p["ngs"])))) for c in ("Blues", "Oranges"))
    for ng, r in vmg.items():
        axs[0].plot(r.times, r.expect["na"], color=blues[ng], label=rf"$N_G={ng}$")
        axs[0].plot(r.times, r.expect["nb"], color=oranges[ng])
        for ax in (axs[1], inset):
            ax.plot(r.times, r.expect["P"], color=blues[ng])
        axs[2].plot(r.times, -correlation(r.expect), color=blues[ng])
    if ref is not None:
        axs[0].plot(T, ref["na"], "k--", lw=0.8, label="exact")
        axs[0].plot(T, ref["nb"], "k--", lw=0.8)
        for ax in (axs[1], inset):
            ax.plot(T, ref["P"], "k--", lw=0.8)
        axs[2].plot(T, -correlation(ref), "k--", lw=0.8)
    if single is not None:
        axs[0].plot(T, single["na"], "-.", color=GREY, lw=0.6, label="single-mode")
        axs[1].plot(T, single["P"], "-.", color=GREY, lw=0.6)
    inset.set_xlim(T[-1] - 2, T[-1])
    inset.set_yscale("symlog", linthresh=1e-3)
    inset.tick_params(labelsize=5)
    axs[0].set(xlabel=r"$\kappa_2 t$", ylabel=r"$\langle a^\dagger a\rangle,\ \langle b^\dagger b\rangle$")
    axs[1].set(xlabel=r"$\kappa_2 t$", ylabel=r"$\langle\hat\Pi_a\rangle$")
    axs[2].set(xlabel=r"$\kappa_2 t$", ylabel=r"$-C$")
    x = sorted(vmg)
    if ref is not None and x:
        for key, mk, lab in (("na", "o", r"$\langle a^\dagger a\rangle$"), ("nb", "s", r"$\langle b^\dagger b\rangle$"),
                             ("P", "^", r"$\langle\hat\Pi_a\rangle$")):
            axs[3].loglog(x, [rel_error(vmg[g].expect[key], ref[key]) for g in x], mk + "-", color=BLUE, label=lab)
        axs[3].loglog(x, [rel_error(correlation(vmg[g].expect), correlation(ref)) for g in x], "p-", color=BLUE, label=r"$C$")
    axs[3].loglog(x, [np.nanmean(vmg[g].residual / vmg[g].norm) for g in x], "kD--", ms=3, lw=0.8, label=r"$\langle r/\|W\|\rangle_t$")
    axs[3].set(ylabel=r"$\max_t|\Delta X| / \max_t|X|$")
    ng_axis(axs[3], p["ngs"])
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside right upper")
    fig.legend(*axs[3].get_legend_handles_labels(), loc="outside right lower")
    for ax, s in zip(axs, "abcd"):
        label(ax, f"({s})")
    save(fig, "fig4_two_mode_cat" + "_quick" * args.quick)


if __name__ == "__main__":
    main()
