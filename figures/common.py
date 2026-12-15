"""Helpers shared by the figure scripts: command line, cached runs and plot style."""
import argparse
import os
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from vamos import Result  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("VAMOS_FIGURE_DATA", HERE / "data"))
OUT = HERE / "output"
BLUE, RED, GREEN, PURPLE, GREY = "#1e90ff", "#ff4500", "#228b22", "#9370db", "#4a4a4a"

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "lines.linewidth": 1.0, "lines.markersize": 3.5, "legend.frameon": False, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight", "mathtext.fontset": "cm"})


def parser(doc):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="laptop settings (minutes) instead of those of the article")
    ap.add_argument("--force", action="store_true", help="recompute the cached runs")
    ap.add_argument("--plot-only", action="store_true", help="plot what is cached, run nothing")
    return ap


class Cache:
    """Runs stored as figures/data/<name>.npz: a vamos Result (Result.save) or a dict of arrays. Missing runs are computed unless
    plot_only, in which case they are None."""

    def __init__(self, args):
        self.force, self.plot_only = args.force, args.plot_only
        DATA.mkdir(parents=True, exist_ok=True)

    def __call__(self, name, compute):
        path = DATA / f"{name}.npz"
        if path.exists() and not self.force:
            d = np.load(path, allow_pickle=False)
            return Result.load(path) if "n_branches" in d.files else dict(d)
        if self.plot_only:
            print(f"  {name}: not cached, skipped")
            return None
        t0 = time.perf_counter()
        out = compute()
        if isinstance(out, Result):
            out.save(path)
        else:
            np.savez(path, **out)
        print(f"  {name}: {time.perf_counter() - t0:.0f} s")
        return Result.load(path) if isinstance(out, Result) else out


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    print(f"wrote {OUT / name}.pdf")


def shades(cmap, n, lo=0.35, hi=1.0):
    """n colours of a matplotlib colour map, light to dark."""
    return [plt.get_cmap(cmap)(x) for x in np.linspace(lo, hi, n)]


def rel_error(x, ref):
    """max_t |x - ref| / max_t |ref|."""
    x, ref = np.asarray(x), np.asarray(ref)
    ok = np.isfinite(x)
    return np.max(np.abs(x[ok] - ref[ok])) / np.max(np.abs(ref[ok])) if ok.any() else np.nan


def label(ax, text):
    ax.text(-0.02, 1.02, text, transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")


def ng_axis(ax, ngs, xlabel=r"$N_G$"):
    """Log2 axis with plain tick labels at the given N_G."""
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(ngs), [str(g) for g in ngs])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel(xlabel)
