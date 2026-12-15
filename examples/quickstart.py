"""Quickstart: a harmonic oscillator with a single-photon drive and loss. From the vacuum, the state stays the coherent state
|alpha(t)> with alpha(t) = alpha_ss (1 - exp(-(kappa/2 + i delta) t)) and alpha_ss = -i eps / (kappa/2 + i delta).

    python examples/quickstart.py              # fixed number of Gaussians
    python examples/quickstart.py --adaptive   # vamos chooses the number of Gaussians
"""
import sys

import numpy as np

from vamos import destroy, vacuum, vamos

kappa, delta, eps = 1.0, 0.5, 1.0                       # loss rate, detuning, drive
a = destroy(0)
H = delta * a.dag() * a + eps * (a + a.dag())
c_ops = [np.sqrt(kappa) * a]
tlist = np.linspace(0, 10, 101)

result = vamos(H, vacuum(), tlist, c_ops, e_ops={"a": a, "n": a.dag() * a}, n_gaussians=4, adaptive="--adaptive" in sys.argv)

alpha = -1j * eps / (kappa / 2 + 1j * delta) * (1 - np.exp(-(kappa / 2 + 1j * delta) * tlist))
print(f"max |<a> - alpha|         {np.abs(result.expect['a'] - alpha).max():.1e}")
print(f"max |<n> - |<a>|^2|       {np.abs(result.expect['n'] - np.abs(result.expect['a']) ** 2).max():.1e}")
print(f"purity at the final time  {result.states[-1].purity():.4f}")
if result.log is not None:
    print(f"N_G at the final time     {result.log[-1, 1]:.0f}")
