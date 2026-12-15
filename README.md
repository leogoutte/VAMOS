# VAMOS

**V**ariational **A**nalytic **M**ulti-gaussian **O**pen quantum system **S**olver

Fully analytical and adaptive variational dynamics of open quantum systems in phase space built from a multi-Gaussian ansatz.
Companion to the article: CITATION HERE.

## Installation

```bash
pip install git+https://github.com/leogoutte/VAMOS.git
```

To work on the code, clone the repository and run `pip install -e .` in it. For a GPU, install the matching JAX build first, for
example `pip install -U "jax[cuda12]"`. Importing `vamos` switches JAX to 64-bit floats.

## Quickstart

A harmonic oscillator with detuning $\Delta$, a single-photon drive $\epsilon$ and loss at rate $\kappa$:

```math
H = \Delta\, a^\dagger a + \epsilon\,(a + a^\dagger), \qquad L = \sqrt{\kappa}\, a.
```

Starting from the vacuum, the state stays coherent, with amplitude

```math
\alpha(t) = \alpha_{\mathrm{ss}} \left(1 - e^{-(\kappa/2 + i\Delta)t}\right), \qquad \alpha_{\mathrm{ss}} = \frac{-i\epsilon}{\kappa/2 + i\Delta}.
```

```python
import numpy as np
from vamos import destroy, vacuum, vamos

kappa, delta, eps = 1.0, 0.5, 1.0                        # loss rate, detuning, drive
a = destroy(0)
H = delta * a.dag() * a + eps * (a + a.dag())
c_ops = [np.sqrt(kappa) * a]
tlist = np.linspace(0, 10, 101)

result = vamos(H, vacuum(), tlist, c_ops, e_ops={"a": a, "n": a.dag() * a}, n_gaussians=4)

alpha = -1j * eps / (kappa / 2 + 1j * delta) * (1 - np.exp(-(kappa / 2 + 1j * delta) * tlist))
print(abs(result.expect["a"] - alpha).max())             # ~1e-3
print(result.states[-1].purity())                        # ≈ 1: a pure state
```

To let VAMOS choose the number of Gaussians $N_G$, pass `adaptive=True`. Here it removes the three Gaussians that carry no weight
and continues with one:

```python
result = vamos(H, vacuum(), tlist, c_ops, e_ops={"a": a, "n": a.dag() * a}, n_gaussians=4, adaptive=True)
print(result.log[:, 1])                                  # N_G(t): 4, then 1
```

[`examples/quickstart.py`](examples/quickstart.py) runs both cases; add `--adaptive` for the second.

For questions, comments, or otherwise, write to [leo.goutte@epfl.ch](mailto:leo.goutte@epfl.ch).
