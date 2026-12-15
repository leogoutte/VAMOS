# VAMOS

**V**ariational **A**nalytic **M**ulti-gaussian **O**pen quantum system **S**olver.

VAMOS simulates the Lindblad dynamics of bosonic modes. It writes the Wigner function as a sum of Gaussians with complex centres
and evolves their parameters with the time-dependent variational principle. Its equations of motion are computed in closed form,
at a cost quadratic in the number of Gaussians N_G and without automatic differentiation. N_G can be fixed, or it can adapt during the
run to keep the variational residual below a tolerance. VAMOS is written in JAX, runs on CPU or GPU, and follows the interface of
QuTiP's `mesolve`.

## Installation

```bash
pip install -e .              # from a clone of this repository
pip install -e ".[figures]"   # with matplotlib, to make the figures
pip install -e ".[test]"      # with pytest
```

For a GPU, install the matching JAX build first, e.g. `pip install -U "jax[cuda12]"`. Importing `vamos` switches JAX to 64-bit
floats.

## Quickstart

This example is a harmonic oscillator with a single-photon drive and loss. Starting from the vacuum, the state stays coherent, with
amplitude α(t) = α_ss (1 − e^{−(κ/2 + iΔ)t}), where α_ss = −iε/(κ/2 + iΔ):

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

To let VAMOS choose the number of Gaussians, pass `adaptive=True`. Here it removes the three Gaussians that carry no weight and
continues with one:

```python
result = vamos(H, vacuum(), tlist, c_ops, e_ops={"a": a, "n": a.dag() * a}, n_gaussians=4, adaptive=True)
print(result.log[:, 1])                                  # N_G(t): 4, then 1
```

[`examples/quickstart.py`](examples/quickstart.py) runs both cases; add `--adaptive` for the second.

## Usage

- **Operators.** `destroy(j)`, `create(j)`, `num(j)` and `identity()` act on mode `j`. Combine them with `+`, `-`, `*`, `**` and
  `.dag()`. Time-dependent terms use QuTiP's list format, `[H0, [H1, f1], ...]`, with `f(t)` written in `jax.numpy`.
- **Initial states.** `vacuum(M)`, `coherent([α1, ..., αM])`, `cat(α, parity, mode, M)`, and `superposition([(u1, β1), ...])` for
  any superposition of coherent states.
- **Observables.** `e_ops` is a list or a dict of operators, which are evaluated in closed form, or of functions `f(t, state)`, for
  example `vamos.observables.parity(modes)`.
- **Symmetry.** `symmetry=[modes]` uses the parity symmetry of the Liouvillian on these modes: Gaussians come in mirrored pairs, and
  each parity sector is evolved separately.
- **Result.** It holds:
  - `times` and `expect`;
  - `states`, each a `State` with `expect`, `parity`, `purity` and `wigner`;
  - `residual` and `error`, which indicate the accuracy without a reference solution;
  - `stats`, and for adaptive runs `log`, which holds N_G(t).

  `result.save(path)` and `vamos.Result.load(path)` store and reload it.
- **Options.** Numerical options are keyword arguments of `vamos`; `help(vamos.Options)` lists them. The settings of the adaptive
  basis are in `vamos.adaptive.DEFAULTS`.
- **Models and references.** `vamos.models` holds the Kerr lattice and the single- and two-mode cat qubits of the article.
  `vamos.exact.mesolve` solves the same problem in Fock space.

## Figures of the article

The scripts in [`figures/`](figures) reproduce Figs. 1, 3, 4 and 7 of the article. Each script caches its runs in `figures/data/`
and writes the figure to `figures/output/`. Run a script again and it only redraws the figure. Use `--force` to recompute the runs
and `--plot-only` to draw only what is cached. `--quick` uses smaller settings that run in minutes on a laptop CPU:

| script | figure | `--quick` | article settings |
| --- | --- | --- | --- |
| `fig1_cost.py` | 1: cost of the gradient, analytic vs. automatic differentiation | M = 4, N_G ≤ 32, ~2 min | N_G ≤ 128, M ≤ 1024 |
| `fig3_single_mode_cat.py` | 3: single-mode cat, n̄ = 10 | N_G = 8, 16, 32, ~2 min | N_G = 8, 32, 128 (tens of minutes) |
| `fig4_two_mode_cat.py` | 4: two-mode cat, n̄ = 10, κ_b/g₂ = 2.4 | n̄ = 4, N_G = 32, 64, ~15 min | N_G = 16 to 256: hours, GPU recommended |
| `fig7_adaptive.py` | 7: adaptive N_G for the single- and two-mode cat | fixed N_G ≤ 16, ~15 min | fixed N_G ≤ 32 |

```bash
python figures/fig3_single_mode_cat.py --quick
```

## Tests

```bash
pytest          # ~2 min on a laptop CPU
```

## Citation

L. Goutte and V. Savona, *Analytic and adaptive variational dynamics of open quantum systems in phase space* (in preparation).
