"""Hamiltonians and collapse operators of the models of the article (units of the relevant loss rate).

  kerr_lattice     driven-dissipative Kerr (Bose-Hubbard) lattice with two-photon drive, Sec. IV (Tosca et al. Eq. 19)
  single_mode_cat  two-photon driven-dissipative cat qubit, Sec. V A
  two_mode_cat     memory + buffer cat qubit (Ferrari et al.), Sec. V B; REGIMES lists their regimes
Each returns (H, c_ops) in the format of vamos (and of vamos.exact.mesolve).
"""
import numpy as np

from .operators import destroy, num

# Ferrari et al. Fig. 3, in units of kappa_2 = 4 g2^2 / kappa_b: regime -> (g2, kappa_b); kappa_b / g2 = 2.4, 3, 4, 20
REGIMES = {"i": (0.6, 1.44), "ii": (0.75, 2.25), "iii": (1.0, 4.0), "iv": (5.0, 100.0)}


def kerr_lattice(shape, U=40.0, Delta=-20.0, G=1.0, J=5.0, gamma=1.0, eta=1.0, periodic=True):
    """sum_j [-Delta n_j + U/2 a_j^dag^2 a_j^2 + G/2 a_j^dag^2 + G*/2 a_j^2] - J sum_<ij> (a_i^dag a_j + h.c.), collapse operators
    sqrt(gamma) a_j and sqrt(eta) a_j^2. shape: (L,) chain or (Lx, Ly) lattice; J is the hopping per bond (Tosca et al. write
    -(J'/z) sum_<ij> with coordination number z, i.e. J = J'/z: their J' = 20 on the square lattice is J = 5). A periodic axis of
    length 2 keeps both bonds (a double bond), so that every site has z = 2 dim bonds."""
    shape = tuple(np.atleast_1d(shape))
    sites = list(np.ndindex(*shape))
    index = {s: k for k, s in enumerate(sites)}
    a = [destroy(k) for k in range(len(sites))]
    H = sum(-Delta * x.dag() * x + U / 2 * x.dag() ** 2 * x ** 2 + G / 2 * x.dag() ** 2 + np.conj(G) / 2 * x ** 2 for x in a)
    for s in sites:
        for axis in range(len(shape)):
            n = list(s)
            n[axis] += 1
            if n[axis] == shape[axis]:
                if not periodic or shape[axis] < 2:
                    continue
                n[axis] = 0
            i, j = index[s], index[tuple(n)]
            H = H - J * (a[i].dag() * a[j] + a[j].dag() * a[i])
    c_ops = [np.sqrt(k) * L for x in a for k, L in ((gamma, x), (eta, x ** 2)) if k > 0]
    return H, c_ops


def single_mode_cat(nbar, kappa_2=1.0, kappa_a=0.01, kappa_phi=0.01, Delta=0.0, K=0.0):
    """H = -Delta n + eps_2/2 a^dag^2 + eps_2*/2 a^2 (+ K/2 a^dag^2 a^2) with eps_2 = i kappa_2 nbar, collapse operators sqrt(kappa_2) a^2,
    sqrt(kappa_a) a, sqrt(kappa_phi) a^dag a. For Delta = kappa_a = kappa_phi = K = 0 this is kappa_2 D[a^2 - nbar]: cats at +-sqrt(nbar)."""
    a = destroy(0)
    eps2 = 1j * kappa_2 * nbar
    H = -Delta * num(0) + eps2 / 2 * a.dag() ** 2 + np.conj(eps2) / 2 * a ** 2 + K / 2 * a.dag() ** 2 * a ** 2
    return H, [np.sqrt(k) * L for k, L in ((kappa_2, a ** 2), (kappa_a, a), (kappa_phi, num(0))) if k > 0]


def two_mode_cat(nbar, g2=0.6, kappa_b=1.44, kappa_a=0.01, kappa_phi=0.01, Kb=1.0, chi=0.5, Ka=0.0):
    """Memory a (mode 0) and buffer b (mode 1): H = g2 (a^dag^2 b + a^2 b^dag) + eps_b b^dag + eps_b* b + Kb/2 b^dag^2 b^2 + chi n_a n_b
    (+ Ka/2 a^dag^2 a^2), eps_b = -g2 nbar, collapse operators sqrt(kappa_b) b, sqrt(kappa_a) a, sqrt(kappa_phi) a^dag a. In the adiabatic
    limit kappa_b >> g2 sqrt(nbar) this is the single-mode cat with kappa_2 = 4 g2^2 / kappa_b. Defaults: regime (i), kappa_b/g2 = 2.4."""
    a, b = destroy(0), destroy(1)
    eps_b = -g2 * nbar
    H = (g2 * (a.dag() ** 2 * b + a ** 2 * b.dag()) + eps_b * b.dag() + np.conj(eps_b) * b
         + Ka / 2 * a.dag() ** 2 * a ** 2 + Kb / 2 * b.dag() ** 2 * b ** 2 + chi * num(0) * num(1))
    return H, [np.sqrt(k) * L for k, L in ((kappa_b, b), (kappa_a, a), (kappa_phi, num(0))) if k > 0]
