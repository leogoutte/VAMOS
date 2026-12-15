"""Initial states as sums of complex-centred Gaussians, and their placement on an ansatz.

A superposition of product coherent states |psi> ~ sum_k u_k |beta_k> has the Wigner function
W = sum_{k <= l} Re[c_kl N(xi; z_kl, I/2)], with c_kl ~ (2 - delta_kl) u_k u_l* <beta_l|beta_k> and z_kl the centre of |beta_k><beta_l|:
a cat is exactly four Gaussians (two lobes, two fringe terms merged into one by conjugation symmetry).
"""
import numpy as np


class InitialState:
    """W = sum_j Re[c_j N(xi; z_j, Sigma_j)]; amps = [(u_k, beta_k)] when the state is a superposition of coherent states."""

    def __init__(self, terms, amps=None):
        self.terms = [(complex(c), np.asarray(z, complex), np.asarray(S, float)) for c, z, S in terms]
        self.amps = amps
        self.M = len(self.terms[0][1]) // 2

    @classmethod
    def from_state(cls, state):
        """Continue from a multi-Gaussian State (e.g. result.states[-1])."""
        return cls(zip(state.c, state.z, state.A))

    def __repr__(self):
        return f"InitialState(M={self.M}, {len(self.terms)} Gaussian terms)"


def centre(b, g):
    """Complex phase-space centre of the Wigner function of |b><g| (product coherent states), one (q, p) pair per mode."""
    b, g = np.asarray(b, complex), np.asarray(g, complex)
    return np.stack([(b + np.conj(g)) / np.sqrt(2), (b - np.conj(g)) / (1j * np.sqrt(2))], -1).ravel()


def superposition(amps):
    """|psi> ~ sum_k u_k |beta_k> for amps = [(u_k, beta_k)], beta_k a sequence of M coherent amplitudes (one per mode)."""
    amps = [(complex(u), np.atleast_1d(np.asarray(b, complex))) for u, b in amps]
    M = len(amps[0][1])
    terms = []
    for k, (u, b) in enumerate(amps):
        for l, (v, g) in enumerate(amps):
            if l >= k:
                ov = np.prod(np.exp(-abs(b) ** 2 / 2 - abs(g) ** 2 / 2 + np.conj(g) * b))
                terms.append(((1 if l == k else 2) * u * np.conj(v) * ov, centre(b, g), 0.5 * np.eye(2 * M)))
    tr = sum(c.real for c, _, _ in terms)
    return InitialState([(c / tr, z, S) for c, z, S in terms], amps)


def vacuum(M=1):
    return superposition([(1.0, np.zeros(M))])


def coherent(alpha):
    """Product coherent state; alpha: one amplitude per mode."""
    return superposition([(1.0, np.atleast_1d(alpha))])


def cat(alpha, parity=1, mode=0, M=1):
    """(|alpha> + parity |-alpha>) on `mode`, the other modes in vacuum."""
    b = np.zeros(M, complex)
    b[mode] = alpha
    return superposition([(1.0, b), (parity, -b)])


def symmetry_vector(symmetry, M):
    """None, 'parity' (all modes), a sequence of modes, or an explicit +-1 vector of length 2M -> +-1 vector or None."""
    if symmetry is None:
        return None
    if isinstance(symmetry, str):
        if symmetry != "parity":
            raise ValueError(f"unknown symmetry {symmetry!r}")
        return -np.ones(2 * M)
    s = np.asarray(symmetry)
    if s.size == 2 * M and set(np.unique(s)) <= {-1, 1}:
        return s.astype(float)
    out = np.ones(2 * M)
    for m in np.atleast_1d(s).astype(int):
        out[2 * m:2 * m + 2] = -1
    return out


def sector_groups(terms, S=None, chi=1):
    """Groups (w, z, Sigma) of the sector chi = +-1 of W = sum Re[c N(z, Sigma)] under the reflection S (diagonal +-1). A group is
    Re[w N(z)] + chi Re[w N(Sz)], so each term gives (c / 2, z); duplicates are merged through (Sz, chi w), (z*, w*), (Sz*, chi w*),
    and groups that vanish in the sector (peak |w| exp(|Im z|^2) below 1e-12) are dropped. Without S a group is one term."""
    groups = []
    half = 0.5 if S is not None else 1.0
    S = np.ones(len(terms[0][1])) if S is None else np.asarray(S)
    for c, z, Sig in terms:
        for g in groups:
            if not np.allclose(Sig, g[2]):
                continue
            match = [ww for zz, ww in ((z, c * half), (z.conj(), np.conj(c) * half)) +
                     (((S * z, chi * c * half), (S * z.conj(), chi * np.conj(c) * half)) if half < 1 else ())
                     if np.allclose(zz, g[1], atol=1e-9)]
            if match:
                g[0] += match[0]
                break
        else:
            groups.append([c * half, z, Sig])
    out = []
    for w, z, Sig in groups:
        if half < 1 and np.allclose(S * z, z):
            w = w * (1 + chi) / 2
        if half < 1 and np.allclose(S * z, z.conj()):
            w = (w + chi * np.conj(w)) / 2
        if np.allclose(z.imag, 0):
            w = complex(w.real)
        if abs(w) > 0 and np.log(abs(w)) + np.sum(z.imag ** 2) > np.log(1e-12):
            out.append((complex(w), z, Sig))
    return out


def initial_parameters(ans, groups, rng, spread=1.0, jitter=1.0, freeze_symmetric=True):
    """Ansatz parameters for the groups of one sector, and a static mask of frozen coordinates.

    The groups are placed exactly; the remaining groups get zero weight and centres drawn around the groups' real centres (normal,
    std `spread`). The uniform random offsets of Ansatz.random (~1e-3 in the centres, ~1e-4 in the chart) are added, scaled by
    `jitter` (0: exact start). freeze_symmetric freezes, for a group mapped onto its conjugate by the symmetry (S z = z*, Im z != 0,
    e.g. a cat fringe), the coordinates along which W is even there: the exact flow keeps them fixed, while the regularized flow is
    stiff near that manifold."""
    G, o, d = ans.G, ans.nw, ans.d
    if len(groups) > G:
        raise ValueError(f"the initial state needs {len(groups)} groups, the ansatz has {G}: increase n_gaussians")
    e = ans.random(rng).reshape(G, ans.n_g)
    base = np.zeros(ans.n_cov_par) if not ans.chol else (np.eye(d) * np.sqrt(0.5))[ans.ci, ans.cj]
    e[:, o:] = jitter * e[:, o:]
    e[:, o + 2 * d:] += (1 - jitter) * base[None]
    off = e[:, o + 2 * d:] - base[None]
    e[:, :o] = 0.0
    for g, (w, z, Sig) in enumerate(groups):
        e[g, :o] = [w.real, w.imag][:o]
        e[g, o:o + d] += z.real
        e[g, o + d:o + 2 * d] += z.imag
        e[g, o + 2 * d:] = ans.chart(Sig) + off[g]
    lobes = np.array([z.real for _, z, _ in groups]) if groups else np.zeros((1, d))
    n_pad = G - len(groups)
    if n_pad:
        pick = rng.integers(len(lobes), size=n_pad) if len(lobes) > 1 else np.zeros(n_pad, int)
        e[len(groups):, o:o + d] = lobes[pick] + rng.normal(0, spread, (n_pad, d))
    frozen = np.zeros((G, ans.n_g), bool)
    if freeze_symmetric and ans.g > 1:
        S = ans.S[-1]
        null = np.zeros(ans.n_g, bool)
        if o == 2:
            null[0 if ans.odd else 1] = True
        null[o:o + d], null[o + d:o + 2 * d] = S < 0, S > 0
        null[o + 2 * d:] = (S[ans.ci] * S[ans.cj] < 0) if ans.chol else False
        for g, (_, z, _) in enumerate(groups):
            if np.allclose(S * z, z.conj()) and not np.allclose(z.imag, 0):
                frozen[g] = null
    return e.ravel(), frozen.ravel()
