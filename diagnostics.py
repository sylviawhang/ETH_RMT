"""Random-matrix and ETH diagnostics for a spectrum E and eigenstate expectation values."""
import numpy as np
from scipy.optimize import curve_fit
from scipy.special import gamma


def middle(x, fraction=0.5):
    """Central `fraction` of an array (by index), dropping the spectral edges."""
    n = len(x)
    cut = int(n * (1 - fraction) / 2)
    return x[cut:n - cut]


# ---------- Level statistics ----------

def unfold(E, degree=9):
    """Map levels so the mean spacing is 1, by fitting a smooth polynomial to the counting function N(E)."""
    E = np.sort(E)
    smooth_N = np.polynomial.Polynomial.fit(E, np.arange(len(E)), degree)
    return smooth_N(E)


def spacings(E, fraction=0.5):
    return np.diff(middle(unfold(E), fraction))


def wigner_surmise(s):
    return np.pi / 2 * s * np.exp(-np.pi * s**2 / 4)


def poisson_spacing(s):
    return np.exp(-s)


def brody(s, beta):
    """Brody distribution: Poisson at beta = 0, Wigner surmise at beta = 1 (both with mean spacing 1)."""
    b = gamma((beta + 2) / (beta + 1)) ** (beta + 1)
    return (beta + 1) * b * s**beta * np.exp(-b * s ** (beta + 1))


def brody_fit(s, bins=40):
    """Brody parameter beta in [0, 1] from unfolded spacings s, by a least-squares fit to their histogram.
    One number for how close P(s) is to GOE (1) or Poisson (0)."""
    hist, edges = np.histogram(s, bins=bins, range=(0, 4), density=True)
    (beta,), _ = curve_fit(brody, (edges[:-1] + edges[1:]) / 2, hist, p0=[0.5], bounds=(0, 1))
    return beta


# ---------- Spectral form factor ----------

def filter_width(eps_list, eta=0.3):
    """One Gaussian filter width (in unfolded level spacings) for a whole ensemble of spectra:
    eta times the spread of the narrowest spectrum, so every spectrum is filtered the same way."""
    return eta * min(eps.std() for eps in eps_list)


def filtered_sum(eps, taus, sigma):
    """Z(tau) = sum_n g_n exp(-2 pi i eps_n tau) for unfolded levels eps, and the norm sum_n g_n^2.

    g_n is a Gaussian filter of width sigma (in unfolded spacings), centred on the middle of the
    spectrum, that suppresses the spectral edges.
    """
    x = eps - eps.mean()
    g = np.exp(-x**2 / (2 * sigma**2))
    return np.exp(-2j * np.pi * np.outer(taus, x)) @ g, np.sum(g**2)


def sff(eps, taus, sigma=None, eta=0.3):
    """Spectral form factor K(tau) = |Z(tau)|^2 / sum_n g_n^2 of one spectrum of unfolded levels,
    with tau in units of the Heisenberg time. Normalized so the late-time plateau is 1.
    sigma: filter width; defaults to eta times this spectrum's spread."""
    Z, norm = filtered_sum(eps, taus, sigma or filter_width([eps], eta))
    return np.abs(Z) ** 2 / norm


def sff_curves(eps_list, taus, eta=0.3):
    """K(tau) for each spectrum in an ensemble of unfolded spectra (rows), all with the same filter width."""
    sigma = filter_width(eps_list, eta)
    return np.array([sff(eps, taus, sigma) for eps in eps_list])


def sff_goe(tau):
    tau = np.asarray(tau, dtype=float)
    early = 2 * tau - tau * np.log(1 + 2 * tau)
    with np.errstate(divide="ignore", invalid="ignore"):
        late = 2 - tau * np.log((2 * tau + 1) / (2 * tau - 1))
    return np.where(tau <= 1, early, late)


# ---------- ETH ----------

def thermal_prediction(E, O_diag, betas=np.linspace(-4, 4, 801)):
    """Canonical-ensemble value of O at the temperature whose mean energy equals each E_n.

    Thermal averages are built from the same spectrum: <O>_beta = sum_n e^{-beta E_n} O_nn / Z.
    """
    x = -np.outer(betas, E)
    w = np.exp(x - x.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    E_beta, O_beta = w @ E, w @ O_diag
    order = np.argsort(E_beta)
    return np.interp(E, E_beta[order], O_beta[order])


def eth_deviations(E, O_diag, fraction=0.5):
    """Two measures of how far eigenstates are from thermal, in the middle of the spectrum:
    mean |O_nn - O_thermal(E_n)| and mean |O_{n+1,n+1} - O_nn| (neighbouring eigenstates)."""
    order = np.argsort(E)
    E, O_diag = E[order], O_diag[order]
    dev = middle(np.abs(O_diag - thermal_prediction(E, O_diag)), fraction)
    neighbour = middle(np.abs(np.diff(O_diag)), fraction)
    return dev.mean(), neighbour.mean()


# ---------- Entanglement entropy ----------
#
# Cut the chain into A = sites 0..LA-1 and B = the rest. In ed.py's convention site 0 is the most
# significant bit, so a full-basis vector reshapes directly into a (2^LA x 2^(L-LA)) matrix psi_ab,
# with rho_A = psi psi^dagger. Its eigenvalues are the squared singular values (Schmidt values) of psi.

def embed(vec, V=None):
    """Map a vector from a symmetry-sector basis back to the full 2^L basis (where the A/B cut is defined)."""
    return vec if V is None else V @ vec


def schmidt_values(psi_full, L, LA):
    """Eigenvalues of rho_A = Tr_B |psi><psi| for A = the first LA sites."""
    s = np.linalg.svd(np.reshape(psi_full, (2**LA, 2 ** (L - LA))), compute_uv=False)
    return s**2


def entanglement_entropy(vec, L, LA, V=None):
    """Von Neumann entropy S_A = -Tr rho_A ln rho_A (natural log), for A = the first LA sites.

    vec: a state in the full basis, or in the sector basis of V (it is embedded first).
    """
    p = schmidt_values(embed(vec, V), L, LA)
    p = p[p > 1e-14]
    return -np.sum(p * np.log(p))


def eigenstate_entropies(vecs, L, LA, V=None, indices=None):
    """S_A for each eigenvector (columns of vecs), or only for the columns in `indices`."""
    indices = range(vecs.shape[1]) if indices is None else indices
    return np.array([entanglement_entropy(vecs[:, n], L, LA, V) for n in indices])


def entropy_profile(vec, L, V=None):
    """S_A as a function of the cut position LA = 0..L.

    Volume law (chaotic): grows ~linearly in LA up to L/2 (a tent shape).
    Area law (MBL, ground states of gapped H): saturates to an LA-independent value.
    """
    psi = embed(vec, V)
    return np.array([0.0] + [entanglement_entropy(psi, L, LA) for LA in range(1, L)] + [0.0])


def page_entropy(L, LA):
    """Mean S_A of a Haar-random pure state in the FULL 2^L Hilbert space (Page 1993):
    S = sum_{k=n+1}^{mn} 1/k - (m-1)/(2n), with m = 2^min(LA, L-LA), n = 2^max(LA, L-LA).
    ~ LA ln 2 - 1/2 at LA = L/2. Used only by check_ed.py, as a test of the entanglement routine.
    """
    from scipy.special import digamma
    m, n = 2 ** min(LA, L - LA), 2 ** max(LA, L - LA)
    return digamma(m * n + 1) - digamma(n + 1) - (m - 1) / (2 * n)


def random_state_entropy(L, LA, V=None, samples=20, rng=None):
    """Mean and std of S_A for random real states drawn within the sector spanned by V (full space if None).

    Used only by check_ed.py, to test the entanglement routine against Page's formula; the figures do
    not use a random-state reference.
    """
    rng = np.random.default_rng(rng)
    dim = 2**L if V is None else V.shape[1]
    S = []
    for _ in range(samples):
        v = rng.normal(size=dim)
        S.append(entanglement_entropy(v / np.linalg.norm(v), L, LA, V))
    return np.mean(S), np.std(S)


def entanglement_data(E, vecs, L, V=None, max_states=2000, fraction=0.1, n_mid=500, n_profile=50, sample_rng=None):
    """Everything the entanglement plots need, for one set of eigenstates (E sorted, vecs in V's basis).
    The plots normalize all entropies by the maximum half-chain value (L/2) ln 2.

    E, S:        energies and half-chain S_A for up to `max_states` eigenstates spread over the spectrum
                 (evenly spaced in index, or drawn at random if sample_rng is given: use random draws when
                 pooling many small spectra, since evenly spaced indices land at the same quantiles of every
                 spectrum, giving stripes in S vs E and always including each spectrum's two edge states)
    S_mid:       half-chain S_A for up to `n_mid` states in the central `fraction` of the spectrum
    profile:     S_A vs cut LA = 0..L, averaged over up to `n_profile` of those central states
    """
    LA, d = L // 2, len(E)
    if sample_rng is None:
        idx = np.unique(np.linspace(0, d - 1, min(d, max_states)).astype(int))
    else:
        idx = np.sort(np.random.default_rng(sample_rng).choice(d, min(d, max_states), replace=False))
    spread = lambda x, n: x[np.unique(np.linspace(0, len(x) - 1, min(len(x), n)).astype(int))]
    mid = middle(np.arange(d), fraction)
    profiles = np.array([entropy_profile(vecs[:, n], L, V) for n in spread(mid, n_profile)])
    return dict(E=E[idx], S=eigenstate_entropies(vecs, L, LA, V, idx),
                S_mid=eigenstate_entropies(vecs, L, LA, V, spread(mid, n_mid)),
                profile=profiles.mean(axis=0))
