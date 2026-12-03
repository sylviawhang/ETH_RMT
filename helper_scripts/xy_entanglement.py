"""Eigenstate entanglement in the long-range XY chain: integrable vs chaotic vs many-body localized.

H = sum_{i<j} J/|i-j|^alpha (XX + YY) + sum_i h_i Z_i, open boundaries, half filling.

  nearest neighbour (alpha = inf, h = 0): free fermions, integrable
  dipolar (alpha = 3, h = 0):             expected chaotic
  dipolar + disorder (h_i in [-W, W]):    expected MBL at large W

Clean models use the (parity, flip) = (+, +) sector. Disorder breaks both symmetries, so the disordered
model uses the whole half-filling sector and is averaged over DISORDER_SAMPLES realizations.
Entropies are normalized by (L/2) ln 2, the same for every sector, so the models stay comparable.

Caveat: free-fermion spectra have exact many-body degeneracies, and eigh returns arbitrary mixtures
inside a degenerate subspace, which can inflate S_A for the alpha = inf model.

Run: python xy_entanglement.py
"""
import time

import numpy as np

from ed import xy_hamiltonian, sector, diagonalize
from diagnostics import entanglement_data
import validation_plots as vp

J = 1.0
LS = [10, 12, 14]  # L = 16 works too (sector dim ~3.2k clean, 12.9k disordered; slow with disorder)
W = 10.0
DISORDER_SAMPLES = 10

MODELS = {  # name -> (alpha, disorder strength W or None)
    r"NN ($\alpha=\infty$)": (np.inf, None),
    r"dipolar ($\alpha=3$)": (3.0, None),
    rf"dipolar + disorder (W={W:g})": (3.0, W),
}


def combine(datas):
    """Pool entanglement data from several disorder realizations."""
    out = {k: np.concatenate([d[k] for d in datas]) for k in ("E", "S", "S_mid")}
    out.update({k: np.mean([d[k] for d in datas], axis=0) for k in ("profile",)})
    return out


def solve(L, alpha, disorder, rng):
    """Entanglement data, pooled over disorder realizations (one if clean)."""
    if disorder is None:
        V = sector(L, n_up_spins=L // 2, parity=1, flip=1)
        E, vecs = diagonalize(xy_hamiltonian(L, J, alpha, 0.0), V)
        return entanglement_data(E, vecs, L, V)
    V = sector(L, n_up_spins=L // 2)
    datas = []
    for _ in range(DISORDER_SAMPLES):
        E, vecs = diagonalize(xy_hamiltonian(L, J, alpha, rng.uniform(-disorder, disorder, L)), V)
        datas.append(entanglement_data(E, vecs, L, V, max_states=2000 // DISORDER_SAMPLES,
                                       n_mid=500 // DISORDER_SAMPLES))
    return combine(datas)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    ent = {name: {} for name in MODELS}
    for name, (alpha, disorder) in MODELS.items():
        for L in LS:
            start = time.time()
            ent[name][L] = solve(L, alpha, disorder, rng)
            print(f"  solved {name} L={L} in {time.time() - start:.0f} s", flush=True)
    vp.print_entanglement_table(ent)
    vp.plot_entanglement_vs_energy(ent, "xy_entanglement_vs_energy.png")
    vp.plot_entanglement_scaling(ent, "xy_entanglement_scaling.png")
    vp.plot_entanglement_profile(ent, "xy_entanglement_profile.png")
    print(f"Figures saved to {vp.FIGS}")
