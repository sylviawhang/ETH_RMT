"""Phase 3b: chaotic vs interacting-integrable spin-1/2 XXZ chain with next-nearest-neighbour coupling.

H = sum_j [XX + YY + delta ZZ]_{j,j+1} + lam * sum_j [XX + YY + delta ZZ]_{j,j+2}, open boundaries.
lam = 0 is Bethe-ansatz integrable; lam = 1 is chaotic (Santos & Rigol, PRE 81, 036206 (2010)).
delta = 0.55 as in Patil & Rigol's ETH chapter. All results are in the half-filling sector with
even parity and even spin flip, except the SFF, which averages over all four (parity, flip) sectors and
delta in SFF_DELTA_RANGE (see sff_spectra). Figures go to ./figures.
Results for each (L, lam) and the SFF spectra are cached in ./data, so restyling figures doesn't redo the
diagonalization. Delete the xxz_results_*.npz / xxz_sff_*.npz files there to recompute.
Run: python xxz_validation.py
"""
import time
from pathlib import Path

import numpy as np

from ed import xxz_nnn_hamiltonian, zz_correlator, sector, diagonalize, eigenvalues, project, diagonal_elements
from diagnostics import entanglement_data
import validation_plots as vp

DELTA = 0.55
LS = [10, 12, 14, 16, 18]  # L = 18 sector dim ~12k: several minutes per model; L = 20 needs ~17 GB
SFF_L, SFF_SAMPLES = 18, 20  # L = 18: roughly 3-5 h for both models, then cached
SFF_DELTA_RANGE = (0.4, 0.7)  # the SFF averages over Hamiltonians with delta in this range
SYM = dict(parity=1, flip=1)

MODELS = {"chaotic": 1.0, "integrable": 0.0}  # name -> lam
PROFILE_STYLES = {"chaotic": dict(ls=":", marker="o"), "integrable": dict(ls="--", marker="D")}


CACHE = Path(__file__).parent / "data"
CACHE.mkdir(exist_ok=True)


def solve(L, lam):
    """Energies, <n| Z_c Z_c+1 |n> (c, c+1 the two central sites), and entanglement data at half filling."""
    path = CACHE / f"xxz_results_L{L}_lam{lam:g}_delta{DELTA:g}.npz"
    if path.exists():
        data = dict(np.load(path))
        E, O = data.pop("E_all"), data.pop("O_all")
        return E, O, data
    V = sector(L, n_up_spins=L // 2, **SYM)
    E, vecs = diagonalize(xxz_nnn_hamiltonian(L, DELTA, lam), V)
    O = diagonal_elements(project(zz_correlator(L, L // 2 - 1), V), vecs)
    ent = entanglement_data(E, vecs, L, V)
    np.savez(path, E_all=E, O_all=O, **ent)
    return E, O, ent


def sff_spectra(lam, L=SFF_L):
    """Spectra from all four (parity, flip) sectors of SFF_SAMPLES Hamiltonians, to average the
    (very noisy) SFF over. Each Hamiltonian has delta drawn uniformly from SFF_DELTA_RANGE and lam
    shifted by up to 5% (lam = 0 stays 0, so the integrable model stays integrable). The wide delta
    range averages out delta-specific structure in the integrable spectrum at small tau.
    Cached in ./data (one file per L and lam); delete xxz_sff_*.npz there to recompute."""
    lo, hi = SFF_DELTA_RANGE
    path = CACHE / f"xxz_sff_L{L}_lam{lam:g}_delta{lo:g}-{hi:g}_n{SFF_SAMPLES}.npz"
    if path.exists():
        data = np.load(path)
        return [data[f"s{i}"] for i in range(len(data.files))]
    rng = np.random.default_rng(0)
    deltas = rng.uniform(lo, hi, SFF_SAMPLES)
    lams = lam * (1 + 0.05 * rng.uniform(-1, 1, SFF_SAMPLES))
    sectors = [sector(L, n_up_spins=L // 2, parity=p, flip=f) for p in (1, -1) for f in (1, -1)]
    spectra = []
    for k, (delta, l) in enumerate(zip(deltas, lams)):
        start = time.time()
        H = xxz_nnn_hamiltonian(L, delta, l)
        spectra += [eigenvalues(H, V) for V in sectors]
        print(f"  SFF L={L} lam={lam:g}: Hamiltonian {k + 1}/{SFF_SAMPLES} in {time.time() - start:.0f} s", flush=True)
    np.savez(path, **{f"s{i}": E for i, E in enumerate(spectra)})
    return spectra


if __name__ == "__main__":
    results = {name: {} for name in MODELS}
    ent = {name: {} for name in MODELS}
    for name, lam in MODELS.items():
        for L in LS:
            start = time.time()
            E, O, ent[name][L] = solve(L, lam)
            results[name][L] = (E, O)
            print(f"  solved {name} L={L} in {time.time() - start:.0f} s", flush=True)
    vp.print_table(results)
    vp.plot_spacing_distribution(results, "xxz_spacing_distribution.png", vp.L_COLORS)
    vp.plot_eth_diagonal(results, r"$\langle n | Z_c Z_{c+1} | n \rangle$", "xxz_eth_diagonal.png", vp.L_COLORS)
    vp.plot_eth_scaling(results, "xxz_eth_scaling.png")
    vp.plot_sff({name: sff_spectra(lam) for name, lam in MODELS.items()},
                "Spin 1/2 XXZ Spectral Form Factor", "xxz_sff.png", per_sample=4, color=vp.L_COLORS[SFF_L])
    vp.print_entanglement_table(ent)
    vp.plot_entanglement_vs_energy(ent, "xxz_entanglement_vs_energy.png", vp.L_COLORS)
    vp.plot_entanglement_scaling(ent, "xxz_entanglement_scaling.png")
    vp.plot_entanglement_profile_fraction(ent, "xxz_entanglement_profile.png", PROFILE_STYLES, vp.L_COLORS)
    print(f"Figures saved to {vp.FIGS}")
