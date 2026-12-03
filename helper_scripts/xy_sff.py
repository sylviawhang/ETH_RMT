"""Spectral form factor of the long-range XY chain, chaotic vs many-body localized.

  chaotic:        alpha = 3, clean, L = 18
  MBL:            alpha = 3, random fields h_i in [-W, W] with W = 16, L = 16

The SFF is only meaningful averaged over an ensemble, so:
  alpha = 3:   SAMPLES Hamiltonians with alpha uniform in ALPHA_RANGE, four sectors each
  MBL:         SAMPLES_MBL disorder realizations, same seeds as xy_disorder_sweep.py
The disordered chain conserves only the number of up spins, so at L = 18 its sector (dim 48,620) is too
large to diagonalize in 16 GB; L = 16 (dim 12,870) is used instead. The clean chain is kept at L = 18, where
its ramp is cleaner. t is in units of the Heisenberg time, so curves for different L can be compared.

Spectra are cached in ./data (xy_sff_*). Delete them to recompute.
Run: python xy_sff.py
"""
import time
from pathlib import Path

import numpy as np

from ed import xy_hamiltonian, sector, eigenvalues
import validation_plots as vp

J, L = 1.0, 18
ALPHA_RANGE, SAMPLES = (2.9, 3.1), 20
L_MBL, W_MBL, SAMPLES_MBL = 16, 16, 50

CACHE = Path(__file__).parent / "data"
CACHE.mkdir(exist_ok=True)
SECTORS = [dict(parity=p, flip=f) for p in (1, -1) for f in (1, -1)]


def cached(path, compute):
    if path.exists():
        data = np.load(path)
        return [data[f"s{i}"] for i in range(len(data.files))]
    spectra = compute()
    np.savez(path, **{f"s{i}": E for i, E in enumerate(spectra)})
    return spectra


def clean_spectra(alphas, name):
    def compute():
        spectra = []
        for k, alpha in enumerate(alphas):
            start = time.time()
            H = xy_hamiltonian(L, J, alpha, 0.0)
            spectra += [eigenvalues(H, sector(L, n_up_spins=L // 2, **s)) for s in SECTORS]
            print(f"  {name}: Hamiltonian {k + 1}/{len(alphas)} in {time.time() - start:.0f} s", flush=True)
        return spectra
    return cached(CACHE / f"xy_sff_{name}_L{L}_n{len(alphas)}.npz", compute)


def mbl_spectra():
    def compute():
        V = sector(L_MBL, n_up_spins=L_MBL // 2)
        hop = xy_hamiltonian(L_MBL, J, 3.0, 0.0)
        fields = [xy_hamiltonian(L_MBL, 0.0, 3.0, np.eye(L_MBL)[i]) for i in range(L_MBL)]
        spectra = []
        for k in range(SAMPLES_MBL):
            start = time.time()
            h = np.random.default_rng([L_MBL, round(10 * W_MBL), k]).uniform(-W_MBL, W_MBL, L_MBL)
            spectra.append(eigenvalues(hop + sum(hi * Zi for hi, Zi in zip(h, fields)), V))
            print(f"  MBL: realization {k + 1}/{SAMPLES_MBL} in {time.time() - start:.0f} s", flush=True)
        return spectra
    return cached(CACHE / f"xy_sff_mbl_L{L_MBL}_W{W_MBL:g}_n{SAMPLES_MBL}.npz", compute)


if __name__ == "__main__":
    alphas = np.random.default_rng(0).uniform(*ALPHA_RANGE, SAMPLES)
    spectra = {
        rf"$\alpha = 3$ (chaotic), L = {L}": clean_spectra(alphas, "alpha3"),
        rf"$\alpha = 3$, $W = {W_MBL}$ (MBL), L = {L_MBL}": mbl_spectra(),
    }
    vp.plot_sff(spectra, "Dipolar XY Spectral Form Factor", "xy_sff.png", color=[vp.XY_COLORS[L], vp.XY_COLORS[L_MBL]])
    print(f"Figure saved to {vp.FIGS / 'xy_sff.png'}")
