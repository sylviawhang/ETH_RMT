"""Density of states of the spin-1/2 XXZ chain with next-nearest-neighbour coupling, after Fig. 1 of
Patil & Rigol's ETH chapter (which shows the spin-1 version).

H = sum_j [XX + YY + delta ZZ]_{j,j+1} + lam * sum_j [XX + YY + delta ZZ]_{j,j+2}, open boundaries,
delta = 0.55 (same as xxz_validation.py). lam = 0 is integrable, lam = 1 is chaotic.

DOS(E) = (number of eigenvalues per unit energy), averaged over the four (parity, spin-flip) sectors at
half filling, plotted against E/L on a log scale. Each curve is fit to a Gaussian
DOS(E) = A / sqrt(2 pi sigma^2) exp[-(E - mu)^2 / (2 sigma^2)] with A, mu, sigma free.
The printed table also gives the skewness and excess kurtosis of the spectrum (both 0 for a Gaussian),
and sigma from the exact second moment, as a check on the fit.

Spectra are cached in ./data so re-plotting is fast. Delete the cache to recompute.
Run: python xxz_dos.py
"""
import time
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import kurtosis, skew

from ed import xxz_nnn_hamiltonian, sector, eigenvalues
import validation_plots as vp

import matplotlib.pyplot as plt

DELTA = 0.55
LS = [10, 12, 14, 16, 18]  # even L only: half filling and the spin-flip sector need even L
MODELS = {"Nonintegrable": 1.0, "Integrable": 0.0}  # name -> lam, ordered as in Rigol's Fig. 1
SECTORS = [(p, f) for p in (1, -1) for f in (1, -1)]
N_BINS = 40
COLORS = vp.L_COLORS  # shared with the other XXZ figures

CACHE = Path(__file__).parent / "data"
CACHE.mkdir(exist_ok=True)


def spectra(L, lam):
    """Eigenvalues of each (parity, flip) sector at half filling, as a list of arrays."""
    path = CACHE / f"xxz_spectra_L{L}_lam{lam:g}_delta{DELTA:g}.npz"
    if path.exists():
        data = np.load(path)
        return [data[f"s{i}"] for i in range(len(SECTORS))]
    H = xxz_nnn_hamiltonian(L, DELTA, lam)
    Es = [eigenvalues(H, sector(L, n_up_spins=L // 2, parity=p, flip=f)) for p, f in SECTORS]
    np.savez(path, **{f"s{i}": E for i, E in enumerate(Es)})
    return Es


def gaussian(E, A, mu, sigma):
    return A / np.sqrt(2 * np.pi * sigma**2) * np.exp(-((E - mu) ** 2) / (2 * sigma**2))


def dos(Es, L):
    """Sector-averaged DOS on N_BINS bins spanning the spectrum. Returns bin centres E, DOS(E)."""
    all_E = np.concatenate(Es)
    edges = np.linspace(all_E.min(), all_E.max(), N_BINS + 1)
    counts = np.mean([np.histogram(E, edges)[0] for E in Es], axis=0)
    return (edges[:-1] + edges[1:]) / 2, counts / np.diff(edges)


def fit(E, rho, all_E):
    """Gaussian fit to the DOS. Starting guess (and comparison) from the exact moments of the spectrum."""
    p0 = (len(all_E) / len(SECTORS), all_E.mean(), all_E.std())
    keep = rho > 0
    popt, _ = curve_fit(gaussian, E[keep], rho[keep], p0=p0)
    return popt


if __name__ == "__main__":
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    print(f"{'model':<15}{'L':>4}{'dim/sector':>11}{'mu/L':>8}{'sigma/L fit':>13}{'sigma/L exact':>15}"
          f"{'skew':>8}{'ex. kurt':>10}")
    for ax, (name, lam) in zip(axes, MODELS.items()):
        for L in reversed(LS):
            start = time.time()
            Es = spectra(L, lam)
            all_E = np.concatenate(Es)
            E, rho = dos(Es, L)
            A, mu, sigma = fit(E, rho, all_E)
            print(f"{name:<15}{L:>4}{len(all_E) // len(SECTORS):>11}{mu / L:>8.3f}{abs(sigma) / L:>13.4f}"
                  f"{all_E.std() / L:>15.4f}{skew(all_E):>8.3f}{kurtosis(all_E):>10.3f}"
                  f"   ({time.time() - start:.0f} s)", flush=True)
            c = COLORS[L]
            ax.semilogy(E / L, rho, "o", mfc="none", mec=c, ms=4, label=f"L = {L}")
            E_fine = np.linspace(E.min() - 0.15 * L, E.max() + 0.15 * L, 400)
            ax.semilogy(E_fine / L, gaussian(E_fine, A, mu, sigma), "k-", lw=0.9)
        ax.set_title(rf"{name} ($\lambda = {lam:g}$)")
        ax.set_xlabel(r"$E_m / L$")
    axes[0].set_ylabel(r"DOS$(E_m)$")
    axes[0].set_ylim(bottom=1)
    axes[0].plot([], [], "k-", lw=0.9, label="Gaussian fit")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Spin-1/2 XXZ DOS")
    fig.tight_layout()
    fig.savefig(vp.FIGS / "xxz_dos.png", dpi=vp.DPI)
    print(f"Saved {vp.FIGS / 'xxz_dos.png'}")
