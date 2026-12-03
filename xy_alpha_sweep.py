"""Phase 4, sweep 1: the clean long-range XY chain as a function of the interaction range alpha.

H = sum_{i<j} J/|i-j|^alpha (XX + YY), open boundaries, h = 0, half filling, (parity, flip) = (+, +).
(A uniform field only shifts energies inside a fixed-magnetization sector, so it is left out.)

  alpha = inf: nearest-neighbour hopping, free fermions (integrable)
  alpha = 0:   all-to-all, H depends only on total S^2 and S^z (integrable, hugely degenerate)
  in between:  expected chaotic

1. Level statistics vs alpha: the Brody parameter beta (0 = Poisson, 1 = Wigner surmise; a GOE matrix
   gives ~0.93) from the spacing distribution, for each L in LS.
2. At L_MAIN, alpha = 3 (dipolar) is compared with alpha = inf: spacing distribution, DOS, ETH diagonal
   elements of Z_c Z_c+1, eigenstate entanglement.

Spectra and eigenstate results are cached in ./data (xy_spectrum_*, xy_results_*). Delete them to recompute.
Run: python xy_alpha_sweep.py
"""
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from ed import xy_hamiltonian, zz_correlator, sector, diagonalize, eigenvalues, project, diagonal_elements
from diagnostics import entanglement_data, spacings, brody_fit
import validation_plots as vp

J = 1.0
# Brody sweep: steps of 0.1 on [0, 6], then steps of 0.5 to 8, then 10, 15 and alpha = inf.
# alpha = inf is exact nearest-neighbour hopping: J / r**inf = 0 for every r >= 2 (see ed.xy_hamiltonian).
# A large finite alpha such as 1000 gives the same spectrum to machine precision (2**-1000 ~ 1e-301).
ALPHAS = [round(0.1 * k, 1) for k in range(61)] + [6.5, 7, 7.5, 8, 10, 15, np.inf]
LS = [14, 16, 18]  # beta(alpha) for each L shows how the chaotic window moves with system size
LS_DOS = [10, 12, 14, 16, 18]
L_MAIN = 16  # single-L plots use L = 16 throughout phase 4 (same as the disorder sweep)
SYM = dict(parity=1, flip=1)

CACHE = Path(__file__).parent / "data"
CACHE.mkdir(exist_ok=True)


def alpha_label(alpha):
    return r"\infty" if np.isinf(alpha) else f"{alpha:g}"


def spectrum(L, alpha):
    path = CACHE / f"xy_spectrum_L{L}_alpha{alpha:g}.npz"
    if path.exists():
        return np.load(path)["E"]
    E = eigenvalues(xy_hamiltonian(L, J, alpha, 0.0), sector(L, n_up_spins=L // 2, **SYM))
    np.savez(path, E=E)
    return E


def solve(L, alpha):
    """Energies, <n| Z_c Z_c+1 |n> (c, c+1 the two central sites), and entanglement data."""
    path = CACHE / f"xy_results_L{L}_alpha{alpha:g}.npz"
    if path.exists():
        data = dict(np.load(path))
        E, O = data.pop("E_all"), data.pop("O_all")
        return E, O, data
    V = sector(L, n_up_spins=L // 2, **SYM)
    E, vecs = diagonalize(xy_hamiltonian(L, J, alpha, 0.0), V)
    O = diagonal_elements(project(zz_correlator(L, L // 2 - 1), V), vecs)
    ent = entanglement_data(E, vecs, L, V)
    np.savez(path, E_all=E, O_all=O, **ent)
    return E, O, ent


def plot_brody_vs_alpha(betas, filename):
    """beta vs alpha for each L, on a linear alpha axis up to the largest finite alpha.
    alpha = inf is drawn off scale, at the last tick. Points only, no connecting lines."""
    finite = [a for a in ALPHAS if np.isfinite(a)]
    a_max = max(finite)
    x_inf = a_max + 3
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for L in sorted(betas):
        c = vp.XY_COLORS[L]
        ax.plot(finite + [x_inf], [betas[L][a] for a in finite + [np.inf]], "o", ms=3.5, mfc=c, mec="k", mew=0.3,
                label=f"L = {L}")
    ax.axhline(1, color="k", ls="--", lw=1, label="Wigner (GOE)")
    ax.axhline(0, color="k", ls=":", lw=1, label="Poisson")
    ticks = [0, 1, 2, 3, 4, 5, 6, 8, 10, 15]
    ax.set_xticks(ticks + [x_inf])
    ax.set_xticklabels([str(t) for t in ticks] + [r"$\infty$"])
    ax.set_xlim(-0.5, x_inf + 1)
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"Brody parameter $\beta$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(vp.FIGS / filename, dpi=vp.DPI)
    plt.close(fig)


if __name__ == "__main__":
    betas = {L: {} for L in LS}
    print(f"{'L':>4}{'alpha':>7}{'dim':>7}{'beta':>7}")
    for L in LS:
        for alpha in ALPHAS:
            start = time.time()
            E = spectrum(L, alpha)
            betas[L][alpha] = brody_fit(spacings(E))
            print(f"{L:>4}{alpha:>7g}{len(E):>7}{betas[L][alpha]:>7.3f}   ({time.time() - start:.0f} s)", flush=True)
    plot_brody_vs_alpha(betas, "xy_brody_vs_alpha.png")

    cases = {r"$\alpha = 3$ (dipolar)": 3.0, r"$\alpha = \infty$ (free fermions)": np.inf}

    results, ent = {}, {}
    for name, alpha in cases.items():
        start = time.time()
        E, O, d = solve(L_MAIN, alpha)
        results[name], ent[name] = {L_MAIN: (E, O)}, {L_MAIN: d}
        print(f"  solved alpha = {alpha:g}, L = {L_MAIN} in {time.time() - start:.0f} s", flush=True)
    color = {L_MAIN: vp.XY_COLORS[L_MAIN]}
    vp.print_table(results)
    vp.plot_spacing_distribution(results, "xy_spacing_distribution.png", color)
    vp.plot_dos_vs_L({name: {L: spectrum(L, alpha) for L in LS_DOS} for name, alpha in cases.items()},
                     "Long-range XY DOS", "xy_dos.png", vp.XY_COLORS)
    vp.plot_eth_diagonal(results, r"$\langle n | Z_c Z_{c+1} | n \rangle$", "xy_eth_diagonal.png", color)
    vp.print_entanglement_table(ent)
    vp.plot_entanglement_vs_energy(ent, "xy_entanglement_vs_energy.png", color)
    vp.plot_entanglement_profile(ent, "xy_entanglement_profile.png")
    print(f"Figures saved to {vp.FIGS}")
