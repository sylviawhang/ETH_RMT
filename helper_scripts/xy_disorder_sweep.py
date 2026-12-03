"""Phase 4, sweep 2: dipolar XY chain (alpha = 3) with random fields, from chaotic toward many-body localized.

H = sum_{i<j} J/|i-j|^3 (XX + YY) + sum_i h_i Z_i, h_i uniform in [-W, W], open boundaries, half filling.
Random fields break parity and spin flip, so only the number of up spins is fixed (sector dim C(L, L/2)).
Each (L, W) is averaged over SAMPLES[L] disorder realizations.

1. vs W, for each L: Brody parameter beta of the pooled spacing distribution (1 ~ GOE, 0 = Poisson),
   mid-spectrum half-chain entanglement S / [(L/2) ln 2] (near 1 = volume law, -> 0 area law),
   and eigenstate-to-eigenstate fluctuations of <n| Z_c Z_c+1 |n> (shrink with L only if ETH holds).
2. At L_MAIN, three disorder strengths: weak (W_LOW), the crossover (beta closest to 0.5), strong
   (W_HIGH): spacing distribution, DOS, ETH diagonal elements, eigenstate entanglement.

Results for each (L, W) are cached in ./data (xy_disorder_*). Delete them to recompute.
Run: python xy_disorder_sweep.py
"""
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from ed import xy_hamiltonian, zz_correlator, sector, diagonalize, project, diagonal_elements
from diagnostics import entanglement_data, spacings, brody_fit, eth_deviations
import validation_plots as vp

J, ALPHA = 1.0, 3.0
WS = [0.5, 1, 2, 3, 4, 6, 8, 12, 16]
SAMPLES = {10: 200, 12: 100, 14: 50, 16: 10}  # realizations per W; L = 16 (dim 12,870) dominates the run time
L_MAIN = max(SAMPLES)
W_LOW, W_HIGH = WS[1], WS[-1]

CACHE = Path(__file__).parent / "data"
CACHE.mkdir(exist_ok=True)


def combine(datas):
    """Pool entanglement data from several disorder realizations."""
    out = {k: np.concatenate([d[k] for d in datas]) for k in ("E", "S", "S_mid")}
    out.update({k: np.mean([d[k] for d in datas], axis=0) for k in ("profile",)})
    return out


def solve(L, W):
    """For each realization: all energies and <n| Z_c Z_c+1 |n> (rows of E, O), plus pooled entanglement data.
    Realization k uses seed (L, round(10 W), k), so results don't depend on which other runs were done."""
    path = CACHE / f"xy_disorder_L{L}_alpha{ALPHA:g}_W{W:g}_n{SAMPLES[L]}.npz"
    if path.exists():
        data = dict(np.load(path))
        return data.pop("E_all"), data.pop("O_all"), data
    V = sector(L, n_up_spins=L // 2)
    hop = xy_hamiltonian(L, J, ALPHA, 0.0)
    fields = [xy_hamiltonian(L, 0.0, ALPHA, np.eye(L)[i]) for i in range(L)]  # Z_i
    Z = project(zz_correlator(L, L // 2 - 1), V)
    n = SAMPLES[L]
    Es, Os, datas = [], [], []
    for k in range(n):
        h = np.random.default_rng([L, round(10 * W), k]).uniform(-W, W, L)
        E, vecs = diagonalize(hop + sum(hi * Zi for hi, Zi in zip(h, fields)), V)
        Es.append(E)
        Os.append(diagonal_elements(Z, vecs))
        datas.append(entanglement_data(E, vecs, L, V, max_states=max(2000 // n, 20), n_mid=max(500 // n, 5),
                                       n_profile=max(50 // n, 2), sample_rng=[L, round(10 * W), k, 1]))
    ent = combine(datas)
    np.savez(path, E_all=np.array(Es), O_all=np.array(Os), **ent)
    return np.array(Es), np.array(Os), ent


def summary(L, E, O, ent):
    """beta of the pooled spacings, mean S_mid / [(L/2) ln 2], mean |O_n+1,n+1 - O_nn| over realizations."""
    beta = brody_fit(np.concatenate([spacings(e) for e in E]))
    return beta, ent["S_mid"].mean() / vp.s_max(L), np.mean([eth_deviations(e, o)[1] for e, o in zip(E, O)])


def plot_vs_W(stats, filename):
    """stats: {L: {W: (beta, S ratio, ETH fluctuation)}}. Three panels, one curve per L."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    labels = [r"Brody parameter $\beta$", r"$\langle S_{L/2} \rangle \,/\, [(L/2) \ln 2]$ (mid-spectrum)",
              r"mean $|O_{n+1,n+1} - O_{nn}|$"]
    for i, (ax, label) in enumerate(zip(axes, labels)):
        for L in sorted(stats):
            c = vp.XY_COLORS[L]
            ax.plot(WS, [stats[L][W][i] for W in WS], "o-", ms=5, lw=1, color=c, mfc=c, mec="k", mew=0.35,
                    label=f"L = {L}")
        ax.set_xscale("log")
        ax.set_xticks(WS)
        ax.set_xticklabels([f"{W:g}" for W in WS])
        ax.set_xlabel(r"disorder $W$")
        ax.set_ylabel(label)
    axes[0].axhline(1, color="k", ls="--", lw=1, label="Wigner (GOE)")
    axes[0].axhline(0, color="k", ls=":", lw=1, label="Poisson")
    axes[2].set_yscale("log")
    axes[0].legend(fontsize="small")
    fig.suptitle(r"Dipolar XY ($\alpha = 3$) with random fields")
    fig.tight_layout()
    fig.savefig(vp.FIGS / filename, dpi=vp.DPI)
    plt.close(fig)


def plot_brody_vs_W(stats, filename):
    """The first panel of plot_vs_W on its own (beta vs W, one curve per L), at the size of xy_brody_vs_alpha.png."""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for L in sorted(stats):
        c = vp.XY_COLORS[L]
        ax.plot(WS, [stats[L][W][0] for W in WS], "o-", ms=5, lw=1, color=c, mfc=c, mec="k", mew=0.35,
                label=f"L = {L}")
    ax.axhline(1, color="k", ls="--", lw=1, label="Wigner (GOE)")
    ax.axhline(0, color="k", ls=":", lw=1, label="Poisson")
    ax.set_xscale("log")
    ax.set_xticks(WS)
    ax.set_xticklabels([f"{W:g}" for W in WS])
    ax.minorticks_off()
    ax.set_ylim(-0.05, 1.05)  # same range as xy_brody_vs_alpha.png, so the GOE line is not on the frame
    ax.set_xlabel(r"disorder $W$")
    ax.set_ylabel(r"Brody parameter $\beta$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(vp.FIGS / filename, dpi=vp.DPI)
    plt.close(fig)


if __name__ == "__main__":
    results = {L: {} for L in SAMPLES}
    stats = {L: {} for L in SAMPLES}
    print(f"{'L':>4}{'W':>6}{'n':>5}{'beta':>7}{'S/S_max':>10}{'|dO_nn|':>10}")
    for L in sorted(SAMPLES):
        for W in WS:
            start = time.time()
            results[L][W] = solve(L, W)
            stats[L][W] = summary(L, *results[L][W])
            print(f"{L:>4}{W:>6g}{SAMPLES[L]:>5}" + "".join(f"{x:>10.3f}" if i else f"{x:>7.3f}"
                  for i, x in enumerate(stats[L][W])) + f"   ({time.time() - start:.0f} s)", flush=True)
    with plt.rc_context(vp.LARGE_FONTS):
        plot_vs_W(stats, "xy_disorder_vs_W.png")
    plot_brody_vs_W(stats, "xy_disorder_brody_vs_W.png")

    W_mid = min(WS, key=lambda W: abs(stats[L_MAIN][W][0] - 0.5))
    print(f"Crossover at L = {L_MAIN}: W = {W_mid:g} (beta = {stats[L_MAIN][W_mid][0]:.3f})")
    cases = {rf"$W = {W_LOW:g}$": W_LOW, rf"$W = {W_mid:g}$": W_mid, rf"$W = {W_HIGH:g}$": W_HIGH}
    # Three-panel figures get larger fonts (vp.LARGE_FONTS); the one-panel profile keeps the default.
    with plt.rc_context(vp.LARGE_FONTS):
        color = {L_MAIN: vp.XY_COLORS[L_MAIN]}
        picked = {name: results[L_MAIN][W] for name, W in cases.items()}
        vp.plot_spacing_distribution({name: {L_MAIN: (E, O)} for name, (E, O, _) in picked.items()},
                                     "xy_disorder_spacing_distribution.png", color)
        vp.plot_dos({name: list(E) for name, (E, _, _) in picked.items()}, L_MAIN,
                    r"Dipolar XY ($\alpha = 3$) DOS with random fields", "xy_disorder_dos.png", vp.XY_COLORS[L_MAIN])
        # Scatter plots vs energy for every L, in the XY colours, with 5 x 4 in panels like the two-panel XXZ plots.
        # Each L shows one disorder realization (all its eigenstates), so the number of points grows with the
        # Hilbert-space dimension as in the XXZ figure and the larger L are not hidden under the smaller ones.
        def eth_points(E, O):
            return E[0], O[0]
        panels = (5 * len(cases), 4)
        vp.plot_eth_diagonal({name: {L: eth_points(*results[L][W][:2]) for L in sorted(SAMPLES)}
                              for name, W in cases.items()},
                             r"$\langle n | Z_c Z_{c+1} | n \rangle$", "xy_disorder_eth_diagonal.png", vp.XY_COLORS,
                             figsize=panels, no_thermal=[rf"$W = {W_HIGH:g}$"])
        ent = {name: {L: results[L][W][2] for L in sorted(SAMPLES)} for name, W in cases.items()}
        vp.plot_entanglement_vs_energy(ent, "xy_disorder_entanglement_vs_energy.png", vp.XY_COLORS, figsize=panels)
    vp.print_entanglement_table(ent)
    # Same style as the XXZ profile: half profile vs L_A/L at L_MAIN, inset S_{L/2} vs 1/L for every L.
    # The inset shows data only: near the crossover S_{L/2} still drifts so strongly with L that a linear
    # 1/L extrapolation overshoots the maximum (free fits give intercepts 1.22 and 1.08 for W = 1, 2).
    labels = [rf"$W = {W_LOW:g}$ chaotic", rf"$W = {W_mid:g}$", rf"$W = {W_HIGH:g}$ MBL"]
    ent_all = {lab: {L: results[L][W][2] for L in sorted(SAMPLES)} for lab, W in zip(labels, cases.values())}
    styles = dict(zip(labels, [dict(ls=":", marker="o"), dict(ls="-.", marker="h", ms=6), dict(ls="--", marker="s")]))
    vp.plot_entanglement_profile_fraction(ent_all, "xy_disorder_entanglement_profile.png", styles,
                                          {L: vp.XY_COLORS[L_MAIN] for L in SAMPLES}, inset_fits=False,
                                          legend_kw=dict(loc="lower right", bbox_to_anchor=(1, 0.07)),
                                          max_label="leading order")
    print(f"Figures saved to {vp.FIGS}")
