"""Shared table and figures for comparing a chaotic and an integrable model.

`results` is {model name: {L: (E, O_diag)}} with energies and diagonal matrix elements of one observable.
Figures are saved to ./figures.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diagnostics import (spacings, unfold, sff_curves, sff_goe, thermal_prediction,
                         eth_deviations, wigner_surmise, poisson_spacing)

FIGS = Path(__file__).parent / "figures"
FIGS.mkdir(exist_ok=True)
DPI = 300  # resolution of every saved figure

# Colours for each system size (Folly, Orange (Pantone), Orange (wheel), Amber, Harlequin).
# Pass colors=L_COLORS to the per-L plots; sizes not in the dict use the default colour cycle.
L_COLORS = {18: "#FF0054", 16: "#FF5400", 14: "#FF8104", 12: "#FFBD00", 10: "#40FF00"}
XY_COLORS = {10: "#00FFD0", 12: "#00C6FF", 14: "#0080FF", 16: "#0018FF", 18: "#6A00FF"}  # teal, cyan, azure, blue, indigo

# Larger text for the three-panel figures, which are shrunk more to fit the page width.
# Use as: with plt.rc_context(LARGE_FONTS): plot_...(...)
LARGE_FONTS = {"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 15, "xtick.labelsize": 13,
               "ytick.labelsize": 13, "legend.fontsize": 12, "figure.titlesize": 16}


def print_table(results):
    print(f"{'model':<12}{'L':>4}{'dim':>7}{'|O-O_th|':>11}{'|dO_nn|':>10}")
    for name, by_L in results.items():
        for L, (E, O) in by_L.items():
            dev, neighbour = eth_deviations(E, O)
            print(f"{name:<12}{L:>4}{len(E):>7}{dev:>11.4f}{neighbour:>10.4f}")


def plot_spacing_distribution(results, filename, colors=None, dpi=None):
    s_grid = np.linspace(0, 4, 200)
    fig, axes = plt.subplots(1, len(results), figsize=(4.5 * len(results), 3.5), sharey=True)
    for ax, (name, by_L) in zip(axes, results.items()):
        L = max(by_L)
        s = np.concatenate([spacings(E) for E in np.atleast_2d(by_L[L][0])])  # 2D E: rows = realizations
        ax.hist(s, bins=60, range=(0, 4), density=True,
                color=(colors or {}).get(L))
        ax.plot(s_grid, wigner_surmise(s_grid), "k--", label="GOE (Wigner)")
        ax.plot(s_grid, poisson_spacing(s_grid), "k:", label="Poisson")
        ax.set_title(f"{name}, L={L}")
        ax.set_xlabel("s (unfolded)")
    axes[0].set_ylabel(r"$\tilde{P}(s)$")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIGS / filename, dpi=dpi or DPI)
    plt.close(fig)


def plot_eth_diagonal(results, ylabel, filename, colors=None, figsize=(10, 4), no_thermal=()):
    """Diagonal elements O_nn vs E/L for each model and L, with the thermal curve at the largest L.
    figsize (10, 4) gives 5 x 4 in panels for two models; pass (5 * n_models, 4) to keep that panel shape.
    no_thermal: model names whose panel gets no thermal curve (e.g. an MBL panel, where it is meaningless)."""
    fig, axes = plt.subplots(1, len(results), figsize=figsize, sharey=True)
    for ax, (name, by_L) in zip(axes, results.items()):
        for L, (E, O) in sorted(by_L.items(), reverse=True):  # largest L first, so smaller L shows on top
            ax.plot(E / L, O, ".", ms=1.5, alpha=0.5, label=f"L={L}", color=(colors or {}).get(L))
        if name not in no_thermal:
            L = max(by_L)
            E, O = by_L[L]
            order = np.argsort(E)
            ax.plot(E[order] / L, thermal_prediction(E[order], O[order]), "k-", lw=1, label=f"thermal (L={L})")
        ax.set_title(name)
        ax.set_xlabel("E / L")
    axes[0].set_ylabel(ylabel)
    axes[0].legend(markerscale=6)
    fig.tight_layout()
    fig.savefig(FIGS / filename, dpi=DPI)
    plt.close(fig)


def plot_eth_scaling(results, filename):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for name, by_L in results.items():
        devs = np.array([eth_deviations(E, O) for E, O in by_L.values()])
        axes[0].semilogy(list(by_L), devs[:, 0], "o-", label=name)
        axes[1].semilogy(list(by_L), devs[:, 1], "o-", label=name)
    axes[0].set_ylabel(r"mean $|O_{nn} - O_{\rm thermal}(E_n)|$")
    axes[1].set_ylabel(r"mean $|O_{n+1,n+1} - O_{nn}|$")
    for ax in axes:
        ax.set_xlabel("L")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / filename, dpi=DPI)
    plt.close(fig)


SFF_TAUS = np.logspace(-2.5, 1, 400)
SFF_BIN = 5  # tau points per bin (taus are log-spaced, so these are log bins); 400 / 5 = 80 points


def ensemble_sff(Es, per_sample=1, bin_size=SFF_BIN):
    """Binned SFF averaged over a list of spectra, and its standard error. Returns (tau, K, err).

    Each spectrum's K(tau) is averaged over bins of `bin_size` consecutive tau points; tau is the
    geometric centre of each bin. Consecutive groups of `per_sample` spectra come from the same
    Hamiltonian (e.g. its symmetry sectors) and are averaged together first, so the error is the
    standard error over Hamiltonians of the bin-averaged K.
    """
    n_bins = len(SFF_TAUS) // bin_size
    tau = np.exp(np.log(SFF_TAUS[:n_bins * bin_size]).reshape(n_bins, bin_size).mean(axis=1))
    K = sff_curves([unfold(E) for E in Es], SFF_TAUS)[:, :n_bins * bin_size]
    K = K.reshape(-1, per_sample, n_bins, bin_size).mean(axis=(1, 3))
    return tau, K.mean(axis=0), K.std(axis=0, ddof=1) / np.sqrt(len(K))


def sff_references(ax):
    ax.loglog(SFF_TAUS, sff_goe(SFF_TAUS), "k--", lw=1, label="GOE")
    ax.axhline(1, color="k", ls=":", lw=1, label="Poisson")
    ax.set_xlabel(r"$t \,/\, t_H$")  # t_H = 2 pi / (mean level spacing); tau = t / t_H in diagnostics.sff


def plot_sff(spectra, title, filename, per_sample=1, color="C0"):
    """spectra: {model name: list of spectra}. Each model's SFF is averaged over its list and over log
    bins in tau; error bars are +- one standard error over Hamiltonians (see ensemble_sff).
    Markers are filled with `color` (one colour, or a list with one per model) with a thin black outline:
    circles, diamonds and squares for the first, second and third model."""
    styles = [dict(marker="o"), dict(marker="D"), dict(marker="s")]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    colors = [color] * len(spectra) if isinstance(color, str) else color
    for (name, Es), style, color in zip(spectra.items(), styles, colors):
        tau, K, err = ensemble_sff(Es, per_sample)
        ax.errorbar(tau, K, yerr=err, fmt="none", ecolor="k", elinewidth=0.6, capsize=1.5, zorder=2)
        ax.plot(tau, K, ls="none", **{"ms": 5, "mew": 0.35, "mfc": color, "mec": "k", **style}, zorder=3, label=name)
    sff_references(ax)
    ax.set_ylabel(r"$K(t)$")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / filename, dpi=DPI)
    plt.close(fig)


# ---------- Density of states ----------

def dos(Es, n_bins=40):
    """DOS (levels per unit energy) on n_bins bins spanning all spectra in the list Es, averaged over them.
    Returns bin centres and DOS."""
    all_E = np.concatenate(Es)
    edges = np.linspace(all_E.min(), all_E.max(), n_bins + 1)
    counts = np.mean([np.histogram(E, edges)[0] for E in Es], axis=0)
    return (edges[:-1] + edges[1:]) / 2, counts / np.diff(edges)


def plot_dos(spectra, L, title, filename, color="C0"):
    """spectra: {case name: list of spectra (e.g. disorder realizations), averaged}. One panel per case:
    DOS vs E/L on a log scale, with the Gaussian that has the spectrum's exact mean and variance."""
    fig, axes = plt.subplots(1, len(spectra), figsize=(3.4 * len(spectra) + 0.6, 3.6), sharey=True, squeeze=False)
    for ax, (name, Es) in zip(axes[0], spectra.items()):
        E, rho = dos(Es)
        all_E = np.concatenate(Es)
        ax.semilogy(E / L, rho, "o", ms=4, mfc=color, mec="k", mew=0.35, label=f"L = {L}")
        E_fine = np.linspace(E.min(), E.max(), 400)
        mu, sigma = all_E.mean(), all_E.std()
        gauss = len(all_E) / len(Es) / np.sqrt(2 * np.pi * sigma**2) * np.exp(-(E_fine - mu) ** 2 / (2 * sigma**2))
        ax.semilogy(E_fine / L, gauss, "k-", lw=0.9, label="Gaussian")
        ax.set_title(name)
        ax.set_xlabel(r"$E / L$")
    axes[0, 0].set_ylabel(r"DOS$(E)$")
    axes[0, 0].set_ylim(bottom=1)
    axes[0, 0].legend(fontsize="small")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(FIGS / filename, dpi=DPI)
    plt.close(fig)



def plot_dos_vs_L(spectra, title, filename, colors):
    """spectra: {case name: {L: spectrum}}. One panel per case: the normalized density of E/L on a log
    scale for each L (markers), with the Gaussian of the same mean and variance (line, same colour)."""
    fig, axes = plt.subplots(1, len(spectra), figsize=(3.4 * len(spectra) + 0.6, 3.6), sharey=True, squeeze=False)
    for ax, (name, by_L) in zip(axes[0], spectra.items()):
        for L in sorted(by_L):
            x = by_L[L] / L
            centres, rho = dos([x], n_bins=min(40, int(np.sqrt(len(x)))))  # fewer bins for the small sectors
            x_fine = np.linspace(x.min(), x.max(), 400)
            gauss = np.exp(-(x_fine - x.mean()) ** 2 / (2 * x.var())) / np.sqrt(2 * np.pi * x.var())
            ax.semilogy(x_fine, gauss, "-", lw=0.8, color=colors[L])
            ax.semilogy(centres, rho / len(x), "o", ms=4, mfc=colors[L], mec="k", mew=0.35, label=f"L = {L}")
        ax.set_title(name)
        ax.set_xlabel(r"$E / L$")
    axes[0, 0].set_ylabel(r"normalized DOS of $E/L$")
    axes[0, 0].set_ylim(bottom=1e-3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title + " (lines: Gaussian with the same mean and variance)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGS / filename, dpi=DPI)
    plt.close(fig)

# ---------- Entanglement ----------
# `ent` is {model name: {L: entanglement_data(...) dict}} (see diagnostics.entanglement_data).
# All entropies are shown as S_A / [(L/2) ln 2], the fraction of the maximum half-chain entropy. This is the
# same number for every model and symmetry sector, so all entanglement figures share one normalization.

def s_max(L):
    """Maximum half-chain entanglement entropy, (L/2) ln 2."""
    return L / 2 * np.log(2)


def print_entanglement_table(ent):
    print(f"{'model':<26}{'L':>4}{'<S_mid>':>9}{'/S_max':>8}{'std':>7}")
    for name, by_L in ent.items():
        for L, d in by_L.items():
            print(f"{name:<26}{L:>4}{d['S_mid'].mean():>9.3f}{d['S_mid'].mean() / s_max(L):>8.3f}"
                  f"{d['S_mid'].std():>7.3f}")


def plot_entanglement_vs_energy(ent, filename, colors=None, figsize=(10, 4)):
    """Half-chain S_A / [(L/2) ln 2] of individual eigenstates vs energy density E/L.
    Same default figure size as plot_eth_diagonal, so the two scatter plots match in the paper."""
    fig, axes = plt.subplots(1, len(ent), figsize=figsize, sharey=True, squeeze=False)
    for ax, (name, by_L) in zip(axes[0], ent.items()):
        for L, d in sorted(by_L.items(), reverse=True):  # largest L first, so smaller L shows on top
            ax.plot(d["E"] / L, d["S"] / s_max(L), ".", ms=1.5, alpha=0.5, label=f"L={L}",
                    color=(colors or {}).get(L))
        ax.set_title(name)
        ax.set_xlabel("E / L")
    axes[0, 0].set_ylabel(r"$S_{L/2} \,/\, [(L/2) \ln 2]$")
    axes[0, 0].legend(markerscale=6)
    fig.tight_layout()
    fig.savefig(FIGS / filename, dpi=DPI)
    plt.close(fig)


def plot_entanglement_scaling(ent, filename):
    """Mid-spectrum half-chain entropy vs L. Left: mean, as a fraction of (L/2) ln 2.
    Right: eigenstate-to-eigenstate spread (shrinks exponentially with L if chaotic)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for name, by_L in ent.items():
        Ls = list(by_L)
        axes[0].plot(Ls, [d["S_mid"].mean() / s_max(L) for L, d in by_L.items()], "o-", label=name)
        axes[1].semilogy(Ls, [d["S_mid"].std() for d in by_L.values()], "o-", label=name)
    axes[0].set_ylabel(r"mid-spectrum $\langle S_{L/2} \rangle \,/\, [(L/2) \ln 2]$")
    axes[1].set_ylabel(r"std of $S_{L/2}$ (mid-spectrum)")
    for ax in axes:
        ax.set_xlabel("L")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / filename, dpi=DPI)
    plt.close(fig)


def plot_entanglement_profile(ent, filename):
    """S_A / [(L/2) ln 2] vs cut position at the largest L, averaged over mid-spectrum eigenstates.
    Volume law: a tent rising ~ln 2 per site. Area law: flat after the first few sites."""
    plt.figure(figsize=(5.5, 4))
    for i, (name, by_L) in enumerate(ent.items()):
        L = max(by_L)
        d = by_L[L]
        plt.plot(range(L + 1), d["profile"] / s_max(L), "o-", color=f"C{i}", ms=4, label=name)
    plt.xlabel(r"cut position $L_A$")
    plt.ylabel(r"$S_A \,/\, [(L/2) \ln 2]$")
    plt.title(f"L = {L}, mid-spectrum eigenstates")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGS / filename, dpi=DPI)
    plt.close()


def plot_entanglement_profile_fraction(ent, filename, styles, colors=None, fixed_intercept=("chaotic",),
                                       legend_kw=None, inset_fits=True, max_label=r"$L_A \ln 2$ (maximum)"):
    """Half profile at the largest L, in the style of Rigol's entanglement figure (arXiv:2604.11872, Fig. 3).

    Main panel: S_A / [(L/2) ln 2] vs the subsystem fraction f = L_A / L, for 0 <= L_A <= L/2, averaged over
    mid-spectrum eigenstates. The solid black line is the maximum entropy of L_A spins, S_A = L_A ln 2,
    i.e. y = 2f.

    Inset: finite-size scaling of the mean mid-spectrum half-chain entropy, S_{L/2} / [(L/2) ln 2], vs 1/L.
    Lines are fits to the 3 largest L, extended to 1/L = 0. For models in `fixed_intercept` the intercept is
    fixed at the maximum value 1 and only the 1/L slope is fitted (c1 + p/L); otherwise both are
    fitted (p' + p/L). The fit parameters are printed. With inset_fits=False the inset shows the data only
    (joined by lines), with its 1/L axis limited to the range of the data. Use this for models still
    drifting so strongly with L that a linear 1/L extrapolation would overshoot the maximum.
    legend_kw: keyword arguments for the main legend (default loc="lower right"). max_label: legend label
    of the black L_A ln 2 line.

    styles: {model name: line/marker kwargs, e.g. dict(ls=":", marker="o")}. Lines and marker faces use
    colors[max L] (default C0)."""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    inset = ax.inset_axes([0.025, 0.56, 0.36, 0.415])  # top left against the y axis, as in Rigol's Fig. 3
    for name, by_L in ent.items():
        L = max(by_L)
        d = by_L[L]
        LA = np.arange(L // 2 + 1)
        color = (colors or {}).get(L, "C0")
        style = {"ms": 5, "mew": 0.35, "mfc": color, "mec": "k", **styles.get(name, {})}
        ax.plot(LA / L, d["profile"][LA] / s_max(L), color=color, lw=1.2, **style, label=name)

        Ls = np.array(sorted(by_L))
        y = np.array([by_L[l]["S_mid"].mean() / s_max(l) for l in Ls])
        x, xf, yf = 1 / Ls, 1 / Ls[-3:], y[-3:]
        if not inset_fits:
            inset.plot(x, y, color=color, lw=1, **{**style, "ms": 4})
            continue
        if name in fixed_intercept:
            c1, p = 1.0, np.sum(xf * (yf - 1)) / np.sum(xf**2)  # least squares for y = 1 + p x
        else:
            p, c1 = np.polyfit(xf, yf, 1)
        print(f"  entanglement inset fit, {name}: S/[(L/2)ln2] = {c1:.3f} + ({p:.3f})/L")
        xs = np.linspace(0, x.max(), 50)
        inset.plot(xs, c1 + p * xs, color=color, lw=1, ls=style.get("ls", "-"))
        inset.plot(x, y, **{**style, "ms": 4, "ls": "none"})
    ax.plot([0, 0.5], [0, 1], "k-", lw=1, label=max_label)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"$L_A / L$")
    ax.set_ylabel(r"$S_A \,/\, [(L/2) \ln 2]$")
    ax.legend(**(legend_kw or {"loc": "lower right"}))
    if inset_fits:
        inset.set_xlim(0, None)
        inset.set_xticks([0, 0.03, 0.06, 0.09], ["0", "0.03", "0.06", "0.09"])
        label_y = 0.45
    else:  # data only: show just the 1/L range that has data
        x_all = np.concatenate([1 / np.array(list(by_L)) for by_L in ent.values()])
        pad = 0.08 * (x_all.max() - x_all.min())
        inset.set_xlim(x_all.min() - pad, x_all.max() + pad)
        label_y = 0.25
    inset.set_ylim(None, 1.06)
    inset.set_xlabel(r"$1/L$", fontsize=8, labelpad=1)
    inset.yaxis.tick_right()  # y tick labels and label on the right, clear of the main y axis
    inset.tick_params(axis="y", left=True)
    inset.text(0.05, label_y, r"$L_A/L = 1/2$", transform=inset.transAxes, ha="left", va="center", fontsize=8)
    inset.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / filename, dpi=DPI)
    plt.close(fig)
