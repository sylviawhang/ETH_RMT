"""Supplemental check: where does the early-time structure in the integrable XXZ SFF come from?

In xxz_sff.png the integrable SFF scatters between ~0.2 and ~3 for tau < 0.02, with small error bars.
Three tests, all on the cached L = 18 spectra from xxz_validation.py (20 Hamiltonians x 4 sectors):

  (a) unfolding degree: recompute the ensemble SFF with polynomial degree 5, 9, 15
  (b) single Hamiltonians: the SFF of individual Hamiltonians (4 sectors averaged), coloured by delta
  (c) Poisson control: the same pipeline (unfold, filter, bin) applied to synthetic spectra of independent
      levels drawn from a Gaussian with each integrable spectrum's mean and width. If the pipeline itself
      made the structure, the control would show it too.

Run after xxz_validation.py has cached the SFF spectra: python xxz_sff_integrable_check.py
"""
import numpy as np
import matplotlib.pyplot as plt

from diagnostics import unfold, sff_curves
from helper_scripts.xxz_validation import sff_spectra, SFF_DELTA_RANGE, SFF_SAMPLES
import validation_plots as vp

PER_SAMPLE = 4  # sectors per Hamiltonian
EARLY = 0.02    # tau below which the integrable SFF shows structure
DEGREES = {5: "#FFBD00", 9: "#FF0054", 15: "#0018FF"}


def binned(Es, degree=9, per_sample=PER_SAMPLE):
    """Per-Hamiltonian SFF (sectors averaged), log-binned in tau as in vp.ensemble_sff. Returns tau, K[h, bin]."""
    n_bins = len(vp.SFF_TAUS) // vp.SFF_BIN
    n = n_bins * vp.SFF_BIN
    tau = np.exp(np.log(vp.SFF_TAUS[:n]).reshape(n_bins, vp.SFF_BIN).mean(axis=1))
    K = sff_curves([unfold(E, degree) for E in Es], vp.SFF_TAUS)[:, :n]
    return tau, K.reshape(-1, per_sample, n_bins, vp.SFF_BIN).mean(axis=(1, 3))


def early_deviation(tau, K):
    """RMS of log10 K over tau < EARLY: 0 for a flat K = 1."""
    return np.sqrt(np.mean(np.log10(K[tau < EARLY]) ** 2))


def poisson_control(Es, rng):
    """Independent levels with the same number, mean and width as each spectrum (Gaussian DOS)."""
    return [np.sort(rng.normal(E.mean(), E.std(), len(E))) for E in Es]


if __name__ == "__main__":
    Es = sff_spectra(0.0)
    deltas = np.random.default_rng(0).uniform(*SFF_DELTA_RANGE, SFF_SAMPLES)  # same draw as sff_spectra
    plt.rcParams.update(vp.LARGE_FONTS)  # three-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)

    # (a) unfolding degree
    ax = axes[0]
    print(f"{'test':<34}{'RMS log10 K, tau < ' + str(EARLY):>26}")
    for degree, color in DEGREES.items():
        tau, K = binned(Es, degree)
        mean, err = K.mean(axis=0), K.std(axis=0, ddof=1) / np.sqrt(len(K))
        ax.errorbar(tau, mean, yerr=err, fmt="o", ms=3.5, mfc=color, mec="k", mew=0.3, ecolor="k",
                    elinewidth=0.5, capsize=1, label=f"degree {degree}")
        print(f"{'integrable, degree ' + str(degree):<34}{early_deviation(tau, mean):>26.3f}")
    ax.set_title("(a) Unfolding polynomial degree")

    # (b) single Hamiltonians
    ax = axes[1]
    tau, K = binned(Es)
    cmap = plt.get_cmap("viridis")
    lo, hi = SFF_DELTA_RANGE
    for k in np.argsort(deltas)[::4]:  # five Hamiltonians spanning the delta range
        ax.plot(tau, K[k], "-", lw=0.9, color=cmap((deltas[k] - lo) / (hi - lo)), label=rf"$\Delta = {deltas[k]:.2f}$")
    ax.plot(tau, K.mean(axis=0), "k-", lw=1.6, label="mean of 20")
    spread = np.std(np.log10(K[:, tau < EARLY]), axis=0).mean()
    print(f"{'spread between Hamiltonians':<34}{spread:>26.3f}   (std of log10 K over Hamiltonians, mean over tau)")
    ax.set_title("(b) Single Hamiltonians (degree 9)")
    ax.legend(fontsize="x-small", loc="lower center", ncol=3)

    # (c) Poisson control
    ax = axes[2]
    tau, K = binned(Es)
    ax.plot(tau, K.mean(axis=0), "D", ms=3.5, mfc=vp.L_COLORS[18], mec="k", mew=0.3, label="integrable XXZ")
    tau, Kp = binned(poisson_control(Es, np.random.default_rng(1)))
    ax.plot(tau, Kp.mean(axis=0), "s", ms=3.5, mfc="#BBBBBB", mec="k", mew=0.3, label="Poisson control")
    print(f"{'integrable, degree 9':<34}{early_deviation(tau, K.mean(axis=0)):>26.3f}")
    print(f"{'Poisson control, degree 9':<34}{early_deviation(tau, Kp.mean(axis=0)):>26.3f}")
    ax.set_title("(c) Pipeline on independent levels")

    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axhline(1, color="k", ls=":", lw=1)
        ax.axvline(EARLY, color="k", ls="-", lw=0.4, alpha=0.4)
        ax.set_xlabel(r"$t \,/\, t_H$")
        if ax is not axes[1]:
            ax.legend(fontsize="small", loc="lower right")
    axes[0].set_ylabel(r"$K(t)$")
    fig.suptitle(r"Integrable XXZ SFF at early times ($L = 18$, $\lambda = 0$)")
    fig.tight_layout()
    fig.savefig(vp.FIGS / "xxz_sff_integrable_check.png", dpi=vp.DPI)
    print(f"Saved {vp.FIGS / 'xxz_sff_integrable_check.png'}")
