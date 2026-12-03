"""Supplemental figure: the integrable XXZ SFF does not depend on the unfolding polynomial degree.

Same data and pipeline as xxz_sff.png (L = 18, lambda = 0, 20 Hamiltonians x 4 sectors), recomputed with
unfolding polynomials of degree 5, 9 and 15. Error bars are one standard error over Hamiltonians.
Panel (a) of xxz_sff_integrable_check.png, as a standalone figure.

Run after xxz_validation.py has cached the SFF spectra: python xxz_sff_unfolding_degree.py
"""
import matplotlib.pyplot as plt

from helper_scripts.xxz_validation import sff_spectra, SFF_L
from helper_scripts.xxz_sff_integrable_check import binned, early_deviation, EARLY
import validation_plots as vp

# Degree 9 (used everywhere else) in the main xxz_sff.png colour; the other two in light and dark green.
DEGREES = {5: "#9BE15D", 9: vp.L_COLORS[SFF_L], 15: "#1B7F3B"}
MARKERS = {5: "o", 9: "D", 15: "s"}

if __name__ == "__main__":
    Es = sff_spectra(0.0)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for degree, color in DEGREES.items():
        tau, K = binned(Es, degree)
        mean, err = K.mean(axis=0), K.std(axis=0, ddof=1) / len(K) ** 0.5
        ax.errorbar(tau, mean, yerr=err, fmt="none", ecolor="k", elinewidth=0.6, capsize=1.5, zorder=2)
        ax.plot(tau, mean, ls="none", marker=MARKERS[degree], ms=5, mew=0.35, mfc=color, mec="k", zorder=3,
                label=f"degree {degree}")
        print(f"degree {degree:>2}: RMS log10 K for tau < {EARLY} = {early_deviation(tau, mean):.3f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(1, color="k", ls=":", lw=1, label="Poisson")
    ax.set_xlabel(r"$t \,/\, t_H$")
    ax.set_ylabel(r"$K(t)$")
    ax.set_title(rf"Integrable XXZ SFF vs. unfolding degree ($L = {SFF_L}$)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(vp.FIGS / "xxz_sff_unfolding_degree.png", dpi=vp.DPI)
    print(f"Saved {vp.FIGS / 'xxz_sff_unfolding_degree.png'}")
