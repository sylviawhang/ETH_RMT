"""Sanity checks for ed.py and diagnostics.py. Run: python check_ed.py"""
from itertools import combinations

import numpy as np

from ed import xy_hamiltonian, xxz_nnn_hamiltonian, sector, diagonalize
from diagnostics import (brody_fit, spacings, entanglement_entropy, eigenstate_entropies, entropy_profile, page_entropy,
                         random_state_entropy)


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    assert ok


def check_hermitian():
    rng = np.random.default_rng(0)
    for name, H in [("XXZ+NNN", xxz_nnn_hamiltonian(8, 0.55, 1.0)),
                    ("XY", xy_hamiltonian(8, 1.0, 3.0, rng.uniform(-1, 1, 8)))]:
        check(f"{name} Hamiltonian is real symmetric", abs(H - H.T).max() < 1e-12)


def check_sectors_cover_spectrum(name, H, L, sector_kwargs_list):
    """Sector spectra combined must reproduce the full spectrum exactly."""
    full = np.linalg.eigvalsh(H.toarray())
    pieces = [diagonalize(H, sector(L, **kw))[0] for kw in sector_kwargs_list]
    combined = np.sort(np.concatenate(pieces))
    check(f"{name}: sectors reproduce full spectrum",
          len(combined) == len(full) and np.allclose(combined, full))


def check_half_filling_split(name, H, L):
    """The four (parity, flip) sectors at half filling must reproduce the half-filling spectrum."""
    half = diagonalize(H, sector(L, n_up_spins=L // 2))[0]
    split = np.concatenate([diagonalize(H, sector(L, n_up_spins=L // 2, parity=p, flip=f))[0]
                            for p in (1, -1) for f in (1, -1)])
    check(f"{name}: half filling splits into parity x flip sectors", np.allclose(np.sort(split), half))


def check_free_fermions(L=10, J=1.0, h=0.3, n=4):
    """Nearest-neighbour XY = free fermions (Jordan-Wigner). Up spin = particle.
    Single-particle energies 4J cos(k pi/(L+1)); field adds 2h per particle minus hL."""
    E = diagonalize(xy_hamiltonian(L, J, np.inf, h), sector(L, n_up_spins=n))[0]
    eps = 4 * J * np.cos(np.arange(1, L + 1) * np.pi / (L + 1)) + 2 * h
    exact = np.sort([sum(occ) - h * L for occ in combinations(eps, n)])
    check(f"XY alpha=inf matches free fermions (L={L}, {n} up spins)", np.allclose(E, exact))


def check_brody(N=3000):
    """Brody fit on a GOE matrix and on uncorrelated levels. GOE gives ~0.93, not 1: the Wigner surmise
    that beta = 1 describes is only an approximation to the exact large-N GOE P(s)."""
    rng = np.random.default_rng(1)
    A = rng.normal(size=(N, N))
    b_goe = brody_fit(spacings(np.linalg.eigvalsh(A + A.T)))
    b_poi = brody_fit(spacings(np.sort(rng.uniform(size=N))))
    print(f"      Brody beta: GOE matrix {b_goe:.3f}, Poisson levels {b_poi:.3f}")
    check("Brody fit separates GOE (> 0.85) from Poisson (< 0.1)", b_goe > 0.85 and b_poi < 0.1)


def check_entanglement_simple():
    """Product state -> 0. A singlet on sites (0, 1) -> ln 2 for the cut after site 0, 0 after site 1.
    This also confirms that "first LA sites" in the reshape matches site_op's site ordering."""
    L = 4
    product = np.zeros(2**L); product[0b0101] = 1
    check("Product state has S_A = 0", np.allclose(entropy_profile(product, L), 0))
    singlet = np.zeros(2**L)
    singlet[0b0100], singlet[0b1000] = 1 / np.sqrt(2), -1 / np.sqrt(2)  # (|ud> - |du>) on sites 0, 1
    prof = entropy_profile(singlet, L)
    check("Singlet on sites 0,1: S = ln2 at LA=1, 0 at LA=2,3", np.allclose(prof, [0, np.log(2), 0, 0, 0]))


def check_page(L=12, samples=30):
    LA = L // 2
    mean, std = random_state_entropy(L, LA, samples=samples, rng=2)
    print(f"      random-state S_A = {mean:.4f} +- {std:.4f}, Page = {page_entropy(L, LA):.4f}")
    check("Random states reproduce Page's formula", abs(mean - page_entropy(L, LA)) < 0.01)


def check_entanglement_free_fermions(L=10, n=5, h=0.3):
    """Nearest-neighbour XY ground state in the n-particle sector is a Slater determinant.
    For A = a block at the start of the chain the Jordan-Wigner string stays inside A, so
    S_A = -sum_k [nu ln nu + (1 - nu) ln(1 - nu)], nu = eigenvalues of C_ij = <c_i^dag c_j>, i,j in A.
    This checks the sector embedding (V) and the reshape on a nontrivial, exactly known state."""
    V = sector(L, n_up_spins=n)
    E, vecs = diagonalize(xy_hamiltonian(L, 1.0, np.inf, h), V)
    ks = np.arange(1, L + 1)
    eps = 4 * np.cos(ks * np.pi / (L + 1))
    occupied = ks[np.argsort(eps)[:n]]
    sites = np.arange(1, L + 1)
    phi = np.sqrt(2 / (L + 1)) * np.sin(np.outer(sites, occupied) * np.pi / (L + 1))
    C = phi @ phi.T
    ok = True
    for LA in range(1, L):
        nu = np.clip(np.linalg.eigvalsh(C[:LA, :LA]), 1e-15, 1 - 1e-15)
        exact = -np.sum(nu * np.log(nu) + (1 - nu) * np.log(1 - nu))
        ok &= np.isclose(eigenstate_entropies(vecs, L, LA, V, indices=[0])[0], exact)
    check(f"XY alpha=inf ground state S_A matches free-fermion formula (L={L}, all cuts)", ok)


if __name__ == "__main__":
    L = 8
    pm = (1, -1)
    check_hermitian()
    check_sectors_cover_spectrum("XXZ+NNN (n_up x parity)", xxz_nnn_hamiltonian(L, 0.55, 1.0), L,
                                 [dict(n_up_spins=n, parity=p) for n in range(L + 1) for p in pm])
    check_sectors_cover_spectrum("XY (n_up x parity)", xy_hamiltonian(L, 1.0, 3.0, 0.5), L,
                                 [dict(n_up_spins=n, parity=p) for n in range(L + 1) for p in pm])
    check_half_filling_split("XY h=0", xy_hamiltonian(L, 1.0, 3.0, 0.0), L)
    check_half_filling_split("XXZ+NNN", xxz_nnn_hamiltonian(L, 0.55, 1.0), L)
    check("XXZ (delta=0, lam=0) equals nearest-neighbour XY",
          abs(xxz_nnn_hamiltonian(L, 0.0, 0.0) - xy_hamiltonian(L, 1.0, np.inf, 0.0)).max() < 1e-12)
    check_free_fermions()
    check_brody()
    check_entanglement_simple()
    check_page()
    check_entanglement_free_fermions()
