"""
4D Soft / Hard Magnetic Material Classifier — Tumble Resonance Model
Dr. D. A. Sinclair, Cambridge, 2026

Predicts whether a material is a soft or hard magnet from first principles
using the 4D Electrostatic Model. The 'tumble' is the reorientation of
a half-photon loop (spin flip); the 'tumble resonance' is the natural
precession frequency of a loop perturbed from its easy axis.



# Copyright (C) 2026  D. A. Sinclair
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files (the
# "Software"), to deal in the Software without restriction, including
# without limitation the rights to use, copy, modify, merge, publish,
# distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject to
# the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
# BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
# ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# SPDX-License-Identifier: MIT





─────────────────────────────────────────────────────────────────────────────
 4D PHYSICS
─────────────────────────────────────────────────────────────────────────────

The correct discriminator is the dimensionless hardness parameter κ:

    κ = √(K / μ₀ Ms²)

    κ > 1   → HARD magnet  (anisotropy energy density > magnetostatic energy)
    κ ≈ 0.3 → semi-hard
    κ < 0.3 → SOFT magnet  (magnetostatic / exchange dominates)

In 4D language:
  K comes from the angular potential well of the half-photon loop:
    • Crystal field distortion (c/a ≠ 1) → preferred oscillation axis
    • SOC anchoring (heavy atoms) → deep angular lock from 6p/4f fields
    • π-lock plates (graphene) → 2D confinement of loop orientation

  Ms comes from n_unpaired × g × band_quench (already in the TC model)

  J (exchange, from TC model) enters via the domain wall energy:
    σ_DW = 4 √(A_ex × K)  where A_ex = J × S(S+1) × SCREEN × V_mag

  In soft materials: domain walls are cheap (low σ_DW) → easy motion → low Hc
  In hard materials: domain walls expensive → pinned by defects → high Hc

The phonon connection (corrected):
  Phonons modulate r_ij → modulate V_mag(r_ij) → create phase jitter δω.
  δV_mag = |dV_mag/dr| × u_zp   (zero-point phonon amplitude)

  For ALL 3d magnets: δV_mag ≈ 25–45 meV (similar regardless of hard/soft).
  This means phonons perturb every spin equally — the restoring force (κ) is
  what differs between soft and hard, not the perturbation strength.
  The tumble rate scales as exp(−E_K_site / k_B T); for a single spin this
  barrier is always much smaller than k_B T, but domain wall pinning in bulk
  raises the effective barrier enormously.

The operating frequency for FMR applications:
    ω_FMR = γ × 2K / Ms   (Kittel formula, μ₀ cancels)
    ≈ 10 GHz for Fe, ≈ 100 GHz for Fe16N2, ≈ 1.7 THz for Nd₂Fe₁₄B
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional

# ── Physical constants (SI throughout) ────────────────────────────────────────
GAMMA    = 1.7608e11    # Gyromagnetic ratio (rad/s/T)
K_B_SI   = 1.38065e-23  # Boltzmann (J/K)
K_B_EV   = 8.617e-5     # Boltzmann (eV/K)
HBAR     = 1.0546e-34   # Reduced Planck (J·s)
MU_0     = 4*np.pi*1e-7 # Permeability of free space (H/m)
MU_B     = 9.274e-24    # Bohr magneton (J/T)
ANG      = 1e-10        # 1 Ångström in metres

# 4D model constants
LAM_MAG   = 0.42        # Phase-locking geometric enhancement (calibrated from He)
DELTA_MAG = 0.026       # Magnetic softening radius (Å) = 0.05 a.u. × 0.529 Å/a.u.
K_E_EV_ANG = 14.4       # Coulomb constant in eV·Å  (= e²/4πε₀ in these units)


# ── 4D potentials ──────────────────────────────────────────────────────────────

def v_mag_eV(r_ang: float) -> float:
    """
    4D magnetic phase-locking potential in eV (Eq. 356, Sinclair 2025).
    V_mag = λ k_e / √(r² + δ_mag²)   with r, δ in Å, k_e in eV·Å.
    """
    return LAM_MAG * K_E_EV_ANG / np.sqrt(r_ang**2 + DELTA_MAG**2)


def dv_mag_dr(r_ang: float) -> float:
    """
    |dV_mag/dr| in eV/Å — magnitude of the gradient of the phase-locking potential.
    Used to compute how strongly a phonon displacement modulates the exchange.
    """
    num = LAM_MAG * K_E_EV_ANG * r_ang
    den = (r_ang**2 + DELTA_MAG**2)**1.5
    return num / den  # positive magnitude


# ── Core tumble model ──────────────────────────────────────────────────────────

@dataclass
class TumbleResult:
    """Full soft/hard characterisation of a magnetic material."""
    name:            str
    # Inputs
    K_MJ_m3:         float   # Anisotropy constant
    Ms_MA_m:         float   # Saturation magnetisation
    T_D_K:           float   # Debye temperature
    r_NN_ang:        float   # Nearest-neighbour magnetic distance
    n_unpaired:      float   # Unpaired d-electrons per site
    # Derived (4D)
    V_mag_eV:        float   # Phase-locking potential at r_NN
    delta_V_mag_meV: float   # Phonon modulation of V_mag (zero-point)
    J_eff_meV:       float   # Effective exchange coupling at r_NN
    # Derived (magnetic)
    kappa:           float   # Dimensionless hardness parameter
    omega_FMR_GHz:   float   # Ferromagnetic resonance frequency
    omega_D_THz:     float   # Debye phonon frequency
    H_c_ideal_kAm:   float   # Stoner-Wohlfarth coercivity upper bound
    T_blocking_K:    float   # Superparamagnetic blocking temperature (per spin)
    # Regime classification
    classification:  str     # 'SOFT' / 'semi-hard' / 'HARD'
    domain_wall_eV_nm2: float  # Domain wall energy per unit area (eV/nm²)
    # Coercive field comparison
    Hc_exp_kAm:      Optional[float] = None

    def report(self):
        W = 60
        print(f"\n{'═'*W}")
        print(f"  4D TUMBLE CLASSIFIER: {self.name}  [{self.classification}]")
        print(f"{'═'*W}")
        print(f"  Input:")
        print(f"    K = {self.K_MJ_m3:.3f} MJ/m³     Ms = {self.Ms_MA_m:.3f} MA/m")
        print(f"    T_Debye = {self.T_D_K} K         r_NN = {self.r_NN_ang:.3f} Å")

        print(f"\n  4D Phase-Locking (at r_NN):")
        print(f"    V_mag(r_NN):       {self.V_mag_eV:.4f} eV   (full pair lock)")
        print(f"    J_eff (screened):  {self.J_eff_meV:.3f} meV  (bulk exchange)")
        print(f"    δV_mag (phonon):   {self.delta_V_mag_meV:.2f} meV  (zero-point modulation)")
        print(f"    δV / J_eff:        {self.delta_V_mag_meV/max(self.J_eff_meV,1e-6):.2f}   "
              f"({'phonons >> exchange: thermally noisy' if self.delta_V_mag_meV>self.J_eff_meV else 'phonons < exchange: lock robust'})")

        print(f"\n  Magnetic Hardness:")
        print(f"    κ = √(K / μ₀Ms²) = {self.kappa:.4f}  [{self.classification}]")
        print(f"    ω_FMR:             {self.omega_FMR_GHz:.2f} GHz")
        print(f"    ω_Debye:           {self.omega_D_THz:.2f} THz")
        print(f"    ω_FMR / ω_D:       {self.omega_FMR_GHz/(self.omega_D_THz*1e3):.2e}  "
              f"(always << 1 for 3d metals — freq ratio NOT the discriminator)")

        print(f"\n  Coercivity:")
        print(f"    H_c (ideal S-W):   {self.H_c_ideal_kAm:.1f} kA/m  (single-domain upper bound)")
        if self.Hc_exp_kAm:
            ratio = self.H_c_ideal_kAm / self.Hc_exp_kAm
            print(f"    H_c (experiment):  {self.Hc_exp_kAm:.1f} kA/m  (ratio ideal/exp = {ratio:.1f}×)")
            print(f"    {'Note: DW pinning factor ~0.1–0.5 in polycrystal' if ratio > 3 else 'Good agreement for near-ideal structure'}")

        print(f"\n  Domain Wall:")
        print(f"    σ_DW:              {self.domain_wall_eV_nm2:.2f} eV/nm²")
        print(f"    T_blocking/spin:   {self.T_blocking_K:.1f} K  (naive per-spin, bulk >> this)")

        print(f"\n  4D Tumble Picture:")
        self._print_tumble_narrative()
        print(f"{'═'*W}")

    def _print_tumble_narrative(self):
        k = self.kappa
        if k > 2.0:
            print(f"    Half-photon loops sit in deep angular wells (SOC/crystal field).")
            print(f"    Phonons cannot rock the loop out of the easy-axis cone.")
            print(f"    Domain walls are energetically expensive (σ_DW={self.domain_wall_eV_nm2:.1f} eV/nm²).")
            print(f"    Coercivity approaches the anisotropy field → PERMANENT MAGNET grade.")
        elif k > 1.0:
            print(f"    Loops pinned in a well-defined easy axis — hard but not ideal.")
            print(f"    Domain walls costly; pinning by defects gives useful coercivity.")
            print(f"    Phonon noise manageable at room temperature.")
        elif k > 0.3:
            print(f"    Loops have moderate angular stiffness (semi-hard).")
            print(f"    Domain walls mobile but not cheap: intermediate coercivity.")
            print(f"    Useful for recording media or intermediate applications.")
        else:
            print(f"    Loops sit in shallow wells: phonon-driven cone wobble is large.")
            print(f"    Domain walls very cheap → easy motion → near-zero coercivity.")
            print(f"    Low hysteresis loss → ideal soft core or transformer material.")


def classify_tumble(
    name:       str,
    K_MJ_m3:   float,          # Anisotropy constant (MJ/m³)
    Ms_MA_m:   float,          # Saturation magnetisation (MA/m)
    T_D_K:     float,          # Debye temperature (K)
    r_NN_ang:  float,          # NN magnetic distance (Å)
    n_unpaired: float,         # Unpaired d-electrons per site
    is_localized: bool = False, # Exchange regime (from TC model)
    Hc_exp_kAm: Optional[float] = None,
    M_amu:     float = 55.0,   # Average atomic mass (AMU)
    SCREEN_I = 0.00265, SCREEN_L = 0.00124,
) -> TumbleResult:
    """
    Full 4D soft/hard classification.

    Parameters
    ----------
    K_MJ_m3    : Magnetocrystalline anisotropy (MJ/m³)
    Ms_MA_m    : Saturation magnetisation (MA/m)
    T_D_K      : Debye temperature (K) — from lattice phonon calculation
    r_NN_ang   : Nearest-neighbour magnetic distance (Å)
    n_unpaired : Number of unpaired d-electrons per magnetic site
    is_localized: Exchange regime for SCREEN selection
    Hc_exp_kAm : Experimental coercivity for comparison (kA/m)
    M_amu      : Average mass of magnetic sublattice atom (AMU)
    """
    K  = K_MJ_m3 * 1e6    # J/m³
    Ms = Ms_MA_m * 1e6     # A/m

    # ── 4D phase-locking potential ─────────────────────────────────────────────
    V_ph = v_mag_eV(r_NN_ang)                # eV, full pair lock

    # ── 4D effective exchange coupling at r_NN ─────────────────────────────────
    # J = SCREEN × V_mag × S(S+1),  S = n_unpaired/2
    SCREEN = SCREEN_L if is_localized else SCREEN_I
    S    = n_unpaired / 2.0
    SS1  = S * (S + 1.0)
    J_eV = SCREEN * V_ph * SS1               # eV
    J_meV = J_eV * 1000

    # ── Phonon zero-point modulation of V_mag ──────────────────────────────────
    # u_zp = √(ħ / (2M ω_D)),  M in kg
    M_kg   = M_amu * 1.6605e-27
    omega_D = K_B_SI * T_D_K / HBAR          # rad/s
    u_zp_m  = np.sqrt(HBAR / (2.0 * M_kg * omega_D))
    u_zp_A  = u_zp_m / ANG                   # Å
    dV      = dv_mag_dr(r_NN_ang)            # eV/Å
    delta_V_meV = dV * u_zp_A * 1000        # meV

    # ── Hardness parameter ──────────────────────────────────────────────────────
    kappa = np.sqrt(K / (MU_0 * Ms**2))

    # ── FMR frequency ───────────────────────────────────────────────────────────
    # Kittel (1948): ω_FMR = γ × 2K/Ms  (μ₀ cancels in SI)
    omega_FMR = GAMMA * 2.0 * K / Ms        # rad/s
    omega_FMR_GHz = omega_FMR / 1e9

    omega_D_THz = omega_D / 1e12

    # ── Coercive field (Stoner-Wohlfarth single-domain upper bound) ─────────────
    H_c_ideal = 2.0 * K / (MU_0 * Ms)       # A/m
    H_c_kAm   = H_c_ideal / 1e3

    # ── Per-spin blocking temperature (Néel-Brown, volume = V_cell ~10 Å³) ──────
    V_spin = (r_NN_ang * ANG)**3 / 2.0      # rough BCC cell volume per atom
    E_K_site = K * V_spin                   # J
    T_block  = E_K_site / (25.0 * K_B_SI)  # K  (Néel criterion: KV/kT=25)

    # ── Domain wall energy per unit area ───────────────────────────────────────
    # σ_DW = 4 √(A_ex × K)
    # A_ex = J × r_NN²  (exchange stiffness constant, in J/m = J/m)
    A_ex     = J_eV * 1.602e-19 / (r_NN_ang * ANG)    # J/m
    sigma_DW = 4.0 * np.sqrt(A_ex * K) if (A_ex > 0 and K > 0) else 0.0
    sigma_eV_nm2 = sigma_DW / (1.602e-19) * (ANG * 10)**2  # eV/nm²

    # ── Classification ─────────────────────────────────────────────────────────
    if kappa > 1.0:
        classification = "HARD"
    elif kappa > 0.3:
        classification = "semi-hard"
    else:
        classification = "SOFT"

    return TumbleResult(
        name=name,
        K_MJ_m3=K_MJ_m3, Ms_MA_m=Ms_MA_m,
        T_D_K=T_D_K, r_NN_ang=r_NN_ang, n_unpaired=n_unpaired,
        V_mag_eV=V_ph,
        delta_V_mag_meV=delta_V_meV,
        J_eff_meV=J_meV,
        kappa=kappa,
        omega_FMR_GHz=omega_FMR_GHz,
        omega_D_THz=omega_D_THz,
        H_c_ideal_kAm=H_c_kAm,
        T_blocking_K=T_block,
        classification=classification,
        domain_wall_eV_nm2=sigma_eV_nm2,
        Hc_exp_kAm=Hc_exp_kAm,
    )


# ── Summary comparison table ───────────────────────────────────────────────────

def tumble_table(results: list[TumbleResult]):
    """Print a compact comparison table of all characterised materials."""
    W = 100
    print(f"\n{'═'*W}")
    print(f"  4D SOFT / HARD CLASSIFIER — SUMMARY TABLE")
    print(f"{'═'*W}")
    hdr = (f"  {'Material':<18} {'K(MJ)':>7} {'κ':>7} {'ω_FMR(GHz)':>12} "
           f"{'δV(meV)':>9} {'J(meV)':>8} {'Hc_ideal':>9} {'Hc_exp':>8} {'Class':>9} {'σ_DW':>8}")
    print(hdr)
    print(f"  {'(MJ/m³)':>24} {'':>7} {'':>12} {'':>9} {'':>8} {'(kA/m)':>9} {'(kA/m)':>8} {'':>9} {'(eV/nm²)':>8}")
    print(f"  {'-'*98}")
    for r in results:
        Hc_str = f"{r.Hc_exp_kAm:.0f}" if r.Hc_exp_kAm else "—"
        print(f"  {r.name:<18} {r.K_MJ_m3:>7.3f} {r.kappa:>7.4f} "
              f"{r.omega_FMR_GHz:>12.1f} {r.delta_V_mag_meV:>9.2f} "
              f"{r.J_eff_meV:>8.2f} {r.H_c_ideal_kAm:>9.1f} "
              f"{Hc_str:>8} {r.classification:>9} {r.domain_wall_eV_nm2:>8.2f}")
    print(f"  {'-'*98}")
    print(f"  κ>1=HARD, 0.3<κ<1=semi-hard, κ<1=SOFT  |  "
          f"σ_DW: domain wall energy density (eV/nm²)  |  Hc_ideal: single-domain upper bound")
    print(f"{'═'*W}\n")


# ── Material library ───────────────────────────────────────────────────────────

def run_all():
    """
    Characterise all target materials plus reference soft/hard extremes.
    K and Ms values from experiment; r_NN and n_unpaired from crystal structure.
    """
    print("\n" + "="*60)
    print("  4D TUMBLE RESONANCE / SOFT-HARD CLASSIFIER  v1.0")
    print("  Dr. D. A. Sinclair  —  Cambridge  2026")
    print("="*60)

    # Calibrate: what are the correct inputs?
    # K:  magnetocrystalline anisotropy (MJ/m³) — from experiment or 4D model
    # Ms: saturation magnetisation (MA/m)       — from magnetic moments
    # T_D: Debye temperature (K)                — from phonon calculation
    # r_NN: nearest-neighbour magnetic distance (Å)
    # n_unpaired: d-electrons per site

    results = []

    # ── Soft references ────────────────────────────────────────────────────────
    results.append(classify_tumble(
        "Fe (BCC, soft)",     K_MJ_m3=0.048, Ms_MA_m=1.70, T_D_K=470,
        r_NN_ang=2.48, n_unpaired=4, is_localized=False, Hc_exp_kAm=0.08,
    ))
    results.append(classify_tumble(
        "FeCo (B2, soft)",    K_MJ_m3=0.020, Ms_MA_m=1.95, T_D_K=500,
        r_NN_ang=2.48, n_unpaired=3.5, is_localized=False, Hc_exp_kAm=0.5,
    ))

    # ── Target materials ───────────────────────────────────────────────────────
    results.append(classify_tumble(
        "Fe₁₆N₂",            K_MJ_m3=0.70,  Ms_MA_m=1.59, T_D_K=500,
        r_NN_ang=2.00, n_unpaired=4, is_localized=True, Hc_exp_kAm=73.0,
    ))
    results.append(classify_tumble(
        "τ-MnAl",             K_MJ_m3=0.15,  Ms_MA_m=0.55, T_D_K=400,
        r_NN_ang=2.77, n_unpaired=5, is_localized=True, Hc_exp_kAm=280.0,
    ))
    results.append(classify_tumble(
        "MnBi",               K_MJ_m3=0.90,  Ms_MA_m=0.52, T_D_K=300,
        r_NN_ang=2.89, n_unpaired=5, is_localized=True, Hc_exp_kAm=400.0,
        M_amu=100.0,   # Mn+Bi average
    ))
    results.append(classify_tumble(
        "FeCo+C (8%)",        K_MJ_m3=0.22,  Ms_MA_m=1.85, T_D_K=520,
        r_NN_ang=2.48, n_unpaired=3.5, is_localized=False,
    ))
    results.append(classify_tumble(
        "FeCo+C (tetragonal)",K_MJ_m3=0.50,  Ms_MA_m=1.80, T_D_K=530,
        r_NN_ang=2.48, n_unpaired=3.5, is_localized=False,
    ))

    # ── Graphene intercalated (hypothetical) ───────────────────────────────────
    # K estimated from 4D graphene lock-plate model (π-confinement)
    results.append(classify_tumble(
        "Fe/graphene (N-10%)",K_MJ_m3=0.58,  Ms_MA_m=1.40, T_D_K=450,
        r_NN_ang=2.65, n_unpaired=4, is_localized=False,
    ))
    results.append(classify_tumble(
        "Fe/graphene (N-25%)",K_MJ_m3=0.75,  Ms_MA_m=1.35, T_D_K=460,
        r_NN_ang=2.65, n_unpaired=4, is_localized=False,
    ))

    # ── Rare-earth reference ───────────────────────────────────────────────────
    results.append(classify_tumble(
        "Nd₂Fe₁₄B (ref)",    K_MJ_m3=4.90,  Ms_MA_m=1.00, T_D_K=300,
        r_NN_ang=2.90, n_unpaired=4, is_localized=True, Hc_exp_kAm=900.0,
        M_amu=100.0,
    ))
    results.append(classify_tumble(
        "SmCo₅ (ref)",        K_MJ_m3=17.0,  Ms_MA_m=0.91, T_D_K=300,
        r_NN_ang=2.70, n_unpaired=5, is_localized=True, Hc_exp_kAm=4000.0,
        M_amu=120.0,
    ))

    # Print individual reports for the four main targets
    print("\n▶  DETAILED REPORTS — main prospector targets\n")
    for r in results:
        if r.name in {"Fe₁₆N₂","τ-MnAl","MnBi","FeCo+C (8%)"}:
            r.report()

    # Print summary table for everything
    tumble_table(results)

    # ── The graphene advantage ─────────────────────────────────────────────────
    print("▶  GRAPHENE LOCK-PLATE ADVANTAGE\n")
    print("  Comparing materials with similar Ms but increasing K via graphene:\n")
    print(f"  {'Material':<22} {'K(MJ/m³)':>10} {'Ms(MA/m)':>10} {'κ':>7} {'Class':>10}")
    print(f"  {'-'*60}")
    grap_compare = [
        ("Fe (baseline)",        0.048, 1.70),
        ("FeCo (baseline)",      0.020, 1.95),
        ("Fe/gr pristine (est)", 0.15,  1.55),
        ("Fe/gr N-10% (est)",    0.58,  1.40),
        ("Fe/gr N-25% (est)",    0.75,  1.35),
        ("Nd₂Fe₁₄B (RE ref)",   4.90,  1.00),
    ]
    for name, K, Ms in grap_compare:
        kap = np.sqrt(K*1e6 / (MU_0 * (Ms*1e6)**2))
        cls = "HARD" if kap>1 else ("semi-hard" if kap>0.3 else "SOFT")
        print(f"  {name:<22} {K:>10.3f} {Ms:>10.3f} {kap:>7.4f} {cls:>10}")
    print(f"\n  Key: graphene raises K towards semi-hard WITHOUT reducing Ms")
    print(f"  (SOC-based hardening, e.g. RE elements, reduces Ms by dilution)")


if __name__ == '__main__':
    run_all()
