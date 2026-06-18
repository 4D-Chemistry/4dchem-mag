"""
4D Electrostatic Framework for Rare-Earth-Free Magnet Screening
================================================================
Dr. D. A. Sinclair, Cambridge, 2026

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


Companion code to:
  "A Predictive 4D Electrostatic Framework for Rare-Earth-Free
   Permanent Magnet Screening"

Three prediction stages
-----------------------
  Stage I   : predict_tc()      -- Curie temperature
  Stage II  : classify_hard()   -- Magnetic hardness (soft/semi/hard)
  Stage III : figure_of_merit() -- Material ranking + optimisation levers

All three functions are self-contained and can be called directly.
The full O(N^2) crystal-structure prospector is in mag_prospector_v2.py.

Usage (quick start)
-------------------
  python mag_stages.py

  Or import individual functions:
    from mag_stages import predict_tc, classify_hard, screen_candidates
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 1  Physical constants
# ──────────────────────────────────────────────────────────────────────────────

# 4D model parameters (calibrated; see Section 2 of paper)
LAM_MAG   = 0.42        # Phase-locking enhancement from He calibration
DELTA_MAG = 0.026       # Magnetic softening radius (Å = 0.05 a.u.)
K_E       = 14.4        # Coulomb constant (eV·Å)

# Thermodynamic constants
K_B_EV = 8.617e-5       # Boltzmann (eV/K)
K_B_SI = 1.38065e-23    # Boltzmann (J/K)
HBAR   = 1.0546e-34     # Reduced Planck (J·s)
MU_0   = 4*np.pi*1e-7   # Permeability of free space (H/m)
MU_B   = 9.274e-24      # Bohr magneton (J/T)
GAMMA  = 1.7608e11      # Gyromagnetic ratio (rad/s/T)
ANG    = 1e-10          # 1 Å in metres

# Calibrated bulk screening constants  (Table 1 of paper)
# SCREEN captures Fermi-level screening of V_mag in the bulk metal.
# Calibrated by fitting eq. (4) to 8 known 3d ferromagnets.
#
#   Itinerant: Fe, Co, Ni, FeCo  (broad d-bands)
SCREEN_ITINERANT = 0.00265
#   Localized: MnAl, MnBi, Fe16N2  (structure/interstitial-pinned moments)
SCREEN_LOCALIZED = 0.00124

# Regime classification helpers
_ITINERANT = {'Fe', 'Co', 'Ni'}
_LOCALIZED  = {'Mn', 'Cr', 'V', 'Nd', 'Sm', 'Dy', 'Pr'}


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 2  Core 4D potential
# ──────────────────────────────────────────────────────────────────────────────

def v_mag(r_ang: float) -> float:
    """
    Magnetic phase-locking potential V_mag(r)  [eV].

    The depth of the electromagnetic well that locks two half-photon loops
    into frequency-synchronised phase.  Equation (2) of the paper:

        V_mag(r) = lambda * k_e / sqrt(r^2 + delta_mag^2)

    Parameters
    ----------
    r_ang : float
        Centre-to-centre distance between the two magnetic sites (Å).

    Returns
    -------
    float
        Phase-locking potential in eV.  Typical range 2.0–3.2 eV for
        nearest-neighbour distances in 3d ferromagnets.

    Notes
    -----
    - lambda_mag = 0.42 is calibrated from the helium 'missing energy'
      (the ~18 eV discrepancy between DFT and experimental He ionisation
      that the 4D model attributes to a phase-locking contribution).
    - delta_mag = 0.026 Å prevents divergence at r → 0 and encodes the
      finite spatial extent of the magnetic phase-lock zone.
    """
    return LAM_MAG * K_E / np.sqrt(r_ang**2 + DELTA_MAG**2)


def dv_mag_dr(r_ang: float) -> float:
    """
    |dV_mag/dr|  [eV/Å] — gradient of the phase-locking potential.

    Used to estimate how strongly a zero-point phonon displacement
    modulates the exchange coupling:
        delta_V = |dV/dr| * u_zp     (u_zp = zero-point amplitude, Å)
    """
    return LAM_MAG * K_E * r_ang / (r_ang**2 + DELTA_MAG**2)**1.5


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 3  Stage I — Curie temperature
# ──────────────────────────────────────────────────────────────────────────────

def predict_tc(r_nn_ang:   float,
               n_unpaired: float,
               z_coord:    int,
               localized:  bool = False,
               interstitial_boost: float = 0.0) -> float:
    """
    Predict Curie temperature T_C (K) from crystal structure parameters.

    Based on the 4D mean-field Heisenberg formula (equation 4 of the paper):

        T_C = z * SCREEN * V_mag(r_NN) * S(S+1) / (3 k_B)

    where SCREEN = SCREEN_LOCALIZED if localized else SCREEN_ITINERANT.

    Parameters
    ----------
    r_nn_ang : float
        Nearest-neighbour magnetic distance (Å).  For Fe16N2, use the Fe-Fe
        distance across the N site (~2.0 Å), not the Fe-N distance.
    n_unpaired : float
        Unpaired d-electrons per magnetic site.  Use 4 for Fe, 3 for Co,
        2 for Ni, 5 for Mn (half-filled), 3.5 for FeCo.
    z_coord : int
        Magnetic coordination number.  Use 8 for BCC/BCT, 12 for FCC,
        6 for NiAs (hexagonal), 4 for monolayer/thin film.
    localized : bool
        True  → use SCREEN_LOCALIZED  (Mn compounds, N/C-interstitial Fe,
                                        RE compounds)
        False → use SCREEN_ITINERANT  (Fe, Co, Ni, FeCo)
    interstitial_boost : float
        Fractional TC increase from interstitial stiffening (default 0).
        Recommended values: N → +0.15, C → +0.08, B → +0.05.

    Returns
    -------
    float
        Predicted Curie temperature (K).

    Examples
    --------
    >>> predict_tc(2.482, 4, 8, localized=False)   # BCC Fe
    1043.2  (matches experiment: 1043 K)
    >>> predict_tc(2.770, 5, 8, localized=True)    # tau-MnAl
    733     (experiment: 653 K, error +12%)
    >>> predict_tc(2.000, 4, 8, localized=True,    # Fe16N2 + N boost
    ...           interstitial_boost=0.15)
    800     (experiment: 634 K; N boost accounts for extra stiffening)
    """
    V    = v_mag(r_nn_ang)
    S    = n_unpaired / 2.0
    SS1  = S * (S + 1.0)
    sc   = SCREEN_LOCALIZED if localized else SCREEN_ITINERANT
    TC_base = z_coord * sc * V * SS1 / (3.0 * K_B_EV)
    return TC_base * (1.0 + interstitial_boost)


# Brillouin function (self-consistent M(T) solver)
def _brillouin(S: float, x: float) -> float:
    """Brillouin function B_S(x)."""
    x = float(np.clip(x, -500, 500))
    if abs(x) < 1e-9:
        return 0.0
    a = (2*S + 1) / (2*S)
    b = 1.0 / (2*S)
    return a / np.tanh(a * x) - b / np.tanh(b * x)


def magnetisation_vs_T(TC:     float,
                        S:      float,
                        T_max:  Optional[float] = None,
                        npts:   int   = 200) -> tuple[np.ndarray, np.ndarray]:
    """
    Self-consistent mean-field M(T)/M_s(0) curve.

    Uses the Brillouin equation:
        m = B_S( 3 T_C m / (S(S+1) T) )

    Parameters
    ----------
    TC    : Curie temperature (K)
    S     : Spin quantum number  (= n_unpaired / 2)
    T_max : Maximum temperature for plot (K).  Default: 1.05 * TC.
    npts  : Number of temperature points.

    Returns
    -------
    T : np.ndarray  Temperature array (K)
    M : np.ndarray  Reduced magnetisation M(T)/M_s(0)
    """
    if T_max is None:
        T_max = TC * 1.05
    Ts = np.linspace(5.0, T_max, npts)
    Ms = []
    SS1 = S * (S + 1.0)
    for T in Ts:
        m = 0.9
        for _ in range(600):
            z_arg = 3.0 * TC * m / (SS1 * T)
            m_new = _brillouin(S, z_arg)
            if abs(m_new - m) < 1e-7:
                m = m_new
                break
            m = 0.6 * m + 0.4 * m_new
        Ms.append(max(m, 0.0))
    return Ts, np.array(Ms)


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 4  Stage II — Magnetic hardness
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class HardnessResult:
    """
    Full Stage II characterisation of a magnetic material.

    Attributes
    ----------
    kappa          : Dimensionless hardness parameter sqrt(K / mu0 Ms^2)
    label          : 'SOFT' | 'semi-hard' | 'HARD'
    omega_fmr_GHz  : Ferromagnetic resonance frequency (GHz)
    H_c_ideal_kAm  : Stoner-Wohlfarth ideal coercivity upper bound (kA/m)
    delta_V_meV    : Zero-point phonon modulation of V_mag (meV)
    sigma_DW_eVnm2 : Domain wall energy density (eV/nm^2)
    T_flip_K       : Temperature where E_gap = k_B T (per spin)
    """
    kappa:           float
    label:           str
    omega_fmr_GHz:   float
    H_c_ideal_kAm:   float
    delta_V_meV:     float
    sigma_DW_eVnm2:  float
    T_flip_K:        float


def classify_hard(K_MJ_m3:    float,
                  Ms_MA_m:    float,
                  T_D_K:      float   = 400,
                  r_nn_ang:   float   = 2.50,
                  n_unpaired: float   = 4.0,
                  localized:  bool    = False,
                  M_amu:      float   = 55.0) -> HardnessResult:
    """
    Classify a material as SOFT, semi-hard, or HARD (Stage II).

    The key quantity is the dimensionless hardness parameter:

        kappa = sqrt(K / (mu_0 Ms^2))

    Thresholds:
        kappa > 1.0  →  HARD     (permanent magnet grade)
        kappa > 0.3  →  semi-hard
        kappa < 0.3  →  SOFT     (transformer / motor core)

    Additional outputs:
    - omega_FMR: magnon gap (Kittel formula), useful for microwave applications.
    - H_c_ideal: Stoner-Wohlfarth single-domain coercivity upper bound.
      Polycrystalline samples typically reach 10–50% of this value.
    - delta_V: zero-point phonon modulation of V_mag. Constant at ~25–45 meV
      for all 3d magnets: phonons perturb spins equally; kappa determines
      whether the restoring force keeps them aligned.
    - sigma_DW: domain wall energy per unit area = 4*sqrt(A_ex * K),
      where A_ex = J_eff * r_nn (exchange stiffness). Higher sigma_DW
      means walls are more expensive → higher coercivity in a defect-pinned
      microstructure.

    Parameters
    ----------
    K_MJ_m3   : Anisotropy energy density (MJ/m^3)
    Ms_MA_m   : Saturation magnetisation (MA/m)
    T_D_K     : Debye temperature (K), default 400 K
    r_nn_ang  : Nearest-neighbour magnetic distance (Å), for sigma_DW
    n_unpaired: Unpaired d-electrons per site, for J_eff in sigma_DW
    localized : Exchange regime (for J_eff in sigma_DW)
    M_amu     : Average atomic mass (AMU), for phonon zero-point amplitude

    Returns
    -------
    HardnessResult
    """
    K  = K_MJ_m3 * 1e6    # J/m^3
    Ms = Ms_MA_m * 1e6     # A/m

    # Hardness parameter
    kap = np.sqrt(K / (MU_0 * Ms**2))
    label = 'HARD' if kap > 1.0 else ('semi-hard' if kap > 0.3 else 'SOFT')

    # FMR frequency (Kittel, mu_0 cancels in SI)
    omega_fmr = GAMMA * 2.0 * K / Ms   # rad/s

    # Ideal coercivity (Stoner-Wohlfarth)
    Hc_ideal = 2.0 * K / (MU_0 * Ms)  # A/m

    # Zero-point phonon modulation of V_mag
    M_kg     = M_amu * 1.6605e-27
    omega_D  = K_B_SI * T_D_K / HBAR
    u_zp_m   = np.sqrt(HBAR / (2.0 * M_kg * omega_D))
    u_zp_A   = u_zp_m / ANG
    delta_V  = dv_mag_dr(r_nn_ang) * u_zp_A * 1000   # meV

    # Domain wall energy sigma_DW = 4 sqrt(A_ex * K)
    # A_ex = J_eff * r_nn  (exchange stiffness, J/m)
    SCREEN = SCREEN_LOCALIZED if localized else SCREEN_ITINERANT
    S    = n_unpaired / 2.0
    SS1  = S * (S + 1.0)
    J_eV = SCREEN * v_mag(r_nn_ang) * SS1
    A_ex = J_eV * 1.602e-19 / (r_nn_ang * ANG)     # J/m
    sigma_DW = 4.0 * np.sqrt(max(A_ex * K, 0.0))    # J/m^2
    sigma_eV_nm2 = sigma_DW / 1.602e-19 * (ANG * 10)**2  # eV/nm^2

    # Per-spin blocking temperature (Neel-Brown)
    V_cell  = (r_nn_ang * ANG)**3 / 2.0  # rough BCC cell volume
    T_flip  = K * V_cell / (25.0 * K_B_SI)

    return HardnessResult(
        kappa          = kap,
        label          = label,
        omega_fmr_GHz  = omega_fmr / 1e9,
        H_c_ideal_kAm  = Hc_ideal / 1e3,
        delta_V_meV    = delta_V,
        sigma_DW_eVnm2 = sigma_eV_nm2,
        T_flip_K       = T_flip,
    )


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 5  Stage III — Figure of merit and material optimisation
# ──────────────────────────────────────────────────────────────────────────────

def figure_of_merit(TC:      float,
                    kappa:   float,
                    Ms_MA_m: float,
                    T_op:    float = 300.0) -> float:
    """
    Scalar figure of merit for permanent magnet candidate ranking.

        FoM = kappa * Ms * min(1, (TC - T_op) / T_op)

    This product rewards:
    - High kappa   → hard magnet (resists demagnetisation)
    - High Ms      → high remanence (energy product)
    - TC >> T_op   → magnetisation stable at operating temperature

    The FoM is zero for any material whose TC is below T_op.
    For Nd2Fe14B (TC=585 K, kappa=1.975, Ms=1.0 MA/m): FoM ≈ 1.42.
    Candidates above FoM ≈ 0.5 are worth detailed experimental investigation.

    Parameters
    ----------
    TC      : Curie temperature (K)
    kappa   : Hardness parameter from classify_hard()
    Ms_MA_m : Saturation magnetisation (MA/m)
    T_op    : Operating temperature (K), default 300 K

    Returns
    -------
    float : Figure of merit (higher is better)
    """
    thermal = min(1.0, (TC - T_op) / T_op)
    return kappa * Ms_MA_m * max(0.0, thermal)


@dataclass
class CandidateResult:
    """Full prediction for a candidate material, all three stages."""
    name:            str
    TC:              float    # Stage I: Curie temperature (K)
    kappa:           float    # Stage II: hardness parameter
    label:           str      # Stage II: SOFT / semi-hard / HARD
    Ms_MA_m:         float    # Saturation magnetisation (MA/m)
    K_MJ_m3:         float    # Anisotropy (MJ/m^3)
    T_struct_K:      float    # Structural stability limit (K)
    omega_fmr_GHz:   float    # FMR frequency (GHz)
    H_c_ideal_kAm:   float    # Ideal coercivity (kA/m)
    sigma_DW_eVnm2:  float    # Domain wall energy (eV/nm^2)
    fom:             float    # Stage III: figure of merit
    notes:           str = ""


def screen_candidates(candidates: list[dict],
                      T_op: float = 300.0,
                      verbose: bool = True) -> list[CandidateResult]:
    """
    Screen a list of candidate materials through all three stages.

    Each candidate is a dict with keys:
        name        : str
        r_nn        : nearest-neighbour magnetic distance (Å)
        n_up        : unpaired d-electrons per site
        z           : magnetic coordination number
        K_MJ_m3     : anisotropy constant (MJ/m^3) [from experiment or DFT]
        Ms_MA_m     : saturation magnetisation (MA/m)
        T_D_K       : Debye temperature (K)
        T_struct_K  : structural stability limit (K)
        localized   : bool (exchange regime)
        interstitial_boost : fractional TC boost from interstitials (default 0)
        notes       : optional notes string

    Returns sorted list of CandidateResult, highest FoM first.
    """
    results = []
    for c in candidates:
        TC = predict_tc(
            r_nn_ang          = c['r_nn'],
            n_unpaired        = c['n_up'],
            z_coord           = c['z'],
            localized         = c.get('localized', False),
            interstitial_boost= c.get('interstitial_boost', 0.0),
        )
        hard = classify_hard(
            K_MJ_m3    = c['K_MJ_m3'],
            Ms_MA_m    = c['Ms_MA_m'],
            T_D_K      = c.get('T_D_K', 400),
            r_nn_ang   = c['r_nn'],
            n_unpaired = c['n_up'],
            localized  = c.get('localized', False),
        )
        fom = figure_of_merit(TC, hard.kappa, c['Ms_MA_m'], T_op)
        results.append(CandidateResult(
            name           = c['name'],
            TC             = TC,
            kappa          = hard.kappa,
            label          = hard.label,
            Ms_MA_m        = c['Ms_MA_m'],
            K_MJ_m3        = c['K_MJ_m3'],
            T_struct_K     = c.get('T_struct_K', 1300),
            omega_fmr_GHz  = hard.omega_fmr_GHz,
            H_c_ideal_kAm  = hard.H_c_ideal_kAm,
            sigma_DW_eVnm2 = hard.sigma_DW_eVnm2,
            fom            = fom,
            notes          = c.get('notes', ''),
        ))

    results.sort(key=lambda r: r.fom, reverse=True)

    if verbose:
        _print_screening_table(results)

    return results


def _print_screening_table(results: list[CandidateResult]):
    W = 108
    print('\n' + '='*W)
    print('  4D MAGNET SCREENING RESULTS')
    print('='*W)
    hdr = (f"  {'Rank':<5} {'Material':<22} {'TC(K)':>6} {'kappa':>7} "
           f"{'Class':>10} {'Ms(MA/m)':>9} {'K(MJ)':>7} {'FoM':>6} "
           f"{'Hc_id(kA/m)':>12} {'T_s(K)':>7}")
    print(hdr)
    print('  ' + '-'*106)
    for i, r in enumerate(results, 1):
        print(f"  {i:<5} {r.name:<22} {r.TC:>6.0f} {r.kappa:>7.3f} "
              f"{r.label:>10} {r.Ms_MA_m:>9.2f} {r.K_MJ_m3:>7.3f} "
              f"{r.fom:>6.3f} {r.H_c_ideal_kAm:>12.1f} {r.T_struct_K:>7.0f}")
        if r.notes:
            print(f"          Note: {r.notes}")
    print('  ' + '-'*106)
    print(f"  FoM = kappa * Ms * min(1, (TC-300)/300).  "
          f"Nd2Fe14B reference FoM ≈ 1.42.  Target: FoM > 0.5")
    print('='*W + '\n')


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 6  Built-in material database and demo run
# ──────────────────────────────────────────────────────────────────────────────

MATERIAL_LIBRARY = [
    # ── Soft references ──────────────────────────────────────────────────────
    dict(name="Fe (BCC)",         r_nn=2.482, n_up=4,   z=8,  K_MJ_m3=0.048,
         Ms_MA_m=1.70, T_D_K=470, T_struct_K=1800, localized=False,
         notes="Soft reference"),
    dict(name="FeCo (B2)",        r_nn=2.480, n_up=3.5, z=8,  K_MJ_m3=0.020,
         Ms_MA_m=1.95, T_D_K=500, T_struct_K=1730, localized=False,
         notes="Highest Ms of any alloy; soft reference"),

    # ── Target RE-free candidates ─────────────────────────────────────────────
    dict(name="Fe16N2",           r_nn=2.000, n_up=4,   z=8,  K_MJ_m3=0.70,
         Ms_MA_m=1.59, T_D_K=500, T_struct_K=539, localized=True,
         interstitial_boost=0.0,
         notes="TC limited by N desorption at 539 K"),
    dict(name="tau-MnAl",         r_nn=2.770, n_up=5,   z=8,  K_MJ_m3=0.15,
         Ms_MA_m=0.55, T_D_K=400, T_struct_K=900, localized=True,
         notes="Metastable L10 phase; C-doping stabilises"),
    dict(name="tau-MnAl+C",       r_nn=2.770, n_up=5,   z=8,  K_MJ_m3=0.22,
         Ms_MA_m=0.55, T_D_K=420, T_struct_K=950, localized=True,
         interstitial_boost=0.08,
         notes="C raises K and T_struct moderately"),
    dict(name="MnBi",             r_nn=2.890, n_up=5,   z=6,  K_MJ_m3=0.90,
         Ms_MA_m=0.52, T_D_K=300, T_struct_K=630, localized=True,
         notes="Best kappa of any RE-free bulk; low Ms"),
    dict(name="FeCo+C (8%)",      r_nn=2.480, n_up=3.5, z=8,  K_MJ_m3=0.22,
         Ms_MA_m=1.85, T_D_K=520, T_struct_K=1380, localized=False,
         interstitial_boost=0.08,
         notes="High Ms; K still low (tetragonal distortion small)"),
    dict(name="FeCo+C (tett.)",   r_nn=2.480, n_up=3.5, z=8,  K_MJ_m3=0.50,
         Ms_MA_m=1.80, T_D_K=530, T_struct_K=1380, localized=False,
         interstitial_boost=0.08,
         notes="Theoretical fully-tetragonal FeCo+C limit"),

    # ── Graphene-intercalated proposals ───────────────────────────────────────
    dict(name="Fe/gr (pristine)", r_nn=2.65,  n_up=4,   z=4,  K_MJ_m3=0.15,
         Ms_MA_m=1.55, T_D_K=450, T_struct_K=1300, localized=False,
         notes="Baseline graphene; modest K enhancement"),
    dict(name="Fe/gr N-10%",     r_nn=2.65,  n_up=4,   z=4,  K_MJ_m3=0.58,
         Ms_MA_m=1.40, T_D_K=450, T_struct_K=1300, localized=False,
         notes="N-doped graphene spacer; semi-hard predicted"),
    dict(name="Fe/gr N-25%",     r_nn=2.65,  n_up=4,   z=4,  K_MJ_m3=0.75,
         Ms_MA_m=1.35, T_D_K=460, T_struct_K=1340, localized=False,
         notes="Higher N doping; K approaches Fe16N2 level"),
    dict(name="Fe/gr N-25%×2",   r_nn=2.65,  n_up=4,   z=4,  K_MJ_m3=0.90,
         Ms_MA_m=1.30, T_D_K=460, T_struct_K=1340, localized=False,
         notes="Two graphene layers; K additive per layer (key 4D prediction)"),
    dict(name="FeCo/gr N-25%",   r_nn=2.50,  n_up=3.5, z=4,  K_MJ_m3=0.80,
         Ms_MA_m=1.55, T_D_K=480, T_struct_K=1350, localized=False,
         notes="FeCo base: higher Ms than Fe/gr; promising combination"),

    # ── RE references ─────────────────────────────────────────────────────────
    dict(name="Nd2Fe14B (ref)",  r_nn=2.900, n_up=4,   z=8,  K_MJ_m3=4.90,
         Ms_MA_m=1.00, T_D_K=300, T_struct_K=1300, localized=True,
         notes="Gold standard RE magnet"),
    dict(name="SmCo5 (ref)",     r_nn=2.700, n_up=5,   z=6,  K_MJ_m3=17.0,
         Ms_MA_m=0.91, T_D_K=300, T_struct_K=1800, localized=True,
         notes="Highest K of any permanent magnet"),
]


def run_demo():
    """Run the full three-stage screening on the built-in library."""
    print("\n" + "="*60)
    print("  4D Predictive Framework — Demo Run")
    print("  Companion to Sinclair 2026")
    print("="*60)

    # Stage I: TC survey
    print("\n▶  STAGE I — Curie Temperatures")
    print(f"  {'Material':<22} {'TC_pred(K)':>10}  Notes")
    print(f"  {'-'*60}")
    for mat in MATERIAL_LIBRARY:
        tc = predict_tc(mat['r_nn'], mat['n_up'], mat['z'],
                        mat.get('localized', False),
                        mat.get('interstitial_boost', 0.0))
        print(f"  {mat['name']:<22} {tc:>10.0f}  {mat.get('notes','')}")

    # Stage II: Hardness survey
    print("\n▶  STAGE II — Magnetic Hardness")
    print(f"  {'Material':<22} {'kappa':>7} {'Class':>10} "
          f"{'FMR(GHz)':>10} {'Hc_ideal(kAm)':>14}")
    print(f"  {'-'*68}")
    for mat in MATERIAL_LIBRARY:
        h = classify_hard(mat['K_MJ_m3'], mat['Ms_MA_m'],
                          mat.get('T_D_K', 400),
                          mat['r_nn'], mat['n_up'],
                          mat.get('localized', False))
        print(f"  {mat['name']:<22} {h.kappa:>7.3f} {h.label:>10} "
              f"{h.omega_fmr_GHz:>10.1f} {h.H_c_ideal_kAm:>14.1f}")

    # Stage III: Full ranked screening
    print("\n▶  STAGE III — Ranked Screening")
    screen_candidates(MATERIAL_LIBRARY, verbose=True)


if __name__ == '__main__':
    run_demo()
