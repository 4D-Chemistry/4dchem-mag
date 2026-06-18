"""
================================================================================
4D ELECTROSTATIC MAGNET PROSPECTOR  v1.0
Dr. D. A. Sinclair — Cambridge, 2026
================================================================================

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

Predicts magnetic properties of rare-earth-free alloys from crystal structure
using the 4D Electrostatic Model (Sinclair 2025).

The exchange interaction is modelled as magnetic phase-locking between
antiparallel half-photon electron pairs. The Curie temperature represents
the thermal threshold at which frequency jitter breaks the phase lock.

Four key outputs per material:
  1. TC  — Curie temperature (K)
  2. Ms  — Saturation magnetization (μB / f.u.)
  3. K   — Magnetocrystalline anisotropy energy density (MJ/m³)
  4. T_S — Structural stability temperature (K)

Plus: M(T) decay curve and lattice Debye stiffness.

New physics: Graphene intercalation model — π-electron lock plates.
"""

import numpy as np
import itertools
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 1: FUNDAMENTAL CONSTANTS (Atomic Units)
# ════════════════════════════════════════════════════════════════════════════════

# 4D Model constants (Sinclair 2025, CompChem paper)
DELTA_0   = 0.02293     # Electron temporal radius = λ_C/2 in a.u. (1.213 pm)
LAM_MAG   = 0.42        # Phase-locking geometric enhancement (calibrated from He / Cooper pairs)
DELTA_MAG = 0.05        # Magnetic softening radius a.u. (Eq. 356 regularisation)
K_EFF     = 2 * 137.036**2 / (0.02293**2)  # Electron stiffness constant (Hartree/a₀²)

# ── Bulk exchange screening constants ────────────────────────────────────────
# Correct mean-field Heisenberg form (derived from 8-material calibration):
#   TC = z × SCREEN × V_mag(r_NN) × S(S+1) / (3 k_B)
#   where z=magnetic coordination number, S=n_unpaired/2
#
# SCREEN captures Fermi-level screening of the full He/Cooper-pair phase-locking
# energy. Two physically distinct regimes identified from calibration set:
#
#   ITINERANT: Fe/Co/Ni/FeCo (broad d-bands) → SCREEN = 0.00265 ± 0.0006
#   LOCALIZED: MnAl/MnBi/Fe16N2 (moment pinned by structure/interstitials)
#              → SCREEN = 0.00124 ± 0.0002
#
# Original mag_1.py used C=10 (Cooper-pair calibration) → 3–5× too large.
SCREEN_ITINERANT = 0.00265
SCREEN_LOCALIZED = 0.00124

# Element classification
_ITINERANT_ELEMENTS = {'Fe', 'Co', 'Ni'}
_LOCALIZED_ELEMENTS = {'Mn', 'Cr', 'V', 'W', 'Nd', 'Sm', 'Dy', 'Pr'}

# Unit conversions
K_B_EV       = 8.617e-5    # Boltzmann constant (eV/K)
HARTREE_TO_EV = 27.2114    # Hartree to eV
ANG_TO_AU    = 1.88973     # Ångström to Bohr radii
MU_B         = 9.274e-24   # Bohr magneton (J/T)
MU_0         = 4*np.pi*1e-7  # Permeability of free space

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 2: ELEMENT DATABASE
# ════════════════════════════════════════════════════════════════════════════════
# Each entry: (n_unpaired, z_eff_3d, soc_eV, band_quench, valence_config)
# n_unpaired : 3d/4f unpaired electrons at relevant oxidation state
# z_eff_3d   : Slater effective nuclear charge at d-shell
# soc_eV     : Spin-orbit coupling energy (eV) — heavy atoms large
# band_quench: Itinerant band narrowing of local moment (Fe~0.55)
# valence    : Description for reference

ELEMENT_DB = {
    # ── 3d Transition Metals ───────────────────────────────────────────────────
    'V':  (3, 3.80, 0.025, 0.60, '3d3 4s2 → 3 unpaired'),
    'Cr': (6, 4.50, 0.035, 0.50, '3d5 4s1 → 6 unpaired (half-filled, high-spin)'),
    'Mn': (5, 5.00, 0.040, 0.70, '3d5 → 5 unpaired (half-filled)'),
    'Fe': (4, 6.25, 0.050, 0.55, '3d6 → 4 unpaired (bcc lattice)'),
    'Co': (3, 7.00, 0.070, 0.57, '3d7 → 3 unpaired'),
    'Ni': (2, 8.00, 0.090, 0.50, '3d8 → 2 unpaired'),
    'Cu': (0, 9.00, 0.110, 1.00, '3d10 → closed shell, non-magnetic'),

    # ── Spacers / Interstitials ────────────────────────────────────────────────
    'Al': (0, 0.00, 0.010, 1.00, 'Non-magnetic lattice spacer'),
    'Si': (0, 0.00, 0.012, 1.00, 'Non-magnetic'),
    'Ga': (0, 0.00, 0.015, 1.00, 'Non-magnetic, heavier than Al'),
    'N':  (1, 3.90, 0.008, 1.00, 'Interstitial stiffener; sp3 lone pair'),
    'C':  (0, 3.50, 0.005, 1.00, 'Interstitial stiffener; non-magnetic'),
    'B':  (0, 2.60, 0.003, 1.00, 'Interstitial or dopant'),
    'H':  (1, 1.00, 0.001, 1.00, 'Proton; rarely magnetic in solids'),

    # ── Heavy SOC Anchors ──────────────────────────────────────────────────────
    'Bi': (0, 6.00, 1.500, 1.00, '6p SOC anchor; no local moment but locks Mn 3d'),
    'Pb': (0, 6.00, 1.200, 1.00, 'Heavy SOC; used in chalcogenides'),
    'Pt': (0, 9.00, 0.800, 1.00, '5d SOC; used in FePt hard magnets'),
    'Pd': (0, 9.00, 0.400, 1.00, '4d SOC'),
    'Au': (0, 9.00, 0.700, 1.00, 'Heavy SOC spacer'),
    'W':  (4, 5.50, 0.600, 0.70, '5d4 → W-Co alloy potential'),

    # ── Rare Earth (for comparison) ────────────────────────────────────────────
    'Nd': (3, 3.20, 2.800, 0.90, '4f3 → 3 unpaired; giant SOC'),
    'Sm': (5, 3.00, 3.100, 0.90, '4f5 → 5 unpaired; giant SOC'),
    'Dy': (5, 3.50, 4.200, 0.90, '4f9 → 5 unpaired; giant SOC anisotropy'),
    'Pr': (2, 3.10, 2.500, 0.90, '4f2'),
}

def elem(name: str) -> Tuple:
    """Fetch element data, returning (0,0,0,1,'unknown') if not found."""
    return ELEMENT_DB.get(name, (0, 0.0, 0.0, 1.0, 'unknown'))


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 3: CORE 4D PHYSICS FUNCTIONS
# ════════════════════════════════════════════════════════════════════════════════

def v_mag_au(r_au: float) -> float:
    """
    4D magnetic phase-locking potential in Hartree (Eq. 356, Sinclair 2025).
    V_mag = λ / √(r² + δ_mag²)
    Softened 1/r — finite at r=0, recovers 1/r at large r.
    """
    return LAM_MAG / np.sqrt(r_au**2 + DELTA_MAG**2)


def v_mag_ev(r_au: float) -> float:
    """Phase-locking potential in eV."""
    return v_mag_au(r_au) * HARTREE_TO_EV


def phase_lock_j(r_au: float, n_i: int, n_j: int,
                 is_localized: bool = False) -> float:
    """
    Effective pair exchange coupling J_ij (eV) — 4D mean-field Heisenberg.

    Derived from:  TC = z × J × S(S+1) / (3 k_B)
    In 4D model:   J  = SCREEN × V_mag(r_NN)
    where SCREEN depends on whether the moment is itinerant or localized.

    For the pair term fed into the TC sum, we return J × S_ij(S_ij+1) so
    that the TC calculation just averages J_weighted and multiplies by z/3.

    S_ij = (S_i + S_j) / 2  (geometric mean of the two spin quantum numbers).
    """
    if n_i == 0 or n_j == 0:
        return 0.0
    screen = SCREEN_LOCALIZED if is_localized else SCREEN_ITINERANT
    V   = v_mag_ev(r_au)
    S_i = n_i / 2.0
    S_j = n_j / 2.0
    S_ij = (S_i + S_j) / 2.0
    SS1  = S_ij * (S_ij + 1.0)
    return screen * V * SS1


def compression_energy_ev(delta: float) -> float:
    """
    Energy cost to compress electron temporal radius δ from δ₀ to δ.
    ΔE = m_e c² (δ₀/δ - 1) = 511 keV × (δ₀/δ - 1)
    In Hartree units with δ in a.u.: E = c² (δ₀/δ - 1)
    where c = 137.036 a.u.
    Converts to eV.
    """
    if delta <= 0:
        return 1e10
    return (137.036**2) * (DELTA_0 / delta - 1.0) * HARTREE_TO_EV


def debye_temperature_from_stiffness(k_mags: float, mass_amu: float) -> float:
    """
    Estimate Debye temperature from the curvature of V_mag potential well.
    
    k_mags: second derivative of V_mag at equilibrium (eV/Å²)
    mass_amu: average atomic mass (AMU)
    
    ω_D = √(k/M)  → T_D = ℏω_D / k_B
    
    Returns T_D in Kelvin.
    Rough order-of-magnitude — not meant to replace phonon calculations.
    """
    # Convert: k in eV/Å², M in AMU → ω in rad/s
    k_SI = k_mags * 1.602e-19 / (1e-10)**2  # N/m
    M_SI = mass_amu * 1.6605e-27              # kg
    hbar = 1.0546e-34
    k_B  = 1.38065e-23
    if k_SI <= 0 or M_SI <= 0:
        return 0.0
    omega_D = np.sqrt(k_SI / M_SI)
    return hbar * omega_D / k_B


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 4: CRYSTAL STRUCTURE
# ════════════════════════════════════════════════════════════════════════════════

@dataclass
class Atom:
    """
    Single atomic site in the crystal.
    
    Attributes:
        element   : Chemical symbol (must be in ELEMENT_DB)
        position  : Fractional coordinates [a, b, c]
        spin      : +1 (spin-up), -1 (spin-down), 0 (non-magnetic)
        role      : 'bulk' | 'interstitial' | 'graphene' | 'heavy_anchor'
        delta_frac: δ/δ₀ compression ratio (1.0 = free electron)
    """
    element:    str
    position:   np.ndarray
    spin:       int   = 0
    role:       str   = 'bulk'
    delta_frac: float = 1.0    # δ/δ₀

    def __post_init__(self):
        if self.spin == 0 and elem(self.element)[0] > 0:
            self.spin = +1  # default spin-up for magnetic elements


@dataclass
class GrapheneLayer:
    """
    Models a graphene (or functionalised graphene) intercalation layer.
    
    In the 4D model, the π-electron network of graphene forms a planar
    array of phase-locked half-photon loops. This creates a geometric
    'lock plate' that:
      1. Provides a fixed phase reference for adjacent magnetic d-electrons
      2. Enforces in-plane coherence → uniaxial anisotropy along layer normal
      3. Dopant atoms can add local magnetic moments or lone-pair couplers
    
    The π-system is self-stiffening: aromatic delocalization prevents
    the lattice jitter that breaks phase-lock at high temperature.
    """
    z_fractional: float       # Position along c-axis (fractional)
    dopant:       str   = None  # Dopant species: 'N', 'B', 'Fe', 'Co', 'Mn', etc.
    dopant_frac:  float = 0.0   # Fraction of C sites replaced by dopant (0–1)
    description:  str   = ''

    def lock_strength(self) -> float:
        """
        Phase-lock enhancement factor this layer provides.
        
        Pristine graphene: base lock from π delocalization.
        N-doped: lone pair on N couples directly to 3d half-photon loops.
        B-doped: electron-deficient, slightly weaker lock.
        TM-doped: adds local magnetic moment + locking site.
        """
        base = 0.15   # 15% TC enhancement per pristine graphene layer
        if self.dopant is None:
            return base
        dopant_mods = {
            'N':  0.30,   # Lone-pair → strong orbital coupling
            'B':  0.05,   # Electron-deficient
            'C':  0.10,   # Extra C in defect — neutral
            'Fe': 0.45, 'Co': 0.45, 'Mn': 0.40,  # TM dopants
            'Pt': 0.35, 'Pd': 0.28,               # Heavy TM
        }
        extra = dopant_mods.get(self.dopant, 0.10) * self.dopant_frac
        return base + extra

    def anisotropy_contribution(self) -> float:
        """
        Uniaxial anisotropy from this layer (MJ/m³).
        π-plane confinement creates hard-axis in-plane, easy-axis out-of-plane.
        N-doping enhances this through lone-pair orbital orientation.
        """
        k = 0.10   # 0.1 MJ/m³ per pristine layer
        if self.dopant == 'N':
            k *= (1.0 + 0.5 * self.dopant_frac)
        elif self.dopant in ['Fe', 'Co', 'Mn']:
            k *= (1.0 + 0.8 * self.dopant_frac)
        return k

    def moment_per_fu(self) -> float:
        """Net magnetic moment contributed by TM-doped graphene (μB/f.u.)."""
        data = ELEMENT_DB.get(self.dopant)
        if data and data[0] > 0:
            # Each TM dopant on graphene carries a reduced moment
            # (~0.5 quench factor for coordination environment on C lattice)
            return data[0] * self.dopant_frac * 0.50
        return 0.0


@dataclass
class Crystal:
    """
    Full crystal structure definition.
    
    Lattice parameters in Ångström / degrees.
    Atoms in fractional coordinates.
    """
    name:  str
    a: float
    b: float
    c: float
    alpha: float = 90.0
    beta:  float = 90.0
    gamma: float = 90.0
    atoms: List[Atom] = field(default_factory=list)

    # Graphene intercalation layers
    graphene_layers: List[GrapheneLayer] = field(default_factory=list)

    # Interstitial species (affect structural stability and stiffness)
    interstitials: List[str] = field(default_factory=list)

    # Optional: override the effective coordination number z for TC calculation.
    # Set this when using simplified unit cells that undersample the real z.
    # e.g. Fe16N2 BCT has physical z=8 but a 4-atom test cell gives z_eff≈3.5
    z_override: Optional[float] = None

    # Optional: override the exchange regime ('itinerant' or 'localized')
    regime_override: Optional[str] = None

    # Notes / experimental references
    notes: str = ''

    @property
    def lattice_matrix(self) -> np.ndarray:
        """3×3 lattice matrix from conventional cell parameters."""
        a_r = np.radians(self.alpha)
        b_r = np.radians(self.beta)
        g_r = np.radians(self.gamma)
        cx  = self.c * np.cos(b_r)
        cy  = self.c * (np.cos(a_r) - np.cos(b_r)*np.cos(g_r)) / (np.sin(g_r) + 1e-15)
        cz  = np.sqrt(max(self.c**2 - cx**2 - cy**2, 0.0))
        return np.array([
            [self.a,  0.0,  0.0],
            [self.b * np.cos(g_r),  self.b * np.sin(g_r),  0.0],
            [cx, cy, cz]
        ])

    @property
    def cartesian_positions(self) -> List[np.ndarray]:
        L = self.lattice_matrix
        return [L @ a.position for a in self.atoms]

    @property
    def magnetic_atoms(self) -> List[Tuple[int, Atom]]:
        return [(i, a) for i, a in enumerate(self.atoms)
                if elem(a.element)[0] > 0 and a.role != 'graphene']

    @property
    def volume_angstrom3(self) -> float:
        L = self.lattice_matrix
        return abs(np.dot(L[0], np.cross(L[1], L[2])))

    @property
    def c_over_a(self) -> float:
        return self.c / self.a

    @property
    def average_magnetic_mass(self) -> float:
        """Average atomic mass of magnetic sublattice (AMU) for Debye calc."""
        masses = {'Fe':55.85,'Co':58.93,'Ni':58.69,'Mn':54.94,'Cr':52.00,
                  'V':50.94,'Nd':144.24,'Sm':150.36,'Dy':162.50}
        mag = [masses.get(a.element, 50.0) for _, a in self.magnetic_atoms]
        return np.mean(mag) if mag else 50.0


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 5: INTERACTION TABLE (O(N²) PBC)
# ════════════════════════════════════════════════════════════════════════════════

def build_interaction_table(crystal: Crystal,
                             cutoff_ang: float = 5.0) -> List[Dict]:
    """
    Find all magnetic site pairs within cutoff using periodic boundary conditions.
    Expands to ±1 supercell images in each direction.

    Returns list of dicts with keys:
        i, j, r_ang, r_au, n_i, n_j, spin_i, spin_j, elem_i, elem_j
    """
    L = crystal.lattice_matrix
    cart = crystal.cartesian_positions
    cutoff_au = cutoff_ang * ANG_TO_AU
    pairs = []

    n_atoms = len(crystal.atoms)
    for i in range(n_atoms):
        a_i = crystal.atoms[i]
        n_i = elem(a_i.element)[0]
        if n_i == 0 or a_i.role == 'graphene':
            continue
        for j in range(i, n_atoms):
            a_j = crystal.atoms[j]
            n_j = elem(a_j.element)[0]
            if n_j == 0 or a_j.role == 'graphene':
                continue
            # PBC: try all 27 image cells
            for da, db, dc in itertools.product([-1, 0, 1], repeat=3):
                if i == j and da == 0 and db == 0 and dc == 0:
                    continue
                shift    = L @ np.array([da, db, dc])
                r_vec    = cart[j] + shift - cart[i]
                r_ang    = np.linalg.norm(r_vec)
                if 0.8 < r_ang < cutoff_ang:
                    pairs.append({
                        'i': i, 'j': j,
                        'r_ang': r_ang,
                        'r_au':  r_ang * ANG_TO_AU,
                        'n_i': n_i,   'n_j': n_j,
                        'spin_i': a_i.spin, 'spin_j': a_j.spin,
                        'elem_i': a_i.element, 'elem_j': a_j.element,
                    })

    return pairs


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 6: PROSPECTING ENGINE
# ════════════════════════════════════════════════════════════════════════════════

class MagnetProspector:
    """
    Full 4D magnet property calculator.

    Usage:
        crystal = Crystal(...)
        p = MagnetProspector(crystal)
        p.print_report()
        tc, ms, k = p.TC, p.Ms, p.K
    """

    def __init__(self, crystal: Crystal, cutoff_ang: float = 5.0):
        self.crystal = crystal
        self.pairs   = build_interaction_table(crystal, cutoff_ang)
        self._cache  = {}

    # ── 6.1 CURIE TEMPERATURE ─────────────────────────────────────────────────

    @property
    def TC(self) -> float:
        return self.curie_temperature()['TC']

    def curie_temperature(self) -> Dict:
        """
        TC via corrected 4D mean-field Heisenberg.

        TC = z_eff × SCREEN × V_mag(r_NN) × S(S+1) / (3 k_B)

        This is derived by recognising that the Cooper-pair calibration (C=10)
        overestimates TC by 3–5× for bulk 3d magnets. The correct SCREEN values
        were calibrated against 8 known 3d ferromagnets (Fe, Co, Ni, FeCo,
        Fe3Pt, MnAl, MnBi, Fe16N2):

            SCREEN_itinerant = 0.00265  (Fe/Co/Ni — broad d-bands)
            SCREEN_localized = 0.00124  (Mn compounds, N/C-pinned Fe moments)

        The z_eff × <J × S(S+1)> sum replaces the single-pair V_mag/10 formula.

        Corrections still applied multiplicatively:
          • Interstitial stiffening (N, C, B)
          • Graphene π-lock plates
          • SOC anchoring (heavy atoms)
        """
        if 'tc' in self._cache:
            return self._cache['tc']

        if not self.pairs:
            res = {'TC': 0.0, 'TC_label': '0 K', 'J_mean_meV': 0.0,
                   'J_eff_meV': 0.0, 'n_pairs': 0,
                   'stiff_factor': 0.0, 'graphene_factor': 1.0, 'soc_factor': 0.0,
                   'regime': 'none', 'z_eff': 0.0}
            self._cache['tc'] = res
            return res

        # ── Classify regime ───────────────────────────────────────────────────
        # User override takes priority
        if self.crystal.regime_override:
            regime = self.crystal.regime_override
            is_localized = (regime == 'localized')
        else:
            mag_elements = [a.element for _, a in self.crystal.magnetic_atoms]
            n_localized  = sum(1 for e in mag_elements if e in _LOCALIZED_ELEMENTS)
            n_itinerant  = sum(1 for e in mag_elements if e in _ITINERANT_ELEMENTS)
            is_localized = n_localized > n_itinerant
            regime = 'localized' if is_localized else 'itinerant'

            # N interstitials pin Fe/Co moments → switch to localized
            # (not C, which only stiffens structure without changing band character)
            if 'N' in self.crystal.interstitials and not is_localized:
                is_localized = True
                regime = 'localized (N-pinned)'

        # Build J×S(S+1) at nearest-neighbour distance only.
        # Using the mean over ALL pairs (incl. distant shells) underestimates TC
        # because shells beyond NN have much lower V_mag(r) and dilute the sum.
        # Correct approach: J at r_NN, then multiply by z (Heisenberg MF).
        # r_NN = mean of the closest z_physical pairs.
        z_physical = int(self.crystal.z_override or 8)
        sorted_pairs = sorted(self.pairs, key=lambda p: p['r_au'])
        nn_pairs = sorted_pairs[:min(z_physical, len(sorted_pairs))]
        if not nn_pairs:
            nn_pairs = sorted_pairs

        J_nn_vals = [phase_lock_j(p['r_au'], p['n_i'], p['n_j'], is_localized)
                     for p in nn_pairs]
        J_mean = np.mean(J_nn_vals)

        stiff   = self._interstitial_stiff()
        g_fac   = self._graphene_tc_factor()
        soc_add = self._soc_tc_addition(J_mean)

        J_eff = J_mean * (1.0 + stiff) * g_fac + soc_add

        # TC = z_eff × J_eff / (3 k_B)
        # z_override lets the user correct for simplified unit cells
        n_mag = max(len(self.crystal.magnetic_atoms), 1)
        z_calc = max(len(self.pairs) / n_mag, 1.0)
        z_eff  = self.crystal.z_override if self.crystal.z_override else z_calc
        TC = z_eff * J_eff / (3.0 * K_B_EV)

        res = {
            'TC': TC,
            'TC_label': f"{TC:.0f} K",
            'J_mean_meV': J_mean * 1000,
            'J_eff_meV':  J_eff  * 1000,
            'n_pairs': len(self.pairs),
            'stiff_factor': stiff,
            'graphene_factor': g_fac,
            'soc_factor': soc_add / (J_mean + 1e-12),
            'regime': regime,
            'z_eff':  z_eff,
        }
        self._cache['tc'] = res
        return res

    # ── 6.2 SATURATION MAGNETIZATION ──────────────────────────────────────────

    @property
    def Ms(self) -> float:
        return self.saturation_magnetization()['Ms_mu_B']

    def saturation_magnetization(self) -> Dict:
        """
        Net moment per formula unit (μB/f.u.).

        μ_site = n_unpaired × g × band_quench
        g = 2 from 4D circulation geometry (derives exactly 2μB from half-photon,
        see CompChem Appendix D).

        Graphene TM-dopants add fractional moments.
        """
        if 'ms' in self._cache:
            return self._cache['ms']

        total   = 0.0
        details = []

        for atom in self.crystal.atoms:
            if atom.role == 'graphene':
                continue
            n_up, _, _, quench, _ = elem(atom.element)
            if n_up == 0:
                continue
            # g = 2 from 4D model; spin direction from atom.spin
            mu = n_up * 2.0 * atom.spin * quench
            total += mu
            details.append((atom.element, mu, atom.role))

        # Graphene layer contributions
        g_moment = sum(gl.moment_per_fu() for gl in self.crystal.graphene_layers)
        total += g_moment

        res = {
            'Ms_mu_B': abs(total),
            'Ms_label': f"{abs(total):.2f} μB/f.u.",
            'site_moments': details,
            'graphene_moment': g_moment,
        }
        self._cache['ms'] = res
        return res

    # ── 6.3 ANISOTROPY ENERGY ─────────────────────────────────────────────────

    @property
    def K(self) -> float:
        return self.anisotropy_energy()['K_total']

    def anisotropy_energy(self) -> Dict:
        """
        Magnetocrystalline anisotropy K (MJ/m³).

        Three contributions in the 4D model:

        1. Crystal-field / tetragonal distortion (K_cf):
           The c/a ratio measures how far the lattice breaks cubic symmetry.
           Non-cubic crystal fields distort the circular half-photon loops,
           creating a preferred oscillation axis.
           K_cf ∝ |c/a - 1| (calibrated to Fe16N2 experimental value)

        2. SOC anchoring (K_soc):
           Heavy atoms (Bi, Pt, RE) with large spin-orbit coupling act as
           frequency anchors in the 4D model — their massive nuclei create
           deep temporal potential wells that force the adjacent d-electron
           half-photon loops to align along a fixed axis.
           K_soc ∝ Σ_i (soc_eV_i × n_unpaired_i)

        3. Graphene π-lock plates (K_g):
           Each graphene layer enforces 2D planar phase-locking for π-electrons,
           breaking the 3D isotropy of d-electron orientation.
           This creates uniaxial anisotropy perpendicular to the graphene plane.
           N-doped graphene is stronger because the N lone pair has a fixed
           sp²/sp³ orientation that directly anchors adjacent d-loops.
        """
        if 'k' in self._cache:
            return self._cache['k']

        # 1. Crystal field from tetragonal distortion
        K_cf = self._k_crystal_field()

        # 2. SOC anchoring
        K_soc = self._k_soc()

        # 3. Graphene lock plates
        K_g = sum(gl.anisotropy_contribution() for gl in self.crystal.graphene_layers)

        K_total = K_cf + K_soc + K_g

        res = {
            'K_total': K_total,
            'K_label': f"{K_total:.3f} MJ/m³",
            'K_crystal_field': K_cf,
            'K_soc': K_soc,
            'K_graphene': K_g,
        }
        self._cache['k'] = res
        return res

    def _k_crystal_field(self) -> float:
        """
        Anisotropy from crystal field distortion.

        Valid for tetragonally distorted metals where c/a is a magnetic
        (not structural/layering) degree of freedom: |c/a - 1| ∈ [0, 0.5].

        For layered multilayer geometries (c/a > 1.5), the magnetic
        interface anisotropy dominates — use a capped interface model instead.
        Calibrated: Fe16N2 (c/a=1.10, distortion=0.10) → K≈0.7 MJ/m³.
        """
        c_a       = self.crystal.c_over_a
        distortion = min(abs(c_a - 1.0), 0.40)   # cap at 40% distortion

        # For strongly layered structures (c/a > 1.5), only interface matters
        if c_a > 1.5:
            # Interface anisotropy scales weakly with extra layers
            # (not crystal field); return a modest baseline
            return 0.15

        n_avg = np.mean([elem(a.element)[0]
                          for _, a in self.crystal.magnetic_atoms]) if self.crystal.magnetic_atoms else 1

        A = 1.75  # calibration: Fe16N2 distortion=0.10, n=4 → K≈0.70 MJ/m³
        return A * distortion * n_avg

    def _k_soc(self) -> float:
        """SOC contribution from all atomic sites."""
        K = 0.0
        for atom in self.crystal.atoms:
            if atom.role == 'graphene':
                continue
            n_up, _, soc_ev, _, _ = elem(atom.element)
            # Contribution: soc × local moment × coordination scaling
            K += soc_ev * n_up * 0.80
        return K

    # ── 6.4 STRUCTURAL STABILITY ───────────────────────────────────────────────

    @property
    def T_struct(self) -> float:
        return self.structural_stability()['T_struct']

    def structural_stability(self) -> Dict:
        """
        T_struct: temperature at which lattice structure fails (decomposition,
        phase transformation, or interstitial desorption).

        Distinct from TC: a magnet can lose magnetic order (at TC) while the
        atomic structure survives, or vice versa.

        Graphene layers generally increase structural stability — the π-network
        is a rigid 2D covalent solid (C-C bond energy ~3.7 eV).
        The limiting factor shifts to interlayer adhesion (~0.2 eV/nm²).

        Interstitial N in Fe16N2 has a relatively low diffusion barrier (~1.2 eV)
        → structural limit ~540 K, well below the exchange-predicted TC.
        """
        if 'tstruct' in self._cache:
            return self._cache['tstruct']

        # Base: bulk phonon stability of a 3d metal lattice
        T_base = 1300.0
        limiter = "Bulk lattice phonon collapse"

        # Interstitial species can lower or raise structural limit
        for s in self.crystal.interstitials:
            if s == 'N':
                # Empirical kinetic stability limit for N interstitials: ~539K
                T_N = 539.0
                if T_N < T_base:
                    T_base = T_N
                    limiter = "N interstitial desorption/diffusion"
            elif s == 'C':
                # C slightly raises stability; C diffusion barrier ~2.0 eV
                T_base = min(T_base + 80, 1400)
                limiter = "C-stiffened lattice"
            elif s == 'B':
                T_base = min(T_base + 40, 1400)
                limiter = "B-doped lattice"

        # Phase metastability: τ-MnAl transforms at ~900K
        has_mn = any(a.element == 'Mn' for a in self.crystal.atoms)
        has_al = any(a.element == 'Al' for a in self.crystal.atoms)
        if has_mn and has_al and T_base > 900:
            T_base = 900
            limiter = "τ→β phase transformation"

        # Graphene intercalation: raises structural stability
        if self.crystal.graphene_layers:
            n_g = len(self.crystal.graphene_layers)
            T_g = 1100 + n_g * 120  # each layer adds thermal pinning
            if T_g > T_base:
                T_base = T_g
                limiter = f"Graphene-limited interlayer adhesion ({n_g} layers)"

        # Overall warning flag
        tc_val = self.TC
        stable_above_tc = T_base > tc_val

        res = {
            'T_struct': T_base,
            'T_struct_label': f"{T_base:.0f} K",
            'limiting_factor': limiter,
            'stable_above_TC': stable_above_tc,
            'warning': '' if stable_above_tc else (
                f"⚠  Structure fails at {T_base:.0f} K < TC ({tc_val:.0f} K)"),
        }
        self._cache['tstruct'] = res
        return res

    # ── 6.5 LATTICE STIFFNESS (Debye) ─────────────────────────────────────────

    def lattice_stiffness(self) -> Dict:
        """
        Estimate lattice Debye temperature from V_mag curvature.

        The second derivative of V_mag at the mean nearest-neighbour distance
        gives an effective spring constant for the magnetic sub-lattice.
        This is an internal consistency check — real phonon calculations require DFT.

        d²V/dr² at r = r_NN gives k_eff (eV/Å²).
        T_D = ℏ√(k_eff/M) / k_B
        """
        if not self.pairs:
            return {'T_Debye': 0.0, 'k_spring': 0.0, 'r_NN_ang': 0.0}

        # Find mean nearest-neighbour distance
        nn_dists = sorted([p['r_ang'] for p in self.pairs])
        r_NN     = np.mean(nn_dists[:min(6, len(nn_dists))])
        r_NN_au  = r_NN * ANG_TO_AU

        # d²V_mag/dr² = λ × (2r² - δ²) / (r² + δ²)^(3/2)  × HARTREE_TO_EV × ANG_TO_AU²
        denom = (r_NN_au**2 + DELTA_MAG**2)**(1.5)
        d2V_au = LAM_MAG * (2*r_NN_au**2 - DELTA_MAG**2) / denom
        k_spring_ev_ang2 = d2V_au * HARTREE_TO_EV * ANG_TO_AU**2  # eV/Å²

        # Average over n_unpaired × band_quench for mean spring
        n_avg = np.mean([elem(a.element)[0] * elem(a.element)[3]
                          for _, a in self.crystal.magnetic_atoms]) if self.crystal.magnetic_atoms else 1.0
        k_spring_ev_ang2 *= n_avg

        M_avg = self.crystal.average_magnetic_mass
        T_D   = debye_temperature_from_stiffness(k_spring_ev_ang2, M_avg)

        return {
            'T_Debye':   T_D,
            'T_D_label': f"{T_D:.0f} K",
            'k_spring':  k_spring_ev_ang2,
            'r_NN_ang':  r_NN,
        }

    # ── 6.6 M(T) DECAY CURVE ──────────────────────────────────────────────────

    def magnetization_vs_T(self, T_array: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        M(T)/M(0) as function of temperature.

        Uses mean-field Brillouin function with spin S estimated from n_unpaired:
          S = n_unpaired / 2

        B_S(x) = (2S+1)/(2S) coth((2S+1)x/(2S)) - 1/(2S) coth(x/(2S))
        Self-consistent equation: m = B_S(z·J·m / (k_B·T))

        Returns (T_array, M_array) where M is normalised 0–1.
        """
        TC = self.TC
        if TC <= 0:
            T_arr = np.linspace(0, 1000, 200)
            return T_arr, np.zeros_like(T_arr)

        if T_array is None:
            T_array = np.linspace(0, TC * 1.3, 300)

        # Effective spin from mean unpaired electrons
        n_avg = np.mean([elem(a.element)[0]
                          for _, a in self.crystal.magnetic_atoms]) if self.crystal.magnetic_atoms else 2.0
        S = max(n_avg / 2.0, 0.5)

        def brillouin(x, S):
            eps = 1e-10
            x = np.atleast_1d(np.float64(x))
            a = (2*S+1) / (2*S)
            b = 1.0 / (2*S)
            with np.errstate(over='ignore', invalid='ignore'):
                coth_a = np.where(np.abs(a*x) > 1e-4,
                                  1.0/np.tanh(a*x+eps),
                                  (a*x)**(-1) + (a*x)/3)
                coth_b = np.where(np.abs(b*x) > 1e-4,
                                  1.0/np.tanh(b*x+eps),
                                  (b*x)**(-1) + (b*x)/3)
            return a * coth_a - b * coth_b

        # Self-consistent solution at each T
        J_eff_eV = self.curie_temperature()['J_eff_meV'] / 1000.0
        z = len(self.pairs) / max(len(self.crystal.magnetic_atoms), 1)

        M_out = np.zeros_like(T_array)
        for idx, T in enumerate(T_array):
            if T <= 0:
                M_out[idx] = 1.0
                continue
            if T >= TC:
                M_out[idx] = 0.0
                continue
            # Iterate to self-consistency
            m = 1.0 - T/TC   # initial guess
            for _ in range(60):
                x = z * J_eff_eV * m / (K_B_EV * T + 1e-30)
                m_new = brillouin(x, S)
                if abs(m_new - m) < 1e-6:
                    break
                m = 0.5 * m + 0.5 * float(np.squeeze(m_new))
            M_out[idx] = max(0.0, min(1.0, float(np.squeeze(m))))

        return T_array, M_out

    # ── 6.7 HARD MAGNET QUALITY FACTOR ────────────────────────────────────────

    def hardness_kappa(self) -> float:
        """
        κ = √(K / μ₀Ms²) — dimensionless hardness parameter.
        κ > 1: hard magnet (suitable for permanent magnet application)
        κ ≈ 1: semi-hard
        κ < 1: soft magnet
        """
        Ms_mu_B  = self.Ms
        K_MJ_m3  = self.K
        if Ms_mu_B <= 0 or K_MJ_m3 <= 0:
            return 0.0
        # Ms in A/m: very rough f.u. estimate
        # Assume 1 f.u. per ~10 Å³ → n_FU ≈ 1e28 /m³
        n_FU  = 1.0e28
        Ms_SI = Ms_mu_B * MU_B * n_FU
        K_SI  = K_MJ_m3 * 1e6
        denom = MU_0 * Ms_SI**2
        if denom <= 0:
            return 0.0
        return np.sqrt(K_SI / denom)

    # ── HELPER FUNCTIONS ──────────────────────────────────────────────────────

    def _interstitial_stiff(self) -> float:
        """Interstitial lattice stiffening factor (fractional TC enhancement)."""
        k = 0.0
        stiff_map = {'N': 0.15, 'C': 0.08, 'B': 0.05, 'H': 0.02}
        for s in self.crystal.interstitials:
            k += stiff_map.get(s, 0.0)
        return k

    def _graphene_tc_factor(self) -> float:
        """Multiplicative TC factor from all graphene layers (diminishing returns)."""
        if not self.crystal.graphene_layers:
            return 1.0
        total_lock = sum(gl.lock_strength() for gl in self.crystal.graphene_layers)
        # Diminishing returns: saturate at ~2×
        return 1.0 + total_lock * np.exp(-total_lock / 0.6)

    def _soc_tc_addition(self, J_mean: float) -> float:
        """Additional J from SOC anchoring by heavy atoms (eV)."""
        soc_total = sum(elem(a.element)[2] for a in self.crystal.atoms
                        if a.role != 'graphene')
        return min(soc_total * 0.01 * abs(J_mean), 0.5 * abs(J_mean))

    # ── VERDICT ───────────────────────────────────────────────────────────────

    def _verdict(self) -> str:
        tc  = self.TC
        ms  = self.Ms
        k   = self.K
        ts  = self.T_struct
        kap = self.hardness_kappa()
        parts = []

        parts.append("✓ High TC"      if tc > 600 else
                     "~ Moderate TC"  if tc > 300 else "✗ Low TC")
        parts.append(f"({tc:.0f} K)")
        parts.append("✓ High Ms"      if ms > 3.0 else
                     "~ Moderate Ms"  if ms > 1.0 else "✗ Low Ms")
        parts.append(f"({ms:.2f} μB)")
        parts.append("✓ Hard K"       if k > 0.5 else
                     "~ Semi-hard K"  if k > 0.1 else "✗ Soft K")
        parts.append(f"({k:.2f} MJ/m³)")
        parts.append("✓ Stable"       if ts > tc  else "⚠ Unstable below TC")
        parts.append(f"[κ={kap:.2f}]")
        return "  ".join(parts)

    # ── FULL REPORT ────────────────────────────────────────────────────────────

    def print_report(self, show_pairs: bool = False):
        tc   = self.curie_temperature()
        ms   = self.saturation_magnetization()
        k    = self.anisotropy_energy()
        stab = self.structural_stability()
        deb  = self.lattice_stiffness()
        kap  = self.hardness_kappa()

        W = 64
        print(f"\n{'═'*W}")
        print(f"  4D MAGNET PROSPECTOR: {self.crystal.name}")
        print(f"  {self.crystal.notes}")
        print(f"{'═'*W}")
        print(f"  Lattice:  a={self.crystal.a:.3f} b={self.crystal.b:.3f} "
              f"c={self.crystal.c:.3f} Å   c/a={self.crystal.c_over_a:.3f}")
        print(f"  Atoms:    {len(self.crystal.atoms)}  |  "
              f"Mag. pairs: {len(self.pairs)}")
        if self.crystal.graphene_layers:
            for gl in self.crystal.graphene_layers:
                desc = (f"  Graphene layer: z={gl.z_fractional:.2f}  "
                        f"dopant={gl.dopant or 'pristine'}  "
                        f"x={gl.dopant_frac:.0%}  "
                        f"lock={gl.lock_strength():.2f}")
                print(desc)

        print(f"\n── Curie Temperature ──────────────────────────────────────")
        print(f"   TC predicted:       {tc['TC_label']}")
        print(f"   Exchange regime:    {tc['regime']}")
        print(f"   z_eff:              {tc['z_eff']:.1f}")
        print(f"   J×S(S+1) mean:      {tc['J_mean_meV']:.2f} meV")
        print(f"   J_eff (corrected):  {tc['J_eff_meV']:.2f} meV")
        print(f"   Interstitial boost: +{tc['stiff_factor']*100:.0f}%")
        print(f"   Graphene lock:      ×{tc['graphene_factor']:.3f}")
        print(f"   SOC anchor:         +{tc['soc_factor']*100:.1f}%")

        print(f"\n── Saturation Magnetization ───────────────────────────────")
        print(f"   Ms:                 {ms['Ms_label']}")
        for elem_name, mu, role in ms['site_moments']:
            if abs(mu) > 0.01:
                print(f"   {elem_name:4s} ({role:12s}):  {mu:+.2f} μB")
        if abs(ms['graphene_moment']) > 0.01:
            print(f"   Graphene layers:    {ms['graphene_moment']:+.2f} μB")

        print(f"\n── Anisotropy Energy ──────────────────────────────────────")
        print(f"   K total:            {k['K_label']}")
        print(f"   Crystal field:      {k['K_crystal_field']:.3f} MJ/m³")
        print(f"   SOC (heavy atoms):  {k['K_soc']:.3f} MJ/m³")
        print(f"   Graphene lock:      {k['K_graphene']:.3f} MJ/m³")

        print(f"\n── Lattice Stiffness ──────────────────────────────────────")
        print(f"   r_NN (mean):        {deb['r_NN_ang']:.2f} Å")
        print(f"   k_spring:           {deb['k_spring']:.4f} eV/Å²")
        print(f"   T_Debye (estimate): {deb['T_D_label']}")

        print(f"\n── Structural Stability ───────────────────────────────────")
        print(f"   T_struct:           {stab['T_struct_label']}")
        print(f"   Limiting factor:    {stab['limiting_factor']}")
        if stab['warning']:
            print(f"   {stab['warning']}")

        print(f"\n── Hard Magnet Quality ────────────────────────────────────")
        print(f"   κ (hardness):       {kap:.3f}  {'(Hard)' if kap>1 else '(Semi-hard)' if kap>0.3 else '(Soft)'}")

        print(f"\n── Verdict ────────────────────────────────────────────────")
        print(f"   {self._verdict()}")
        print(f"{'═'*W}\n")

        if show_pairs:
            print("   Interaction pairs (r_NN):")
            for p in sorted(self.pairs, key=lambda x: x['r_ang'])[:10]:
                J = phase_lock_j(p['r_au'], p['n_i'], p['n_j'])
                print(f"   {p['elem_i']}-{p['elem_j']:4s}  "
                      f"r={p['r_ang']:.2f} Å  J={J*1000:.2f} meV")


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 7: MATERIAL LIBRARY
# ════════════════════════════════════════════════════════════════════════════════

def make_fe16n2(doping: str = None) -> Crystal:
    """
    α''-Fe₁₆N₂: Body-centred tetragonal (I4/mmm)
    a = 5.72 Å, c = 6.29 Å → c/a ≈ 1.100
    N at 2a sites (0,0,0); Fe at 4d, 8h, 4e sites.
    Simplified to representative 4-atom unit for O(N²) demo.

    Experimental: TC ≈ 540–780 K (disputed), Ms ≈ 2.9 μB/Fe
    Structural limit: ~539 K (N desorption).

    doping: 'Al', 'Ga' → substitutes one 4d Fe site to improve stability.
    """
    # 4d sites: (0, 0.5, 0.25) family — most sensitive to N field
    fe_4d = Atom('Fe', np.array([0.00, 0.50, 0.25]), spin=+1)
    fe_4e = Atom('Fe', np.array([0.00, 0.00, 0.35]), spin=+1)
    fe_8h = Atom('Fe', np.array([0.25, 0.25, 0.00]), spin=+1)
    fe_8h2= Atom('Fe', np.array([0.25, 0.75, 0.00]), spin=+1)

    if doping in ('Al', 'Ga'):
        # Replace one 4d Fe with spacer
        fe_4d = Atom(doping, np.array([0.00, 0.50, 0.25]), spin=0)

    atoms = [fe_4d, fe_4e, fe_8h, fe_8h2]

    return Crystal(
        name=f"Fe₁₆N₂{' +'+doping if doping else ''}",
        a=5.72, b=5.72, c=6.29,
        atoms=atoms,
        interstitials=['N'],
        z_override=8.0,          # BCT Fe: 8 magnetic NN per site
        regime_override='localized',  # N pins Fe 4e moments
        notes="α''-Fe₁₆N₂: BCT, giant Ms candidate. TC disputed; T_struct limited by N diffusion."
    )


def make_mnAl_tau(c_doped: bool = False) -> Crystal:
    """
    τ-MnAl: L10 tetragonal (P4/mmm)
    a = 2.77 Å, c = 3.57 Å → c/a ≈ 1.289
    Mn at (0,0,0), Al at (0.5,0.5,0.5)

    Metastable phase; C-doping suppresses β-decomposition.
    Experimental: TC ≈ 650 K, Ms ≈ 2.4 μB/Mn
    """
    atoms = [
        Atom('Mn', np.array([0.0, 0.0, 0.0]), spin=+1),
        Atom('Al', np.array([0.5, 0.5, 0.5]), spin=0),
    ]
    inters = ['C'] if c_doped else []
    return Crystal(
        name=f"τ-MnAl{' +C' if c_doped else ''}",
        a=2.77, b=2.77, c=3.57,
        atoms=atoms,
        interstitials=inters,
        z_override=8.0,          # L10: 8 Mn-Mn NN per Mn site
        regime_override='localized',
        notes="L10 τ-MnAl: metastable. C-doping stabilises structure, raises coercivity."
    )


def make_mnBi() -> Crystal:
    """
    MnBi: NiAs structure (P6₃/mmc)
    a = 4.26 Å, c = 6.11 Å
    Mn at (0,0,0), Bi at (1/3, 2/3, 1/4)

    Bi acts as a heavy SOC anchor in the 4D model.
    Experimental: TC ≈ 630 K (1st-order transition), K ≈ 0.9 MJ/m³
    Highest room-temperature coercivity of any binary compound.
    """
    atoms = [
        Atom('Mn', np.array([0.000, 0.000, 0.000]), spin=+1),
        Atom('Mn', np.array([0.000, 0.000, 0.500]), spin=+1),   # second 2a site
        Atom('Bi', np.array([0.333, 0.667, 0.250]), spin=0),
        Atom('Bi', np.array([0.667, 0.333, 0.750]), spin=0),
    ]
    return Crystal(
        name="MnBi",
        a=4.26, b=4.26, c=6.11,
        gamma=120.0,
        atoms=atoms,
        z_override=6.0,          # NiAs: 6 Mn-Mn NN per site
        regime_override='localized',
        notes="NiAs structure. Bi 6p SOC anchors Mn 3d moment → highest binary coercivity."
    )


def make_feco_c(c_fraction: float = 0.05) -> Crystal:
    """
    FeCo + C interstitial: B2 ordered (Pm-3m) + tetragonal distortion from C.
    Base: a_cubic = 2.856 Å.
    C-induced tetragonal: c/a ≈ 1.02–1.08 depending on C content.
    
    Fe at (0,0,0), Co at (0.5,0.5,0.5).
    Experimental: TC ≈ 1150 K (FeCo baseline), K grows with C but remains low.
    """
    # C-induced tetragonal distortion: Δ(c/a) ≈ 0.6 × x_C
    ca_ratio = 1.0 + 0.60 * c_fraction
    c_val    = 2.856 * ca_ratio

    atoms = [
        Atom('Fe', np.array([0.0, 0.0, 0.0]), spin=+1),
        Atom('Co', np.array([0.5, 0.5, 0.5]), spin=+1),
    ]
    inters = ['C'] if c_fraction > 0 else []

    return Crystal(
        name=f"FeCo-C (x_C={c_fraction:.0%})",
        a=2.856, b=2.856, c=c_val,
        atoms=atoms,
        interstitials=inters,
        z_override=8.0,          # BCC/B2: 8 NN per site
        regime_override='itinerant',  # C stiffens structure, doesn't localize moment
        notes=f"B2+C: highest TC binary. C → tetragonal distortion c/a={ca_ratio:.3f}. Low K."
    )


def make_graphene_fe_multilayer(
        graphene_dopant: str = 'N',
        dopant_frac: float = 0.10,
        n_graphene_layers: int = 1) -> Crystal:
    """
    Hypothetical Fe / graphene multilayer stack.
    Models a single repeating [Fe-layer | graphene | Fe-layer] unit cell.

    Graphene layer provides π-electron orbital lock plates between Fe layers.
    The N-doped graphene lone pairs couple directly to Fe 3d half-photon loops.

    This is the 'new generation' magnet concept: anisotropy from 2D orbital
    confinement rather than rare-earth SOC or tetragonal distortion.

    Parameters:
        graphene_dopant:    'N', 'B', 'Fe', 'Co', 'Mn' or None
        dopant_frac:        fraction of C sites doped
        n_graphene_layers:  number of graphene planes per unit cell
    """
    # BCC Fe layer: a = 2.87 Å, but stretched to match graphene a = 2.46 Å
    # In practice this is a compromise lattice — we use 2.65 Å
    a_latt = 2.65
    # c: Fe layer (~2 Å) + graphene layer (~3.35 Å) × n + interlayer spacing
    c_latt = 2.0 + (3.35 + 1.5) * n_graphene_layers

    atoms = [
        Atom('Fe', np.array([0.0, 0.0, 0.0]),  spin=+1),
        Atom('Fe', np.array([0.5, 0.5, 0.15]), spin=+1),
    ]

    g_layers = []
    for i in range(n_graphene_layers):
        z_g = 0.40 + i * (0.45 / max(n_graphene_layers, 1))
        g_layers.append(GrapheneLayer(
            z_fractional=z_g,
            dopant=graphene_dopant,
            dopant_frac=dopant_frac,
            description=f"Layer {i+1}: {graphene_dopant or 'pristine'}"
        ))

    return Crystal(
        name=f"Fe/Graphene ({graphene_dopant or 'pristine'}-doped, x={dopant_frac:.0%}, {n_graphene_layers} layers)",
        a=a_latt, b=a_latt, c=c_latt,
        atoms=atoms,
        graphene_layers=g_layers,
        z_override=4.0,          # Fe monolayer: 4 in-plane NN (compressed BCC on graphene)
        regime_override='itinerant',
        notes=(f"Fe/graphene multilayer concept. π-lock plates enforce uniaxial anisotropy. "
               f"{graphene_dopant}-doped ({dopant_frac:.0%}) graphene spacer.")
    )


def make_nd2fe14b() -> Crystal:
    """
    Nd₂Fe₁₄B: reference rare-earth magnet (simplified 4-atom representative cell).
    Tetragonal P4₂/mnm, a=8.80, c=12.19 Å.
    For benchmarking the 4D model against the current gold standard.
    Exp: TC = 585 K, K = 4.9 MJ/m³, Ms = 1.27 T.
    """
    atoms = [
        Atom('Nd', np.array([0.00, 0.00, 0.00]), spin=+1),
        Atom('Fe', np.array([0.25, 0.25, 0.10]), spin=+1),
        Atom('Fe', np.array([0.50, 0.00, 0.20]), spin=+1),
        Atom('B',  np.array([0.00, 0.50, 0.25]), spin=0),
    ]
    return Crystal(
        name="Nd₂Fe₁₄B (reference)",
        a=8.80, b=8.80, c=12.19,
        atoms=atoms,
        z_override=8.0,          # Effective Fe-Fe coordination in Nd2Fe14B sublattice
        regime_override='localized',  # Nd 4f localises exchange; SCREEN_L appropriate
        notes="Current gold standard RE magnet. Benchmark for 4D model calibration."
    )


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 8: COMPARISON TABLE
# ════════════════════════════════════════════════════════════════════════════════

EXPERIMENTAL_DATA = {
    "Fe₁₆N₂":              {'TC': 540,  'Ms': 2.9,  'K': 0.70, 'T_struct': 539},
    "τ-MnAl":              {'TC': 650,  'Ms': 2.4,  'K': 0.19, 'T_struct': 900},
    "MnBi":                {'TC': 630,  'Ms': 3.4,  'K': 0.89, 'T_struct': 630},
    "FeCo":                {'TC': 1150, 'Ms': 3.8,  'K': 0.02, 'T_struct': 1200},
    "Nd₂Fe₁₄B (reference)":{'TC': 585,  'Ms': 6.5,  'K': 4.90, 'T_struct': 700},
}

def comparison_table(materials: List[Crystal]):
    """Print a compact comparison table with experimental data where available."""
    print(f"\n{'═'*100}")
    print(f"  4D MAGNET PROSPECTOR — COMPARISON TABLE")
    print(f"{'═'*100}")
    hdr = (f"{'Material':<35} {'TC_pred':>8} {'TC_exp':>8} "
           f"{'Ms_pred':>8} {'Ms_exp':>8} "
           f"{'K_pred':>8} {'K_exp':>8} "
           f"{'T_S':>7} {'κ':>6}")
    print(hdr)
    print(f"{'─'*100}")
    print(f"{'':35} {'(K)':>8} {'(K)':>8} {'(μB)':>8} {'(μB)':>8} "
          f"{'(MJ/m³)':>8} {'(MJ/m³)':>8} {'(K)':>7} {'':>6}")
    print(f"{'─'*100}")

    for crys in materials:
        p = MagnetProspector(crys)
        exp = EXPERIMENTAL_DATA.get(crys.name, {})

        tc_p = p.TC
        ms_p = p.Ms
        k_p  = p.K
        ts_p = p.T_struct
        kap  = p.hardness_kappa()

        def fmt_exp(val):
            return f"{val:>8.0f}" if isinstance(val, (int, float)) else f"{'—':>8}"

        print(f"{crys.name:<35} "
              f"{tc_p:>8.0f} {fmt_exp(exp.get('TC'))} "
              f"{ms_p:>8.2f} {fmt_exp(exp.get('Ms'))} "
              f"{k_p:>8.3f} {fmt_exp(exp.get('K'))} "
              f"{ts_p:>7.0f} {kap:>6.2f}")

    print(f"{'─'*100}")
    print("  TC=Curie temp  Ms=saturation magnetization  K=anisotropy  T_S=structural stability  κ=hardness")
    print(f"{'═'*100}\n")


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 9: M(T) DECAY PLOT (ASCII)
# ════════════════════════════════════════════════════════════════════════════════

def ascii_mt_plot(materials: List[Crystal], width: int = 70, height: int = 20):
    """Simple ASCII plot of M(T)/M(0) for comparison."""
    T_max = max(MagnetProspector(m).TC * 1.2 for m in materials if MagnetProspector(m).TC > 0)
    T_max = max(T_max, 100)
    T_arr = np.linspace(0, T_max, 300)

    curves = []
    symbols = ['■', '●', '▲', '◆', '★', '◯', '△']
    for i, mat in enumerate(materials):
        p = MagnetProspector(mat)
        _, M = p.magnetization_vs_T(T_arr)
        curves.append((mat.name[:20], M, symbols[i % len(symbols)]))

    grid = [[' ']*width for _ in range(height)]

    # Axes
    for r in range(height):
        grid[r][0] = '│'
    for c in range(width):
        grid[height-1][c] = '─'
    grid[height-1][0] = '└'

    # Plot curves
    for name, M, sym in curves:
        for idx, T in enumerate(T_arr):
            m_val = M[idx]
            col = int(idx * (width-2) / len(T_arr)) + 1
            row = int((1 - m_val) * (height-2))
            row = max(0, min(height-2, row))
            if grid[row][col] == ' ':
                grid[row][col] = sym

    print(f"\n  M(T)/M(0) — Magnetization Decay Curves")
    print(f"  {'1.0':<6}", end='')
    print()
    for row in grid:
        print('  ' + ''.join(row))
    print(f"  T=0{'':>{width-12}}T={T_max:.0f} K")
    print()
    for name, _, sym in curves:
        print(f"  {sym} {name}")
    print()


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 10: CUSTOM CRYSTAL BUILDER (INTERACTIVE-STYLE API)
# ════════════════════════════════════════════════════════════════════════════════

def build_custom(
    name: str,
    a: float, b: float, c: float,
    species_positions_spins: List[Tuple[str, List[float], int]],
    interstitials: List[str] = None,
    graphene_dopant: str = None,
    graphene_dopant_frac: float = 0.0,
    n_graphene_layers: int = 0,
    graphene_z_positions: List[float] = None,
    alpha: float = 90.0, beta: float = 90.0, gamma: float = 90.0,
    notes: str = '',
) -> Crystal:
    """
    Convenience builder for custom crystal structures.

    species_positions_spins: list of (element, [fx, fy, fz], spin)
    graphene_z_positions: fractional c-positions for each graphene layer
    """
    atoms = [Atom(sp, np.array(pos), spin=s)
             for sp, pos, s in species_positions_spins]

    g_layers = []
    if n_graphene_layers > 0:
        z_pos = graphene_z_positions or [0.5 + i*0.1 for i in range(n_graphene_layers)]
        for z in z_pos[:n_graphene_layers]:
            g_layers.append(GrapheneLayer(
                z_fractional=z,
                dopant=graphene_dopant,
                dopant_frac=graphene_dopant_frac,
            ))

    return Crystal(
        name=name, a=a, b=b, c=c,
        alpha=alpha, beta=beta, gamma=gamma,
        atoms=atoms,
        interstitials=interstitials or [],
        graphene_layers=g_layers,
        notes=notes,
    )


# ════════════════════════════════════════════════════════════════════════════════
# SECTION 11: MAIN DEMONSTRATION
# ════════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*64)
    print("  4D ELECTROSTATIC MAGNET PROSPECTOR  v1.0")
    print("  Dr. D. A. Sinclair  —  Cambridge  2026")
    print("="*64)

    # ── Build all target materials ────────────────────────────────────────────
    fe16n2       = make_fe16n2()
    fe16n2_al    = make_fe16n2(doping='Al')
    tau_mnal     = make_mnAl_tau()
    tau_mnal_c   = make_mnAl_tau(c_doped=True)
    mnbi         = make_mnBi()
    feco         = make_feco_c(c_fraction=0.0)
    feco_c       = make_feco_c(c_fraction=0.08)
    nd2fe14b     = make_nd2fe14b()

    # ── Graphene intercalation variants ───────────────────────────────────────
    fe_g_pristine = make_graphene_fe_multilayer(graphene_dopant=None, n_graphene_layers=1)
    fe_g_N        = make_graphene_fe_multilayer(graphene_dopant='N',  dopant_frac=0.10, n_graphene_layers=1)
    fe_g_N2       = make_graphene_fe_multilayer(graphene_dopant='N',  dopant_frac=0.20, n_graphene_layers=2)
    fe_g_co       = make_graphene_fe_multilayer(graphene_dopant='Co', dopant_frac=0.10, n_graphene_layers=1)

    # ── Individual detailed reports ───────────────────────────────────────────
    print("\n\n▶  DETAILED REPORTS — Target Materials\n")
    for mat in [fe16n2, fe16n2_al, tau_mnal, tau_mnal_c, mnbi, feco_c, nd2fe14b]:
        MagnetProspector(mat).print_report()

    print("\n\n▶  GRAPHENE INTERCALATION — New Magnet Concepts\n")
    for mat in [fe_g_pristine, fe_g_N, fe_g_N2, fe_g_co]:
        MagnetProspector(mat).print_report()

    # ── Comparison table ─────────────────────────────────────────────────────
    all_mats = [fe16n2, tau_mnal, mnbi, feco, feco_c,
                fe_g_N, fe_g_N2, fe_g_co, nd2fe14b]
    comparison_table(all_mats)

    # ── M(T) decay curves ─────────────────────────────────────────────────────
    decay_mats = [fe16n2, tau_mnal, mnbi, feco, fe_g_N]
    ascii_mt_plot(decay_mats)

    # ── Graphene dopant sweep ──────────────────────────────────────────────────
    print("\n▶  GRAPHENE DOPANT SWEEP (TC and K vs dopant species)\n")
    dopants = [None, 'N', 'B', 'Fe', 'Co', 'Mn', 'Pt']
    print(f"  {'Dopant':<8} {'x_D':>6} {'TC (K)':>8} {'Ms (μB)':>8} {'K (MJ/m³)':>11} {'κ':>6}")
    print(f"  {'─'*55}")
    for d in dopants:
        for xd in [0.0, 0.10, 0.25]:
            if d is None and xd > 0:
                continue
            mat = make_graphene_fe_multilayer(graphene_dopant=d, dopant_frac=xd, n_graphene_layers=1)
            p   = MagnetProspector(mat)
            print(f"  {str(d or 'pristine'):<8} {xd:>6.0%} "
                  f"{p.TC:>8.0f} {p.Ms:>8.2f} {p.K:>11.3f} {p.hardness_kappa():>6.2f}")


if __name__ == '__main__':
    main()
