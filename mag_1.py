"""
4D Hamiltonian: Curie Point Prospector (O(N^2) Scaling)
Calculates the breakdown of magnetic phase-locking due to thermal frequency jitter.
"""
import numpy as np

# 4D Constants (Atomic Units)
k_e = 1.0           # Coulomb constant
delta_0 = 0.02293    # Electron temporal radius (1.213 pm)
lam_mag = 0.42       # Calibrated magnetic enhancement
delta_mag = 0.05     # Magnetic softening radius
k_B_ev = 8.617e-5    # Boltzmann constant in eV/K

def predict_tc(dist_au, z_eff):
    """
    Predicts TC by evaluating the depth of the magnetic potential well.
    As thermal energy increases, the frequency mismatch (delta_omega) 
    breaks the tracking lock of the half-photon loops.
    """
    # Magnetic Phase-Locking Potential (Eq. 356)
    # Calibrated from Helium (Missing energy ~18 eV)
    v_mag_au = lam_mag * k_e / np.sqrt(dist_au**2 + delta_mag**2)
    v_mag_ev = v_mag_au * 27.2114  # Convert Hartrees to eV
    
    # TC Threshold: Thermal jitter overcomes the locking bandwidth
    # Empirically, the lock holds until kT reaches ~1/10 of the binding energy.
    tc_predicted = (v_mag_ev / (10 * k_B_ev))
    return tc_predicted

# Target Simulations
# ---------------------------------------------------------
targets = {
    "Fe16N2": {"dist": 3.78, "exp": 634},  # a.u. (~2.0 Angstroms)
    "MnAl (tau)": {"dist": 5.23, "exp": 653},  # Lattice spacer effect
}

print(f"{'Material':<15} | {'Predicted TC (K)':<18} | {'Exp. TC (K)':<10}")
for name, data in targets.items():
    pred = predict_tc(data["dist"], 1.0)
    print(f"{name:<15} | {pred:<18.2f} | {data['exp']:<10}")
