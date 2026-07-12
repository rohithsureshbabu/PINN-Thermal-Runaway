"""Generate synthetic ARC (Accelerating Rate Calorimetry) curves as ground truth."""
import numpy as np
from scipy.integrate import odeint
import pandas as pd
import os

# Thermal properties of cylindrical cell (18650 format)
rho_cp = 2e6      # Volumetric heat capacity [J/m³·K]
h_conv = 50.0     # Convection coefficient [W/m²·K]
T_inf = 298.0     # Ambient temperature [K]
T_initial = 298.0 # Initial cell temperature [K]
R_gas = 8.314     # Universal gas constant [J/(mol·K)]

# Illustrative Arrhenius parameters (not fitted to a specific cell)
E_arr = np.array([150e3, 120e3, 100e3, 80e3])  # Activation energies [J/mol]
A_arr = np.array([1e14, 2e13, 1e13, 5e12])    # Pre-exponential factors [W/m³]
m_arr = np.array([0.0, 0.5, 0.0, 1.0])        # Reaction orders
B_arr = np.array([1e3, 5e2, 2e2, 1e2])        # Depletion rate constants [1/s]

def arrhenius_heat(T, y_array):
    """Total exothermic heat from all decomposition stages."""
    q_total = 0.0
    for i in range(4):
        exp_term = np.exp(-E_arr[i] / (R_gas * T))
        q_i = A_arr[i] * exp_term * (y_array[i] ** m_arr[i])
        q_total += q_i
    return q_total

def thermal_runaway_ode(state, t):
    """ODE system: 1 thermal + 4 kinetic equations."""
    T, y1, y2, y3, y4 = state
    y_array = np.array([y1, y2, y3, y4])

    q_total = arrhenius_heat(T, y_array)
    dT_dt = (q_total - h_conv * (T - T_inf)) / rho_cp

    dy_dt = np.zeros(4)
    for i in range(4):
        k_i = B_arr[i] * np.exp(-E_arr[i] / (R_gas * T))
        dy_dt[i] = -k_i * y_array[i]

    return np.concatenate([[dT_dt], dy_dt])

# Generate and save ground truth
os.makedirs('data', exist_ok=True)
t = np.linspace(0, 300, 301)
y0 = np.concatenate([[T_initial], np.array([0.4, 0.5, 0.2, 0.1])])
sol = odeint(thermal_runaway_ode, y0, t)

df = pd.DataFrame({
    'time_s': t,
    'T_K': sol[:, 0],
    'dT_dt_K_s': np.gradient(sol[:, 0], t)
})
df.to_csv('data/arc_synthetic_nmc_100.csv', index=False)

T_peak = sol[:, 0].max()
print(f"✓ Generated: data/arc_synthetic_nmc_100.csv (T_peak={T_peak:.0f} K)")
