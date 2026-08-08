"""Synthetic adiabatic ARC curve from the lumped version of the reaction model (same kinetics as the PINN, see kinetics.py).

    rho*cp dT/dt = sum(H_i r_i),   dy_i/dt = -r_i

It starts at 400 K, just above where the SEI decomposition becomes visible in a heat-wait-seek
test, so there is slow self-heating first and the runaway after about 5 min. This is not a
measurement of a real cell, it is only for testing the loader and the evaluation.
"""
import os

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

import kinetics

rho_cp = 2e6        # Volumetric heat capacity [J/(m^3 K)]
T_initial = 400.0   # Start temperature [K]
t_end = 600.0       # Simulated time [s]

E = np.array(kinetics.E_ACT)
K0 = np.array(kinetics.K0)
H = np.array(kinetics.H_VOL)
Y0 = np.array(kinetics.Y0)


def thermal_runaway_ode(t, state):
    """state = [T, y1..y4]: adiabatic energy balance and first order depletion"""
    T = state[0]
    y = np.maximum(state[1:], 0.0)
    r = K0 * np.exp(-E / (kinetics.R_GAS * T)) * y
    return np.concatenate([[np.sum(H * r) / rho_cp], -r])


def generate(path='data/arc_synthetic_nmc_100.csv'):
    t = np.linspace(0, t_end, int(t_end) + 1)
    # very stiff once the runaway starts, so LSODA (odeint blew up here)
    sol = solve_ivp(thermal_runaway_ode, (0, t_end),
                    np.concatenate([[T_initial], Y0]), t_eval=t,
                    method='LSODA', rtol=1e-8, atol=1e-10)
    T = sol.y[0]

    # sanity check: dT cannot be more than all the reactions can release
    dT_ad = float(np.sum(H * Y0) / rho_cp)
    if T.max() - T_initial > 1.001 * dT_ad:
        raise RuntimeError(f"Integration left the physical range: dT = "
                           f"{T.max() - T_initial:.0f} K > adiabatic limit {dT_ad:.0f} K")
    dT_dt = np.gradient(T, t)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame({'time_s': t, 'T_K': T, 'dT_dt_K_s': dT_dt}).to_csv(path, index=False)
    return t, T, dT_dt


if __name__ == '__main__':
    t, T, dT_dt = generate()
    i = int(np.argmax(dT_dt))
    print("Generated: data/arc_synthetic_nmc_100.csv")
    print(f"  T_start = {T[0]:.0f} K, T_peak = {T.max():.0f} K")
    print(f"  max self-heating rate = {dT_dt[i]:.1f} K/s at t = {t[i]:.0f} s")
