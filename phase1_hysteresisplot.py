# -*- coding: utf-8 -*-
"""
Created on Sun Aug  9 15:19:47 2026

@author: shiva
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root_scalar

# Define physical constants from the Energy Balance Model (EBM)

sigma = 5.670374419e-8       # Stefan-Boltzmann constant [W/m^2/K^4]
epsilon = 0.61               # Effective emissivity
C = 2.08e8                   # Effective heat capacity [J/m^2/K]

# Define required threshold temperatures

T1 = 260
T2 = 290

# Define albedo values

alpha_ice = 0.60
alpha_open_ocean = 0.30

# Define albedo function

def albedo(T):
    if T<=T1:
        return alpha_ice
    elif T>=T2:
        return alpha_open_ocean
    else:
        return (alpha_ice+(alpha_open_ocean-alpha_ice)*(T-T1)/(T2-T1))

# Define Energy Balance Model ODE (EBM)

def dTdt(T, S):
    absorbed_energy = S * (1 - albedo(T))
    emitted_energy = epsilon * sigma * T**4
    return absorbed_energy - emitted_energy

# Find equilibrium temperatures for given value of S

def find_roots(S):
    # Create possible temperature values
    temperatures = np.linspace(200, 320, 1000)
    roots = []
    # Check each pair of neighboring temperatures
    for i in range(len(temperatures)-1):
        a = temperatures[i]
        b = temperatures[i + 1]
        fa = dTdt(a,S)
        fb = dTdt(b,S)
        # Check for a sign change (when dTdt crosses 0, may be a root)
        if fa * fb <= 0:
            try:
                # Calculate root accurately
                sol = root_scalar(dTdt, args=(S,), bracket=[a, b], method="brentq")
                root = sol.root
                # Avoid adding the same root twice
                if not any(abs(root - r) < 0.05 for r in roots):
                    roots.append(root)
            # If root_scalar cannot find valid root in an interval, skip
            except ValueError:
                pass
    return sorted(roots)


#Loop to increase solar forcing

S_up = np.linspace(300, 420, 1000)
#Create empty list of T values
T_up = []
# Begin in ice-covered state
current_T = 230
for S in S_up:
    roots = find_roots(S)
    # If not roots found:
    if len(roots) == 0:
        T_up.append(np.nan)
        continue
    # If cold state
    if current_T < 275:
        cold_roots = [T for T in roots if T < 275]
        if len(cold_roots) > 0:
            current_T = cold_roots[0]
        else:
            current_T = max(roots)
    # If already on warm branch...
    else:
        warm_roots = [T for T in roots if T >= 275]
        if len(warm_roots) > 0:
            current_T = warm_roots[-1]
        else:
            current_T = min(roots)
    # Store selected temperature
    T_up.append(current_T)


# Loop to decrease solar forcing (backwards)

S_down = np.linspace(420, 300, 1000)
T_down = []
# Start in ice-free state
current_T = 310
for S in S_down:
    roots = find_roots(S)
    if len(roots) == 0:
        T_down.append(np.nan)
        continue
    if current_T >= 275:
        warm_roots = [T for T in roots if T >= 275]
        if len(warm_roots) > 0:
            current_T = warm_roots[-1]
        else:
            current_T = min(roots)
    # If already on cold branch...
    else:
        cold_roots = [T for T in roots if T < 275]
        if len(cold_roots) > 0:
            current_T = cold_roots[0]
        else:
            current_T = max(roots)
    T_down.append(current_T)


# Generate climate hysteresis plot

plt.figure(figsize=(12, 7))
# Increasing S 
plt.plot(S_up, T_up, linewidth=3, label="Increasing S (Cold to Warm)")
# Decreasing S
plt.plot(S_down, T_down, linewidth=3, label="Decreasing S (Warm to Cold)")
# Add arrows that indicate the direction increase/decrease
plt.annotate("", xy=(390, T_up[np.argmin(abs(S_up - 390))]), xytext=(370, T_up[np.argmin(abs(S_up - 370))]),arrowprops=dict(arrowstyle="->", linewidth=2))
plt.annotate("", xy=(370, T_down[np.argmin(abs(S_down - 370))]), xytext=(390, T_down[np.argmin(abs(S_down - 390))]), arrowprops=dict(arrowstyle="->", linewidth=2))

# Mark the two transition points (climate tipping points)
warming_S_tipping_point = 395.16
cooling_S_tipping_point = 349.49

plt.axvline(warming_S_tipping_point, linestyle="--")
plt.axvline(cooling_S_tipping_point, linestyle="--")
plt.text(warming_S_tipping_point + 1, 265, "Warming tipping point (S = 395 W m^-2)")
plt.text(cooling_S_tipping_point + 1, 275, "Cooling tipping point (S = 349 W m^-2)")

# Add labels

plt.xlabel("Solar forcing S [W m^-2]", fontsize=12)
plt.ylabel("Temperature [K]", fontsize=12)
plt.title("Climate Hysteresis Diagram", fontsize=15)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()