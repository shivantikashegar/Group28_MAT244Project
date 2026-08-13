# -*- coding: utf-8 -*-
"""
Created on Sun Aug  9 15:17:34 2026

@author: shiva
"""

"""
Created on Fri Jul 31 00:47:45 2026

@author: shiva
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root_scalar

# Define physical constants from the Energy Balance Model (EBM)

sigma = 5.670374419e-8     # Stefan-Boltzmann constant [W/m^2/K^4]
epsilon = 0.61             # Effective emissivity 
C = 2.08e8                 # Effective heat capacity [J/m^2/K]

# Define required threshold temperatures

T1 = 260
T2 = 290

# Define albedo values

alpha_ice = 0.60
alpha_open_ocean = 0.30

# Define albedo function

def albedo(T):
    if T <= T1:
        return alpha_ice
    elif T >= T2:
        return alpha_open_ocean
    else:
        return alpha_ice + (alpha_open_ocean-alpha_ice)*(T-T1)/(T2-T1)

# Define Energy Balance Model ODE (EBM)

def dTdt(T, S):
    absorbed_energy = S*(1-albedo(T))
    emitted_energy = epsilon*sigma*T**4
    return (absorbed_energy - emitted_energy)/C

# Define solar forcing values

S_forcing = np.linspace(300,420,1000)

stable_lower_equilibrium = []
unstable_equilibrium = []
stable_higher_equilibrium = []

# Find all roots

for S in S_forcing:
    roots = []
    # Perform a search over several temperature intervals
    temperature_values = np.linspace(200,320,241)
    for i in range(len(temperature_values)-1):
        a = temperature_values[i]
        b = temperature_values[i+1]
        fa = dTdt(a,S)
        fb = dTdt(b,S)
        if fa*fb <= 0:
            try:
                sol = root_scalar(dTdt, args=(S,), bracket=[a,b], method='brentq')
                root = sol.root
                # Avoid possible duplicate values
                if not any(abs(root-r)<0.1 for r in roots):
                    roots.append(root)
            except:
                pass
    roots.sort()
    # Classify roots found for each iteration and store them in three lists for each equilibium state
    if len(roots)==1:
        # Decides whether root is lower or higher stable equilibrium by comparing it to the midpoint between T1 and T2
        if roots[0] < (T1 + T2)/2:
            stable_lower_equilibrium.append(roots[0])
            stable_higher_equilibrium.append(np.nan)
        else:
            stable_lower_equilibrium.append(np.nan)
            stable_higher_equilibrium.append(roots[0])
        unstable_equilibrium.append(np.nan)
    elif len(roots)==2:
        # Two stable equilibrium, no unstable equilibrium
        stable_lower_equilibrium.append(roots[0])
        unstable_equilibrium.append(np.nan)
        stable_higher_equilibrium.append(roots[1])
    elif len(roots)==3:
        # Assumes two stable, one unstable
        stable_lower_equilibrium.append(roots[0])
        unstable_equilibrium.append(roots[1])
        stable_higher_equilibrium.append(roots[2])
    else:
        # More roots, or more than three
        stable_lower_equilibrium.append(np.nan)
        unstable_equilibrium.append(np.nan)
        stable_higher_equilibrium.append(np.nan)

# Generate climate bifurcation plot

plt.figure(figsize=(12,7))
plt.plot(S_forcing, stable_lower_equilibrium, color="blue", linewidth=2, label="Stable (Snowball Earth)")
plt.plot(S_forcing, unstable_equilibrium, linewidth=2, linestyle=':', label="Unstable")
plt.plot(S_forcing, stable_higher_equilibrium, color="red", linewidth=2, label="Stable (Ice-free Earth)")
plt.xlabel("Solar forcing S [W m^-2]")
plt.ylabel("Equilibrium temperature [K]")
plt.title("Climate Bifurcation Diagram")
plt.grid(True)
plt.legend()
plt.show()