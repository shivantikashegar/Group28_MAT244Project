# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt

# Define parameters and preliminary values to run the Monte Carlo simulation

C0 = 420          # Preliminary CO2 concentration [ppm]
Ctip = 460        # Tipping point [ppm]
years = 100       # Number of years to record simulated data
dt = 1            # Length of time interval
N = 500           # Number of Monte Carlo simulations to run

time = np.arange(0, years + 1, dt)

# Allows results to be reproducible for each simulation
np.random.seed(42)

# Define function that runs the Monte Carlo simulations

def run_monte_carlo(start_emissions, capture_range, emission_decline, delay_range):
    # Store all simulations
    all_C = np.zeros((N, len(time)))
    for simulation in range(N):
        # Randomize results for simulation
        emissions_start = np.random.uniform(start_emissions[0], start_emissions[1])
        # Account for rate of carbon capture 
        capture_rate = np.random.uniform(capture_range[0], capture_range[1])
        delay = np.random.randint(delay_range[0], delay_range[1] + 1)
        # Preliminary CO2
        C = np.zeros(len(time))
        C[0] = C0
        # Solve the differential equation
        for i in range(1, len(time)):
            # Emissions decrease over time
            emissions = emissions_start * (1 + emission_decline) ** time[i]
            # Find delayed CO2 concentration
            delay_steps = int(delay / dt)
            delayed_index = i - delay_steps
            if delayed_index < 0:
                delayed_C = C0
            else:
                delayed_C = C[delayed_index]
            # Define equation that demonstrates the change in CO2 over time (does not include fluctuations/Brownian motion)
            dCdt = emissions - capture_rate * delayed_C
            # Implement Euler method with the above equation
            C[i] = C[i - 1] + dCdt * dt
        # Save simulation
        all_C[simulation] = C
    return all_C

# Description of three carbon emission scenarios

# Scenario 1:
# High emissions, but emissions slowly decrease (minimal carbon capture)
high = run_monte_carlo(start_emissions=(3.3, 3.5), capture_range=(0.0055, 0.0057), emission_decline=-0.005, delay_range=(5, 10))

# Scenario 2:
# Moderate emissions reduction, moderate carbon capture level
moderate = run_monte_carlo(start_emissions=(2.5, 2.7), capture_range=(0.0052, 0.0054), emission_decline=-0.002, delay_range=(3, 7))

# Scenario 3:
# Strong emissions reduction, stronger carbon capture level
strong = run_monte_carlo(start_emissions=(2.3, 2.5), capture_range=(0.0048, 0.0050), emission_decline=-0.005, delay_range=(2, 5))

# Print results

scenarios = {"HIGH EMISSIONS": high,"MODERATE MITIGATION": moderate,"STRONG MITIGATION": strong}

for name, results in scenarios.items():
    # Highest CO2 value from ALL simulations
    maximum_CO2 = np.max(results)
    # Number of simulations that cross 460 ppm
    number_over = np.sum(np.max(results, axis=1) >= Ctip)
    print("\n" + name + "-")
    print("Maximum atmospheric CO2 concentration:", round(maximum_CO2, 2), "ppm")

# Generate plot of simulation results

plt.figure(figsize=(11, 7))

# Plot every Monte Carlo simulation that is run

for i in range(N):
    plt.plot(time, high[i], alpha=0.02)
    plt.plot(time, moderate[i], alpha=0.02)
    plt.plot(time, strong[i], alpha=0.02)

# Plot average CO2 for each scenario

plt.plot(time, np.mean(high, axis=0), linewidth=3, label="High emissions")
plt.plot(time, np.mean(moderate, axis=0), linewidth=3, label="Moderate mitigation")
plt.plot(time, np.mean(strong, axis=0), linewidth=3, label="Strong mitigation")

# Tipping threshold
plt.axhline(Ctip, linestyle="--", linewidth=2, label="Tipping threshold = 460 ppm")
# Preliminary concentration
plt.axhline(C0, linestyle=":", linewidth=1.5, label="Preliminary CO2 = 420 ppm")

# Labels

plt.xlabel("Time [yrs]")
plt.ylabel("Atmospheric CO2 [ppm]")
plt.title("Monte Carlo Simulations")
plt.legend()
plt.grid()
plt.show()