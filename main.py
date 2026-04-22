"""
Main simulation entry point for the 2D Room Thermal Simulator.

Runs a transient convection-diffusion simulation of a 2D room with:
  - Multiple internal heat sources (occupants, electronics)
  - A directional AC cooling unit
  - Real-time heatmap visualization
  - Saved temperature field and metrics at simulation end

Usage:
    python main.py
"""

import cupy as cp
import matplotlib.pyplot as plt

from solver.grid import initialize_grid
from solver.diffusion import diffuse
from solver.convection import convection
from physics.boundary_conditions import apply_boundary
from physics.cooling_unit import apply_cooling_units
from physics.heat_sources import apply_heat_sources
from utils.metrics import compute_metrics
from utils.results_io import (
    save_simulation_metrics,
    save_temperature_field,
    plot_simulation_results,
)


# ---------------------------------------------------------------------------
# Simulation domain
# ---------------------------------------------------------------------------
NX, NY = 100, 100   # Grid dimensions (cells)
DX     = 0.1        # Grid spacing (m)

# ---------------------------------------------------------------------------
# Physical parameters
# ---------------------------------------------------------------------------
ALPHA = 0.15    # Thermal diffusivity (m²/s)
DT    = 0.001   # Time step size (s)
STEPS = 2000    # Total simulation steps

U, V  = 1.5, 1.5   # Ambient airflow velocities (m/s)

# ---------------------------------------------------------------------------
# Heat source definitions
# ---------------------------------------------------------------------------
HEAT_SOURCES = [
    {"x": 70, "y": 70, "radius": 5, "strength": 70, "type": "continuous"},
    {"x": 40, "y": 60, "radius": 4, "strength": 30, "type": "constant"},
    {"x": 60, "y": 30, "radius": 3, "strength": 20, "type": "constant"},
    {"x": 20, "y": 20, "radius": 6, "strength": 30, "type": "intermittent", "period": 200},
]

# ---------------------------------------------------------------------------
# AC unit definitions (positioned on the top wall, blowing downward)
# ---------------------------------------------------------------------------
COOLING_UNITS = [
    {
        "x": 20,
        "y": 0,
        "radius": 18,
        "temperature": 12,
        "direction": (0, 1),   # downward airflow
    }
]

# Step at which the AC units are switched on
AC_START_STEP = 10


def run_simulation():
    """Run the full 2D room thermal simulation and display results."""

    T = initialize_grid(NX, NY, initial_temp=30.0)

    # Storage for per-step thermal metrics
    max_temps, avg_temps, variances = [], [], []

    # Real-time interactive heatmap
    plt.ion()
    fig, ax = plt.subplots()
    im = ax.imshow(cp.asnumpy(T), cmap='hot', vmin=0, vmax=100)
    plt.colorbar(im, ax=ax)

    for step in range(STEPS):

        # Apply heat generation from sources
        T = apply_heat_sources(T, HEAT_SOURCES, DT, step)

        # Switch on AC after warm-up period
        if step >= AC_START_STEP:
            T = apply_cooling_units(T, COOLING_UNITS)

        # Advance PDE: convection then diffusion
        T = convection(T, U, V, DX, DT)
        T = diffuse(T, ALPHA, DX, DT)
        T = apply_boundary(T)

        # Clamp temperatures to physical range
        T = cp.clip(T, 0, 100)

        # Record metrics for this step
        max_temp, avg_temp, var = compute_metrics(T)
        max_temps.append(max_temp)
        avg_temps.append(avg_temp)
        variances.append(var)

        # Update live visualization every 10 steps
        if step % 10 == 0:
            im.set_data(cp.asnumpy(T))
            ax.set_title(f"Step: {step}")
            plt.pause(0.01)

    plt.ioff()

    # Plot thermal metrics over time
    plt.figure()
    plt.plot(max_temps,  label="Max Temperature")
    plt.plot(avg_temps,  label="Avg Temperature")
    plt.plot(variances,  label="Variance")
    plt.xlabel("Simulation Step")
    plt.ylabel("Temperature (°C) / Variance")
    plt.title("Thermal Metrics Over Time")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Save results: CSV files + summary figure
    save_simulation_metrics(max_temps, avg_temps, variances)
    save_temperature_field(T)
    plot_simulation_results(max_temps, avg_temps, variances, T)
    print("Simulation complete. Results saved to results/")


if __name__ == "__main__":
    run_simulation()
