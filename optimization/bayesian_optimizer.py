"""
Bayesian optimization for AC vent placement.

Uses Gaussian Process regression (via scikit-optimize) to find the
optimal continuous vent position parameter `t ∈ [0, 1]` that maps
to a physical wall location. This approach requires far fewer
simulation evaluations than a grid search.

Wall mapping:
    t ∈ [0.0, 0.4) → Top wall,   blowing downward
    t ∈ [0.4, 0.7) → Left wall,  blowing rightward (upper 20%)
    t ∈ [0.7, 1.0] → Right wall, blowing leftward  (upper 20%)

Scoring function (lower is better):
    score = 0.5 * variance + 0.4 * max_temp + 0.1 * |avg_temp - TARGET|

Usage:
    python -m optimization.bayesian_optimizer
"""

import cupy as cp
from skopt import gp_minimize
from skopt.space import Real

from solver.grid import initialize_grid
from solver.diffusion import diffuse
from solver.convection import convection
from physics.boundary_conditions import apply_boundary
from physics.heat_sources import apply_heat_sources
from physics.cooling_unit import apply_cooling_unit
from utils.results_io import save_bayesian_results


# ---------------------------------------------------------------------------
# Simulation parameters (must match main.py for comparable results)
# ---------------------------------------------------------------------------
NX, NY      = 100, 100
DX          = 0.1
DT          = 0.001
ALPHA       = 0.15
STEPS       = 600
U, V        = 1.5, 1.5
TARGET_TEMP = 24.0
AC_START_STEP = 200

HEAT_SOURCES = [
    {"x": 70, "y": 70, "radius": 5, "strength": 50, "type": "continuous"},
    {"x": 40, "y": 60, "radius": 4, "strength": 25, "type": "constant"},
    {"x": 60, "y": 30, "radius": 3, "strength": 15, "type": "constant"},
    {"x": 20, "y": 20, "radius": 6, "strength": 30, "type": "intermittent", "period": 200},
]


def map_parameter_to_wall(t: float) -> dict:
    """
    Convert a continuous parameter t ∈ [0, 1] to a wall AC configuration.

    Args:
        t: Normalized position parameter.

    Returns:
        AC configuration dict with x, y, radius, temperature, direction.
    """
    if t < 0.4:
        x         = int(10 + (t / 0.4) * (NX - 20))
        y         = 0
        direction = (0, 1)        # Top wall → downward
    elif t < 0.7:
        x         = 0
        y         = int((t - 0.4) / 0.3 * (0.2 * NY))
        direction = (1, 0)        # Left wall → rightward
    else:
        x         = NX - 1
        y         = int((t - 0.7) / 0.3 * (0.2 * NY))
        direction = (-1, 0)       # Right wall → leftward

    return {
        "x": x, "y": y,
        "radius": 18,
        "temperature": 12,
        "direction": direction,
    }


def objective(params: list) -> float:
    """
    Evaluate the cost of a single AC configuration.

    Runs a full simulation and returns the weighted composite score.

    Args:
        params: Single-element list containing the wall parameter t.

    Returns:
        Scalar cost (lower is better).
    """
    t  = params[0]
    ac = map_parameter_to_wall(t)

    T = initialize_grid(NX, NY, initial_temp=30.0)

    for step in range(STEPS):
        T = apply_heat_sources(T, HEAT_SOURCES, DT, step)

        if step >= AC_START_STEP:
            T = apply_cooling_unit(T, ac)

        T = convection(T, U, V, DX, DT)
        T = diffuse(T, ALPHA, DX, DT)
        T = apply_boundary(T)

    variance = float(cp.var(T))
    avg_temp = float(cp.mean(T))
    max_temp = float(cp.max(T))

    score = (
        0.5 * variance +
        0.4 * max_temp +
        0.1 * abs(avg_temp - TARGET_TEMP)
    )

    print(f"  t={t:.3f}  →  score={score:.2f}")
    return score


def run_bayesian_optimization(n_calls: int = 20, n_initial: int = 5) -> dict:
    """
    Run Bayesian optimization to find the best AC vent position.

    Args:
        n_calls:   Total number of objective evaluations.
        n_initial: Number of random initial evaluations before GP kicks in.

    Returns:
        Best AC configuration dict.
    """
    result = gp_minimize(
        func=objective,
        dimensions=[Real(0.0, 1.0)],
        n_calls=n_calls,
        n_initial_points=n_initial,
        random_state=42,
    )

    best_t  = result.x[0]
    best_ac = map_parameter_to_wall(best_t)

    save_bayesian_results(result, best_ac, result.fun)
    return best_ac, result.fun


if __name__ == "__main__":
    print("Running Bayesian Optimization...")
    best_config, best_score = run_bayesian_optimization()

    print("\nBayesian Optimization Results")
    print("==============================")
    print(f"Best Position : ({best_config['x']}, {best_config['y']})")
    print(f"Best Direction: {best_config['direction']}")
    print(f"Best Score    : {best_score:.4f}")
