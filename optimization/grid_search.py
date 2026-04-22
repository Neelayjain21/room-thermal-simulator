"""
GPU-accelerated grid search for optimal AC vent placement.

Evaluates all candidate vent positions in parallel batches on the GPU.
Each batch entry is an independent simulation with a different vent
configuration; the best configuration (lowest score) is returned.

Scoring function (lower is better):
    score = 0.5 * variance + 0.4 * max_temp + 0.1 * |avg_temp - TARGET|

Usage:
    python -m optimization.grid_search
"""

import cupy as cp
from tqdm import tqdm

from solver.grid import initialize_grid
from solver.diffusion import diffuse
from solver.convection import convection
from physics.boundary_conditions import apply_boundary
from physics.heat_sources import apply_heat_sources_batch
from physics.cooling_unit import apply_cooling_units_batch
from utils.results_io import save_grid_search_results


# ---------------------------------------------------------------------------
# Simulation parameters (must match main.py for comparable results)
# ---------------------------------------------------------------------------
NX, NY      = 100, 100
DX          = 0.1
DT          = 0.001
ALPHA       = 0.15
STEPS       = 800
U, V        = 1.5, 1.5
BATCH_SIZE  = 32
TARGET_TEMP = 24.0
AC_START_STEP = 20

HEAT_SOURCES = [
    {"x": 70, "y": 70, "radius": 5, "strength": 50, "type": "continuous"},
    {"x": 40, "y": 60, "radius": 4, "strength": 25, "type": "constant"},
    {"x": 60, "y": 30, "radius": 3, "strength": 15, "type": "constant"},
    {"x": 20, "y": 20, "radius": 6, "strength": 30, "type": "intermittent", "period": 200},
]


def initialize_batch(batch_size: int) -> cp.ndarray:
    """Replicate a single initialized grid across a batch dimension."""
    base = initialize_grid(NX, NY, initial_temp=30.0)
    return cp.repeat(base[cp.newaxis, :, :], batch_size, axis=0)


def simulate_batch(ac_configs: list) -> cp.ndarray:
    """
    Run one simulation step-sequence for a batch of AC configurations.

    Args:
        ac_configs: List of AC configuration dicts (one per batch entry).

    Returns:
        Final batched temperature field (batch, NX, NY).
    """
    batch = len(ac_configs)
    T = initialize_batch(batch)

    for step in range(STEPS):
        T = apply_heat_sources_batch(T, HEAT_SOURCES)

        if step >= AC_START_STEP:
            T = apply_cooling_units_batch(T, ac_configs)

        # Apply convection and diffusion per simulation in the batch
        for i in range(batch):
            T[i] = convection(T[i], U, V, DX, DT)
            T[i] = diffuse(T[i], ALPHA, DX, DT)

        T = apply_boundary(T)

    return T


def evaluate_batch(T: cp.ndarray) -> cp.ndarray:
    """
    Compute a scalar optimization score for each simulation in the batch.

    Args:
        T: Final batched temperature field (batch, NX, NY).

    Returns:
        1D array of scores (lower is better), shape (batch,).
    """
    var      = cp.var(T,  axis=(1, 2))
    avg      = cp.mean(T, axis=(1, 2))
    max_temp = cp.max(T,  axis=(1, 2))

    score = (
        0.5 * var +
        0.4 * max_temp +
        0.1 * cp.abs(avg - TARGET_TEMP)
    )

    return score.get()


def generate_candidate_positions(step: int = 10) -> list:
    """
    Enumerate all valid AC vent positions along the room walls.

    Candidates are placed on the top wall (full width) and the
    upper 20% of the left and right walls, blowing inward.

    Args:
        step: Spacing between candidate positions (grid cells).

    Returns:
        List of AC configuration dicts.
    """
    positions = []

    # Top wall – vent blows downward into the room
    for x in range(10, NX - 10, step):
        positions.append({
            "x": x, "y": 0,
            "direction": (0, 1),
            "radius": 18, "temperature": 12
        })

    # Left wall (upper 20%) – vent blows rightward
    for y in range(0, int(0.2 * NY), step):
        positions.append({
            "x": 0, "y": y,
            "direction": (1, 0),
            "radius": 18, "temperature": 12
        })

    # Right wall (upper 20%) – vent blows leftward
    for y in range(0, int(0.2 * NY), step):
        positions.append({
            "x": NX - 1, "y": y,
            "direction": (-1, 0),
            "radius": 18, "temperature": 12
        })

    return positions


def grid_search() -> tuple[dict, float]:
    """
    Exhaustively search all candidate positions in GPU batches.

    Returns:
        Tuple of (best_config, best_score).
    """
    positions    = generate_candidate_positions()
    best_score   = float("inf")
    best_config  = None
    all_configs  = []
    all_scores   = []

    for i in tqdm(range(0, len(positions), BATCH_SIZE), desc="Grid Search"):
        batch_configs = positions[i:i + BATCH_SIZE]
        T_final       = simulate_batch(batch_configs)
        scores        = evaluate_batch(T_final)

        for config, score in zip(batch_configs, scores):
            all_configs.append(config)
            all_scores.append(float(score))
            if score < best_score:
                best_score  = score
                best_config = config

    save_grid_search_results(all_configs, all_scores, best_config, best_score)
    return best_config, best_score


if __name__ == "__main__":
    best_config, best_score = grid_search()

    print("\nGrid Search Results")
    print("===================")
    print(f"Best Position : ({best_config['x']}, {best_config['y']})")
    print(f"Best Direction: {best_config['direction']}")
    print(f"Best Score    : {best_score:.4f}")
