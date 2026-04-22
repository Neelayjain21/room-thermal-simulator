"""
Heat source models for the 2D room simulation.

Provides functions to apply localized heat generation (from occupants,
electronics, etc.) to the temperature field. Both single-grid and
batched variants are available to support GPU-parallel grid searches.

Each heat source is described by a dictionary with the following keys:
    x, y      : Grid index of the source center.
    radius    : Gaussian spread radius (grid cells).
    strength  : Peak heat addition rate (°C / step).
    type      : "continuous", "constant", or "intermittent".
    period    : (intermittent only) On/off period in simulation steps.
"""

import cupy as cp


def apply_heat_sources(T, heat_sources: list, dt: float, step: int):
    """
    Apply all heat sources to a single temperature grid.

    Supports three source behaviors:
      - "continuous":   Always active at full strength.
      - "constant":     Always active at 60% strength.
      - "intermittent": Alternates on/off based on a fixed period.

    Args:
        T:            2D temperature array (nx, ny).
        heat_sources: List of source configuration dicts.
        dt:           Time step size (s). Scales the heat added per step.
        step:         Current simulation step index.

    Returns:
        Updated temperature array.
    """
    nx, ny = T.shape
    X, Y = cp.meshgrid(cp.arange(nx), cp.arange(ny), indexing='ij')

    for src in heat_sources:
        x, y      = src["x"], src["y"]
        r         = src["radius"]
        strength  = src["strength"]
        src_type  = src.get("type", "constant")

        dist2    = (X - x) ** 2 + (Y - y) ** 2
        gaussian = cp.exp(-dist2 / (r ** 2))

        if src_type == "continuous":
            factor = 1.0
        elif src_type == "constant":
            factor = 0.6
        elif src_type == "intermittent":
            period = src.get("period", 200)
            factor = 1.0 if (step % period < period // 2) else 0.0
        else:
            factor = 1.0

        T += strength * gaussian * factor * dt

    return T


def apply_heat_sources_batch(T, heat_sources: list):
    """
    Apply heat sources to a batched temperature tensor.

    Designed for GPU-parallel grid search where many simulations
    run simultaneously. All batch members receive the same sources.

    Args:
        T:            3D temperature array (batch, nx, ny).
        heat_sources: List of source configuration dicts.

    Returns:
        Updated batched temperature array.
    """
    nx, ny = T.shape[1], T.shape[2]
    X, Y = cp.meshgrid(cp.arange(nx), cp.arange(ny), indexing='ij')

    for src in heat_sources:
        x, y      = src["x"], src["y"]
        r         = src["radius"]
        strength  = src["strength"]

        dist2    = (X - x) ** 2 + (Y - y) ** 2
        gaussian = cp.exp(-dist2 / (r ** 2))

        # Broadcast gaussian across entire batch dimension
        T += strength * gaussian

    return T
