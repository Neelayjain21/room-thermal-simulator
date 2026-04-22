"""
Thermal performance metrics for the room simulation.

Provides scalar summary statistics extracted from a 2D temperature
field. These metrics are tracked over time to evaluate how well
the room is being cooled and how uniform the temperature is.
"""

import cupy as cp


def compute_metrics(T) -> tuple[float, float, float]:
    """
    Compute scalar thermal metrics from a 2D temperature field.

    Args:
        T: 2D temperature array (nx, ny).

    Returns:
        Tuple of (max_temp, avg_temp, variance) as Python floats.
    """
    max_temp = float(cp.max(T))
    avg_temp = float(cp.mean(T))
    variance = float(cp.var(T))

    return max_temp, avg_temp, variance
