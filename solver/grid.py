"""
Grid initialization for the 2D room thermal simulation.

The grid represents a discretized 2D room domain where each cell
holds a temperature value. An initial hot spot is placed at the
center to seed the simulation.
"""

import cupy as cp


def initialize_grid(nx: int, ny: int, initial_temp: float = 30.0) -> cp.ndarray:
    """
    Create a 2D temperature grid with a warm spot at the center.

    Args:
        nx: Number of grid points along the x-axis.
        ny: Number of grid points along the y-axis.
        initial_temp: Uniform background temperature in degrees Celsius.

    Returns:
        A (nx, ny) CuPy array with temperatures initialized.
    """
    T = cp.ones((nx, ny)) * initial_temp

    # Place a small hot patch at the grid center to seed thermal dynamics
    cx, cy = nx // 2, ny // 2
    T[cx - 3:cx + 3, cy - 3:cy + 3] = 60.0

    return T
