"""
Heat diffusion solver using the Finite Difference Method (FDM).

Implements the explicit forward-Euler discretization of the 2D
heat equation. Interior points are updated using a vectorized
5-point Laplacian stencil, and insulated (Neumann) boundary
conditions are re-applied after each step.

Stability requirement (CFL): alpha * dt / dx^2 <= 0.25
"""

import numpy as np


def diffuse(T, alpha: float, dx: float, dt: float):
    """
    Advance the temperature field by one diffusion time step.

    Uses the explicit finite-difference approximation of:
        dT/dt = alpha * (d²T/dx² + d²T/dy²)

    Args:
        T:     2D temperature array (nx, ny). Accepts NumPy or CuPy arrays.
        alpha: Thermal diffusivity coefficient (m²/s).
        dx:    Uniform grid spacing in both spatial directions (m).
        dt:    Time step size (s).

    Returns:
        Updated temperature array of the same shape and type as input.
    """
    T_new = T.copy()

    # Vectorized 5-point Laplacian over interior cells
    laplacian = (
        T[2:, 1:-1] + T[:-2, 1:-1] +
        T[1:-1, 2:] + T[1:-1, :-2] -
        4 * T[1:-1, 1:-1]
    ) / (dx ** 2)

    T_new[1:-1, 1:-1] = T[1:-1, 1:-1] + alpha * dt * laplacian

    # Enforce insulated (zero-flux) boundary conditions on all four walls
    T_new[0, :]  = T_new[1, :]
    T_new[-1, :] = T_new[-2, :]
    T_new[:, 0]  = T_new[:, 1]
    T_new[:, -1] = T_new[:, -2]

    return T_new
