"""
Convection solver using the first-order upwind scheme.

Implements the advection part of the convection-diffusion equation:
    dT/dt + u * dT/dx + v * dT/dy = 0

The upwind scheme chooses the finite-difference direction based on
the sign of the velocity, which ensures numerical stability by
respecting the physical direction of information propagation.
"""


def convection(T, u: float, v: float, dx: float, dt: float):
    """
    Advance the temperature field by one convection time step.

    Uses the first-order upwind finite-difference scheme on
    interior grid points. Boundary values are left unchanged.

    Args:
        T:  2D temperature array (nx, ny). Accepts NumPy or CuPy arrays.
        u:  Advection velocity component along x (m/s).
        v:  Advection velocity component along y (m/s).
        dx: Uniform grid spacing in both directions (m).
        dt: Time step size (s).

    Returns:
        Updated temperature array of the same shape and type as input.
    """
    T_new = T.copy()

    # Upwind differencing in x: use left neighbor when flow is positive
    if u > 0:
        dTdx = (T[1:-1, 1:-1] - T[:-2, 1:-1]) / dx
    else:
        dTdx = (T[2:, 1:-1] - T[1:-1, 1:-1]) / dx

    # Upwind differencing in y: use bottom neighbor when flow is positive
    if v > 0:
        dTdy = (T[1:-1, 1:-1] - T[1:-1, :-2]) / dx
    else:
        dTdy = (T[1:-1, 2:] - T[1:-1, 1:-1]) / dx

    T_new[1:-1, 1:-1] = T[1:-1, 1:-1] - dt * (u * dTdx + v * dTdy)

    return T_new
