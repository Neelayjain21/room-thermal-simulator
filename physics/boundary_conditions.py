"""
Boundary condition enforcement for the simulation domain.

All four walls use insulated (Neumann) boundary conditions,
meaning zero normal heat flux — i.e., no heat escapes through
the walls. This is achieved by setting each boundary row/column
equal to its immediate interior neighbor.
"""


def apply_boundary(T):
    """
    Apply insulated (zero-flux) Neumann boundary conditions.

    Sets each wall cell equal to its first interior neighbor,
    enforcing dT/dn = 0 on all four sides.

    Args:
        T: 2D temperature array (nx, ny). Modified in place.

    Returns:
        The same array with updated boundary values.
    """
    T[0, :]  = T[1, :]    # Left wall
    T[-1, :] = T[-2, :]   # Right wall
    T[:, 0]  = T[:, 1]    # Bottom wall
    T[:, -1] = T[:, -2]   # Top wall

    return T
