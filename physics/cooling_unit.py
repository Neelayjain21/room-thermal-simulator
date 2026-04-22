"""
Air conditioning (cooling vent) models for the 2D room simulation.

Each AC unit is modeled as a directional cold-air jet that pulls
nearby cell temperatures toward a target cooling temperature. The
influence is computed as a combination of Gaussian distance decay
and a forward-only directional projection, so only the area
"downstream" of the vent is cooled.

Each AC unit is described by a dictionary with the following keys:
    x, y        : Grid index of the vent center.
    radius      : Spatial influence radius (grid cells).
    temperature : Target cooling temperature (°C).
    direction   : (dx, dy) unit vector indicating airflow direction.
"""

import cupy as cp


def apply_cooling_unit(T, ac: dict):
    """
    Apply a single AC unit's cooling effect to the temperature field.

    The cooling influence at each cell is proportional to both the
    Gaussian proximity to the vent and the forward directional
    projection along the airflow vector. The result is normalized
    to avoid scale-dependent artifacts.

    Args:
        T:  2D temperature array (nx, ny).
        ac: AC unit configuration dict.

    Returns:
        Updated temperature array.
    """
    nx, ny = T.shape
    X, Y = cp.meshgrid(cp.arange(nx), cp.arange(ny), indexing='ij')

    x0, y0  = ac["x"], ac["y"]
    r       = ac["radius"]
    T_ac    = ac["temperature"]
    dx, dy  = ac.get("direction", (0, 1))

    dist2 = (X - x0) ** 2 + (Y - y0) ** 2

    # Project each cell onto the airflow direction; clamp to forward half-space
    dir_proj = (X - x0) * dx + (Y - y0) * dy
    dir_proj = cp.maximum(dir_proj, 0)

    # Combined influence: spatial decay × forward projection
    influence = cp.exp(-dist2 / (r ** 2)) * (dir_proj / (r + 1e-6))

    # Normalize to keep effect magnitude consistent across positions
    influence = influence / (cp.max(influence) + 1e-8)

    # Pull each cell temperature toward the AC setpoint proportionally
    T = T - influence * (T - T_ac)

    return T


def apply_cooling_units(T, acs: list):
    """
    Apply multiple AC units sequentially to the temperature field.

    Args:
        T:   2D temperature array (nx, ny).
        acs: List of AC unit configuration dicts.

    Returns:
        Updated temperature array.
    """
    for ac in acs:
        T = apply_cooling_unit(T, ac)
    return T


def apply_cooling_units_batch(T, ac_configs: list):
    """
    Apply a batch of AC configurations to a batched temperature tensor.

    Each simulation in the batch corresponds to one AC configuration,
    enabling GPU-parallel evaluation of many vent placements at once.

    Args:
        T:          3D temperature array (batch, nx, ny).
        ac_configs: List of AC dicts, one per batch entry.

    Returns:
        Updated batched temperature array.
    """
    batch, nx, ny = T.shape
    X, Y = cp.meshgrid(cp.arange(nx), cp.arange(ny), indexing='ij')

    # Expand spatial grids for broadcasting across batch
    X = X[None, :, :]
    Y = Y[None, :, :]

    x0    = cp.array([ac["x"]              for ac in ac_configs])[:, None, None]
    y0    = cp.array([ac["y"]              for ac in ac_configs])[:, None, None]
    dx_d  = cp.array([ac["direction"][0]   for ac in ac_configs])[:, None, None]
    dy_d  = cp.array([ac["direction"][1]   for ac in ac_configs])[:, None, None]

    r    = ac_configs[0]["radius"]
    T_ac = ac_configs[0]["temperature"]

    dist2    = (X - x0) ** 2 + (Y - y0) ** 2
    dir_proj = (X - x0) * dx_d + (Y - y0) * dy_d
    dir_proj = cp.maximum(dir_proj, 0)

    influence  = cp.exp(-dist2 / (r ** 2)) * (dir_proj / (r + 1e-6))
    influence /= (cp.max(influence, axis=(1, 2), keepdims=True) + 1e-8)

    T = T - influence * (T - T_ac)

    return T
