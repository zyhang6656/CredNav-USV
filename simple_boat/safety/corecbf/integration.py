"""Numerical held-input integration of equation (1); never velocity clamps."""

import numpy as np

from .model import CoreCBFDomainError, dynamics


def semi_implicit_ship(ship, control, dt, params):
    """Original environment integrator, with directly applied generalized force."""
    ship = np.asarray(ship, dtype=float)
    result = ship.copy()
    result[3:] += dt * dynamics(ship, control, params)[3:]
    for index, key, default in (
        (3, "u_max", 10.0),
        (4, "v_max", 5.0),
        (5, "r_max", 3.0),
    ):
        limit = params.get(key, default)
        result[index] = np.clip(result[index], -limit, limit)
    cs, sn = np.cos(ship[2]), np.sin(ship[2])
    result[0] += dt * (result[3] * cs - result[4] * sn)
    result[1] += dt * (result[3] * sn + result[4] * cs)
    result[2] = (ship[2] + dt * result[5] + np.pi) % (2 * np.pi) - np.pi
    if not np.all(np.isfinite(result)):
        raise CoreCBFDomainError("nonfinite_integration")
    return result


def rk4_ship(ship, control, dt, params):
    f = lambda x: dynamics(x, control, params)
    k1 = f(ship)
    k2 = f(ship + 0.5 * dt * k1)
    k3 = f(ship + 0.5 * dt * k2)
    k4 = f(ship + dt * k3)
    result = ship + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    if not np.all(np.isfinite(result)):
        raise CoreCBFDomainError("nonfinite_integration")
    for index, key in ((3, "u_max"), (4, "v_max"), (5, "r_max")):
        if key in params and any(
            abs(x[index]) > params[key]
            for x in (
                ship,
                ship + 0.5 * dt * k1,
                ship + 0.5 * dt * k2,
                ship + dt * k3,
                result,
            )
        ):
            raise CoreCBFDomainError(
                "velocity_domain_exit",
                {"component": key, "value": float(result[index])},
            )
    return result
