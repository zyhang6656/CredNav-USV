"""corecbf equation (1), physical input rectangle and explicit failure types."""

import itertools
import math
from dataclasses import dataclass

import numpy as np


class CoreCBFDomainError(RuntimeError):
    def __init__(self, reason, diagnostics=None):
        self.reason = str(reason)
        self.diagnostics = {} if diagnostics is None else diagnostics
        super().__init__(f"CoReCBF: {self.reason}; {self.diagnostics}")


@dataclass(frozen=True)
class CoreCBFConfig:
    safety_distance: float = 2.0
    alpha_r: float = 1.0
    alpha0: float = 1.0
    omega_c: float = 50.0
    kappa_f: float = 1.0
    epsilon: float = 0.001
    theta0: float = 0.0
    confidence0: float = 1.0
    target_accel_bound: float = 0.1
    substep: float = 0.01
    weights: tuple = (1.0, 1.0)
    lower: tuple | None = None
    upper: tuple | None = None
    independent_inputs: bool = False
    gate_targets: bool = False
    integration_method: str = "rk4"
    colregs_reference_scale: float = 0.0

    def validate(self):
        if not 0 <= self.colregs_reference_scale <= 1:
            raise ValueError("colregs_reference_scale must be in [0, 1]")
        if self.integration_method not in ("rk4", "semi_implicit"):
            raise ValueError("invalid integration_method")
        for name in (
            "safety_distance",
            "alpha_r",
            "alpha0",
            "omega_c",
            "kappa_f",
            "epsilon",
            "substep",
        ):
            x = float(getattr(self, name))
            if not math.isfinite(x) or x <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.theta0) or not 0 < self.confidence0 <= 1:
            raise ValueError("invalid theta0 or confidence0")
        if not math.isfinite(self.target_accel_bound) or self.target_accel_bound < 0:
            raise ValueError("target_accel_bound must be finite and nonnegative")
        w = np.asarray(self.weights, dtype=float)
        if w.shape != (2,) or not np.all(np.isfinite(w)) or np.any(w <= 0):
            raise ValueError("weights must be two finite positive values")


def input_rectangle(params, lower=None, upper=None, independent=False):
    L = -float(params["k_neg"]) * float(params["n_min"]) ** 2
    U = float(params["k_pos"]) * float(params["n_max"]) ** 2
    yp = float(params["y_pontoon"])
    if not np.all(np.isfinite([L, U, yp])) or not L < 0 < U or yp <= 0:
        raise ValueError("invalid physical thrust bounds")
    if (lower is None) != (upper is None):
        raise ValueError("provide both lower and upper input bounds")
    default_lo = (
        [2 * L, -yp * (U - L)] if independent else [(3 * L + U) / 2, -yp * (U - L) / 2]
    )
    default_hi = (
        [2 * U, yp * (U - L)] if independent else [(L + 3 * U) / 2, yp * (U - L) / 2]
    )
    lo = np.array(default_lo) if lower is None else np.asarray(lower, dtype=float)
    hi = np.array(default_hi) if upper is None else np.asarray(upper, dtype=float)
    if (
        lo.shape != (2,)
        or hi.shape != (2,)
        or not np.all(np.isfinite([lo, hi]))
        or np.any(lo >= hi)
    ):
        raise ValueError("invalid input rectangle")
    for u, r in [] if independent else itertools.product(*zip(lo, hi)):
        thrust = 0.5 * np.array([u + r / yp, u - r / yp])
        if np.min(thrust) < L - 1e-9 or np.max(thrust) > U + 1e-9:
            raise ValueError("input rectangle exceeds physical thruster set")
    return lo.copy(), hi.copy()


def validate_params(params):
    for key in ("m11", "m22", "m33", "k_pos", "k_neg", "y_pontoon"):
        if not math.isfinite(float(params[key])) or params[key] <= 0:
            raise ValueError(f"invalid physical parameter {key}")
    for key in ("x_u", "y_v", "n_r"):
        if not math.isfinite(float(params[key])) or params[key] >= 0:
            raise ValueError(f"{key} must be a negative signed damping coefficient")
    if (
        not math.isfinite(params.get("yaw_nonlinear", 10.0))
        or params.get("yaw_nonlinear", 10.0) < 0
    ):
        raise ValueError("invalid yaw_nonlinear")


def dynamics(ship, control, params):
    _, _, psi, u, v, r = ship
    tu, tr = control
    m11, m22, m33 = (params[k] for k in ("m11", "m22", "m33"))
    return np.array(
        [
            math.cos(psi) * u - math.sin(psi) * v,
            math.sin(psi) * u + math.cos(psi) * v,
            r,
            (m22 * v * r + params["x_u"] * u + tu) / m11,
            (-m11 * u * r + params["y_v"] * v) / m22,
            (
                (m11 - m22) * u * v
                + params["n_r"] * (1 + params.get("yaw_nonlinear", 10.0) * abs(r)) * r
                + tr
            )
            / m33,
        ],
        dtype=float,
    )


def state_arrays(ship, targets, allow_empty=False):
    ship, targets = np.asarray(ship, dtype=float), np.asarray(targets, dtype=float)
    if (
        ship.shape != (6,)
        or targets.ndim != 2
        or targets.shape[1] != 4
        or (len(targets) == 0 and not allow_empty)
    ):
        raise CoreCBFDomainError(
            "invalid_state_shape", {"ship": ship.shape, "targets": targets.shape}
        )
    if not np.all(np.isfinite(ship)) or not np.all(np.isfinite(targets)):
        raise CoreCBFDomainError("nonfinite_state")
    return ship, targets
