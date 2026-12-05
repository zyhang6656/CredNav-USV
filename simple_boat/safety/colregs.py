"""Shared COLREGs reference and covariance calculations."""
import math

import numpy as np


def _finite_array(name: str, value, shape: tuple[int, ...]) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a real numeric array") from exc
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite shape-{shape} array")
    return array


def credible_covariance(filter_covariance, true_error_covariance) -> np.ndarray:
    """Return Pf + [Pm - Pf]_+ for symmetric 4-state covariance matrices."""
    p_filter = _finite_array("filter_covariance", filter_covariance, (4, 4))
    p_tmse = _finite_array("true_error_covariance", true_error_covariance, (4, 4))
    p_filter = 0.5 * (p_filter + p_filter.T)
    p_tmse = 0.5 * (p_tmse + p_tmse.T)
    if np.min(np.linalg.eigvalsh(p_filter)) < -1e-10 or np.min(np.linalg.eigvalsh(p_tmse)) < -1e-10:
        raise ValueError("filter and true-error covariance matrices must be positive semidefinite")
    eigenvalues, eigenvectors = np.linalg.eigh(p_tmse - p_filter)
    positive_part = (eigenvectors * np.maximum(eigenvalues, 0.0)) @ eigenvectors.T
    result = p_filter + positive_part
    return 0.5 * (result + result.T)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-float(np.clip(x, -60.0, 60.0)))))


def colregs_duty(
    *,
    relative_position,
    own_velocity,
    target_velocity,
    d_safe,
    tcpa_horizon,
    kappa_beta,
    kappa_time,
    theta_head,
    theta_limit,
) -> dict:
    """Evaluate the continuous Rules 14-15 right-turn duty for one target."""
    relative_position = _finite_array("relative_position", relative_position, (2,))
    own_velocity = _finite_array("own_velocity", own_velocity, (2,))
    target_velocity = _finite_array("target_velocity", target_velocity, (2,))
    try:
        d_safe, tcpa_horizon, kappa_beta, kappa_time, theta_head, theta_limit = map(
            float,
            (d_safe, tcpa_horizon, kappa_beta, kappa_time, theta_head, theta_limit),
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("COLREGs parameters must be real numbers") from exc
    values = np.array([d_safe, tcpa_horizon, kappa_beta, kappa_time, theta_head, theta_limit])
    if (
        not np.all(np.isfinite(values))
        or d_safe <= 0.0
        or tcpa_horizon <= 0.0
        or kappa_beta <= 0.0
        or kappa_time <= 0.0
        or not 0.0 < theta_head < theta_limit < math.pi
    ):
        raise ValueError("invalid COLREGs parameters")

    beta = math.atan2(float(relative_position[1]), float(relative_position[0]))
    psi_head = _sigmoid(kappa_beta * (math.cos(beta) - math.cos(theta_head)))
    psi_crossing = _sigmoid(kappa_beta * (-beta - theta_head)) * _sigmoid(
        kappa_beta * (beta + theta_limit)
    )
    closing_velocity = own_velocity - target_velocity
    speed_squared = float(closing_velocity @ closing_velocity)
    if speed_squared <= 1e-12:
        tcpa = 0.0
        dcpa = float(np.linalg.norm(relative_position))
        risk = 0.0
    else:
        tcpa = float(relative_position @ closing_velocity / speed_squared)
        dcpa = float(np.linalg.norm(relative_position - closing_velocity * tcpa))
        risk = max(0.0, 1.0 - dcpa / d_safe)
        risk *= _sigmoid(kappa_time * tcpa) * _sigmoid(kappa_time * (tcpa_horizon - tcpa))
    duty = risk * (1.0 - (1.0 - psi_head) * (1.0 - psi_crossing))
    return {
        "phi": float(np.clip(duty, 0.0, 1.0)),
        "beta": float(beta),
        "psi_head": float(psi_head),
        "psi_crossing": float(psi_crossing),
        "risk": float(np.clip(risk, 0.0, 1.0)),
        "tcpa": float(tcpa),
        "dcpa": float(dcpa),
    }


def aggregate_colregs_duty(duties) -> float:
    try:
        duties = np.asarray(list(duties), dtype=float).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("COLREGs duties must be real numbers") from exc
    if not np.all(np.isfinite(duties)) or np.any(duties < 0.0) or np.any(duties > 1.0):
        raise ValueError("COLREGs duties must lie in [0, 1]")
    return float(1.0 - np.prod(1.0 - duties))


def colregs_reference_control(
    *,
    nominal_control,
    aggregate_duty,
    turn_accel,
    yaw_control_gain,
    reference_scale=1.0,
) -> np.ndarray:
    nominal_control = _finite_array("nominal_control", nominal_control, (2,))
    try:
        aggregate_duty = float(aggregate_duty)
        turn_accel = float(turn_accel)
        yaw_control_gain = float(yaw_control_gain)
        reference_scale = float(reference_scale)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("COLREGs reference parameters must be real numbers") from exc
    if (
        not np.all(
            np.isfinite(
                [aggregate_duty, turn_accel, yaw_control_gain, reference_scale]
            )
        )
        or not 0.0 <= aggregate_duty <= 1.0
        or turn_accel <= 0.0
        or yaw_control_gain <= 0.0
        or not 0.0 <= reference_scale <= 1.0
    ):
        raise ValueError("invalid COLREGs reference parameters")
    reference = nominal_control.copy()
    reference[1] -= (
        reference_scale * aggregate_duty * turn_accel / yaw_control_gain
    )
    return reference
