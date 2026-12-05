"""Finite derivative rows (10) and physical boundary diagnostic (16)-(17)."""

from itertools import product

import numpy as np
import torch

from .barrier import _geometry, normalized_gradients
from .model import CoreCBFDomainError, dynamics


def physical_K(ship, target, control, params, cfg):
    z = torch.tensor(np.r_[ship, target], dtype=torch.float64, requires_grad=True)
    tau = torch.tensor(control, dtype=torch.float64)
    t = _geometry(z, params, cfg, tau)
    zd = torch.tensor(
        np.r_[dynamics(ship, control, params), target[2:], 0.0, 0.0],
        dtype=torch.float64,
    )
    derivative = lambda value: float(
        torch.autograd.grad(value, z, retain_graph=True)[0] @ zd
    )
    adot = np.array([derivative(t["acc"][j]) for j in range(2)])
    gdd = derivative(t["gd"])
    scalar = lambda name: float(t[name].detach())
    vector = lambda name: t[name].detach().numpy()
    q, w, acc, e, ep = (vector(k) for k in ("q", "w", "acc", "e", "ep"))
    d, vp, vt, chi, delta, g, gb, gd, vpd, vtd = (
        scalar(k)
        for k in ("d", "vp", "vt", "chi", "delta", "g", "gb", "gd", "vpd", "vtd")
    )
    cross = lambda a, b: a[0] * b[1] - a[1] * b[0]
    norm = np.linalg.norm
    abar, R = cfg.target_accel_bound, cfg.safety_distance
    Egeom = (
        2 * abs(cross(q, w)) / R**2 * (abs(cross(w, acc)) + abs(cross(q, adot)))
        + 2 * abs(w @ adot)
        + 2 * abar * (norm(acc) + d * abs(cross(q, acc)) / R**2)
    )
    Eparallel = 2 * (vp <= 0) * abar * abs(vpd) + 2 * abs(min(vp, 0)) * (
        2 * abs(vt) * (abs(vtd) + abar) / d
        + vt**2 * abs(vp) / d**2
        + abs(vt) * norm(acc) / d
        + norm(adot)
    )
    Erob = (
        2
        * abar
        * (abs(vpd) + abar + chi * (abs(vtd) + abar) + 2 * d * abs(vp * vt) / R**2)
    )
    return float(
        2 * d * d / R**2 * (ep @ acc) ** 2
        - 2 * norm(acc) ** 2
        + 2 * g * vp**2
        - Egeom
        - Eparallel
        - Erob
        - 2 * delta * g * vpd
        - 4 * delta * vp * gd
        + delta**2 * gdd
        - abar * norm(2 * delta * g * e + delta**2 * gb / d * ep)
    )


def derivative_rows(
    ship, targets, control, params, cfg, weights, alpha_dot, raw_margin=None
):
    support = np.flatnonzero(np.any(weights > 1e-12, axis=0))
    gradients = {
        i: normalized_gradients(ship, targets[i], control, params, cfg, raw_margin)
        for i in support
    }
    xd = dynamics(ship, control, params)
    D, k = [], []
    for lam in weights:
        ids = np.flatnonzero(lam > 1e-12)
        for combination in product(*(gradients[i] for i in ids)):
            rowD = float(alpha_dot)
            rowk = np.zeros(2)
            for i, grad in zip(ids, combination):
                rowD += lam[i] * (
                    grad[:6] @ xd
                    + grad[6:8] @ targets[i, 2:]
                    - cfg.target_accel_bound * np.linalg.norm(grad[8:10])
                )
                rowk += lam[i] * np.array(
                    [grad[3] / params["m11"], grad[5] / params["m33"]]
                )
            D.append(rowD)
            k.append(rowk)
    D, k = np.array(D), np.array(k)
    if not len(D) or not np.all(np.isfinite(D)) or not np.all(np.isfinite(k)):
        raise CoreCBFDomainError("invalid_derivative_rows")
    return D, k
