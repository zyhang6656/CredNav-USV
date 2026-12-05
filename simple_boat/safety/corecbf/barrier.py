"""Equations (3)-(6), (14a); fixed-input branch-local autodiff of N/H.

Torch is already a project dependency. All calculations here use float64 on
CPU. LP solutions are constants; autograd never differentiates an optimizer.
"""

import math

import numpy as np
import torch

from .model import CoreCBFDomainError, state_arrays


def _geometry(z, params, cfg, tau):
    psi, u, v, r = z[2:6]
    cs, sn = torch.cos(psi), torch.sin(psi)
    Q = torch.stack((torch.stack((cs, -sn)), torch.stack((sn, cs))))
    q = z[6:8] - z[:2]
    d = torch.linalg.vector_norm(q)
    e = q / d
    ep = torch.stack((-e[1], e[0]))
    w = Q @ z[3:5] - z[8:10]
    vp, vt = e @ w, ep @ w
    # sin/cos beta without angle wrapping or an atan2 branch cut.
    sb, cb = ep @ (-Q[:, 0]), e @ Q[:, 0]
    delta = d - cfg.safety_distance
    chi = (d * d - cfg.safety_distance**2) / cfg.safety_distance**2
    root = torch.sqrt(r * r + math.pi * cfg.alpha_r)
    denom = root + r * sb
    g = cfg.alpha_r**2 / denom**2
    gr = -2 * g * (r / root + sb) / denom
    gb = -2 * g * r * cb / denom
    m11, m22, m33 = (params[k] for k in ("m11", "m22", "m33"))
    ud = (m22 * v * r + params["x_u"] * u + tau[0]) / m11
    vd = (-m11 * u * r + params["y_v"] * v) / m22
    rd = (
        (m11 - m22) * u * v
        + params["n_r"] * (1 + params.get("yaw_nonlinear", 10.0) * torch.abs(r)) * r
        + tau[1]
    ) / m33
    acc = Q @ torch.stack((ud - r * v, vd + r * u))
    vpd = -vt * vt / d + e @ acc
    vtd = vp * vt / d + ep @ acc
    bd = -vt / d - r
    gd = gr * rd + gb * bd
    H = chi * vt * vt - torch.clamp(vp, min=0) ** 2 + delta * torch.abs(delta) * g
    return dict(
        q=q,
        d=d,
        e=e,
        ep=ep,
        w=w,
        vp=vp,
        vt=vt,
        delta=delta,
        chi=chi,
        g=g,
        gr=gr,
        gb=gb,
        acc=acc,
        vpd=vpd,
        vtd=vtd,
        bd=bd,
        gd=gd,
        rd=rd,
        ud=ud,
        vd=vd,
        Q=Q,
        H=H,
    )


def _N(t, cfg, radial_branch=None, norm_branch=None):
    vp, vt = t["vp"], t["vt"]
    negative = (float(vp.detach()) < 0) if radial_branch is None else radial_branch
    vm = vp if negative else vp * 0
    if norm_branch is None:
        norm = torch.sqrt(torch.clamp(vp, min=0) ** 2 + (t["chi"] * vt) ** 2)
    else:
        norm = norm_branch * t["chi"] * vt
    cross = lambda a, b: a[0] * b[1] - a[1] * b[0]
    return (
        2 * cross(t["q"], t["w"]) * cross(t["q"], t["acc"]) / cfg.safety_distance**2
        - 2 * t["w"] @ t["acc"]
        + 2 * vm * t["vpd"]
        - 2 * t["delta"] * vp * t["g"]
        + t["delta"] ** 2 * t["gd"]
        - 2 * cfg.target_accel_bound * norm
    )


def barrier_terms(ship, targets, params, cfg):
    ship, targets = state_arrays(ship, targets)
    H, b, a, robust, relative = [], [], [], [], []
    for target in targets:
        if np.linalg.norm(target[:2] - ship[:2]) <= 0:
            raise CoreCBFDomainError("coincident_position")
        z = torch.tensor(np.r_[ship, target], dtype=torch.float64)
        t = _geometry(z, params, cfg, torch.zeros(2, dtype=torch.float64))
        vp, vt = float(t["vp"]), float(t["vt"])
        hu = -2 * max(vp, 0) * float(t["e"] @ t["Q"][:, 0]) + 2 * float(
            t["chi"]
        ) * vt * float(t["ep"] @ t["Q"][:, 0])
        H.append(float(t["H"]))
        b.append(float(_N(t, cfg)))
        a.append([hu / params["m11"], float(t["delta"] ** 2 * t["gr"]) / params["m33"]])
        robust.append(
            2 * cfg.target_accel_bound * math.hypot(max(vp, 0), float(t["chi"]) * vt)
        )
        relative.append(float(torch.linalg.vector_norm(t["w"])))
    result = {
        k: np.asarray(v, dtype=float)
        for k, v in dict(H=H, b=b, a=a, robust=robust, relative_speed=relative).items()
    }
    if any(not np.all(np.isfinite(v)) for v in result.values()):
        raise CoreCBFDomainError("nonfinite_barrier")
    return result


def normalized_gradients(ship, target, control, params, cfg, raw_margin=None):
    z = torch.tensor(np.r_[ship, target], dtype=torch.float64, requires_grad=True)
    tau = torch.tensor(control, dtype=torch.float64)
    t = _geometry(z, params, cfg, tau)
    if raw_margin is None and float(t["H"].detach()) <= 0:
        raise CoreCBFDomainError("H_nonpositive")
    vp, vt = float(t["vp"].detach()), float(t["vt"].detach())
    if (
        cfg.target_accel_bound > 0
        and float(torch.linalg.vector_norm(t["w"]).detach()) <= 1e-12
    ):
        raise CoreCBFDomainError("active_zero_relative_speed")
    radial = [False, True] if abs(vp) <= 1e-12 else [vp < 0]
    norm = (
        [-1, 1]
        if cfg.target_accel_bound > 0 and vp < 0 and abs(vt) <= 1e-12
        else [None]
    )
    gradients = []
    for radial_branch in radial:
        for norm_branch in norm:
            # With abar=0 eliminate the norm entirely, including its undefined gradient at zero.
            n = _N(t, cfg, radial_branch, norm_branch if cfg.target_accel_bound else 1)
            value = n / t["H"] if raw_margin is None else n - raw_margin * t["H"]
            grad = torch.autograd.grad(value, z, retain_graph=True)[0].detach().numpy()
            if not np.all(np.isfinite(grad)):
                raise CoreCBFDomainError("nonfinite_branch_gradient")
            if not any(
                np.allclose(grad, old, rtol=1e-12, atol=1e-14) for old in gradients
            ):
                gradients.append(grad)
    return np.array(gradients)
