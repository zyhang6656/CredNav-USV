"""Joint max-min LP, complete low-dimensional dual vertices and hard QP."""

from itertools import combinations, product

import numpy as np
from scipy.optimize import linprog

from .model import CoreCBFDomainError


def minimum_first_slack(nominal, weights, a, rhs, lower, upper):
    """Return None unless the bounded hard LP is confirmed infeasible."""
    bounds = list(zip(lower, upper))
    hard = linprog([0.0, 0.0], A_ub=-a, b_ub=-rhs, bounds=bounds, method="highs")
    if hard.status != 2:
        return None
    n = len(rhs)
    minimum = linprog(
        np.r_[0.0, 0.0, np.ones(n)],
        A_ub=np.c_[-a, -np.eye(n)],
        b_ub=-rhs,
        bounds=bounds + [(0, None)] * n,
        method="highs",
    )
    if not minimum.success:
        raise CoreCBFDomainError("minimum_slack_lp_failed")
    # Sum of positive deficits is the maximum of all subset sums. Add
    # violated subset inequalities until the closest control meets the LP optimum.
    rows = []
    limits = []
    seen = set()
    tau = np.clip(nominal, lower, upper)
    while True:
        deficits = np.maximum(rhs - a @ tau, 0.0)
        if deficits.sum() <= minimum.fun + 1e-7:
            return tau, deficits, float(minimum.fun)
        subset = tuple(np.flatnonzero(deficits > 0))
        if subset in seen:
            raise CoreCBFDomainError("minimum_slack_residual_failed")
        seen.add(subset)
        rows.append(a[list(subset)].sum(axis=0))
        limits.append(rhs[list(subset)].sum() - minimum.fun)
        tau = project_qp(
            nominal, weights, np.asarray(rows), np.asarray(limits), lower, upper
        )


def _raw_joint_lp(H, b, a, lower, upper):
    """Equation (7) with original inequality directions, including zero H."""
    bounds = list(zip(lower, upper))
    options = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
    primary = linprog(
        [0.0, 0.0, -1.0],
        A_ub=np.column_stack((-a, H)),
        b_ub=b,
        bounds=bounds + [(None, None)],
        method="highs",
        options=options,
    )
    if not primary.success:
        reason = {2: "common_margin_infeasible", 3: "common_margin_unbounded"}.get(
            primary.status, "lp_failed"
        )
        raise CoreCBFDomainError(reason, {"H": H.tolist(), "message": primary.message})
    value = float(primary.x[2])
    face_rhs = b - H * value
    face = linprog(
        [1.0, 0.0],
        A_ub=-a,
        b_ub=face_rhs,
        bounds=bounds,
        method="highs",
        options=options,
    )
    if not face.success:
        raise CoreCBFDomainError("lp_face_failed", {"message": face.message})
    last = linprog(
        [0.0, 1.0],
        A_ub=-a,
        b_ub=face_rhs,
        bounds=[(face.x[0], face.x[0]), bounds[1]],
        method="highs",
        options=options,
    )
    if not last.success:
        raise CoreCBFDomainError("lp_selection_failed", {"message": last.message})
    residual = b + a @ last.x - H * value
    tolerance = 1e-8 * (1 + abs(b) + abs(H * value) + abs(a) @ abs(last.x))
    if np.any(residual < -tolerance):
        raise CoreCBFDomainError("lp_residual_failed")
    return dict(
        value=value, control=last.x, active=np.flatnonzero(residual <= tolerance)
    )


def joint_lp(H, b, a, lower, upper):
    H, b, a = np.asarray(H), np.asarray(b), np.asarray(a)
    if np.any(H <= 0):
        return _raw_joint_lp(H, b, a, lower, upper)
    zeta = a / H[:, None]
    intercept = b / H
    matrix = np.column_stack((-zeta, np.ones(len(H))))
    bounds = [*zip(lower, upper), (None, None)]
    opts = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
    primary = linprog(
        [0.0, 0.0, -1.0],
        A_ub=matrix,
        b_ub=intercept,
        bounds=bounds,
        method="highs",
        options=opts,
    )
    if not primary.success:
        raise CoreCBFDomainError("lp_failed", {"message": primary.message})
    value = float(primary.x[2])
    # Lexicographic selection on the optimal face, independent of alpha and policy.
    face = linprog(
        [1.0, 0.0],
        A_ub=-zeta,
        b_ub=intercept - value,
        bounds=list(zip(lower, upper)),
        method="highs",
        options=opts,
    )
    if not face.success:
        raise CoreCBFDomainError("lp_face_failed", {"message": face.message})
    last = linprog(
        [0.0, 1.0],
        A_ub=-zeta,
        b_ub=intercept - value,
        bounds=[(face.x[0], face.x[0]), (lower[1], upper[1])],
        method="highs",
        options=opts,
    )
    if not last.success:
        raise CoreCBFDomainError("lp_selection_failed", {"message": last.message})
    tau = last.x
    rows = intercept + zeta @ tau
    tol = 1e-8 * (1 + abs(value))
    if (
        np.min(rows) < value - tol
        or np.any(tau < lower - 1e-8)
        or np.any(tau > upper + 1e-8)
    ):
        raise CoreCBFDomainError("lp_residual_failed")
    # Re-evaluate at the actually selected feasible input; do not overstate the margin.
    value = float(np.min(rows))
    active = np.flatnonzero(rows - value <= tol)
    return dict(value=value, control=tau, active=active)


def dual_vertices(zeta, control, lower, upper, active):
    active = np.asarray(active, dtype=int)
    corners = np.array(list(product(*zip(lower, upper))))
    normals = (corners - control) @ np.asarray(zeta)[active].T
    # Rank <=2: at any vertex at most 3 nonzero lambda components. Enumerate
    # supports and the remaining binding corner inequalities plus sum(lambda)=1.
    m = len(active)
    vertices = []
    for size in range(1, min(3, m) + 1):
        for support in combinations(range(m), size):
            for binding in combinations(range(4), size - 1):
                A = np.vstack((np.ones(size), normals[np.ix_(binding, support)]))
                scales = np.maximum(np.linalg.norm(A, axis=1), 1e-30)
                A = A / scales[:, None]
                rhs = np.r_[1.0, np.zeros(size - 1)] / scales
                if np.linalg.matrix_rank(A, tol=1e-11) < size:
                    continue
                w = np.linalg.solve(A, rhs)
                full = np.zeros(m)
                full[list(support)] = w
                scale = 1 + np.max(np.abs(normals))
                if np.min(w) < -1e-9 or np.max(normals @ full) > 1e-9 * scale:
                    continue
                full = np.maximum(full, 0)
                full /= np.sum(full)
                padded = np.zeros(len(zeta))
                padded[active] = full
                if not any(
                    np.allclose(padded, old, rtol=1e-8, atol=1e-9) for old in vertices
                ):
                    vertices.append(padded)
    if not vertices:
        raise CoreCBFDomainError("dual_vertices_empty")
    return np.array(vertices)


def project_qp(nominal, weights, A, b, lower, upper):
    """Exact candidate enumeration for a strictly convex two-input hard QP.

    Candidates are the free optimum, weighted projections on each edge and
    all pairwise intersections. No slack variables or relaxed fallback.
    """
    nominal, weights = (
        np.asarray(nominal, dtype=float),
        np.asarray(weights, dtype=float),
    )
    A = np.vstack((np.asarray(A, dtype=float), np.eye(2), -np.eye(2)))
    b = np.r_[np.asarray(b, dtype=float), lower, -np.asarray(upper)]
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)):
        raise CoreCBFDomainError("nonfinite_qp")
    norms = np.linalg.norm(A, axis=1)
    zero = norms <= 1e-30
    if np.any(b[zero] > 1e-10):
        raise CoreCBFDomainError("qp_infeasible")
    A, b = A[~zero] / norms[~zero, None], b[~zero] / norms[~zero]
    candidates = [nominal]
    inv = 1 / weights
    for row, rhs in zip(A, b):
        candidates.append(
            nominal + (rhs - row @ nominal) / (row @ (inv * row)) * inv * row
        )
    for i, j in combinations(range(len(A)), 2):
        mat = A[[i, j]]
        if abs(np.linalg.det(mat)) > 1e-12:
            candidates.append(np.linalg.solve(mat, b[[i, j]]))
    feasible = [
        x for x in candidates if np.all(np.isfinite(x)) and np.min(A @ x - b) >= -1e-8
    ]
    if not feasible:
        raise CoreCBFDomainError("qp_infeasible")
    return min(feasible, key=lambda x: float(weights @ (x - nominal) ** 2)).copy()
