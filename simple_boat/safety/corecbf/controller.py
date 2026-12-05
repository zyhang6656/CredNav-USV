"""Strict corecbf hard-constraint controller with persistent c_bar and theta.

The continuous-time theorem is conditional. Numerical substeps and KF jumps
are explicitly diagnosed; this class does not claim a hybrid-system proof.
"""

import math
import time

import numpy as np

from .barrier import barrier_terms
from .certificate import derivative_rows, physical_K
from .feasibility import dual_vertices, joint_lp, minimum_first_slack, project_qp
from .integration import rk4_ship, semi_implicit_ship
from .model import (
    CoreCBFConfig,
    CoreCBFDomainError,
    input_rectangle,
    state_arrays,
    validate_params,
)


class CoreCBFController:
    def __init__(self, params, config=None):
        self.params = dict(params)
        self.config = CoreCBFConfig() if config is None else config
        self.config.validate()
        validate_params(self.params)
        self.lower, self.upper = input_rectangle(
            self.params,
            self.config.lower,
            self.config.upper,
            self.config.independent_inputs,
        )
        self.reset()

    def reset(self):
        self.theta = float(self.config.theta0)
        self.confidence = float(self.config.confidence0)

    def _evaluate(self, ship, targets, confidence, nominal, cbar, theta):
        try:
            return self._evaluate_hard(ship, targets, confidence, nominal, cbar, theta)
        except CoreCBFDomainError as exc:
            if self.config.integration_method != "semi_implicit" or exc.reason not in (
                "F_nonpositive",
                "common_margin_infeasible",
                "qp_infeasible",
            ):
                raise
            cfg = self.config
            t = barrier_terms(ship, targets, self.params, cfg)
            H, a = t["H"], t["a"]
            alpha = cfg.alpha0 * math.sqrt(cbar)
            rhs = -t["b"] - alpha * H
            reference = np.clip(nominal, self.lower, self.upper)
            result = minimum_first_slack(
                reference, cfg.weights, a, rhs, self.lower, self.upper
            )
            if result is None:
                raise
            tau, slacks, minimum = result
            residual = a @ tau - rhs
            if np.any(tau < self.lower - 1e-8) or np.any(tau > self.upper + 1e-8):
                raise CoreCBFDomainError("minimum_slack_input_bounds")
            return dict(
                control=tau,
                diagnostics=dict(
                    execution_mode="first_minimum_slack",
                    H=H.tolist(),
                    min_H=float(min(H)),
                    F=None,
                    min_F=None,
                    Y=None,
                    min_Y=None,
                    theta=theta,
                    theta_dot=0.0,
                    c_bar=cbar,
                    alpha=alpha,
                    alpha_dot=0.5
                    * cfg.omega_c
                    * (cfg.alpha0**2 * confidence / alpha - alpha),
                    first_residuals=residual.tolist(),
                    min_first_residual=float(min(residual)),
                    second_residuals=[],
                    min_second_residual=None,
                    minimum_slack_sum=minimum,
                    first_slacks=slacks.tolist(),
                    nominal_raw=np.asarray(nominal).tolist(),
                    nominal_limited=reference.tolist(),
                    nominal_projected=bool(np.any(reference != nominal)),
                    control=tau.tolist(),
                ),
            )

    def _evaluate_hard(self, ship, targets, confidence, nominal, cbar, theta):
        started = time.perf_counter()
        ship, targets = state_arrays(
            ship, targets, allow_empty=self.config.gate_targets
        )
        if not math.isfinite(confidence) or not 0 < confidence <= 1:
            raise CoreCBFDomainError("invalid_confidence", {"c_k": confidence})
        nominal = np.asarray(nominal, dtype=float)
        if nominal.shape != (2,) or not np.all(np.isfinite(nominal)):
            raise CoreCBFDomainError("invalid_nominal_control")
        if not math.isfinite(theta) or not math.isfinite(cbar) or not 0 < cbar <= 1:
            raise CoreCBFDomainError("invalid_auxiliary_state")
        cfg = self.config
        alpha = cfg.alpha0 * math.sqrt(cbar)
        alpha_dot = 0.5 * cfg.omega_c * (cfg.alpha0**2 * confidence / alpha - alpha)
        if not len(targets):
            tau = np.clip(nominal, self.lower, self.upper)
            return dict(
                control=tau,
                diagnostics=dict(
                    H=[],
                    min_H=None,
                    F=None,
                    min_F=None,
                    Y=None,
                    min_Y=None,
                    c_bar=cbar,
                    theta=theta,
                    theta_dot=0.0,
                    alpha=alpha,
                    alpha_dot=alpha_dot,
                    first_residuals=[],
                    second_residuals=[],
                    min_first_residual=None,
                    min_second_residual=None,
                    boundary_condition_margin=None,
                    boundary_condition_holds=None,
                    no_gated_targets=True,
                    nominal_raw=nominal.tolist(),
                    nominal_limited=tau.tolist(),
                    nominal_projected=bool(np.any(tau != nominal)),
                    control=tau.tolist(),
                    total_ms=(time.perf_counter() - started) * 1000,
                ),
            )
        terms = barrier_terms(ship, targets, self.params, cfg)
        H, b, a = terms["H"], terms["b"], terms["a"]
        lp_start = time.perf_counter()
        try:
            lp = joint_lp(H, b, a, self.lower, self.upper)
        except CoreCBFDomainError as exc:
            if (
                exc.reason != "common_margin_unbounded"
                or cfg.integration_method != "semi_implicit"
            ):
                raise
            # The sampled execution rule keeps all first-layer rows. With no
            # finite F there is no auxiliary derivative; hold theta for this step.
            reference = np.clip(nominal, self.lower, self.upper)
            rhs = -b - alpha * H
            tau = project_qp(reference, cfg.weights, a, rhs, self.lower, self.upper)
            residual = a @ tau - rhs
            if (
                min(residual) < -1e-7
                or np.any(tau < self.lower - 1e-8)
                or np.any(tau > self.upper + 1e-8)
            ):
                raise CoreCBFDomainError(
                    "qp_residual_failed", {"first": residual.tolist()}
                )
            return dict(
                control=tau,
                diagnostics=dict(
                    H=H.tolist(),
                    min_H=float(min(H)),
                    F=None,
                    min_F=None,
                    Y=None,
                    min_Y=None,
                    theta=theta,
                    theta_dot=0.0,
                    c_bar=cbar,
                    alpha=alpha,
                    alpha_dot=alpha_dot,
                    first_residuals=residual.tolist(),
                    min_first_residual=float(min(residual)),
                    second_residuals=[],
                    min_second_residual=None,
                    nominal_raw=nominal.tolist(),
                    nominal_limited=reference.tolist(),
                    nominal_projected=bool(np.any(reference != nominal)),
                    control=tau.tolist(),
                    execution_mode="first_only_unbounded",
                    total_ms=(time.perf_counter() - started) * 1000,
                ),
            )
        lp_ms = (time.perf_counter() - lp_start) * 1000
        A, tau_star = lp["value"], lp["control"]
        F = A + alpha
        if not math.isfinite(F) or F <= 0:
            raise CoreCBFDomainError(
                "F_nonpositive", {"F": F, "H": H.tolist(), "A": A, "alpha": alpha}
            )
        logY = theta + math.log(F)
        required_logY = math.log(cfg.epsilon / cfg.kappa_f)
        auxiliary_margin_holds = logY >= required_logY
        if cfg.target_accel_bound > 0 and np.any(
            terms["relative_speed"][lp["active"]] <= 1e-12
        ):
            raise CoreCBFDomainError(
                "active_zero_relative_speed", {"active": lp["active"].tolist()}
            )
        active = lp["active"]
        mixed_active = bool(np.any(H[active] <= 0))
        if mixed_active:
            # Differentiate (7) directly on a unique regular optimal basis.
            # Target multipliers multiply d(N_i - A*H_i), without division by H_i.
            matrix = np.column_stack((-a[active], H[active]))
            for axis in range(2):
                for bound, sign in ((self.lower, -1.0), (self.upper, 1.0)):
                    if abs(tau_star[axis] - bound[axis]) <= 1e-8:
                        row = np.zeros(3)
                        row[axis] = sign
                        matrix = np.vstack((matrix, row))
            if matrix.shape != (3, 3) or np.linalg.matrix_rank(matrix) != 3:
                raise CoreCBFDomainError("mixed_margin_degenerate_basis")
            multipliers = np.linalg.solve(matrix.T, [0.0, 0.0, 1.0])
            if min(multipliers) <= 0:
                raise CoreCBFDomainError("mixed_margin_nonregular_basis")
            lam = np.zeros((1, len(H)))
            lam[0, active] = multipliers[: len(active)]
            D, k = derivative_rows(
                ship, targets, tau_star, self.params, cfg, lam, alpha_dot, raw_margin=A
            )
        else:
            slopes = np.zeros_like(a)
            slopes[active] = a[active] / H[active, None]
            lam = dual_vertices(slopes, tau_star, self.lower, self.upper, active)
            D, k = derivative_rows(
                ship, targets, tau_star, self.params, cfg, lam, alpha_dot
            )
        DM = float(np.min(D))
        try:
            epsilon_scaled = cfg.epsilon * math.exp(-theta)
            Y = math.exp(logY) if logY <= math.log(np.finfo(float).max) else None
        except OverflowError as exc:
            raise CoreCBFDomainError("auxiliary_numeric_range") from exc
        if not math.isfinite(epsilon_scaled):
            raise CoreCBFDomainError("auxiliary_numeric_range")
        first_rhs = -b - alpha * H
        second_rhs = epsilon_scaled - D + DM + k @ tau_star - cfg.kappa_f * F
        nominal_limited = np.clip(nominal, self.lower, self.upper)
        qp_start = time.perf_counter()
        execution_mode = "two_layers"
        try:
            tau = project_qp(
                nominal_limited,
                cfg.weights,
                np.vstack((a, k)),
                np.r_[first_rhs, second_rhs],
                self.lower,
                self.upper,
            )
        except CoreCBFDomainError as exc:
            if (
                exc.reason != "qp_infeasible"
                or cfg.integration_method != "semi_implicit"
            ):
                raise
            tau = project_qp(
                nominal_limited, cfg.weights, a, first_rhs, self.lower, self.upper
            )
            execution_mode = "first_only_joint_conflict"
        qp_ms = (time.perf_counter() - qp_start) * 1000
        first = a @ tau - first_rhs
        second = k @ tau - second_rhs
        # The actual solve and its residual check use the scaled rows. Only
        # materialize original-unit diagnostics when representable.
        second_original = None
        if theta <= math.log(np.finfo(float).max):
            with np.errstate(over="ignore", invalid="ignore"):
                values = (
                    math.exp(theta) * (D - DM + k @ (tau - tau_star) + cfg.kappa_f * F)
                    - cfg.epsilon
                )
            if np.all(np.isfinite(values)):
                second_original = values.tolist()
        # First-layer units and equation (21) divided by exp(theta).
        # No tolerance, QP coefficient, candidate or control input is changed.
        if (
            np.min(first) < -1e-7
            or (execution_mode == "two_layers" and np.min(second) < -1e-7)
            or np.any(tau < self.lower - 1e-8)
            or np.any(tau > self.upper + 1e-8)
        ):
            raise CoreCBFDomainError(
                "qp_residual_failed",
                {"first": first.tolist(), "second": second.tolist()},
            )
        # tau_star is the theorem's witness: validate it independently.
        witness_feasible = bool(
            np.min(a @ tau_star - first_rhs) >= -1e-7
            and np.min(k @ tau_star - second_rhs) >= -1e-7
        )
        if (
            execution_mode == "two_layers"
            and np.all(H > 0)
            and auxiliary_margin_holds
            and not witness_feasible
        ):
            raise CoreCBFDomainError("lp_witness_failed")
        alpha_boundary = -A
        physical_margin = None
        K = np.full(len(H), np.nan)
        if not mixed_active and 0 < alpha_boundary <= cfg.alpha0:
            for i in lp["active"]:
                K[i] = physical_K(ship, targets[i], tau_star, self.params, cfg)
            physical_margin = float(
                np.min(lam[:, lp["active"]] @ (K[lp["active"]] / H[lp["active"]]))
                - alpha_boundary**2
                - 0.5 * cfg.omega_c * alpha_boundary
            )
        diagnostics = dict(
            H=H.tolist(),
            min_H=float(np.min(H)),
            F=float(F),
            Y=Y,
            logY=logY,
            alpha=alpha,
            execution_mode=execution_mode,
            required_logY=required_logY,
            auxiliary_margin_holds=bool(auxiliary_margin_holds),
            lp_witness_feasible=witness_feasible,
            alpha_dot=alpha_dot,
            c_bar=cbar,
            theta=theta,
            D_M=DM,
            theta_dot=-DM / F,
            A=float(A),
            tau_star=tau_star.tolist(),
            active=lp["active"].tolist(),
            raw_margin_multipliers=mixed_active,
            dual_vertices=lam.tolist(),
            dual_vertex_count=len(lam),
            derivative_row_count=len(D),
            first_residuals=first.tolist(),
            second_residuals=second.tolist(),
            second_residuals_original=second_original,
            min_first_residual=float(np.min(first)),
            min_second_residual=float(np.min(second)),
            second_residual_convention="equation_21_divided_by_exp_theta",
            nominal_raw=nominal.tolist(),
            nominal_limited=nominal_limited.tolist(),
            control=tau.tolist(),
            nominal_projected=bool(np.any(nominal_limited != nominal)),
            input_saturated=bool(
                np.any(np.isclose(tau, self.lower, atol=1e-7))
                or np.any(np.isclose(tau, self.upper, atol=1e-7))
            ),
            boundary_condition_margin=physical_margin,
            boundary_condition_checked=physical_margin is not None,
            boundary_condition_holds=None
            if physical_margin is None
            else physical_margin >= 0,
            lp_ms=lp_ms,
            qp_ms=qp_ms,
            total_ms=(time.perf_counter() - started) * 1000,
            guarantee="continuous_interval_conditions_only; KF jumps and discretization require separate checks",
        )
        return dict(control=tau, diagnostics=diagnostics)

    def check(self, ship, targets, confidence, nominal):
        """Evaluate a current or KF-corrected state without mutating auxiliary state."""
        return self._evaluate(
            ship, targets, confidence, nominal, self.confidence, self.theta
        )

    def advance(self, ship, targets, confidence, nominal, dt):
        """Commit one sampling interval only after all substeps pass domain checks."""
        if self.config.integration_method == "semi_implicit":
            return self._advance_semi_implicit(ship, targets, confidence, nominal, dt)
        ship, targets = state_arrays(ship, targets)
        ship, targets = ship.copy(), targets.copy()
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        count = int(math.ceil(dt / self.config.substep - 1e-12))
        h = dt / count
        cbar, theta = self.confidence, self.theta
        samples = []
        started = time.perf_counter()
        for step in range(count):
            checked = self._evaluate(ship, targets, confidence, nominal, cbar, theta)
            tau = checked["control"]
            diag = checked["diagnostics"]
            diag["substep"] = step
            diag["time_offset"] = step * h
            diag["ship"] = ship.tolist()
            diag["min_predicted_distance"] = float(
                np.min(np.linalg.norm(targets[:, :2] - ship[:2], axis=1))
            )
            samples.append(diag)
            ship = rk4_ship(ship, tau, h, self.params)
            targets[:, :2] += h * targets[:, 2:]
            cbar = confidence + (cbar - confidence) * math.exp(-self.config.omega_c * h)
            theta += h * diag["theta_dot"]
            if not math.isfinite(theta):
                raise CoreCBFDomainError("auxiliary_numeric_range")
        endpoint = self._evaluate(ship, targets, confidence, nominal, cbar, theta)
        self.confidence, self.theta = cbar, theta
        diagnostic = dict(endpoint["diagnostics"])
        diagnostic.update(
            min_H=min(d["min_H"] for d in samples + [endpoint["diagnostics"]]),
            min_F=min(d["F"] for d in samples + [endpoint["diagnostics"]]),
            min_Y=min(
                (
                    d["Y"]
                    for d in samples + [endpoint["diagnostics"]]
                    if d["Y"] is not None
                ),
                default=None,
            ),
            min_first_residual=min(d["min_first_residual"] for d in samples),
            min_second_residual=min(d["min_second_residual"] for d in samples),
            substeps=count,
            total_ms=(time.perf_counter() - started) * 1000,
            control=tau.tolist(),
            endpoint_control=endpoint["control"].tolist(),
        )
        return dict(
            ship=ship,
            targets=targets,
            control=tau,
            diagnostics=diagnostic,
            samples=samples,
        )

    def _advance_semi_implicit(self, ship, targets, confidence, nominal, dt):
        ship, targets = state_arrays(
            ship, targets, allow_empty=self.config.gate_targets
        )
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        checked = self.check(ship, targets, confidence, nominal)
        tau = checked["control"]
        sample = dict(checked["diagnostics"])
        mode = sample.get(
            "execution_mode", "no_targets" if not len(targets) else "two_layers"
        )
        executed_slack = dict(
            executed_first_slacks=sample.get("first_slacks", []),
            executed_minimum_slack_sum=sample.get("minimum_slack_sum", 0.0),
        )
        sample.update(substep=0, time_offset=0.0, ship=ship.tolist())
        next_ship = semi_implicit_ship(ship, tau, dt, self.params)
        next_targets = targets.copy()
        next_targets[:, :2] += dt * next_targets[:, 2:]
        cbar = confidence + (self.confidence - confidence) * math.exp(
            -self.config.omega_c * dt
        )
        theta = self.theta + dt * sample["theta_dot"]
        # Only the current sampled QP determines the executed input. The CV
        # endpoint is not the next posterior and cannot veto this valid step.
        try:
            endpoint = self._evaluate(
                next_ship, next_targets, confidence, nominal, cbar, theta
            )
            endpoint_check = dict(success=True, diagnostics=endpoint["diagnostics"])
        except CoreCBFDomainError as exc:
            endpoint = None
            endpoint_check = dict(
                success=False, reason=exc.reason, diagnostics=exc.diagnostics
            )
        self.confidence, self.theta = cbar, theta
        if endpoint is None:
            diagnostic = dict(sample)
            diagnostic.update(
                **executed_slack,
                substeps=1,
                executed_mode=mode,
                control=tau.tolist(),
                endpoint_control=None,
                endpoint_check=endpoint_check,
                diagnostic_state="executed_sample",
                min_F=sample["F"],
                min_Y=sample["Y"],
            )
            return dict(
                ship=next_ship,
                targets=next_targets,
                control=tau,
                diagnostics=diagnostic,
                samples=[sample],
            )
        diagnostic = dict(endpoint["diagnostics"])
        diagnostic.update(
            **executed_slack,
            substeps=1,
            executed_mode=mode,
            control=tau.tolist(),
            endpoint_control=endpoint["control"].tolist(),
            endpoint_check=endpoint_check,
            min_F=min(
                (f for f in (sample["F"], diagnostic["F"]) if f is not None),
                default=None,
            ),
            min_Y=min(
                (y for y in (sample["Y"], diagnostic["Y"]) if y is not None),
                default=None,
            ),
            min_H=min(sample["min_H"], diagnostic["min_H"]) if len(targets) else None,
            min_first_residual=sample["min_first_residual"],
            min_second_residual=sample["min_second_residual"],
        )
        return dict(
            ship=next_ship,
            targets=next_targets,
            control=tau,
            diagnostics=diagnostic,
            samples=[sample],
        )
