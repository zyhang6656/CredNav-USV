"""Strict corecbf bridge to both replay environments and their current KF posterior."""

from __future__ import annotations

import time

import numpy as np

from simple_boat.safety.colregs import colregs_reference_control

from .controller import CoreCBFController
from .model import CoreCBFConfig, CoreCBFDomainError


class CoreCBFEnvAdapter:
    def __init__(self, env, config=None):
        self.env = env
        if not env.civo_shield_enabled:
            raise ValueError("corecbf requires civo_shield_enabled=True")
        if env.actuator_tau_u_dot_max is not None or env.actuator_n_dot_max:
            raise ValueError(
                "strict corecbf is incompatible with actuator rate/slew limits"
            )
        self.config = CoreCBFConfig(**dict(config or {}))
        if self.config.safety_distance < env.R_usv + env.dyn_radius:
            raise ValueError(
                "corecbf safety_distance must cover the combined physical radius"
            )
        self.controller = CoreCBFController(env.usv_params, self.config)
        if self.config.colregs_reference_scale:
            env.rc_colregs_enabled = True
        self.reset()

    def reset(self):
        self.controller.reset()
        self.target_ids = None
        self.pending = None
        self.jump = {}
        self.predicted_targets = None
        self.predicted_target_ids = None

    def snapshot(self):
        env = self.env
        ids = tuple(sorted(env.obstacle_estimates))
        if self.config.gate_targets:
            env._refresh_civo_cones()
            ids = tuple(
                i
                for i in ids
                if i in env.civo_cones and env._civo_shield_cone_is_gated(i)
            )
            self.target_ids = ids
        elif (
            not ids
            or len(ids) != env.dyn_obs_num
            or (self.target_ids is not None and ids != self.target_ids)
        ):
            raise CoreCBFDomainError(
                "target_set_changed_or_empty",
                {
                    "target_ids": ids,
                    "expected_target_ids": self.target_ids,
                },
            )
        if self.target_ids is None:
            self.target_ids = ids
        # The cache at k is the current posterior. Never consume k+1 here.
        if env.use_filter:
            targets = np.asarray(
                [env.dyn_hat_world[i][env.dyn_step] for i in ids], dtype=float
            )
        else:
            targets = np.asarray([env.dyn_pos[i, :4] for i in ids], dtype=float)
        return targets.reshape(-1, 4).copy(), float(env._compute_global_trust())

    def prepare(self):
        started = time.perf_counter_ns()
        targets, confidence = self.snapshot()
        before = None if self.pending is None else self.pending["diagnostics"]
        try:
            result = self.controller.check(
                self.env.ship_state, targets, confidence, np.zeros(2)
            )
        except CoreCBFDomainError as exc:
            if self.config.integration_method == "semi_implicit":
                # This zero-reference solve is diagnostic, not the next policy
                # control. The actual sampled solve in shield remains mandatory.
                self.jump = {
                    "before": before,
                    "after": {
                        "diagnostic_failure": exc.reason,
                        "diagnostics": exc.diagnostics,
                    },
                    "target_ids": self.target_ids,
                    "estimator_step": int(self.env.dyn_step),
                }
                self.env._last_safety_precompute_ns = time.perf_counter_ns() - started
                return
            raise CoreCBFDomainError(
                "jump_condition_failed",
                {
                    "target_ids": self.target_ids,
                    "estimator_step": int(self.env.dyn_step),
                    "cause": exc.reason,
                    "posterior": exc.diagnostics,
                    "before": before,
                },
            ) from exc
        self.jump = {
            "before": before,
            "after": result["diagnostics"],
            "target_ids": self.target_ids,
            "estimator_step": int(self.env.dyn_step),
        }
        if (
            self.predicted_targets is not None
            and self.predicted_target_ids == self.target_ids
        ):
            self.jump["posterior_prediction_error"] = (
                targets - self.predicted_targets
            ).tolist()
        self.env._last_safety_precompute_ns = time.perf_counter_ns() - started

    def shield(self, action):
        env = self.env
        started = time.perf_counter_ns()
        targets, confidence = self.snapshot()
        policy_control = env._action_to_control(action)
        nominal = policy_control
        duty = 0.0
        if self.config.colregs_reference_scale:
            env._update_colregs_signal()
            duty = env._last_colregs_aggregate_duty
            nominal = colregs_reference_control(
                nominal_control=policy_control,
                aggregate_duty=duty,
                turn_accel=env.corecbf_turn_accel,
                yaw_control_gain=1.0 / env.usv_params["m33"],
                reference_scale=self.config.colregs_reference_scale,
            )
        result = self.controller.advance(
            env.ship_state.copy(), targets, confidence, nominal, env.dt
        )
        control = np.asarray(result["control"], dtype=float)
        if self.config.independent_inputs:
            # No inverse thruster mapping: this model executes generalized force directly.
            env._last_civo_prop_override = None
            applied_action = np.asarray(action, dtype=np.float32).copy()
        else:
            thrusts = env._control_to_thrusts(control)
            if np.any(thrusts < env._thrust_min() - 1e-7) or np.any(
                thrusts > env._thrust_max() + 1e-7
            ):
                raise CoreCBFDomainError(
                    "actuator_mapping_outside_bounds", {"thrusts": thrusts.tolist()}
                )
            props = tuple(env._prop_speed_for_thrust(t) for t in thrusts)
            env._last_civo_prop_override = props
            applied_action = env._prop_speeds_to_action(*props)
        env._last_civo_shield_changed = bool(
            np.linalg.norm(control - policy_control) > 1e-8
        )
        env._last_civo_shield_delta = float(np.linalg.norm(applied_action - action))
        env._last_civo_qp_success = True
        env._last_civo_qp_solver = "corecbf"
        env._last_civo_qp_status = "solved"
        env._last_civo_constraint_count = len(self.target_ids)
        self.pending = result
        env._last_civo_slack = max(
            result["diagnostics"].get("executed_first_slacks", []), default=0.0
        )
        self.predicted_targets = np.asarray(result["targets"]).copy()
        self.predicted_target_ids = self.target_ids
        diagnostics = dict(result["diagnostics"])
        # Ground truth is used only after solving, for offline diagnostic distance.
        # Linear replay interpolation is not a continuous physical truth guarantee.
        if env.dyn_traj is not None and self.target_ids:
            now = np.asarray(
                env.dyn_traj[env.dyn_step, list(self.target_ids), :2], dtype=float
            )
            after = np.asarray(
                env.dyn_traj[
                    min(env.dyn_step + 1, len(env.dyn_traj) - 1),
                    list(self.target_ids),
                    :2,
                ],
                dtype=float,
            )
            for sample in result["samples"]:
                fraction = sample["time_offset"] / float(env.dt)
                position = now + fraction * (after - now)
                sample["min_replay_interpolated_true_distance"] = float(
                    np.min(
                        np.linalg.norm(
                            position - np.asarray(sample["ship"])[:2], axis=1
                        )
                    )
                )
        diagnostics.update(
            target_ids=self.target_ids,
            nominal_raw=nominal.tolist(),
            policy_control=policy_control.tolist(),
            colregs_aggregate_duty=duty,
            executed_control=control.tolist(),
            substeps=len(result["samples"]),
            samples=result["samples"],
            jump=self.jump,
            continuous_theorem_certified=False,
        )
        env._last_civo_mechanism = {"corecbf": diagnostics}
        env._last_civo_shield_latency_ns = time.perf_counter_ns() - started
        env._last_civo_shield_latency_ms = env._last_civo_shield_latency_ns / 1e6
        return applied_action

    def apply_state(self):
        if self.pending is None:
            raise RuntimeError("corecbf control interval has not been integrated")
        self.env.ship_state = np.asarray(self.pending["ship"], dtype=float).copy()
