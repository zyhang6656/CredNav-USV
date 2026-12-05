"""Environment settings shared by training and evaluation entry points."""
import copy
import pathlib
from typing import Any


def build_env_kwargs(config: dict, scenario_dir: pathlib.Path) -> dict:
    env_cfg = config.get("env", {})
    noise_cfg = config.get("noise", {})
    trust_cfg = config.get("trust", {})
    reward_cfg = config.get("reward", {})
    cache_cfg = config.get("cache", {})
    civo_cfg = config.get("civo", {})
    colregs_cfg = config.get("rc_colregs", config.get("colregs", {}))
    if "vo_cbf_prediction_steps" in civo_cfg:
        raise ValueError("CBF-VO prediction horizon is fixed to one step")
    retired_corecbf_keys = sorted(
        {
            "eta",
            "qp_solver",
            "hocbf_gamma",
            "hocbf_margin_gate",
            "recovery_accel",
            "hocbf_qp_enabled",
            "qp_slack_weight",
            "qp_dot_tau_u_weight",
            "min_surge_action",
            "nominal_min_surge_action",
            "hocbf_gain",
            "barrier_distance",
        }.intersection(civo_cfg)
    )
    if retired_corecbf_keys:
        raise ValueError(
            f"retired CoReCBF config key(s): {', '.join(retired_corecbf_keys)}; "
            "use surge_accel, turn_accel, turn_direction, cbf_gain, and safety_distance"
        )

    kwargs = dict(
        scenario_dir=scenario_dir,
        load_on_reset=True,
        max_episode_steps=int(env_cfg.get("max_episode_steps", 512)),
        dt=float(env_cfg.get("dt", 0.1)),
        render_freq=5,
        render_mode=False,
        dynamic_obstacles=True,
        init_goal_threshold=float(env_cfg.get("init_goal_threshold", 1.0)),
        init_collision_threshold=float(env_cfg.get("init_collision_threshold", 1.6)),
        use_filter=bool(env_cfg.get("use_filter", True)),
        filter_execution_mode=str(
            env_cfg.get("filter_execution_mode", "precomputed")
        ),
        actuator_tau_u_dot_max=(
            None
            if env_cfg.get("actuator_tau_u_dot_max", None) is None
            else float(env_cfg.get("actuator_tau_u_dot_max"))
        ),
        actuator_n_dot_max=(
            None
            if env_cfg.get("actuator_n_dot_max", None) is None
            else float(env_cfg.get("actuator_n_dot_max"))
        ),
        # Noise: disabled
        burst_enabled=bool(noise_cfg.get("burst_enabled", False)),
        burst_episode_prob=float(noise_cfg.get("burst_episode_prob", 0.0)),
        burst_duration_steps=int(noise_cfg.get("burst_duration_steps", 0)),
        measurement_cov_scale=float(noise_cfg.get("measurement_cov_scale", 0)),
        bias_enabled=bool(noise_cfg.get("bias_enabled", False)),
        bias_position_y=float(noise_cfg.get("bias_position_y", 0.75)),
        bias_duration_steps=int(noise_cfg.get("bias_duration_steps", 30)),
        burst_start_mode=str(noise_cfg.get("start_mode", "risk_onset")),
        measurement_delay_steps=int(noise_cfg.get("measurement_delay_steps", 0)),
        nominal_position_std=float(noise_cfg.get("nominal_position_std", 0.10)),
        nominal_velocity_std=float(noise_cfg.get("nominal_velocity_std", 0.03)),
        path_progress_arrival_steps=int(noise_cfg.get("path_progress_arrival_steps", 230)),
        path_progress_candidate_stride=int(noise_cfg.get("path_progress_candidate_stride", 1)),
        path_progress_max_pulses=int(noise_cfg.get("path_progress_max_pulses", 1)),
        path_progress_topk=int(noise_cfg.get("path_progress_topk", 1)),
        path_progress_min_separation_steps=int(noise_cfg.get("path_progress_min_separation_steps", 60)),
        path_progress_anchor_lead_steps=int(noise_cfg.get("path_progress_anchor_lead_steps", 0)),
        path_progress_candidate_distance_threshold=(
            None
            if noise_cfg.get("path_progress_candidate_distance_threshold", None) is None
            else float(noise_cfg.get("path_progress_candidate_distance_threshold"))
        ),
        kf_cache_dir=cache_cfg.get("kf_cache_dir", None),
        kf_cache_mode=str(cache_cfg.get("kf_cache_mode", "off")),
        # Trust
        trust_mode=str(trust_cfg.get("mode", "oracle_tmse")),
        trust_window_size=int(trust_cfg.get("window_size", 20)),
        trust_t_min=float(trust_cfg.get("t_min", 0.05)),
        trust_t_max=float(trust_cfg.get("t_max", 1.0)),
        trust_aggregate=str(trust_cfg.get("aggregate", "min_over_risk_active")),
        trust_innovation_mode=str(trust_cfg.get("innovation_mode", "position_only_2d")),
        risk_distance_threshold=float(trust_cfg.get("risk_distance_threshold", 10.0)),
        tcpa_horizon=float(trust_cfg.get("tcpa_horizon", 12.0)),
        # Reward
        success_bonus=float(reward_cfg.get("success_bonus", 200.0)),
        collision_penalty=float(reward_cfg.get("collision_penalty", -300.0)),
        timeout_penalty=float(reward_cfg.get("timeout_penalty", -50.0)),
        progress_weight=float(reward_cfg.get("progress_weight", 30.0)),
        cte_penalty_weight=float(reward_cfg.get("cte_penalty_weight", 0.1)),
        time_penalty=float(reward_cfg.get("time_penalty", -0.01)),
        near_risk_weight=float(reward_cfg.get("near_risk_weight", 3.0)),
        actual_clearance_weight=float(reward_cfg.get("actual_clearance_weight", 0.0)),
        actual_clearance_margin=float(reward_cfg.get("actual_clearance_margin", 2.0)),
        # Optional eval-time CI-VO shield. Defaults preserve existing runs.
        civo_enabled=bool(civo_cfg.get("enabled", False) or civo_cfg.get("shield_enabled", False)),
        civo_confidence=float(civo_cfg.get("confidence", 0.99)),
        civo_shield_enabled=bool(civo_cfg.get("shield_enabled", False)),
        civo_shield_distance=float(civo_cfg.get("shield_distance", 10.0)),
        civo_shield_tcpa_horizon=float(civo_cfg.get("shield_tcpa_horizon", 12.0)),
        civo_shield_method=str(civo_cfg.get("shield_method", "none")),
        corecbf_config=dict(civo_cfg.get("corecbf", {})),
        civo_shield_gate_mode=str(
            civo_cfg.get("shield_gate_mode", "distance_tcpa")
        ),
        vo_cbf_alpha_vo=float(civo_cfg.get("vo_cbf_alpha_vo", 10.0)),
        vo_cbf_alpha_c=float(civo_cfg.get("vo_cbf_alpha_c", 10.0)),
        vo_cbf_k_u=float(civo_cfg.get("vo_cbf_k_u", 2.0)),
        vo_cbf_k_vo=float(civo_cfg.get("vo_cbf_k_vo", 50.0)),
        corecbf_variant=str(civo_cfg.get("corecbf_variant", "deterministic")),
        corecbf_surge_accel=float(civo_cfg.get("surge_accel", 1.0)),
        corecbf_turn_accel=float(civo_cfg.get("turn_accel", 1.0)),
        corecbf_turn_direction=int(civo_cfg.get("turn_direction", -1)),
        corecbf_gain=float(civo_cfg.get("cbf_gain", 1.0)),
        corecbf_safety_distance=float(civo_cfg.get("safety_distance", 2.0)),
        corecbf_colregs_reference_scale=float(
            civo_cfg.get("colregs_reference_scale", 0.1875)
        ),
        corecbf_tau_u_weight=float(civo_cfg.get("qp_tau_u_weight", 1.0)),
        corecbf_tau_r_weight=float(civo_cfg.get("qp_tau_r_weight", 1.0)),
        corecbf_separable_slack_enabled=bool(
            civo_cfg.get("separable_slack_enabled", False)
        ),
        corecbf_slack_weight=float(civo_cfg.get("shared_slack_weight", 1.0e4)),
        corecbf_osqp_max_iter=int(civo_cfg.get("osqp_max_iter", 4000)),
        corecbf_osqp_eps_abs=float(civo_cfg.get("osqp_eps_abs", 1e-5)),
        corecbf_osqp_eps_rel=float(civo_cfg.get("osqp_eps_rel", 1e-5)),
        corecbf_osqp_polishing=bool(civo_cfg.get("osqp_polishing", True)),
        # Optional RC-COLREGs metrics/reward. Defaults preserve existing runs.
        rc_colregs_enabled=bool(colregs_cfg.get("enabled", False)),
        rc_colregs_reward_weight=float(colregs_cfg.get("reward_weight", 0.0)),
        rc_colregs_d_safe=float(colregs_cfg.get("d_safe", 3.0)),
        rc_colregs_tau=float(colregs_cfg.get("tau", 10.0)),
        rc_colregs_kappa=float(colregs_cfg.get("kappa", 60.0)),
        rc_colregs_kappa_beta=float(colregs_cfg.get("kappa_beta", colregs_cfg.get("kappa", 60.0))),
        rc_colregs_kappa_time=float(colregs_cfg.get("kappa_time", colregs_cfg.get("kappa", 60.0))),
    )
    kwargs["trigger_on_risk_active"] = True
    return kwargs


def env_config_for_dqn_vo(
    config: dict,
    kf_cache_dir: str,
    *,
    online_exact: bool = False,
) -> dict:
    cfg = dict(config)
    env_cfg = dict(cfg.get("env", {}))
    env_cfg["use_filter"] = True
    if online_exact:
        env_cfg["filter_execution_mode"] = "online_exact"
    cfg["env"] = env_cfg
    cfg["cache"] = dict(config.get("cache", {}), kf_cache_dir=str(kf_cache_dir), kf_cache_mode="read_strict")
    cfg["civo"] = {"enabled": False, "shield_enabled": False}
    cfg["rc_colregs"] = {"enabled": False, "reward_weight": 0.0}
    return cfg


def env_config_for_lag_u(
    config: dict[str, Any],
    kf_cache_dir: str,
    *,
    online_exact: bool = False,
) -> dict[str, Any]:
    resolved = copy.deepcopy(config)
    resolved["env"] = dict(resolved.get("env", {}), use_filter=True)
    if online_exact:
        resolved["env"]["filter_execution_mode"] = "online_exact"
    resolved["cache"] = dict(config.get("cache", {}), kf_cache_dir=str(kf_cache_dir), kf_cache_mode="read_strict")
    resolved["civo"] = {"enabled": False, "shield_enabled": False}
    resolved["rc_colregs"] = {"enabled": False, "reward_weight": 0.0}
    return resolved
