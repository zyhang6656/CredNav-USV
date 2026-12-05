"""Full-episode paired comparison: latest frozen CWVL, no shield and corecbf."""

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np

from simple_boat.nonuniform.evaluation.frozen_inputs import load_frozen_config
from simple_boat.nonuniform.evaluation.records import sha256
from simple_boat.safety.corecbf.model import CoreCBFDomainError

from .evaluate_corecbf import resolve_protocol
from .records import json_value

METHODS = ("none", "corecbf")


def arm_kwargs(common, method):
    result = copy.deepcopy(common)
    if method == "none":
        result.update(
            civo_enabled=False,
            civo_shield_enabled=False,
            civo_shield_method="none",
            corecbf_variant="deterministic",
            rc_colregs_enabled=False,
        )
    elif method == "corecbf":
        result.update(
            civo_enabled=True, civo_shield_enabled=True, civo_shield_method="corecbf"
        )
    else:
        raise ValueError(method)
    return result


def summarize(rows):
    result = []
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        if not group:
            continue
        result.append(
            dict(
                method=method,
                episodes=len(group),
                goals=sum(r["goal"] for r in group),
                goal_rate=sum(r["goal"] for r in group) / len(group),
                collisions=sum(r["collision"] for r in group),
                timeouts=sum(r["timeout"] for r in group),
                controller_failures=sum(r["controller_failure"] for r in group),
                episodes_with_positive_slack=sum(r["slack_steps"] > 0 for r in group),
                min_recorded_distance=min(
                    r["min_distance"] for r in group if r["min_distance"] is not None
                ),
                reasons={
                    reason: sum(r["reason"] == reason for r in group)
                    for reason in sorted({r["reason"] for r in group})
                },
            )
        )
    return result


def distance(env):
    if not env.dyn_obs_num:
        return None
    return float(
        np.min(np.linalg.norm(env.dyn_pos[:, :2] - env.ship_state[:2], axis=1))
    )


def collision_geometry(position, grid, targets, radius):
    from simple_boat.utils.utils import in_bounds

    x, y = position[:2]
    height, width = grid.shape
    if not in_bounds(x, y, width, height):
        return "out_of_bounds"
    xi, yi = int(round(x)), int(round(y))
    if 0 <= xi < width and 0 <= yi < height and grid[yi, xi] == 1:
        return "static_obs"
    if len(targets) and np.any(
        np.linalg.norm(np.asarray(targets)[:, :2] - np.array([x, y]), axis=1) < radius
    ):
        return "dynamic_obs"
    return None


def episode(model, vn, kwargs, identity, method, seed, output):
    from scripts.eval_helpers import load_scenario_into_env
    from simple_boat.nonuniform.environment import USVEnvMinimal

    kwargs = copy.deepcopy(kwargs)
    kwargs["grid_map"] = np.zeros((32, 32), dtype=np.uint8)
    env = USVEnvMinimal(**kwargs)
    row = dict(
        method=method,
        training_seed=seed,
        map=identity["path"],
        map_sha256=identity["sha256"],
        episode_seed=identity["seed"],
        steps=0,
        goal=False,
        collision=False,
        timeout=False,
        controller_failure=False,
        reason="initializing",
        slack_steps=0,
        max_slack=0.0,
        min_distance=None,
    )
    logs = []
    timings = []
    started = time.perf_counter()
    phase = "reset"
    try:
        load_scenario_into_env(env, Path(identity["path"]))
        obs, _ = env.reset(seed=identity["seed"])
        row["min_distance"] = distance(env)
        if env._online_filter_x[0].shape != (6,):
            raise RuntimeError("not six-state online EKF")
        row["horizon"] = env.max_episode_steps
        phase = "step"
        for step in range(env.max_episode_steps):
            action, _ = model.predict(vn.normalize_obs(obs), deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            d = distance(env)
            row["min_distance"] = min(row["min_distance"], d)
            slack = float(info.get("civo_qp_slack", 0.0))
            row["slack_steps"] += int(slack > 1e-5)
            row["max_slack"] = max(row["max_slack"], slack)
            row["steps"] = step + 1
            latency = float(info.get("civo_shield_latency_ms", 0.0))
            timings.append(latency)
            item = dict(
                step=step + 1,
                ship=env.ship_state.tolist(),
                action=np.asarray(action).tolist(),
                reward=float(reward),
                true_distance=d,
                slack=slack,
                control_ms=latency,
                qp_status=info.get("civo_qp_status"),
                qp_residual=(
                    float(info["civo_cbf_residual"])
                    if np.isfinite(info.get("civo_cbf_residual", np.nan))
                    else None
                ),
            )
            if method == "corecbf":
                diag = info["corecbf"]
                item.update(
                    {
                        k: diag[k]
                        for k in (
                            "policy_control",
                            "nominal_raw",
                            "executed_control",
                            "colregs_aggregate_duty",
                        )
                    }
                )
                item.update(
                    {
                        k: diag.get(k)
                        for k in (
                            "min_H",
                            "min_F",
                            "min_Y",
                            "min_first_residual",
                            "min_second_residual",
                            "boundary_condition_margin",
                            "boundary_condition_holds",
                            "nominal_projected",
                        )
                    }
                )
                item["jump_after"] = diag["jump_after"]
            logs.append(item)
            if terminated or truncated:
                row["reason"] = str(
                    info.get("reason", info.get("timeout_reason", "unknown_terminal"))
                )
                row["goal"] = row["reason"] == "goal_reached"
                row["collision"] = row["reason"] in (
                    "collision",
                    "dynamic_obs",
                    "static_obs",
                    "out_of_bounds",
                )
                row["timeout"] = row["reason"] in (
                    "max_steps",
                    "scenario_end",
                    "timeout",
                )
                break
        else:
            row.update(reason="max_steps", timeout=True)
    except (CoreCBFDomainError, RuntimeError) as exc:
        row.update(
            controller_failure=True,
            reason=getattr(exc, "reason", type(exc).__name__),
            failure_phase=phase,
            failure_diagnostics=getattr(exc, "diagnostics", {}),
            error=str(exc),
            attempted_environment_step=int(env.current_step),
        )
        # A posterior jump can fail after physical state was advanced, before
        # normal collision/reward bookkeeping. Record that state explicitly.
        row["failure_ship"] = env.ship_state.tolist()
        d = distance(env)
        if d is not None:
            row["min_distance"] = (
                d if row["min_distance"] is None else min(row["min_distance"], d)
            )
        subtype = collision_geometry(
            env.ship_state[:2],
            env.grid_map,
            env.dyn_pos[:, :2],
            env.R_usv + env.dyn_radius,
        )
        row["failure_collision_type"] = subtype
        row["collision_at_failure_state"] = subtype is not None
        row["collision"] = subtype is not None
    finally:
        row.update(
            elapsed_seconds=time.perf_counter() - started,
            cache_hit=bool(env._kf_cache_hit),
            cache_path=str(env._kf_cache_path),
            online_cache_mismatches=int(env._online_cache_mismatches),
            control_ms_mean=float(np.mean(timings)) if timings else None,
            control_ms_max=float(np.max(timings)) if timings else None,
        )
        if env._kf_cache_path is not None and Path(env._kf_cache_path).is_file():
            row["cache_sha256"] = sha256(env._kf_cache_path)
        env.close()
    # The caller passes a distinct output per density.
    logpath = output / f"{method}_{Path(identity['path']).stem}_steps.json"
    logpath.write_text(
        json.dumps(logs, indent=2, default=json_value, allow_nan=False),
        encoding="utf-8",
    )
    row["step_log"] = str(logpath)
    return row


def run(output, seed, counts, episodes, three_changes=False):
    import torch

    from scripts.eval_helpers import load_vn
    from scripts.model_loading import load_unified_policy

    if not counts or len(set(counts)) != len(counts) or not 1 <= episodes <= 200:
        raise ValueError("invalid selection")
    torch.set_num_threads(1)
    protocols = [resolve_protocol(seed, count) for count in counts]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    model = load_unified_policy(protocols[0]["checkpoint"], device="cpu")
    vn = load_vn(protocols[0]["vec_normalize"], missing_ok=False)
    rows = []
    resolved = []
    for protocol in protocols:
        count = protocol["obstacles"]
        config_path, reference = load_frozen_config(count, "common")
        arms = {m: arm_kwargs(protocol["env_kwargs"], m) for m in METHODS}
        if three_changes:
            arms["corecbf"]["corecbf_config"].update(
                independent_inputs=True,
                gate_targets=True,
                integration_method="semi_implicit",
            )
            for key in (
                "civo_shield_distance",
                "civo_shield_tcpa_horizon",
                "civo_shield_gate_mode",
            ):
                arms["corecbf"][key] = reference["env_kwargs"][key]
        resolved.append(
            dict(
                protocol=protocol,
                arms=arms,
                original_config_source=str(config_path),
                original_config_source_sha256=sha256(config_path),
            )
        )
        (output / "protocol.json").write_text(
            json.dumps(resolved, indent=2), encoding="utf-8"
        )
        folder = output / f"obs{count}"
        folder.mkdir()
        for identity in protocol["maps"][:episodes]:
            if sha256(identity["path"]) != identity["sha256"]:
                raise ValueError("map hash mismatch")
            paired = []
            for method in METHODS:
                row = episode(model, vn, arms[method], identity, method, seed, folder)
                row["obstacles"] = count
                rows.append(row)
                paired.append(row)
                with (output / "episodes.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(row, default=json_value, allow_nan=False) + "\n"
                    )
                print(
                    f"obs{count} {Path(identity['path']).name} {method}: {row['reason']}, steps={row['steps']}, min_d={row['min_distance']}, slack_steps={row['slack_steps']}",
                    flush=True,
                )
                (output / "summary.json").write_text(
                    json.dumps(summarize(rows), indent=2), encoding="utf-8"
                )
            if len({r.get("cache_sha256") for r in paired}) != 1 or any(
                r["online_cache_mismatches"] for r in paired
            ):
                raise RuntimeError("paired EKF cache identity mismatch")
    fields = [
        "obstacles",
        "map",
        "method",
        "reason",
        "steps",
        "goal",
        "collision",
        "timeout",
        "controller_failure",
        "slack_steps",
        "max_slack",
        "min_distance",
        "control_ms_mean",
        "control_ms_max",
        "elapsed_seconds",
    ]
    with (output / "episodes.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (output / "completion.json").write_text(
        json.dumps(
            dict(
                complete=True,
                episodes=len(rows),
                training_seed=seed,
                full_episode_horizons=sorted(
                    {r["horizon"] for r in rows if r.get("horizon") is not None}
                ),
                expected_episodes=len(counts) * episodes * len(METHODS),
            )
        ),
        encoding="utf-8",
    )
    return summarize(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--counts", type=int, nargs="+", default=[3, 6, 10])
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument(
        "--three-changes",
        action="store_true",
        help="Independent generalized inputs, legacy gate and semi-implicit integration",
    )
    a = p.parse_args()
    print(
        json.dumps(
            run(a.output, a.seed, a.counts, a.episodes, a.three_changes), indent=2
        )
    )


if __name__ == "__main__":
    main()
