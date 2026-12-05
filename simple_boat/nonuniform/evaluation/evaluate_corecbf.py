"""Latest CWVL-VOshape + online CTRA-EKF + frozen nonuniform full200 maps.

Reuses verified formal evaluation identities, never selects a checkpoint based
on corecbf performance. Per-episode domain exits, including reset, are retained.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np

from simple_boat.nonuniform.evaluation.frozen_inputs import ROOT
from simple_boat.nonuniform.evaluation.records import sha256
from simple_boat.safety.corecbf.model import CoreCBFDomainError


def resolve_protocol(seed, count):
    if seed not in range(5) or count not in range(3, 11):
        raise ValueError("training seed must be 0..4; obstacle count must be 3..10")
    # Seed 1 uses the same evaluation protocol as all other seeds, including 0.
    manifest_path = (
        ROOT / f"results/vo_shaping_multiseed_full200/seed{seed or 1}/manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("complete"):
        raise ValueError("reference full200 evaluation is incomplete")
    arm = copy.deepcopy(manifest["arms"][str(count)]["cwvl_vo_shape"])
    from simple_boat.nonuniform.vo_shaping.multiseed import run_dir

    directory = run_dir("cwvl", seed)
    marker = json.loads((directory / "completion.json").read_text(encoding="utf-8"))
    training = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (
        not marker.get("complete")
        or marker["actual_timesteps"] < 5_000_000
        or training["seed"] != seed
        or training["smoke"]
    ):
        raise ValueError("CWVL formal training identity mismatch")
    import yaml

    config = yaml.safe_load(
        (directory / "resolved_config.yaml").read_text(encoding="utf-8")
    )
    if sha256(directory / "resolved_config.yaml") != training["resolved_config_sha256"]:
        raise ValueError("resolved training configuration hash mismatch")
    if config["algo"] != "cwvl" or config.get("vo_shaping") != dict(
        direction_weight=1.8, vo_weight=1.0, horizon=12.0, response_time=0.0
    ):
        raise ValueError("latest CWVL VOshape identity mismatch")
    result = {}
    for key, name in (
        ("checkpoint", "best_model.zip"),
        ("vec_normalize", "vec_normalize_best.pkl"),
    ):
        path = directory / "best_model" / name
        digest = sha256(path)
        if marker["artifacts"]["best_model/" + name] != digest:
            raise ValueError(f"checkpoint provenance mismatch: {path}")
        result[key] = str(path)
        result[key + "_sha256"] = digest
    kwargs = arm["env_kwargs"]
    kwargs.update(
        civo_shield_method="corecbf",
        civo_shield_enabled=True,
        civo_enabled=True,
        corecbf_variant="deterministic",
        corecbf_colregs_reference_scale=0.0,
        use_filter=True,
        filter_execution_mode="online_exact",
        kf_cache_mode="read_strict",
        actuator_tau_u_dot_max=None,
        actuator_n_dot_max=None,
        corecbf_config=dict(safety_distance=2.0, target_accel_bound=0.1, substep=0.01),
    )
    maps = manifest["maps"][str(count)]
    if len(maps) != 200 or any(
        Path(m["path"]).parent.parent.name not in {"nonuniform_otter_v1_full200", "test" if count <= 6 else "generalization"}
        for m in maps
    ):
        raise ValueError("expected frozen nonuniform full200 maps")
    kwargs["scenario_dir"] = str(Path(maps[0]["path"]).parent)
    kwargs["load_on_reset"] = False
    result.update(
        training_seed=seed,
        obstacles=count,
        env_kwargs=kwargs,
        maps=maps,
        environment="simple_boat.nonuniform.environment.USVEnvMinimal",
        estimator="CTRA-EKF",
        reference_manifest=str(manifest_path),
        reference_manifest_sha256=sha256(manifest_path),
        training_run=str(directory),
        training_completion_sha256=sha256(directory / "completion.json"),
        resolved_training_config_sha256=sha256(directory / "resolved_config.yaml"),
        trust_mode=kwargs["trust_mode"],
        target_acceleration_bound_status="configured_reference_value_not_certified_for_map_motion",
    )
    return result


def run(output, seeds, counts, episodes, max_steps):
    import torch

    from scripts.eval_helpers import load_scenario_into_env, load_vn
    from scripts.model_loading import load_unified_policy
    from simple_boat.nonuniform.environment import USVEnvMinimal

    if (
        episodes < 1
        or episodes > 200
        or max_steps < 1
        or len(set(seeds)) != len(seeds)
        or len(set(counts)) != len(counts)
    ):
        raise ValueError("invalid evaluation selection")
    protocols = [resolve_protocol(seed, count) for seed in seeds for count in counts]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_text(
        json.dumps(protocols, indent=2), encoding="utf-8"
    )
    torch.set_num_threads(1)
    models = {}
    rows = []
    for protocol in protocols:
        key = protocol["checkpoint"]
        if key not in models:
            models[key] = (
                load_unified_policy(key, device="cpu"),
                load_vn(protocol["vec_normalize"], missing_ok=False),
            )
        model, vn = models[key]
        for identity in protocol["maps"][:episodes]:
            path = Path(identity["path"])
            if sha256(path) != identity["sha256"]:
                raise ValueError("frozen map hash mismatch")
            kwargs = copy.deepcopy(protocol["env_kwargs"])
            kwargs["grid_map"] = np.zeros((32, 32), dtype=np.uint8)
            env = USVEnvMinimal(**kwargs)
            record = dict(
                training_seed=protocol["training_seed"],
                obstacles=protocol["obstacles"],
                map=str(path),
                map_sha256=identity["sha256"],
                episode_seed=identity["seed"],
                estimator="CTRA-EKF",
                steps=[],
                status="initializing",
            )
            started = time.perf_counter()
            try:
                load_scenario_into_env(env, path)
                obs, _ = env.reset(seed=identity["seed"])
                if env._online_filter_x[0].shape != (6,):
                    raise RuntimeError("expected six-state online CTRA-EKF")
                record["ekf_state_dimension"] = 6
                for k in range(min(max_steps, env.max_episode_steps)):
                    action, _ = model.predict(vn.normalize_obs(obs), deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    diag = info["corecbf"]
                    record["steps"].append(
                        dict(
                            step=k + 1,
                            action=np.asarray(action).tolist(),
                            reward=float(reward),
                            min_H=diag["min_H"],
                            min_F=diag["min_F"],
                            min_Y=diag["min_Y"],
                            control_ms=diag["total_ms"],
                            ship=env.ship_state.tolist(),
                            true_min_distance=float(
                                np.min(
                                    np.linalg.norm(
                                        env.dyn_pos[:, :2] - env.ship_state[:2], axis=1
                                    )
                                )
                            ),
                        )
                    )
                    if terminated or truncated:
                        record.update(
                            status="episode_finished", reason=info.get("reason")
                        )
                        break
                else:
                    record["status"] = (
                        "smoke_horizon_reached"
                        if max_steps < env.max_episode_steps
                        else "horizon_reached"
                    )
            except CoreCBFDomainError as exc:
                record.update(
                    status="corecbf_domain_exit",
                    reason=exc.reason,
                    diagnostics=exc.diagnostics,
                )
            except RuntimeError as exc:
                record.update(status="runtime_failure", reason=str(exc))
            finally:
                record.update(
                    elapsed_seconds=time.perf_counter() - started,
                    cache_hit=bool(env._kf_cache_hit),
                    cache_path=str(env._kf_cache_path),
                    online_cache_mismatches=env._online_cache_mismatches,
                )
                if (
                    env._kf_cache_path is not None
                    and Path(env._kf_cache_path).is_file()
                ):
                    record["cache_sha256"] = sha256(env._kf_cache_path)
                env.close()
            rows.append(record)
            with (output / "episodes.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                )
            print(
                f"seed{record['training_seed']} obs{record['obstacles']} {path.name}: {record['status']} ({len(record['steps'])} steps)",
                flush=True,
            )
    summary = dict(
        episodes=len(rows),
        completed_without_domain_exit=sum(
            r["status"] not in ("corecbf_domain_exit", "runtime_failure") for r in rows
        ),
        domain_exits=sum(r["status"] == "corecbf_domain_exit" for r in rows),
        runtime_failures=sum(r["status"] == "runtime_failure" for r in rows),
        scope="Latest frozen CWVL-VOshape, online CTRA-EKF, full200 nonuniform maps; bounded smoke is not full performance evaluation",
    )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--counts", type=int, nargs="+", default=[3])
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=10)
    a = p.parse_args()
    result = run(a.output, a.seeds, a.counts, a.episodes, a.max_steps)
    print(json.dumps(result, indent=2))
    return 1 if result["domain_exits"] or result["runtime_failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
