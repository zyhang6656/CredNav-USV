"""Generate paired test caches and evaluate released policies from the repository root."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from scripts.eval_helpers import load_scenario_into_env, load_vn
from scripts.model_loading import load_unified_policy
from simple_boat.nonuniform.environment import USVEnvMinimal
from simple_boat.nonuniform.evaluate import run_one_episode
from simple_boat.nonuniform.run_external import evaluate_job
from simple_boat.nonuniform.vo_shaping.evaluate import safety_outcome


from math import hypot
from simple_boat.safety.corecbf.env_adapter import CoreCBFEnvAdapter
from simple_boat.safety.corecbf.target_selection import retained_ids

def install_retention():
    original = CoreCBFEnvAdapter.snapshot

    def snapshot(adapter):
        previous = tuple(adapter.target_ids or ())
        _, confidence = original(adapter)
        env = adapter.env
        distances = {
            i: hypot(e["dx"], e["dy"]) for i, e in env.obstacle_estimates.items()
        }
        adapter.target_ids = retained_ids(
            adapter.target_ids, previous, distances, env.civo_shield_distance
        )
        return np.asarray(
            [env.dyn_hat_world[i][env.dyn_step] for i in adapter.target_ids]
        ).reshape(-1, 4), confidence

    CoreCBFEnvAdapter.snapshot = snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["cache", "test"])
    parser.add_argument("--counts", type=int, nargs="+", default=list(range(3, 7)), choices=range(3, 11))
    parser.add_argument("--maps", type=int, nargs="+", default=range(200), choices=range(200))
    parser.add_argument("--method", default="cwvl", choices=["ppo", "hetero_ppo", "cwvl", "lag_u", "drl_vo", "colregs_mpcc"])
    parser.add_argument("--seed", type=int, default=3, choices=range(5))
    parser.add_argument("--arm", default="base", choices=["base", "cbf_vo", "corecbf"])
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.arm != "base" and args.method != "cwvl":
        parser.error("Safety layers require CWVL")
    if args.arm == "corecbf":
        install_retention()
    model_dir = args.models / args.method / f"seed{args.seed}"
    external = {"lag_u": "lag_u_baseline", "drl_vo": "dqn_vo_baseline", "colregs_mpcc": "colregs_mpc_baseline"}
    torch.set_num_threads(1)
    if args.command == "test" and args.method not in external:
        model = load_unified_policy(str(model_dir/"policy.zip"), device="cpu")
        vn = load_vn(model_dir/"vecnormalize.pkl", missing_ok=False)
    records = []
    for count in args.counts:
        env = json.loads(Path(f"configs/obs{count}.json").read_bytes())[args.arm]
        env.update(grid_map=np.zeros((32, 32), dtype=np.uint8))
        for index in args.maps:
            path = Path(env["scenario_dir"]) / f"map_{index:03}.npz"
            if args.command == "cache":
                simulator = USVEnvMinimal(**dict(env, kf_cache_mode="read_write", filter_execution_mode="precomputed"))
                try:
                    load_scenario_into_env(simulator, path.resolve())
                    simulator.reset(seed=index)
                finally:
                    simulator.close()
                continue
            if args.method in external:
                cfg = yaml.safe_load(Path(f"configs/experiments/{external[args.method]}.yaml").read_bytes())
                suffix = "pt" if args.method == "lag_u" else "zip"
                arm = dict(config=cfg, env_kwargs=env, checkpoint=str(model_dir/f"policy.{suffix}"), vec_normalize=str(model_dir/"vecnormalize.pkl"))
                row = evaluate_job((args.method, count, arm, path.resolve(), index))
            else:
                row = run_one_episode(model=model, vn=vn, map_path=path.resolve(), env_kwargs=env, seed=index, deterministic=True, max_steps=env["max_episode_steps"])
            if not row["kf_cache_hit"]:
                raise ValueError(f"Missing paired cache for {path}")
            steps = row.get("_step_rows", row.get("_latency_rows"))
            from simple_boat.nonuniform.evaluation.colregs import true_episode_series
            from simple_boat.evaluation.colregs_event_compliance import evaluate_episode, event_rates
            series = true_episode_series(steps, path, expected_steps=row["steps"])
            events = evaluate_episode(series, args.method, count, terminal_reason=row["reason"])
            rates = event_rates(events)
            result = dict(method=args.method, arm=args.arm, seed=args.seed, targets=count, map=path.name,
                          steps=row["steps"], reason=row["reason"], min_clearance=row["min_actual_distance"],
                          path_length=row["path_length"], eligible_events=rates["eligible_events"], compliant_events=rates["compliant_events"],
                          **safety_outcome(row))
            records.append(result)
            print(json.dumps(result), flush=True)
    if records:
        args.output.mkdir(parents=True, exist_ok=True)
        name = f"{args.method}_{args.arm}_seed{args.seed}"
        with (args.output / (name+".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
        for count in args.counts:
            group = [r for r in records if r["targets"]==count]
            print(f"{count} targets: {sum(r['strict_success'] for r in group)}/{len(group)} succeeded")


if __name__ == "__main__":
    main()
