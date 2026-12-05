"""Frozen-weight four-arm pilot for the independent nonuniform experiment.

Run from the repository root with ``python -m simple_boat.nonuniform.run_pilot``.
Map generation is separate; this command never trains or selects checkpoints.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from simple_boat.nonuniform.evaluation.frozen_inputs import (
    ARM_NAMES, MAP_ROOT, RESULT_ROOT, ROOT, resolve_arms,
)
from simple_boat.nonuniform.evaluation.records import sha256, write_csv


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], int(row["obstacles"]))].append(row)
    summaries = []
    for (method, count), group in sorted(groups.items()):
        successful = [r for r in group if int(r["strict_success"])]
        def mean(key, data=group):
            values = [float(r[key]) for r in data if key in r and np.isfinite(float(r[key]))]
            return float(np.mean(values)) if values else None
        summaries.append(dict(method=method, obstacles=count, episodes=len(group),
            successes=sum(int(r["strict_success"]) for r in group),
            success_rate=mean("strict_success"), collision_rate=mean("collision"),
            timeout_rate=mean("timeout"), controller_failure_rate=mean("controller_failure"),
            minimum_clearance_mean=mean("min_actual_distance"),
            successful_path_m=mean("path_length", successful),
            successful_time_s=(mean("steps", successful) * .1 if successful else None),
            filter_position_rmse=mean("filter_position_rmse"),
            filter_velocity_rmse=mean("filter_velocity_rmse"),
            mean_trust=mean("filter_mean_trust")))
    return summaries


def run_count(count, episodes, map_root, result_root, methods=ARM_NAMES):
    from scripts.model_loading import load_unified_policy
    from scripts.eval_helpers import load_vn
    from simple_boat.nonuniform.evaluate import run_one_episode
    arms = resolve_arms(count)
    output = result_root / "pilot" / f"obs{count}"
    output.mkdir(parents=True, exist_ok=True)
    maps = sorted((map_root / f"obs{count}").glob("*.npz"))[:episodes]
    if len(maps) != episodes:
        raise ValueError(f"expected {episodes} maps for obs{count}, found {len(maps)}")
    identities = []
    for path in maps:
        with np.load(path, allow_pickle=False) as data:
            source = Path(str(data["source_path"].item()))
        identities.append(dict(path=str(path), sha256=sha256(path), source_path=str(source)))
    code_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT / "simple_boat/nonuniform").glob("*.py"))}
    manifest = dict(obstacles=count, episodes=episodes, training_seed=0, methods=list(methods),
                    mode="nonuniform_ekf", maps=identities,
                    code_sha256=code_hashes, arms=arms, deterministic=True,
                    normalization="frozen", elapsed_s=None)
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    started = time.perf_counter()
    all_rows = []
    loaded = {}
    for name in methods:
        arm = arms[name]
        pair = (arm["checkpoint"], arm["vec_normalize"])
        if pair not in loaded:
            loaded[pair] = (load_unified_policy(pair[0], device="cpu"), load_vn(pair[1], missing_ok=False))
        model, vn = loaded[pair]
        kwargs = copy.deepcopy(arm["env_kwargs"])
        kwargs.update(grid_map=np.zeros((32, 32), dtype=np.uint8),
                      scenario_dir=str(map_root / f"obs{count}"), load_on_reset=False,
                      render_mode=False, filter_execution_mode="precomputed",
                      kf_cache_mode="read_write",
                      kf_cache_dir=str(result_root / "ekf_cache" / f"obs{count}"))
        kwargs.pop("kf_cache_dirs", None)
        rows = []
        for index, (path, identity) in enumerate(zip(maps, identities)):
            episode_start = time.perf_counter()
            row = run_one_episode(model=model, vn=vn, map_path=path,
                                  env_kwargs=kwargs, seed=index, deterministic=True,
                                  max_steps=int(kwargs["max_episode_steps"]))
            step_rows = row.pop("_latency_rows", [])
            row.update(method=name, obstacles=count, template_map=Path(identity["source_path"]).name,
                       experiment_map=path.name, elapsed_s=time.perf_counter()-episode_start)
            rows.append(row)
            all_rows.append(row)
            write_csv(output / name / "episodes.csv", rows)
            write_csv(output / name / "steps" / f"{path.stem}.csv", step_rows)
            print(f"[{manifest['mode']}] obs{count} {name} {index+1}/{episodes} "
                  f"success={row['strict_success']} reason={row['reason']}", flush=True)
        write_csv(output / name / "summary.csv", aggregate(rows))
    write_csv(output / "summary.csv", aggregate(all_rows))
    manifest["elapsed_s"] = time.perf_counter()-started
    manifest["complete"] = len(all_rows) == episodes * len(methods)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return all_rows


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", nargs="+", type=int, default=list(range(3, 11)))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--methods", nargs="+", choices=ARM_NAMES, default=list(ARM_NAMES))
    parser.add_argument("--map-root", type=Path, default=MAP_ROOT)
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    args = parser.parse_args()
    if args.episodes <= 0 or any(n not in range(3, 11) for n in args.counts):
        parser.error("episodes must be positive and counts must be 3..10")
    # Interop thread configuration is process-wide and may only be set once.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    all_rows = []
    for count in args.counts:
        all_rows.extend(run_count(count, args.episodes, args.map_root, args.result_root,
                                  args.methods))
    write_csv(args.result_root / "pilot_summary.csv", aggregate(all_rows))


if __name__ == "__main__":
    main()
