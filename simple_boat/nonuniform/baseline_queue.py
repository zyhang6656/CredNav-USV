"""Sequential nonuniform baseline training and paired full200 evaluation."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/experiments"
RUNS = ROOT / "runs/nonuniform_external_multiseed"
OUTPUT = ROOT / "results/nonuniform_external_multiseed"
REFERENCE = ROOT / "results/vo_shaping_multiseed_full200/seed1"
TRAINERS = {"drl_vo": "dqn_vo_baseline", "lag_u": "lag_u_baseline"}
BUDGET = {"drl_vo": 5_000_000, "lag_u": 1_000_000}


def training_jobs():
    for method, steps in BUDGET.items():
        for seed in range(5):
            yield method, seed, steps


def training_config(method, seed):
    config = yaml.safe_load((CONFIGS / f"{TRAINERS[method]}.yaml").read_text())
    reference = yaml.safe_load((ROOT / "configs/training/ppo.yaml").read_text())
    for key in ("data", "env", "noise", "trust", "cache", "colregs_training"):
        config[key] = reference[key]
    config["environment_version"] = "nonuniform_training_v1"
    config["run"] = dict(name=method, seed=seed, output_root=str(RUNS))
    return config


def artifacts(method, directory, steps):
    if method == "drl_vo":
        return dict(checkpoint=directory / f"model_{steps}.zip",
                    vec_normalize=directory / f"vecnormalize_{steps}.pkl")
    return dict(checkpoint=directory / f"lag_u_{steps}.pt")


def train(method, seed, steps, output, smoke):
    config = training_config(method, seed)
    if smoke:
        config["run"]["output_root"] = str(output / "runs")
        if method == "drl_vo":
            config["dqn"].update(buffer_size=256, batch_size=8, learning_starts=16)
        else:
            config["lag_u"].update(buffer_size=256, batch_size=8, learning_starts=16)
    config_path = output / f"{method}_seed{seed}.yaml"
    if config_path.exists() and yaml.safe_load(config_path.read_text()) != config:
        raise ValueError(f"Training configuration changed: {config_path}")
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    directory = Path(config["run"]["output_root"]) / f"{method}_seed{seed}"
    models = artifacts(method, directory, steps)
    print(f"[train] {method} seed={seed} target={steps} directory={directory}", flush=True)

    def complete():
        return (directory / "manifest.json").is_file() and all(p.is_file() for p in models.values())

    if not complete():
        command = [sys.executable, "-u", "-m", f"scripts.train_{TRAINERS[method]}",
                   "--config", str(config_path), "--seed", str(seed), "--max-timesteps", str(steps)]
        state = directory / ("trainer_state_latest.pkl" if method == "drl_vo" else "trainer_state_latest.pt")
        if state.is_file():
            command.extend(["--resume", str(state)])
        subprocess.run(command, cwd=ROOT, check=True)
        if not complete():
            raise RuntimeError(f"Training stopped before {steps} steps: {directory}")
    return config, models


def evaluate(method, seed, config, models, directory, reference, paired, smoke):
    from simple_boat.evaluation.colregs_event_compliance import EvaluationConfig, evaluate_episode
    from simple_boat.nonuniform.run_external import evaluate_job, sha256, _LOADED
    from .vo_shaping.compare_variants import motion_metrics, summaries
    from .evaluation.colregs import true_episode_series
    from .vo_shaping.evaluate import safety_outcome, write_csv

    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "summary.json"
    identity = dict(training_seed=seed, method=method, reference=sha256(REFERENCE / "manifest.json"),
                    checkpoints={key: sha256(path) for key, path in models.items()})
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved["identity"] != identity:
            raise ValueError(f"Evaluation inputs changed: {directory}")
        return saved["rows"]
    # The legacy evaluator caches a single loaded policy per method.
    _LOADED.clear()
    rows, events = [], []
    scoring = EvaluationConfig()
    for count in ([3] if smoke else range(3, 11)):
        group = str(count)
        maps = reference["maps"][group]
        if len(maps) != 200 or len({item["name"] for item in maps}) != 200:
            raise ValueError(f"Incomplete full200 evaluation manifest for obs{count}")
        kwargs = reference["arms"][group]["ppo_vo_shape"]["env_kwargs"]
        arm = dict(config=config, env_kwargs=kwargs, **models)
        for item in (maps[:1] if smoke else maps):
            path = Path(item["path"])
            if sha256(path) != item["sha256"]:
                raise ValueError(f"Map mismatch: {path}")
            row = evaluate_job((method, count, arm, path, item["seed"]))
            expected = paired[count, item["name"]]
            if (not row["kf_cache_hit"] or row["kf_cache_sha256"] != expected["kf_cache_sha256"]
                    or row["burst_start_step"] != int(expected["burst_start_step"])):
                raise ValueError(f"Unpaired EKF replay: {path}")
            steps = row.pop("_step_rows")
            row.update(safety_outcome(row), **motion_metrics(steps, kwargs["dt"]))
            series = true_episode_series(steps, path, expected_steps=row["steps"])
            events.extend(evaluate_episode(series, method, count, scoring, terminal_reason=row["reason"]))
            rows.append(row)
        print(f"[eval] {directory.name} obs{count} finished", flush=True)
    write_csv(directory / "episodes.csv", rows)
    write_csv(directory / "events.csv", events, ("map", "rule", "compliant"))
    summary = summaries(rows, events, methods=[method])
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(identity=identity, rows=summary), allow_nan=False))
    temporary.replace(marker)
    return summary


def run(smoke):
    from .vo_shaping.pipeline import ExclusiveLock
    from .vo_shaping.multiseed import flatten, mean_sd
    from .vo_shaping.evaluate import write_csv

    os.chdir(ROOT)
    output = OUTPUT / "smoke" if smoke else OUTPUT
    with ExclusiveLock(output / "queue.lock"):
        reference = json.loads((REFERENCE / "manifest.json").read_text())
        if not reference["complete"]:
            raise ValueError("Incomplete full200 reference")
        with (REFERENCE / "episodes.csv").open(newline="") as handle:
            paired = {(int(r["obstacles"]), r["experiment_map"]): r
                      for r in csv.DictReader(handle) if r["method"] == "ppo_vo_shape"}
        for source in training_config("drl_vo", 0)["data"]["train_sources"]:
            count = len(list(Path(source["scenario_dir"]).glob("*.npz")))
            if count != source["expected_count"] or not Path(source["kf_cache_dir"]).is_dir():
                raise ValueError(f"Incomplete nonuniform training source: {source['label']}")
        for count in range(3, 11):
            maps = reference["maps"][str(count)]
            if len(maps) != 200:
                raise ValueError(f"Incomplete full200 reference: obs{count}")
            for item in maps:
                row = paired[count, item["name"]]
                if row["map_sha256"] != item["sha256"] or int(row["seed"]) != item["seed"]:
                    raise ValueError(f"Reference map/seed mismatch: {item['path']}")
        inputs = []
        for method, seed, steps in training_jobs():
            if smoke and seed != 0:
                continue
            config, models = train(method, seed, 64 if smoke else steps, output, smoke)
            inputs.append((method, seed, config, models))
        mpcc = yaml.safe_load((CONFIGS / "colregs_mpc_baseline.yaml").read_text())
        inputs.append(("colregs_mpcc", None, mpcc, {}))
        tables = {}
        for method, seed, config, models in inputs:
            label = method if seed is None else f"{method}_seed{seed}"
            table = evaluate(method, seed, config, models, output / label, reference, paired, smoke)
            tables.setdefault(method, []).append(table)
        if not smoke:
            aggregated = []
            for method in TRAINERS:
                for split in ("main_3_6", "ood_7_10", "all_3_10"):
                    entries = [flatten(next(r for r in table if r["split"] == split))
                               for table in tables[method]]
                    for metric in sorted(set.intersection(*(set(entry) for entry in entries))):
                        values = [entry[metric] for entry in entries]
                        mean, sd = mean_sd(values)
                        aggregated.append(dict(method=method, split=split, metric=metric,
                                               mean=mean, sd=sd, n_seeds=5,
                                               **{f"seed{i}": v for i, v in enumerate(values)}))
            write_csv(output / "five_seed_mean_sd.csv", aggregated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="execute the full serial queue")
    mode.add_argument("--smoke", action="store_true", help="64 steps per trainer and one paired test map")
    args = parser.parse_args()
    if args.run or args.smoke:
        run(args.smoke)
    else:
        for method, seed, steps in training_jobs():
            print(f"train {method} seed={seed} steps={steps}")
        print("evaluate 10 trained policies and COLREGs-MPCC on full200")


if __name__ == "__main__":
    main()
