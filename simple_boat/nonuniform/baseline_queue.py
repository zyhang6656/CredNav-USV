"""Training settings and checkpoint paths for DRL-VO and Lag-U."""
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/experiments"
RUNS = ROOT / "runs/nonuniform_external_multiseed"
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
        command = [sys.executable, "-u", "-m", f"scripts.training.{method}_trainer",
                   "--config", str(config_path), "--seed", str(seed), "--max-timesteps", str(steps)]
        state = directory / ("trainer_state_latest.pkl" if method == "drl_vo" else "trainer_state_latest.pt")
        if state.is_file():
            command.extend(["--resume", str(state)])
        subprocess.run(command, cwd=ROOT, check=True)
        if not complete():
            raise RuntimeError(f"Training stopped before {steps} steps: {directory}")
    return config, models
