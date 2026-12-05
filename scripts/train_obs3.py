"""Stage O3-train: PPO from scratch on obs3 with detailed metrics."""

import argparse
import json
import os
import pathlib
import sys
import yaml
import multiprocessing
from typing import Callable

import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback, CallbackList
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.vec_env import VecNormalize, sync_envs_normalization
from stable_baselines3.common.utils import set_random_seed

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simple_boat.envs.experiment_config import build_env_kwargs


def linear_floor_schedule(initial_value: float, final_value: float) -> Callable[[float], float]:
    def func(progress_remaining: float) -> float:
        return final_value + (initial_value - final_value) * max(0.0, progress_remaining)
    return func


def linear_schedule(initial_value: float) -> Callable[[float], float]:
    return linear_floor_schedule(initial_value, 0.0)


def constant_schedule(initial_value: float) -> Callable[[float], float]:
    return linear_floor_schedule(initial_value, initial_value)


class SyncVecNormalizeCallback(BaseCallback):
    def __init__(self, eval_env, verbose=0):
        super().__init__(verbose)
        self.eval_env = eval_env

    def _on_step(self) -> bool:
        train_env = self.model.get_vec_normalize_env()
        if train_env is not None and self.eval_env is not None:
            sync_envs_normalization(train_env, self.eval_env)
        return True


class SaveCheckpointCallback(BaseCallback):
    def __init__(self, save_dir: str, save_freq: int, verbose: int = 0):
        super().__init__(verbose)
        self.save_dir = pathlib.Path(save_dir)
        self.save_freq = save_freq
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            step = self.num_timesteps
            path = self.save_dir / f"checkpoint_{step:07d}"
            vn = self.model.get_vec_normalize_env()
            self.model.save(str(path))
            if vn:
                vn.save(str(self.save_dir / f"vecnormalize_{step:07d}.pkl"))
        return True


def make_env(rank: int, seed: int, env_class, env_kwargs: dict) -> Callable:
    def _init():
        set_random_seed(seed + rank)
        env = env_class(**env_kwargs)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    return _init


def make_vec_env(n_envs: int, seed: int, env_class, env_kwargs: dict, use_subproc: bool = True):
    env_fns = [make_env(i, seed, env_class, env_kwargs) for i in range(n_envs)]
    if use_subproc:
        return SubprocVecEnv(env_fns, start_method="spawn")
    from stable_baselines3.common.vec_env import DummyVecEnv
    return DummyVecEnv(env_fns)


def make_vec_env_from_kwargs_list(seed: int, env_class, env_kwargs_list: list[dict], use_subproc: bool = True):
    env_fns = [make_env(i, seed, env_class, kwargs) for i, kwargs in enumerate(env_kwargs_list)]
    if use_subproc and len(env_fns) > 1:
        return SubprocVecEnv(env_fns, start_method="spawn")
    from stable_baselines3.common.vec_env import DummyVecEnv
    return DummyVecEnv(env_fns)


def resolve_scratch_dirs(config: dict) -> tuple[pathlib.Path, pathlib.Path]:
    data_cfg = config.get("data", {})
    return (
        pathlib.Path(data_cfg.get("train_scenario_dir", "./simple_boat/assets/nav3_new_map")),
        pathlib.Path(data_cfg.get("eval_scenario_dir", "./simple_boat/assets/eval3_new_map")),
    )


def resolve_train_sources(config: dict) -> list[dict]:
    sources = []
    for item in config.get("data", {}).get("train_sources", []) or []:
        scenario_dir = pathlib.Path(item["scenario_dir"])
        files = sorted(scenario_dir.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"missing train source scenarios: {scenario_dir}")
        sources.append({
            "label": str(item["label"]),
            "scenario_dir": scenario_dir,
            "kf_cache_dir": str(item["kf_cache_dir"]),
            "kf_cache_mode": str(item.get("kf_cache_mode", "read_strict")),
            "file_count": len(files),
        })
    return sources


def resolve_scratch_run(config: dict, seed: int) -> tuple[pathlib.Path, str]:
    exp_name = config.get("experiment_name", "obs3_ppo_scratch")
    run_cfg = config.get("run", {})
    run_tag = str(run_cfg.get("run_tag", f"ppo_obs3_seed{seed}"))
    run_root = pathlib.Path(run_cfg.get("run_root", f"./runs/obs3/{exp_name}"))
    return run_root / run_tag, run_tag


def write_run_metadata(
    *,
    run_dir: pathlib.Path,
    config: dict,
    seed: int,
    config_source: pathlib.Path,
) -> None:
    """Persist the inputs needed to reproduce a training run."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "entrypoint": "scripts/train_obs3.py",
        "config_source": config_source.as_posix(),
        "seed": int(seed),
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def resolve_value_loss_type(config: dict) -> str:
    algo = str(config.get("algo", "ppo")).lower()
    modes = {"ppo": "mse", "hetero_ppo": "hetero", "cwvl": "cwvl"}
    if algo not in modes:
        raise ValueError(f"algo must be 'ppo', 'hetero_ppo', or 'cwvl', got {algo!r}")
    return modes[algo]




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/experiments/obs3/ppo_scratch.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-steps", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-tensorboard", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    ppo_cfg = config.get("ppo", {})
    critic_cfg = config.get("critic", {})
    features_cfg = config.get("features", {})
    eval_cfg = config.get("eval", {})

    from simple_boat.envs.usv_env_minimal import USVEnvMinimal
    from simple_boat.envs.custom_feature_extractor_minimal import MinimalFeatureExtractor
    from simple_boat.envs.custom_ppo_policy_unified import UnifiedPolicy
    from simple_boat.envs.unified_ppo_trainer import UnifiedPPOTrainer
    from simple_boat.envs.eval_callback import DetailedEvalCallback, TrainingMetricsCallback

    train_sources = resolve_train_sources(config)
    train_scenario_dir, eval_scenario_dir = resolve_scratch_dirs(config)

    if train_sources:
        if not eval_scenario_dir.exists() or not list(eval_scenario_dir.glob("*.npz")):
            print(f"[ERROR] eval scenarios not found at {eval_scenario_dir.resolve()}")
            return 1
        print(f"[INFO] Train sources: {len(train_sources)}")
        for source in train_sources:
            print(f"[INFO]   {source['label']}: {source['file_count']} files cache={source['kf_cache_dir']}")
    else:
        for d, name in [(train_scenario_dir, "train"), (eval_scenario_dir, "eval")]:
            if not d.exists() or not list(d.glob("*.npz")):
                print(f"[ERROR] {name} scenarios not found at {d.resolve()}")
                return 1
        print(f"[INFO] Train: {len(list(train_scenario_dir.glob('*.npz')))} files")
    print(f"[INFO] Eval:  {len(list(eval_scenario_dir.glob('*.npz')))} files")

    run_dir, run_tag = resolve_scratch_run(config, args.seed)
    train_log_dir = run_dir / "logs" / "train"
    eval_log_dir = run_dir / "logs" / "eval"
    best_model_dir = run_dir / "best_model"
    os.makedirs(train_log_dir, exist_ok=True)
    os.makedirs(eval_log_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)
    write_run_metadata(
        run_dir=run_dir,
        config=config,
        seed=args.seed,
        config_source=pathlib.Path(args.config),
    )
    tensorboard_log_dir = None if args.no_tensorboard else train_log_dir / "tb"
    if tensorboard_log_dir is not None:
        os.makedirs(tensorboard_log_dir, exist_ok=True)

    print(f"[INFO] Run dir: {run_dir}")
    print(f"[INFO] Seed: {args.seed}")

    n_envs = int(ppo_cfg.get("n_envs", 8))
    if train_sources and n_envs != len(train_sources):
        raise ValueError(f"ppo.n_envs must equal train_sources count ({len(train_sources)}) for equal-source mixed training")
    seed = args.seed
    n_eval_episodes = int(eval_cfg.get("n_eval_episodes", 100))

    if train_sources:
        train_env_kwargs_list = []
        for source in train_sources:
            source_config = dict(config)
            source_cache = dict(source_config.get("cache", {}))
            source_cache["kf_cache_dir"] = source["kf_cache_dir"]
            source_cache["kf_cache_mode"] = source["kf_cache_mode"]
            source_config["cache"] = source_cache
            kwargs = build_env_kwargs(source_config, source["scenario_dir"])
            kwargs["grid_map"] = np.zeros((32, 32), dtype=np.uint8)
            train_env_kwargs_list.append(kwargs)
    else:
        train_env_kwargs = build_env_kwargs(config, train_scenario_dir)
        train_env_kwargs["grid_map"] = np.zeros((32, 32), dtype=np.uint8)
    eval_env_kwargs = build_env_kwargs(config, eval_scenario_dir)
    eval_env_kwargs["grid_map"] = np.zeros((32, 32), dtype=np.uint8)

    if train_sources:
        env = make_vec_env_from_kwargs_list(seed, USVEnvMinimal, train_env_kwargs_list, use_subproc=True)
    else:
        env = make_vec_env(n_envs, seed, USVEnvMinimal, train_env_kwargs, use_subproc=True)
    eval_env = make_vec_env(1, seed + 1000, USVEnvMinimal, eval_env_kwargs, use_subproc=True)

    norm_obs_keys = ["state", "dyn"]
    env = VecNormalize(
        env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        gamma=0.99,
        norm_obs_keys=norm_obs_keys,
    )
    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
        training=False,
        gamma=0.99,
        norm_obs_keys=norm_obs_keys,
    )

    value_loss_type = resolve_value_loss_type(config)
    freeze_sigma = bool(critic_cfg.get("freeze_sigma", False))

    policy_kwargs = dict(
        features_extractor_class=MinimalFeatureExtractor,
        features_extractor_kwargs=dict(features_dim=int(features_cfg.get("dim", 128))),
        value_loss_type=value_loss_type,
        freeze_sigma=freeze_sigma,
        log_std_init=-1.0,
    )

    n_steps = int(ppo_cfg.get("rollout_steps", 1024))
    batch_size = int(ppo_cfg.get("batch_size", 2048))
    n_epochs = int(ppo_cfg.get("epochs", 4))
    lr = float(ppo_cfg.get("learning_rate_initial", 3e-4))
    lr_final = float(ppo_cfg.get("learning_rate_final", 5e-5))
    lr_schedule_type = str(ppo_cfg.get("lr_schedule", "linear_floor"))

    gamma = float(ppo_cfg.get("gamma", 0.99))
    gae_lambda = float(ppo_cfg.get("gae_lambda", 0.95))
    clip_range = float(ppo_cfg.get("clip_range", 0.15))
    ent_coef = float(ppo_cfg.get("entropy_coef", 0.02))
    vf_coef = float(ppo_cfg.get("vf_coef", 0.5))
    target_kl = float(ppo_cfg.get("target_kl", 0.03))
    max_grad_norm = float(ppo_cfg.get("max_grad_norm", 0.5))

    if lr_schedule_type == "constant":
        lr_fn = constant_schedule(lr)
    elif lr_schedule_type == "linear":
        lr_fn = linear_schedule(lr)
    elif lr_schedule_type == "linear_floor":
        lr_fn = linear_floor_schedule(lr, lr_final)
    else:
        raise ValueError(f"Unknown lr_schedule: {lr_schedule_type}")
    print(f"[INFO] LR schedule: {lr_schedule_type}, initial={lr}, final={lr_final}")

    model = UnifiedPPOTrainer(
        policy=UnifiedPolicy,
        env=env,
        value_loss_type=value_loss_type,
        cwvl_trust_power=float(critic_cfg.get("trust_power", 1.0)),
        cwvl_normalize_trust_weights=bool(critic_cfg.get("normalize_trust_weights", False)),
        learning_rate=lr_fn,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        target_kl=target_kl,
        max_grad_norm=max_grad_norm,
        tensorboard_log=None if tensorboard_log_dir is None else str(tensorboard_log_dir),
        policy_kwargs=policy_kwargs,
        verbose=1,
        device=str(ppo_cfg.get("device", "auto")),
        seed=seed,
    )

    eval_freq_steps = int(eval_cfg.get("eval_freq_steps", 20000))
    eval_freq = max(1, eval_freq_steps // n_envs)
    checkpoint_freq = max(1, 20000 // n_envs)

    print(f"[INFO] Eval every {eval_freq} calls = {eval_freq * n_envs} steps, {n_eval_episodes} episodes")
    print(f"[INFO] N envs: {n_envs}, n_steps per rollout: {n_steps}")

    sync_cb = SyncVecNormalizeCallback(eval_env, verbose=0)
    save_ckpt_cb = SaveCheckpointCallback(str(run_dir / "checkpoints"), checkpoint_freq, verbose=0)

    eval_callback = DetailedEvalCallback(
        eval_env=eval_env,
        n_eval_episodes=n_eval_episodes,
        eval_freq=eval_freq,
        log_path=str(eval_log_dir),
        best_model_save_path=str(best_model_dir),
        csv_path=str(eval_log_dir / "eval_metrics.csv"),
        safety_distance=2.0,
        verbose=1,
    )

    train_metrics_cb = TrainingMetricsCallback(
        csv_path=str(train_log_dir / "training_metrics.csv"),
        verbose=0,
    )

    callback = CallbackList([sync_cb, eval_callback, save_ckpt_cb, train_metrics_cb])

    if args.smoke:
        total_steps = 10000
    elif args.train_steps is not None:
        total_steps = args.train_steps
    else:
        total_steps = int(config.get("train_steps", 1000000))
    print(f"[INFO] Total training steps: {total_steps}")

    try:
        model.learn(
            total_timesteps=total_steps,
            callback=callback,
            progress_bar=False,
            tb_log_name=None if args.no_tensorboard else run_tag,
        )

        final_model_path = str(run_dir / "final_model")
        model.save(final_model_path)
        env.save(str(run_dir / "vec_normalize_final.pkl"))
        print(f"[DONE] Model saved to {final_model_path}")
        print(f"[DONE] Best strict_success_rate: {eval_callback.best_strict_success_rate:.4f}")

    except KeyboardInterrupt:
        print("[INTERRUPTED] Saving current model...")
        model.save(str(run_dir / "interrupted_model"))
    finally:
        env.close()
        eval_env.close()


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
