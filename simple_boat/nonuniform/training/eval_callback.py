"""Custom evaluation callback for obs3 experiment.

Computes strict_success_rate (based on min_actual_distance) and other
fine-grained metrics. Logs to CSV. Selects best model by strict_success_rate.
"""

import csv
import hashlib
import numpy as np
import pathlib
from collections import defaultdict
from typing import Optional

from stable_baselines3.common.callbacks import BaseCallback


def compact_logger_key(key: str, max_length: int = 36) -> str:
    """Keep SB3 tabular keys unique after its fixed-width column truncation."""
    if len(key) <= max_length:
        return key
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
    return key[: max_length - 9] + "_" + digest
from stable_baselines3.common.vec_env import VecEnv

class DetailedEvalCallback(BaseCallback):
    """Periodic evaluation with detailed success/failure metrics.

    Saves best model by strict_success_rate (goal_reached AND min_actual_distance >= safety_distance).
    Logs all metrics to a CSV file.
    """

    def __init__(
        self,
        eval_env: VecEnv,
        n_eval_episodes: int = 100,
        eval_freq: int = 2500,  # in timesteps (will be divided by n_envs internally)
        log_path: str = "./eval_logs",
        best_model_save_path: str = "./best_model",
        csv_path: str = "./eval_logs/eval_metrics.csv",
        safety_distance: float = 2.0,
        episode_quota_per_env: Optional[list[int]] = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.n_eval_episodes = n_eval_episodes
        self.eval_freq = eval_freq
        self.log_path = pathlib.Path(log_path)
        self.best_model_save_path = pathlib.Path(best_model_save_path)
        self.csv_path = pathlib.Path(csv_path)
        self.safety_distance = safety_distance
        self.episode_quota_per_env = episode_quota_per_env

        self.log_path.mkdir(parents=True, exist_ok=True)
        self.best_model_save_path.mkdir(parents=True, exist_ok=True)

        self.best_strict_success_rate = -1.0
        self.evaluations_timesteps = []
        self.evaluations_results = []

        # Init CSV
        self._csv_header_written = False

    def _init_callback(self) -> None:
        if self.csv_path.parent != self.log_path:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        metrics = self._evaluate()
        timestep = self.num_timesteps

        # Log to CSV
        self._log_to_csv(timestep, metrics)

        # Log to tensorboard
        if self.logger is not None:
            for k, v in metrics.items():
                if v is not None and np.isfinite(v):
                    self.logger.record(compact_logger_key(f"eval/{k}"), v)
            self.logger.dump(timestep)

        # Best model by strict_success_rate
        ssr = metrics.get("strict_success_rate", 0.0)
        if ssr > self.best_strict_success_rate:
            self.best_strict_success_rate = ssr
            if self.best_model_save_path is not None:
                model_path = self.best_model_save_path / "best_model"
                vec_norm = self.model.get_vec_normalize_env()
                self.model.save(str(model_path))
                if vec_norm is not None:
                    vec_norm.save(str(self.best_model_save_path / "vec_normalize_best.pkl"))
            if self.verbose > 0:
                print(f"[EVAL] New best strict_success_rate={ssr:.4f} at step {timestep}")

        if self.verbose > 0:
            print(f"[EVAL step={timestep//1000}K] strict={metrics.get('strict_success_rate',0):.3f} "
                  f"raw={metrics.get('raw_success_rate',0):.3f} "
                  f"col={metrics.get('collision_rate',0):.3f} "
                  f"timeout={metrics.get('timeout_rate',0):.3f} "
                  f"unsafe={metrics.get('unsafe_near_miss_rate',0):.3f} "
                  f"min_ad={metrics.get('mean_min_actual_distance',0):.1f} "
                  f"ret={metrics.get('mean_return',0):.0f}")

        return True

    def _append_outcome(self, results: defaultdict, ep_rew: float, ep_steps: int, min_ad: float, reason: str) -> None:
        results['return'].append(float(ep_rew))
        results['steps'].append(int(ep_steps))
        results['min_actual_distance'].append(float(min_ad))

        is_collision = any(kw in str(reason).lower() for kw in
                           ['dynamic_obs', 'static_obs', 'out_of_bounds', 'collision'])
        if is_collision:
            results['collision'].append(1)
            results['raw_success'].append(0)
            results['strict_success'].append(0)
            results['unsafe_near_miss'].append(0)
            results['timeout'].append(0)
        elif reason == 'goal_reached':
            results['raw_success'].append(1)
            results['strict_success'].append(1 if min_ad >= self.safety_distance else 0)
            results['unsafe_near_miss'].append(0 if min_ad >= self.safety_distance else 1)
            results['collision'].append(0)
            results['timeout'].append(0)
        else:
            results['timeout'].append(1)
            results['raw_success'].append(0)
            results['strict_success'].append(0)
            results['collision'].append(0)
            results['unsafe_near_miss'].append(0)

    def _metrics_from_results(self, results: defaultdict) -> dict:
        n = len(results['return'])
        for k in ['collision', 'raw_success', 'strict_success', 'timeout', 'unsafe_near_miss']:
            while len(results[k]) < n:
                results[k].append(0)

        min_ads = [d for d in results['min_actual_distance'] if d < 999]
        arrival_times = [s * 0.1 for s, r in zip(results['steps'], results['raw_success']) if r == 1]

        return {
            'raw_success_rate': float(np.mean(results['raw_success'])) if n else 0.0,
            'strict_success_rate': float(np.mean(results['strict_success'])) if n else 0.0,
            'collision_rate': float(np.mean(results['collision'])) if n else 0.0,
            'timeout_rate': float(np.mean(results['timeout'])) if n else 0.0,
            'unsafe_near_miss_rate': float(np.mean(results['unsafe_near_miss'])) if n else 0.0,
            'mean_min_actual_distance': float(np.mean(min_ads)) if min_ads else float('inf'),
            '5p_min_actual_distance': float(np.percentile(min_ads, 5)) if min_ads else float('inf'),
            'mean_return': float(np.mean(results['return'])) if n else 0.0,
            'return_std': float(np.std(results['return'])) if n else 0.0,
            'mean_path_length': float(np.mean(results['steps'])) if n else 0.0,
            'mean_arrival_time': float(np.mean(arrival_times)) if arrival_times else float('inf'),
        }

    def _evaluate_vectorized_exact(self) -> dict:
        """Run fixed per-env episode quotas on a vectorized eval env."""
        quotas = np.asarray(self.episode_quota_per_env, dtype=np.int32)
        n_envs = int(getattr(self.eval_env, "num_envs", len(quotas)))
        if len(quotas) != n_envs:
            raise ValueError(f"episode_quota_per_env length {len(quotas)} != eval_env.num_envs {n_envs}")

        results = defaultdict(list)
        completed = np.zeros(n_envs, dtype=np.int32)
        ep_returns = np.zeros(n_envs, dtype=np.float64)
        ep_steps = np.zeros(n_envs, dtype=np.int32)
        ep_min_actual = np.full(n_envs, np.inf, dtype=np.float64)

        obs = self.eval_env.reset()
        while int(completed.sum()) < int(quotas.sum()):
            action, _ = self.model.predict(obs, deterministic=True)
            obs, rewards, dones, info_list = self.eval_env.step(action)

            for i in range(n_envs):
                if completed[i] >= quotas[i]:
                    continue

                info = info_list[i] if isinstance(info_list, (list, tuple)) else info_list
                ep_returns[i] += float(rewards[i]) if hasattr(rewards, '__iter__') else float(rewards)
                ep_steps[i] += 1

                ad = info.get('min_actual_distance', float('inf'))
                if np.isfinite(ad):
                    ep_min_actual[i] = min(ep_min_actual[i], float(ad))

                done_i = bool(dones[i]) if hasattr(dones, '__iter__') else bool(dones)
                if not done_i:
                    continue

                reason = info.get('reason') or info.get('timeout_reason') or 'timeout'
                terminal_min_ad = info.get('ep_min_actual_distance', ep_min_actual[i])
                min_ad = float(terminal_min_ad) if np.isfinite(terminal_min_ad) else float(ep_min_actual[i])
                self._append_outcome(results, ep_returns[i], int(ep_steps[i]), min_ad, str(reason))

                completed[i] += 1
                ep_returns[i] = 0.0
                ep_steps[i] = 0
                ep_min_actual[i] = np.inf

        return self._metrics_from_results(results)

    def _evaluate(self) -> dict:
        """Run n_eval_episodes and compute detailed metrics."""
        if self.episode_quota_per_env is not None:
            return self._evaluate_vectorized_exact()

        results = defaultdict(list)

        n_episodes_done = 0
        obs = self.eval_env.reset()

        # We need to handle VecEnv properly — run episodes one at a time
        # Actually for simplicity, run episodes sequentially using the first env
        # Get the underlying env
        try:
            # For DummyVecEnv or SubprocVecEnv, we can access the envs
            env = self.eval_env.envs[0] if hasattr(self.eval_env, 'envs') else self.eval_env
        except (IndexError, AttributeError):
            # Fallback: use the vec env directly
            env = self.eval_env

        # For VecNormalize, get the raw env
        if hasattr(env, 'venv'):
            raw_env = env.venv.envs[0] if hasattr(env.venv, 'envs') else env.venv
        elif hasattr(env, 'env'):
            raw_env = env.env
        else:
            raw_env = env

        # Actually, let's use a better approach: run via predict() on the vec env
        for ep_idx in range(self.n_eval_episodes):
            obs = self.eval_env.reset()
            done = False
            ep_rew = 0.0
            ep_steps = 0
            actual_ds = []

            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, rew, done_arr, info_list = self.eval_env.step(action)
                done = done_arr[0] if hasattr(done_arr, '__iter__') else done_arr
                ep_rew += float(rew[0]) if hasattr(rew, '__iter__') else float(rew)
                ep_steps += 1

                info = info_list[0] if isinstance(info_list, (list, tuple)) else info_list
                ad = info.get('min_actual_distance', float('inf'))
                if np.isfinite(ad):
                    actual_ds.append(float(ad))

            # Determine outcome
            info = info_list[0] if isinstance(info_list, (list, tuple)) else info_list
            reason = info.get('reason', 'timeout')
            min_ad = min(actual_ds) if actual_ds else float('inf')

            self._append_outcome(results, ep_rew, ep_steps, min_ad, str(reason))

        return self._metrics_from_results(results)

    def _log_to_csv(self, timestep: int, metrics: dict):
        """Append eval metrics to CSV. Always writes a fixed set of columns."""
        # Use fixed column order so DictReader never sees new fields mid-file
        fixed_keys = [
            'timestep', 'raw_success_rate', 'strict_success_rate',
            'collision_rate', 'timeout_rate', 'unsafe_near_miss_rate',
            'mean_min_actual_distance', '5p_min_actual_distance',
            'mean_return', 'return_std', 'mean_path_length',
        ]
        row = {'timestep': timestep}
        for k in fixed_keys[1:]:
            v = metrics.get(k, np.nan)
            row[k] = v if (v is not None and np.isfinite(v)) else np.nan

        file_exists = self.csv_path.exists()
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fixed_keys)
            if not file_exists or not self._csv_header_written:
                writer.writeheader()
                self._csv_header_written = True
            writer.writerow(row)


class TrainingMetricsCallback(BaseCallback):
    """Logs training metrics (losses, entropy, etc.) to CSV for later plotting."""

    def __init__(self, csv_path: str, verbose: int = 0):
        super().__init__(verbose)
        self.csv_path = pathlib.Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._header_written = False

    def _on_step(self) -> bool:
        # SB3 logs training metrics to logger every rollout
        # We collect them at each call
        if self.logger is not None and hasattr(self.logger, 'name_to_value'):
            values = self.logger.name_to_value
            train_metrics = {k: v for k, v in values.items()
                           if any(p in k for p in ['train/', 'loss', 'entropy', 'kl', 'clip',
                                                    'explained_variance', 'learning_rate'])}
            if train_metrics:
                row = {'timestep': self.num_timesteps}
                row.update({k.replace('train/', ''): v for k, v in train_metrics.items()})

                file_exists = self.csv_path.exists()
                with open(self.csv_path, 'a', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                    if not file_exists or not self._header_written:
                        writer.writeheader()
                        self._header_written = True
                    writer.writerow(row)
        return True
