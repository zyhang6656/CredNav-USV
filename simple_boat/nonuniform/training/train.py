"""Stage O3-train: PPO from scratch on obs3 with detailed metrics."""

import argparse
import json
import os
import pathlib
import sys
import yaml
import multiprocessing
import hashlib
import uuid
import platform
from collections import defaultdict
import gymnasium as gym
from typing import Callable

import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback, CallbackList
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.vec_env import VecNormalize, sync_envs_normalization
from stable_baselines3.common.utils import set_random_seed

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simple_boat.envs.eval_callback import DetailedEvalCallback


def trust_mode(config):
    mode = config.get("trust", {}).get("mode", "oracle_tmse")
    if mode not in ("oracle_tmse", "tfe_dns"):
        raise ValueError(f"unsupported training trust mode: {mode!r}")
    return mode


def trust_cache_directory(config, directory):
    if directory and trust_mode(config) == "tfe_dns":
        directory = pathlib.Path(directory)
        if directory.name != "tfe_dns":
            directory = directory / "tfe_dns"
    return directory


def validate_config(config: dict, seed: int = 0) -> None:
    """Reject accidental changes to the frozen experiment contract."""
    if seed != 0 or config.get('train_steps') != 5000000:
        raise ValueError('initial experiment requires seed0 and 5000000 steps')
    resolve_value_loss_type(config)
    if config.get('ppo', {}).get('n_envs') != 4:
        raise ValueError('four equal-source training environments required')
    sources = config.get('data', {}).get('train_sources', [])
    if [s['label'] for s in sources] != ['obs3', 'obs4', 'obs5', 'obs6']:
        raise ValueError('training sources must be obs3 through obs6 in order')
    if any(s.get('kf_cache_mode') != 'read_strict' for s in sources):
        raise ValueError('training requires read_strict precomputed caches')
    if config.get('cache', {}).get('kf_cache_mode') != 'read_strict':
        raise ValueError('validation requires read_strict precomputed caches')
    trust_mode(config)
    if config.get('env', {}).get('filter_execution_mode') != 'precomputed':
        raise ValueError('precomputed filtering required')
    if any(config.get('civo', {}).get(k, False) for k in ('enabled', 'shield_enabled')):
        raise ValueError('training must not use safety filtering')
    if config.get('rc_colregs', {}).get('reward_weight', 0) != 0:
        raise ValueError('legacy right-turn metric must not contribute reward')
    if config.get('colregs_training', {}).get('reward_weight') != 3:
        raise ValueError('initial COLREGS weight is frozen at 3')


def validate_data_counts(config: dict) -> None:
    from simple_boat.nonuniform.training.prepare_data import validate_dataset
    manifest = validate_dataset(pathlib.Path(config['data']['manifest']).parent)
    if manifest.get('status') != 'complete':
        raise ValueError('dataset audit must be complete before training')
    entries = [(pathlib.Path(s['scenario_dir']), s['expected_count'])
               for s in config['data']['train_sources']]
    entries.append((pathlib.Path(config['data']['eval_scenario_dir']),
                    config['data']['eval_expected_count']))
    for directory, expected in entries:
        actual = len(list(directory.glob('*.npz')))
        if actual != expected:
            raise ValueError(f'{directory}: expected {expected} maps, found {actual}')


def reserve_run_directory(run_dir: pathlib.Path) -> None:
    """Atomic reservation: never overwrite even an incomplete prior run."""
    run_dir.mkdir(parents=True, exist_ok=False)


def cache_protocol_digest(config):
    # Resolved defaults matter just as much as explicit YAML settings. Rewards,
    # actor/critic settings and storage location do not affect replay numbers.
    kwargs = build_env_kwargs(config, pathlib.Path('.'))
    keys = {'dt', 'max_episode_steps', 'use_filter', 'filter_execution_mode',
            'risk_distance_threshold', 'tcpa_horizon', 'trigger_on_risk_active'}
    prefixes = ('burst_', 'bias_', 'measurement_', 'nominal_', 'path_progress_', 'trust_')
    protocol = {k: v for k, v in kwargs.items() if k in keys or k.startswith(prefixes)}
    from simple_boat.nonuniform import ekf
    from simple_boat.nonuniform.training.cache import CACHE_NAMESPACE
    protocol['estimator'] = ekf.estimator_metadata()
    protocol['training_cache_format'] = CACHE_NAMESPACE
    from simple_boat.nonuniform.training.environment import BURST_WINDOW_POLICY
    protocol['burst_window_policy'] = BURST_WINDOW_POLICY
    return hashlib.sha256(yaml.safe_dump(protocol, sort_keys=True).encode()).hexdigest()


def file_sha256(path):
    hasher = hashlib.sha256()
    with pathlib.Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def cache_code_hashes():
    """Track the actual numerical implementation, including the compact codec."""
    names = ('simple_boat/nonuniform/environment.py', 'simple_boat/nonuniform/ekf.py',
             'simple_boat/nonuniform/dynamics.py', 'simple_boat/envs/filter_trust.py',
             'simple_boat/envs/noise_models.py', 'simple_boat/utils/utils.py',
             'simple_boat/nonuniform/training/environment.py',
             'simple_boat/nonuniform/training/cache.py',
             'simple_boat/nonuniform/training/prepare_cache.py',
             'simple_boat/nonuniform/training/train.py', 'scripts/eval_helpers.py')
    names += ('simple_boat/envs/tfe_dns.py', 'simple_boat/nonuniform/tfe_dns.py')
    return {name: file_sha256(REPO_ROOT / name) for name in names}


def validate_cache_audits(config):
    sources = [(s['kf_cache_dir'], s['scenario_dir']) for s in config['data']['train_sources']]
    sources.append((config['cache']['kf_cache_dir'], config['data'].get('eval_scenario_dir', '.')))
    current_code = cache_code_hashes()
    for cache_dir, scenario_dir in sources:
        cache_dir = trust_cache_directory(config, cache_dir)
        audit_path = pathlib.Path(cache_dir) / 'strict_audit.json'
        if not audit_path.is_file():
            raise FileNotFoundError(f'missing strict cache audit: {audit_path}')
        receipt = audit_path.read_bytes()
        audit = json.loads(receipt)
        if audit.get('status') != 'pass' or audit.get('mode') != 'read_strict':
            raise ValueError(f'cache audit must confirm read_strict coverage: {audit_path}')
        if audit.get('cache_protocol_sha256') != cache_protocol_digest(config):
            raise ValueError(f'cache audit protocol mismatch: {audit_path}')
        migrated = audit.get('code_sha256') != current_code
        if migrated:
            from simple_boat.nonuniform.training.cache_compatibility import reviewed_receipt
            if not reviewed_receipt(receipt, current_code, config):
                raise ValueError(f'cache audit code mismatch: {audit_path}')
        if not audit.get('all_binned_candidates'):
            raise ValueError(f'cache audit must cover all binned candidates: {audit_path}')
        expected = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(pathlib.Path(scenario_dir).glob('*.npz'))}
        if audit.get('scenario_sha256') != expected:
            raise ValueError(f'cache audit map coverage mismatch: {audit_path}')
        if audit.get('cache_hits') != audit.get('resets') or audit.get('resets', 0) <= 0:
            raise ValueError(f'cache audit incomplete: {audit_path}')
        if migrated:
            from simple_boat.nonuniform.training.cache_compatibility import verify_reviewed_files
            verify_reviewed_files(pathlib.Path(cache_dir), audit)
            continue
        from simple_boat.nonuniform.training.prepare_cache import cache_inventory
        actual = cache_inventory(pathlib.Path(cache_dir))
        if actual['cache_file_count'] != audit['resets']:
            raise ValueError(f'cache audit inventory coverage mismatch: {audit_path}')
        if any(actual[key] != audit.get(key) for key in
               ('cache_namespace', 'cache_file_count', 'cache_bytes', 'cache_sha256', 'cache_metadata_sha256')):
            raise ValueError(f'cache audit inventory changed: {audit_path}')


def build_validation_schedule(directory: pathlib.Path, episodes: int = 200) -> list[str]:
    if episodes <= 0 or episodes % 4:
        raise ValueError('validation episode count must be a positive multiple of four')
    groups = {n: [] for n in range(3, 7)}
    for path in sorted(directory.glob('*.npz')):
        with np.load(path, allow_pickle=False) as data:
            count = int(data['dyn_traj'].shape[1])
        if count not in groups:
            raise ValueError(f'unexpected validation density {count}: {path}')
        groups[count].append(str(path.resolve()))
    rng = np.random.default_rng(1000)
    schedule = []
    for count, paths in groups.items():
        if len(paths) < episodes // 4:
            raise ValueError(f'not enough obs{count} validation maps')
        schedule.extend(str(p) for p in rng.choice(paths, episodes // 4, replace=False))
    return schedule


class PairedValidationWrapper(gym.Wrapper):
    """Select explicit map/seed pairs independently of policy episode lengths."""
    def __init__(self, env, files):
        super().__init__(env)
        self.files = files
        self.episode_index = 0

    def set_validation_episode(self, episode_index):
        self.episode_index = int(episode_index)

    def reset(self, *, seed=None, options=None):
        from scripts.eval_helpers import load_scenario_into_env
        load_scenario_into_env(self.env, self.files[self.episode_index])
        return self.env.reset(seed=1000 + self.episode_index, options=options)


def colregs_record(info: dict) -> dict:
    return {k: (v.item() if isinstance(v, np.generic) else v)
            for k, v in info.items() if 'colregs' in k.lower() or k.startswith('r_') or k == 'training_base_reward'}


def append_jsonl(path: pathlib.Path, row: dict) -> None:
    # Strict JSON represents unavailable rates as null, never as a fabricated zero.
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, np.ndarray)):
            return [clean(v) for v in value]
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(clean(row), allow_nan=False) + '\n')


class EpisodeMetrics:
    """Accumulate raw physical reward parts, never normalized rollout rewards."""
    def __init__(self):
        self.sums = defaultdict(float)

    def update(self, info):
        for key, value in info.items():
            if key.startswith('r_') or key == 'training_base_reward':
                if not np.isfinite(value):
                    raise FloatingPointError(f'nonfinite reward component {key}')
                self.sums['reward_sum_' + key] += float(value)
            if key.startswith('training_colregs_') and key.endswith(('_emergency_count', '_conflict_count')) and 'episode_' not in key:
                self.sums['sum_' + key] += int(value)

    def finish(self, info):
        row = {**colregs_record(info), **self.sums}
        self.sums.clear()
        return row


def pool_episode_metrics(rows):
    """Pool counts before dividing; never average rates or invent no-risk zeros."""
    totals = defaultdict(float)
    for row in rows:
        for key, value in row.items():
            if value is not None and (key.endswith('_count') and 'episode_' in key
                                      or key.startswith(('reward_sum_', 'sum_training_colregs_'))):
                totals[key] += value
    for key, value in list(totals.items()):
        if key.endswith('eligible_encounter_count'):
            prefix = key[:-len('eligible_encounter_count')]
            totals[prefix + 'encounter_violation_rate'] = totals.get(prefix + 'violated_encounter_count', 0) / value if value else None
        if key.endswith('eligible_count'):
            prefix = key[:-len('eligible_count')]
            totals[prefix + 'violation_rate'] = totals.get(prefix + 'violation_count', 0) / value if value else None
    return dict(totals)


class ColregsTrainingCallback(BaseCallback):
    def __init__(self, path):
        super().__init__()
        self.path = pathlib.Path(path)
        self.episodes = defaultdict(EpisodeMetrics)

    def _on_step(self):
        if not np.isfinite(self.locals['rewards']).all():
            raise FloatingPointError('non-finite training reward')
        for index, (done, info) in enumerate(zip(self.locals['dones'], self.locals['infos'])):
            self.episodes[index].update(info)
            if done:
                append_jsonl(self.path, {'timestep': self.num_timesteps, 'env_index': index,
                                        **self.episodes[index].finish(info)})
        return True


class PairedEvalCallback(DetailedEvalCallback):
    def _evaluate(self):
        results = defaultdict(list)
        rows = []
        for episode in range(self.n_eval_episodes):
            self.eval_env.env_method('set_validation_episode', episode)
            obs = self.eval_env.reset()
            reward_sum, steps, min_distance = 0.0, 0, float('inf')
            accumulator = EpisodeMetrics()
            while True:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, rewards, dones, infos = self.eval_env.step(action)
                info = infos[0]
                accumulator.update(info)
                reward_sum += float(rewards[0])
                steps += 1
                distance = float(info.get('min_actual_distance', float('inf')))
                if np.isfinite(distance):
                    min_distance = min(min_distance, distance)
                if dones[0]:
                    break
            self._append_outcome(results, reward_sum, steps, min_distance,
                                 str(info.get('reason', 'timeout')))
            row = accumulator.finish(info)
            rows.append(row)
            append_jsonl(self.log_path / 'colregs_episodes.jsonl', {
                'timestep': self.num_timesteps, 'episode': episode,
                'seed': 1000 + episode, **row})
        metrics = {**self._metrics_from_results(results), **pool_episode_metrics(rows)}
        append_jsonl(self.log_path / 'evaluation_summary.jsonl', {'timestep': self.num_timesteps, **metrics})
        return metrics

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
        kwargs = dict(env_kwargs)
        validation_files = kwargs.pop("_validation_files", None)
        env = env_class(**kwargs)
        if validation_files is not None:
            env = PairedValidationWrapper(env, validation_files)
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


def resolve_scratch_run(config: dict, seed: int, smoke: bool = False) -> tuple[pathlib.Path, str]:
    exp_name = config.get("experiment_name", "obs3_ppo_scratch")
    run_cfg = config.get("run", {})
    run_tag = str(run_cfg.get("run_tag", f"ppo_obs3_seed{seed}"))
    run_root = pathlib.Path(run_cfg.get("run_root", f"./runs/obs3/{exp_name}"))
    if trust_mode(config) == "tfe_dns":
        run_tag += "_tfe_dns"
    if smoke:
        run_root = run_root / "smoke"
        run_tag += "_" + uuid.uuid4().hex[:12]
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
    def digest(path):
        hasher = hashlib.sha256()
        with pathlib.Path(path).open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                hasher.update(block)
        return hasher.hexdigest()

    code_files = sorted((REPO_ROOT / 'simple_boat').rglob('*.py'))
    code_files.extend(REPO_ROOT / name for name in
                      ('scripts/train_obs3.py', 'scripts/eval_helpers.py'))
    directories = [pathlib.Path(s['scenario_dir']) for s in config['data']['train_sources']]
    directories.append(pathlib.Path(config['data']['eval_scenario_dir']))
    data_files = [p for directory in directories for p in sorted(directory.glob('*.npz'))]
    import importlib.metadata
    manifest = {
        "schema_version": 2,
        "entrypoint": "simple_boat/nonuniform/training/train.py",
        "config_source": config_source.as_posix(),
        "config_sha256": digest(config_source),
        "resolved_config_sha256": digest(run_dir / 'resolved_config.yaml'),
        "code_sha256": {str(p.relative_to(REPO_ROOT)): digest(p) for p in code_files},
        "data_sha256": {str(p): digest(p) for p in data_files},
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ('numpy', 'torch', 'stable_baselines3', 'gymnasium')},
        "validation_schedule": config.get('validation_schedule', []),
        "validation_seed_rule": "1000 + episode_index; explicit stratified unique maps",
        "smoke": config.get('smoke', False),
        "effective_train_steps": config.get('effective_train_steps'),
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
        kf_cache_dir=trust_cache_directory(config, cache_cfg.get("kf_cache_dir")),
        kf_cache_mode=str(cache_cfg.get("kf_cache_mode", "off")),
        compact_cache=bool(cache_cfg.get("compact_cache", True)),
        compact_cache_memory_budget_bytes=int(cache_cfg.get("memory_budget_bytes", 128 * 1024 * 1024)),
        compact_cache_compressed=bool(cache_cfg.get("compressed", True)),
        # Trust
        trust_mode=trust_mode(config),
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
    kwargs["filter_execution_mode"] = "precomputed"
    kwargs["colregs_reward_weight"] = float(config.get("colregs_training", {}).get("reward_weight", 3.0))
    return kwargs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/reference/ppo.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-steps", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-tensorboard", action="store_true")
    parser.add_argument("--in-process", action="store_true", help="Four logical envs in one process to limit Windows commit memory")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)

    config = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    validate_config(config, seed=args.seed)
    if args.train_steps is not None and args.train_steps <= 0:
        raise ValueError("--train-steps must be positive")
    if args.train_steps is not None and not args.smoke and args.train_steps != 5000000:
        raise ValueError("short runs require --smoke to protect production outputs")
    if args.smoke:
        config["ppo"]["rollout_steps"] = 32
        config["ppo"]["batch_size"] = 128
        config["ppo"]["epochs"] = 2
        config["eval"]["eval_freq_steps"] = 128
        config["eval"]["n_eval_episodes"] = 4
    config["effective_train_steps"] = (args.train_steps or 256) if args.smoke else 5000000
    config["smoke"] = bool(args.smoke)
    ppo_cfg = config.get("ppo", {})
    critic_cfg = config.get("critic", {})
    features_cfg = config.get("features", {})
    eval_cfg = config.get("eval", {})

    from simple_boat.nonuniform.training.environment import USVEnvTraining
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

    validate_data_counts(config)
    validate_cache_audits(config)
    validation_files = build_validation_schedule(eval_scenario_dir, int(eval_cfg["n_eval_episodes"]))
    config["validation_schedule"] = validation_files
    run_dir, run_tag = resolve_scratch_run(config, args.seed, smoke=args.smoke)
    reserve_run_directory(run_dir)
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
    eval_env_kwargs["colregs_truth_audit"] = True
    eval_env_kwargs["load_on_reset"] = False
    eval_env_kwargs["_validation_files"] = validation_files

    if train_sources:
        env = make_vec_env_from_kwargs_list(seed, USVEnvTraining, train_env_kwargs_list, use_subproc=not args.in_process)
    else:
        env = make_vec_env(n_envs, seed, USVEnvTraining, train_env_kwargs, use_subproc=True)
    eval_env = make_vec_env(1, seed + 1000, USVEnvTraining, eval_env_kwargs, use_subproc=False)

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

    eval_callback = PairedEvalCallback(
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

    colregs_cb = ColregsTrainingCallback(train_log_dir / "colregs_episodes.jsonl")
    callback = CallbackList([sync_cb, eval_callback, save_ckpt_cb, train_metrics_cb, colregs_cb])

    total_steps = int(config["effective_train_steps"])
    print(f"[INFO] Total training steps: {total_steps}")
    print(f"[INFO] SB3 full-rollout budget rounds up to {int(np.ceil(total_steps / (n_envs*n_steps)))*n_envs*n_steps}")
    initial_parameters = ([p.detach().cpu().clone() for p in model.policy.parameters()]
                          if args.smoke else None)

    try:
        model.learn(
            total_timesteps=total_steps,
            callback=callback,
            progress_bar=False,
            tb_log_name=None if args.no_tensorboard else run_tag,
        )

        if args.smoke:
            changed = any(not np.array_equal(before.numpy(), after.detach().cpu().numpy())
                          for before, after in zip(initial_parameters, model.policy.parameters()))
            losses = {k: float(v) for k, v in model.logger.name_to_value.items()
                      if k.startswith('train/') and np.isscalar(v)}
            finite = all(np.isfinite(v) for v in losses.values())
            updates = int(model._n_updates)
            if not changed or updates <= 0 or not finite or not losses:
                raise RuntimeError('smoke failed: expected real gradient updates and finite training metrics')
            (run_dir / 'smoke_report.json').write_text(json.dumps({
                'parameters_changed': changed, 'gradient_updates': updates,
                'train_metrics_finite': finite, 'train_metrics': losses,
                'actual_timesteps': model.num_timesteps,
            }, indent=2), encoding='utf-8')

        final_model_path = str(run_dir / "final_model")
        model.save(final_model_path)
        env.save(str(run_dir / "vec_normalize_final.pkl"))
        (run_dir / "completion.json").write_text(json.dumps({"requested_timesteps": total_steps, "actual_timesteps": model.num_timesteps, "gradient_updates": int(model._n_updates)}, indent=2), encoding="utf-8")
        print(f"[DONE] Model saved to {final_model_path}")
        print(f"[DONE] Best strict_success_rate: {eval_callback.best_strict_success_rate:.4f}")

    except KeyboardInterrupt:
        print("[INTERRUPTED] Saving current model...")
        model.save(str(run_dir / "interrupted_model"))
        env.save(str(run_dir / "vec_normalize_interrupted.pkl"))
        raise
    finally:
        env.close()
        eval_env.close()


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    raise SystemExit(main())
