"""Train CWVL with velocity-obstacle reward shaping."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import numpy as np
import yaml

from simple_boat.nonuniform.training import train as base
from simple_boat.nonuniform.training import environment as base_environment
from simple_boat.nonuniform.training.eval_callback import DetailedEvalCallback

ROOT = Path(__file__).resolve().parents[3]
REFERENCE_CONFIG = ROOT / 'configs/reference/cwvl.yaml'
DEFAULT_CONFIG = 'configs/training/cwvl.yaml'
SHAPING = dict(direction_weight=1.8, vo_weight=1.0, horizon=12.0, response_time=0.0)
RUN = dict(run_root='runs/training', run_tag='cwvl_vo_shape_seed0')
_BASE_VALIDATE = base.validate_config
_BASE_BUILD = base.build_env_kwargs
_BASE_METADATA = base.write_run_metadata
_ACTIVE_RUN_DIR = None


def validate_config(config: dict, seed: int = 0) -> None:
    reference = yaml.safe_load(REFERENCE_CONFIG.read_text(encoding='utf-8'))
    if config.get('experiment_name') != 'training_cwvl' or config.get('run') != RUN:
        raise ValueError('VOshape requires its independent experiment and output directory')
    if config.get('vo_shaping') != SHAPING:
        raise ValueError('Unexpected VO shaping parameters')
    if config.get('colregs_training') != {'reward_weight': 0}:
        raise ValueError('disable the original training rule reward to avoid double counting')
    projected = deepcopy(config)
    projected.pop('vo_shaping')
    for key in ('experiment_name', 'run', 'colregs_training'):
        projected[key] = deepcopy(reference[key])
    if projected != reference:
        raise ValueError('training protocol must exactly match the original nonuniform CWVL config')
    _BASE_VALIDATE(projected, seed)


def build_env_kwargs(config: dict, scenario_dir: Path) -> dict:
    kwargs = _BASE_BUILD(config, scenario_dir)
    kwargs['vo_shaping_config'] = deepcopy(config['vo_shaping'])
    return kwargs


def write_run_metadata(**kwargs) -> None:
    global _ACTIVE_RUN_DIR
    _BASE_METADATA(**kwargs)
    path = kwargs['run_dir'] / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    manifest.update(
        entrypoint='simple_boat/nonuniform/vo_shaping/train.py',
        startup_cache_validation='all_file_sha256_match_then_reuse_strict_payload_audit',
        reused_training_entrypoint='simple_boat/nonuniform/training/train.py',
        reference_config=str(REFERENCE_CONFIG.relative_to(ROOT)),
        reference_config_sha256=base.file_sha256(REFERENCE_CONFIG),
        vo_shaping=deepcopy(kwargs['config']['vo_shaping']),
        vectorization='in_process' if '--in-process' in sys.argv else 'four_subprocesses',
        expected_full_rollout_timesteps=(
            int(np.ceil(kwargs['config']['effective_train_steps'] /
                        (kwargs['config']['ppo']['n_envs'] * kwargs['config']['ppo']['rollout_steps'])))
            * kwargs['config']['ppo']['n_envs'] * kwargs['config']['ppo']['rollout_steps']),
    )
    path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    _ACTIVE_RUN_DIR = kwargs['run_dir']


def write_progress(run_dir: Path, timestep: int, phase: str) -> None:
    path = Path(run_dir) / 'progress.json'
    payload = dict(phase=phase, timestep=int(timestep), pid=os.getpid(),
                   updated_at=datetime.now(timezone.utc).isoformat())
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    temporary.replace(path)


class VOShapeEvalCallback(base.PairedEvalCallback):
    def _on_step(self):
        due = self.n_calls % self.eval_freq == 0
        run_dir = self.log_path.parents[1]
        if due:
            write_progress(run_dir, self.num_timesteps, 'validation')
        result = DetailedEvalCallback._on_step(self)
        if due:
            write_progress(run_dir, self.num_timesteps, 'training')
        return result


class RewardBounds:
    def __init__(self):
        self.steps = 0
        self.minimum = 0.
        self.maximum = -2.8

    def observe(self, info):
        direction, vo, total = [float(info[k]) for k in
                               ('r_vo_shape_direction', 'r_vo_shape_vo', 'r_vo_shape_total')]
        if (not np.isfinite([direction, vo, total]).all()
                or not -1.80000001 <= direction <= 1e-8
                or not -1.00000001 <= vo <= 1e-8
                or not np.isclose(direction + vo, total, atol=1e-8)):
            raise ValueError('invalid per-step VOshape reward bounds or component sum')
        self.steps += 1
        self.minimum = min(self.minimum, total)
        self.maximum = max(self.maximum, total)

    def summary(self):
        return dict(status='pass' if self.steps else 'empty', observed_steps=self.steps,
                    minimum_total=self.minimum, maximum_total=self.maximum)


class VOShapeTrainingCallback(base.ColregsTrainingCallback):
    def _on_training_start(self):
        self.reward_bounds = RewardBounds()
        write_progress(self.path.parents[2], self.num_timesteps, 'training')

    def _on_step(self):
        for info in self.locals['infos']:
            self.reward_bounds.observe(info)
        result = super()._on_step()
        if self.num_timesteps % 1024 == 0:
            write_progress(self.path.parents[2], self.num_timesteps, 'training')
        return result

    def _on_training_end(self):
        (self.path.parents[2] / 'reward_bounds.json').write_text(
            json.dumps(self.reward_bounds.summary(), indent=2), encoding='utf-8')


@contextmanager
def adapt_trainer():
    from .environment import USVEnvVOShape
    from .audit import cache_inventory
    from simple_boat.nonuniform.training import prepare_cache
    if base.validate_config is validate_config:
        raise RuntimeError('nested trainer adaptation is not supported')
    updates = [(base, 'validate_config', validate_config),
               (prepare_cache, 'cache_inventory', cache_inventory),
               (base, 'build_env_kwargs', build_env_kwargs),
               (base, 'write_run_metadata', write_run_metadata),
               (base, 'PairedEvalCallback', VOShapeEvalCallback),
               (base, 'ColregsTrainingCallback', VOShapeTrainingCallback),
               (base_environment, 'USVEnvTraining', USVEnvVOShape)]
    originals = [(module, name, getattr(module, name)) for module, name, _ in updates]
    try:
        for module, name, value in updates:
            setattr(module, name, value)
        yield base
    finally:
        for module, name, value in reversed(originals):
            setattr(module, name, value)


def finalize_run(run_dir: Path) -> None:
    run_dir = Path(run_dir)
    path = run_dir / 'completion.json'
    completion = json.loads(path.read_text(encoding='utf-8'))
    manifest = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
    if (completion['actual_timesteps'] != manifest['expected_full_rollout_timesteps']
            or completion['gradient_updates'] <= 0):
        raise ValueError('training did not complete its full rollout budget and gradient updates')
    artifacts = {}
    for name in ('best_model/best_model.zip', 'best_model/vec_normalize_best.pkl',
                 'final_model.zip', 'vec_normalize_final.pkl'):
        artifact = run_dir / name
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise FileNotFoundError(f'missing/nonempty training artifact: {artifact}')
        artifacts[name] = base.file_sha256(artifact)
    completion.update(complete=True, artifacts=artifacts,
                      finished_at=datetime.now(timezone.utc).isoformat())
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(completion, indent=2), encoding='utf-8')
    temporary.replace(path)
    write_progress(run_dir, completion['actual_timesteps'], 'complete')


def main():
    global _ACTIVE_RUN_DIR
    _ACTIVE_RUN_DIR = None
    if '--config' not in sys.argv and not any(x.startswith('--config=') for x in sys.argv):
        sys.argv.extend(['--config', DEFAULT_CONFIG])
    with adapt_trainer():
        result = base.main()
    if result not in (None, 0):
        return result
    if _ACTIVE_RUN_DIR is None:
        raise RuntimeError('trainer exited without reserving a run directory')
    finalize_run(_ACTIVE_RUN_DIR)
    return result


if __name__ == '__main__':
    raise SystemExit(main())
