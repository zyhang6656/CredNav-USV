"""Independent PPO and Hetero PPO runs using the frozen CWVL VOshape protocol."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import sys

import yaml

from . import train as legacy

ROOT = legacy.ROOT
ALGORITHMS = ('ppo', 'hetero_ppo')
DEFAULT_CONFIG = 'configs/training/ppo.yaml'
_ORIGINAL_METADATA = legacy.write_run_metadata


def fast_validate_data_counts(config):
    """Trust the already completed dataset audit; check only its compact contract."""
    manifest_path = ROOT / config['data']['manifest']
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('status') != 'complete' or manifest.get('expected_maps') != 4800:
        raise ValueError('dataset manifest is not a completed 4800-map audit')
    for source in config['data']['train_sources']:
        if len(list((ROOT / source['scenario_dir']).glob('*.npz'))) != int(source['expected_count']):
            raise ValueError(f"dataset count changed: {source['scenario_dir']}")
    if len(list((ROOT / config['data']['eval_scenario_dir']).glob('*.npz'))) != int(config['data']['eval_expected_count']):
        raise ValueError('validation dataset count changed')


def fast_validate_cache_audits(config):
    """Use prior strict audits as the cache gate without reopening every payload."""
    sources = [(s['kf_cache_dir'], s['scenario_dir']) for s in config['data']['train_sources']]
    sources.append((config['cache']['kf_cache_dir'], config['data']['eval_scenario_dir']))
    for cache_dir, _ in sources:
        audit_path = ROOT / cache_dir / 'strict_audit.json'
        audit = json.loads(audit_path.read_text(encoding='utf-8'))
        if audit.get('status') != 'pass' or audit.get('mode') != 'read_strict' or not audit.get('all_binned_candidates'):
            raise ValueError(f'cache lacks a completed strict audit: {cache_dir}')
        if audit.get('cache_hits') != audit.get('resets') or int(audit.get('resets', 0)) <= 0:
            raise ValueError(f'cache audit incomplete: {cache_dir}')


def reference_config(algo: str) -> Path:
    if algo not in ALGORITHMS:
        raise ValueError('VOshape comparison supports ppo and hetero_ppo only')
    return ROOT / f'configs/reference/{algo}.yaml'


def run_identity(algo: str) -> dict:
    reference_config(algo)
    return dict(run_root='runs/training', run_tag=f'{algo}_vo_shape_seed0')


def validate_config(config: dict, seed: int = 0) -> None:
    algo = config.get('algo')
    reference = yaml.safe_load(reference_config(algo).read_text(encoding='utf-8'))
    if (config.get('experiment_name') != f'training_{algo}'
            or config.get('run') != run_identity(algo)):
        raise ValueError('VOshape requires its independent experiment and output directory')
    if config.get('vo_shaping') != legacy.SHAPING:
        raise ValueError('VOshape reward settings must match the frozen CWVL experiment')
    if config.get('colregs_training') != {'reward_weight': 0}:
        raise ValueError('disable the original training rule reward to avoid double counting')
    projected = deepcopy(config)
    projected.pop('vo_shaping')
    for key in ('experiment_name', 'run', 'colregs_training'):
        projected[key] = deepcopy(reference[key])
    if projected != reference:
        raise ValueError('training protocol must exactly match the canonical algorithm config')
    legacy._BASE_VALIDATE(projected, seed)


def write_run_metadata(**kwargs) -> None:
    _ORIGINAL_METADATA(**kwargs)
    path = kwargs['run_dir'] / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    manifest['entrypoint'] = 'simple_boat/nonuniform/vo_shaping/train_variants.py'
    path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')


@contextmanager
def adapt_trainer(algo: str):
    """Reuse VOshape hooks while leaving algorithm construction in the base trainer."""
    reference = reference_config(algo)
    if legacy.base.validate_config is not legacy._BASE_VALIDATE:
        raise RuntimeError('nested trainer adaptation is not supported')

    def validate_selected(config, seed=0):
        if config.get('algo') != algo:
            raise ValueError('config algorithm does not match selected adapter')
        validate_config(config, seed)

    updates = dict(REFERENCE_CONFIG=reference, RUN=run_identity(algo),
                   validate_config=validate_selected, write_run_metadata=write_run_metadata,
                   _ACTIVE_RUN_DIR=None)
    originals = {name: getattr(legacy, name) for name in updates}
    try:
        for name, value in updates.items():
            setattr(legacy, name, value)
        with legacy.adapt_trainer() as base:
            base_originals = (base.validate_data_counts, base.validate_cache_audits)
            base.validate_data_counts = fast_validate_data_counts
            base.validate_cache_audits = fast_validate_cache_audits
            try:
                yield base
            finally:
                base.validate_data_counts, base.validate_cache_audits = base_originals
    finally:
        for name, value in originals.items():
            setattr(legacy, name, value)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    args, _ = parser.parse_known_args()
    # Let the canonical parser print its supported options without reading data.
    if '--help' in sys.argv or '-h' in sys.argv:
        return legacy.base.main()
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    original_argv = sys.argv[:]
    try:
        if '--config' not in sys.argv and not any(x.startswith('--config=') for x in sys.argv):
            sys.argv.extend(['--config', DEFAULT_CONFIG])
        with adapt_trainer(config.get('algo')) as base:
            result = base.main()
            if result not in (None, 0):
                return result
            if legacy._ACTIVE_RUN_DIR is None:
                raise RuntimeError('trainer exited without reserving a run directory')
            legacy.finalize_run(legacy._ACTIVE_RUN_DIR)
            return result
    finally:
        sys.argv[:] = original_argv


if __name__ == '__main__':
    raise SystemExit(main())
