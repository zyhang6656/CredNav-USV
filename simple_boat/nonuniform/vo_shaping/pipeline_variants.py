"""Sequential PPO/Hetero-PPO VOshape training followed by a paired comparison."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from .pipeline import (ROOT, ExclusiveLock, run_child, write_status,
                      verify_completion, verify_evaluation, find_new_smoke)
from .train import check_smoke_evidence
from .compare_variants import METHODS, verify_variant_training

RUN_ROOT = ROOT / 'runs/training'
ALGORITHMS = ('ppo', 'hetero_ppo')

def verify_comparison(directory):
    verify_evaluation(directory)
    manifest = json.loads((Path(directory) / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('methods') != list(METHODS):
        raise ValueError('evaluation methods differ from the approved comparison')
    paths = {f'{algo}_vo_shape': RUN_ROOT / f'{algo}_vo_shape_seed0' for algo in ALGORITHMS}
    paths['cwvl_vo_shape'] = ROOT / 'runs/training/cwvl_vo_shape_seed0'
    for count in range(3, 11):
        for method, path in paths.items():
            actual = verify_variant_training(path, method)
            recorded = manifest['arms'][str(count)][method]
            for key in ('checkpoint_sha256', 'vec_normalize_sha256', 'manifest_sha256'):
                if actual[key] != recorded[key]:
                    raise ValueError(f'evaluation training identity mismatch: {method}/{key}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'results/vo_shaping_comparison_v1')
    parser.add_argument('--in-process', action='store_true')
    parser.add_argument('--no-tensorboard', action='store_true')
    args = parser.parse_args(argv)
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    status = root/'pipeline_status.json'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    stage = 'preflight'
    with ExclusiveLock(RUN_ROOT/'pipeline.lock'):
        try:
            # Validate all existing outputs before starting any expensive job.
            for algo in ALGORITHMS:
                formal = RUN_ROOT/f'{algo}_vo_shape_seed0'
                if formal.exists():
                    verify_variant_training(formal, f'{algo}_vo_shape')
            directory = root/'evaluation'
            if directory.exists():
                verify_comparison(directory)
                write_status(status, status='complete', stage='complete', child_pid=None,
                             evaluation_dir=str(directory), error=None)
                return 0
            write_status(status, status='running', stage=stage, child_pid=None,
                         error=None, failed_stage=None,
                         started_at=datetime.now(timezone.utc).isoformat())
            for algo in ALGORITHMS:
                formal = RUN_ROOT/f'{algo}_vo_shape_seed0'
                if formal.exists():
                    continue
                common = [sys.executable, '-u', '-m',
                          'simple_boat.nonuniform.vo_shaping.train_variants',
                          '--config', f'configs/training/{algo}.yaml',
                          '--seed', '0']
                if args.in_process:
                    common.append('--in-process')
                if args.no_tensorboard:
                    common.append('--no-tensorboard')
                write_status(status, algorithm=algo, run_dir=str(formal), smoke_dir=None)
                smoke_root = RUN_ROOT/'smoke'
                smoke_root.mkdir(parents=True, exist_ok=True)
                before = {p for p in smoke_root.iterdir() if p.is_dir()}
                stage = f'{algo}_smoke'
                run_child([*common, '--smoke', '--train-steps', '1024'],
                          root/f'{stamp}_{stage}.log', status, stage)
                smoke = find_new_smoke(smoke_root, before)
                verify_completion(smoke, 1024)
                report = json.loads((smoke/'smoke_report.json').read_text(encoding='utf-8'))
                rows = [json.loads(line) for line in
                        (smoke/'logs/train/colregs_episodes.jsonl').read_text(encoding='utf-8').splitlines()
                        if line.strip()]
                bounds = json.loads((smoke/'reward_bounds.json').read_text(encoding='utf-8'))
                evidence = check_smoke_evidence(report, rows, bounds)
                (root/f'{algo}_reward_scale_report.json').write_text(
                    json.dumps(evidence, indent=2), encoding='utf-8')
                write_status(status, smoke_dir=str(smoke))
                stage = f'{algo}_formal'
                run_child(common, root/f'{stamp}_{stage}.log', status, stage)
                verify_completion(formal, 5_000_000)
                verify_variant_training(formal, f'{algo}_vo_shape')
            stage = 'evaluation'
            run_child([sys.executable, '-u', '-m',
                       'simple_boat.nonuniform.vo_shaping.compare_variants',
                       '--output-dir', str(directory)],
                      root/f'{stamp}_{stage}.log', status, stage)
            verify_comparison(directory)
            write_status(status, status='complete', stage='complete', child_pid=None,
                         evaluation_dir=str(directory), finished_at=datetime.now(timezone.utc).isoformat())
        except BaseException as exc:
            write_status(status, status='failed', stage='failed', failed_stage=stage,
                         error=str(exc), child_pid=None)
            raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
