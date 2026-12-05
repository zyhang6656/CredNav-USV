"""Sequential artifact-verified smoke, fresh formal training and paired evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from .train import check_smoke_evidence

ROOT = Path(__file__).resolve().parents[3]
RUN_ROOT = ROOT / 'runs/training'
RUN_TAG = 'cwvl_vo_shape_seed0'
ARTIFACTS = ('best_model/best_model.zip', 'best_model/vec_normalize_best.pkl',
             'final_model.zip', 'vec_normalize_final.pkl')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class ExclusiveLock:
    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open('a+b')
        self.handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.handle.close()
            raise RuntimeError('pipeline already running') from exc
        return self

    def __exit__(self, *args):
        self.handle.close()


def write_status(path, **fields):
    path = Path(path)
    state = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    state.update(fields, pid=os.getpid(), updated_at=datetime.now(timezone.utc).isoformat())
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2), encoding='utf-8')
    temporary.replace(path)


def run_child(command, log, status, stage):
    with Path(log).open('x', encoding='utf-8') as stream:
        stream.write('COMMAND: ' + subprocess.list2cmdline(command) + '\n')
        stream.flush()
        child = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        write_status(status, status='running', stage=stage, child_pid=child.pid, log=str(log))
        try:
            while True:
                try:
                    code = child.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    write_status(status, child_pid=child.pid)
        except BaseException:
            child.terminate()
            child.wait()
            raise
    write_status(status, child_pid=None, last_exit_code=code)
    if code != 0:
        raise RuntimeError(f'{stage} failed with exit code {code}; log={log}')


def verify_completion(run, requested):
    run = Path(run)
    marker = json.loads((run / 'completion.json').read_text(encoding='utf-8'))
    manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    expected = 1024 if requested == 1024 else 5_001_216
    if (marker.get('complete') is not True or marker.get('requested_timesteps') != requested
            or marker.get('actual_timesteps') != expected
            or manifest.get('expected_full_rollout_timesteps') != expected
            or marker.get('gradient_updates', 0) <= 0):
        raise ValueError('incomplete training completion or full rollout budget mismatch')
    for name in ARTIFACTS:
        path = run / name
        if not path.is_file() or not path.stat().st_size or marker.get('artifacts', {}).get(name) != sha256(path):
            raise ValueError(f'artifact hash mismatch: {name}')
    return marker


def find_new_smoke(root, before):
    candidates = [p for p in Path(root).iterdir() if p.is_dir() and p not in before]
    if len(candidates) != 1:
        raise RuntimeError('could not identify unique smoke run directory')
    return candidates[0]


def verify_evaluation(directory):
    directory = Path(directory)
    path = directory / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    completion = json.loads((directory / 'completion.json').read_text(encoding='utf-8'))
    if (manifest.get('complete') is not True or manifest.get('completed_cells') != 480
            or manifest.get('expected_cells') != 480 or completion.get('complete') is not True
            or completion.get('completed_cells') != 480 or completion.get('manifest_sha256') != sha256(path)):
        raise ValueError('paired evaluation is incomplete')
    for name in ('episodes.csv', 'events.csv', 'summary.json'):
        if manifest.get('output_sha256', {}).get(name) != sha256(directory / name):
            raise ValueError(f'evaluation artifact hash mismatch: {name}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'results/cwvl_vo_shaping_v1')
    parser.add_argument('--in-process', action='store_true')
    parser.add_argument('--no-tensorboard', action='store_true')
    args = parser.parse_args(argv)
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    formal = RUN_ROOT / RUN_TAG
    smoke_root = RUN_ROOT / 'smoke'
    status = root / 'pipeline_status.json'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    common = [sys.executable, '-u', '-m', 'simple_boat.nonuniform.vo_shaping.train',
              '--config', 'configs/training/cwvl.yaml', '--seed', '0']
    if args.in_process:
        common.append('--in-process')
    if args.no_tensorboard:
        common.append('--no-tensorboard')
    stage = 'preflight'
    with ExclusiveLock(RUN_ROOT / 'pipeline.lock'):
        try:
            if formal.exists():
                raise FileExistsError(f'formal output already exists; refusing overwrite: {formal}')
            if (root / 'evaluation').exists():
                raise FileExistsError('evaluation output exists; choose a fresh result root')
            write_status(status, status='running', stage=stage, run_dir=str(formal),
                         smoke_dir=None, child_pid=None, error=None, failed_stage=None,
                         started_at=datetime.now(timezone.utc).isoformat())
            smoke_root.mkdir(parents=True, exist_ok=True)
            before = {p for p in smoke_root.iterdir() if p.is_dir()}
            stage = 'smoke'
            run_child([*common, '--smoke', '--train-steps', '1024'],
                      root / f'{stamp}_smoke.log', status, stage)
            smoke = find_new_smoke(smoke_root, before)
            verify_completion(smoke, 1024)
            write_status(status, smoke_dir=str(smoke))
            report = json.loads((smoke / 'smoke_report.json').read_text(encoding='utf-8'))
            rows = [json.loads(line) for line in
                    (smoke / 'logs/train/colregs_episodes.jsonl').read_text(encoding='utf-8').splitlines()
                    if line.strip()]
            bounds = json.loads((smoke / 'reward_bounds.json').read_text(encoding='utf-8'))
            evidence = check_smoke_evidence(report, rows, bounds)
            (root / 'reward_scale_report.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
            stage = 'formal'
            run_child(common, root / f'{stamp}_formal.log', status, stage)
            verify_completion(formal, 5_000_000)
            stage = 'evaluation'
            directory = root / 'evaluation'
            run_child([sys.executable, '-u', '-m', 'simple_boat.nonuniform.vo_shaping.evaluate',
                       '--run-dir', str(formal), '--output-dir', str(directory)],
                      root / f'{stamp}_evaluation.log', status, stage)
            verify_evaluation(directory)
            write_status(status, status='complete', stage='complete', child_pid=None,
                         evaluation_dir=str(directory), finished_at=datetime.now(timezone.utc).isoformat())
        except BaseException as exc:
            write_status(status, status='failed', stage='failed', failed_stage=stage,
                         error=str(exc), child_pid=None)
            raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

