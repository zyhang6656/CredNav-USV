"""Independent maneuvering maps from fixed legacy templates; geometry-only selection."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .motion import MotionConfig, OTTER_PARAMS, sample_commands, simulate_target


ASSETS = Path(__file__).resolve().parents[1] / 'assets'
TEMPLATE_DIRS = {**{n: f'eval{n}_new_map' for n in range(3,7)},
                 7: 'eval7_paired_standard_t1024_20260726',
                 8: 'eval8_paired_standard_t1024_20260726',
                 9: 'eval9_paired_standard_t1024_20260727',
                 10: 'eval10_paired_standard_t1024_20260727'}


def continuous_encounter(pos_a, pos_b):
    """Minimum synchronized piecewise-linear distance and fractional sample index."""
    a, b = np.asarray(pos_a, dtype=float), np.asarray(pos_b, dtype=float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2 or len(a) < 1:
        raise ValueError('positions must have matching nonempty (T,2) shapes')
    rel = a-b
    if len(a) == 1:
        return float(np.linalg.norm(rel[0])), 0.
    delta = np.diff(rel, axis=0)
    denominator = np.einsum('ij,ij->i', delta, delta)
    fractions = np.divide(-np.einsum('ij,ij->i', rel[:-1], delta), denominator,
                          out=np.zeros_like(denominator), where=denominator>0)
    fractions = np.clip(fractions, 0, 1)
    closest = rel[:-1]+fractions[:,None]*delta
    squared = np.einsum('ij,ij->i', closest, closest)
    k = int(np.argmin(squared))
    return float(np.sqrt(squared[k])), float(k+fractions[k])


def initial_states_from_template(dyn_traj, dt=0.1):
    """Legacy generators store the first integrated sample, not the true start."""
    first = np.asarray(dyn_traj, dtype=float)[0]
    states = np.zeros((len(first),6))
    states[:,:2] = first[:,:2]-dt*first[:,2:4]
    states[:,2] = np.arctan2(first[:,3], first[:,2])
    states[:,3] = np.linalg.norm(first[:,2:4], axis=1)
    return states


def generate_map(source, output, *, seed, steps=1025, max_attempts=200,
                 max_scene_attempts=10, min_separation=None, config=MotionConfig()):
    """Resample each target's schedule against all previously accepted targets.

    Restart the whole scene if an accepted path blocks a later target. Initial
    poses and velocities are retained exactly; failures are explicit and never
    replaced with relaxed-clearance or policy-success-selected scenes.
    """
    source, output = Path(source), Path(output)
    with np.load(source, allow_pickle=False) as archive:
        template = {key: archive[key] for key in archive.files}
    initial = initial_states_from_template(template['dyn_traj'], config.dt)
    count = len(initial)
    if 'dyn_seeds' in template:
        sensor_seeds = np.asarray(template['dyn_seeds'], dtype=np.int64)
        if sensor_seeds.shape != (count,) or np.any(sensor_seeds < 0):
            raise ValueError('template must have one nonnegative sensor seed per target')
    else:
        sensor_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 7919]))
        sensor_seeds = sensor_rng.integers(0, 2**31 - 1, size=count, dtype=np.int64)
    clearance = (1.2 if count <= 6 else 2.) if min_separation is None else float(min_separation)
    if max_attempts < 1 or max_scene_attempts < 1 or steps < 2 or clearance < 0:
        raise ValueError('invalid attempt budget, horizon or clearance')
    scene_failures = []
    total_schedule_attempts = 0
    for scene_attempt in range(max_scene_attempts):
        results, schedules, attempt_counts = [], [], []
        for i, state in enumerate(initial):
            best_distance = 0.
            for attempt in range(max_attempts):
                # Preserve the original stream exactly for every scene that
                # already succeeded. Only retries add a scene seed component.
                entropy = [int(seed), i, attempt]
                if scene_attempt:
                    entropy.append(scene_attempt)
                target_seed = np.random.SeedSequence(entropy)
                commands = sample_commands(state, steps, target_seed, config)
                result = simulate_target(state, commands, config)
                total_schedule_attempts += 1
                distance = min((continuous_encounter(result['truth'][:,:2], old['truth'][:,:2])[0]
                                for old in results), default=float('inf'))
                best_distance = max(best_distance, distance)
                if distance + 1e-10 >= clearance:
                    results.append(result)
                    schedules.append(commands)
                    attempt_counts.append(attempt+1)
                    break
            else:
                scene_failures.append(dict(scene_attempt=scene_attempt, target=i,
                                           attempts=max_attempts, best_clearance=best_distance))
                break
        else:
            break
    else:
        raise RuntimeError(f'{source.name}: exhausted {max_scene_attempts} scene attempts '
                           f'({total_schedule_attempts} total schedules); last target {i} '
                           f'best clearance {best_distance:.6f} < {clearance}; '
                           f'scene failures: {json.dumps(scene_failures, sort_keys=True)}')
    states = np.stack([r['states'] for r in results], axis=1)
    truth = np.stack([r['truth'] for r in results], axis=1)
    controls = np.stack([r['controls'] for r in results], axis=1)
    desired = np.stack(schedules, axis=1)
    pair_distances = np.full((count,count), np.nan)
    pair_steps = np.full((count,count), np.nan)
    for i in range(count):
        for j in range(i):
            distance, step = continuous_encounter(truth[:,i,:2], truth[:,j,:2])
            pair_distances[i,j] = pair_distances[j,i] = distance
            pair_steps[i,j] = pair_steps[j,i] = step
    # This reference encounter is geometry, not a learned-policy evaluation.
    # Explicit nominal assumption: straight to goal at 1 m/s, then hold.
    start, goal = np.asarray(template['init_pos']), np.asarray(template['goal'])
    vector = goal-start
    length = np.linalg.norm(vector)
    fractions = np.clip(np.arange(steps)*config.dt/max(length,1e-12), 0, 1)
    nominal = start + fractions[:,None]*vector
    nominal_encounters = np.array([continuous_encounter(nominal, truth[:,i,:2]) for i in range(count)])
    stops = np.array([r['stop_index'] for r in results])
    active_end = np.where(stops<0, steps, stops)
    maneuvered = []
    for i in range(count):
        end = min(int(active_end[i]), int(round(20/config.dt))+1)
        maneuvered.append(bool(np.ptp(states[:end,i,3]) > .02 or
                               np.ptp(np.unwrap(states[:end,i,2])) > np.deg2rad(1)))
    metadata = {
        'version': 'nonuniform_otter_v1', 'source_path': str(source.resolve()),
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'dynamics_sha256': hashlib.sha256(Path(__file__).with_name('dynamics.py').read_bytes()).hexdigest(),
        'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'motion_sha256': hashlib.sha256(Path(__file__).with_name('motion.py').read_bytes()).hexdigest(),
        'seed': int(seed), 'config': asdict(config), 'otter_parameters': OTTER_PARAMS,
        'selection': 'geometry_only', 'initial_source_convention': 'legacy first integrated sample minus dt*velocity',
        'truth_time_convention': 'row 0 is initial; shaft_commands[k] advances state k to k+1',
        'boundary_convention': 'freeze last interior pose, zero all velocity at attempted exit',
        'stopped_target_compatibility': 'legacy environment excludes targets with speed <=1e-4',
        'min_separation_required': clearance, 'attempts_per_target': attempt_counts,
        'attempts': max(attempt_counts), 'max_attempts_per_target': max_attempts,
        'scene_attempts': scene_attempt+1, 'max_scene_attempts': max_scene_attempts,
        'total_schedule_attempts': total_schedule_attempts, 'scene_failures': scene_failures,
        'steps': steps, 'nominal_own_ship_speed_mps': 1.,
        'actual_maneuver_first_20s': maneuvered,
        'maneuvered_fraction_first_20s': float(np.mean(maneuvered)),
        'stop_times_s': [None if s<0 else float(s*config.dt) for s in stops],
    }
    payload = {key: template[key] for key in ('grid','init_pos','init_psi','goal')}
    payload.update({f'template_{key}': value for key,value in template.items()
                    if key not in ('grid','init_pos','init_psi','goal','dyn_traj')})
    payload.update(dyn_traj=truth, dyn_seeds=sensor_seeds,
                   source_path=np.array(str(source.resolve())),
                   source_sha256=np.array(metadata['source_sha256']),
                   otter_states=states, shaft_commands=controls,
                   desired_commands=desired, initial_otter_states=initial, stop_indices=stops,
                   pairwise_min_distances=pair_distances, pairwise_closest_steps=pair_steps,
                   nominal_own_ship_encounters=nominal_encounters,
                   motion_metadata_json=np.array(json.dumps(metadata, sort_keys=True)))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **payload)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts', nargs='+', type=int, default=list(range(3,11)))
    parser.add_argument('--maps-per-count', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20261013)
    parser.add_argument('--steps', type=int, default=1025)
    parser.add_argument('--max-attempts', type=int, default=200)
    parser.add_argument('--max-scene-attempts', type=int, default=10)
    parser.add_argument('--output', type=Path, default=ASSETS/'nonuniform_otter_v1')
    args = parser.parse_args()
    manifest = {'version': 'nonuniform_otter_v1', 'selection': 'first fixed templates, geometry only',
                'maps': [], 'failures': []}
    args.output.mkdir(parents=True, exist_ok=True)
    for count in args.counts:
        paths = sorted((ASSETS/TEMPLATE_DIRS[count]).glob('*.npz'))[:args.maps_per_count]
        if len(paths) != args.maps_per_count:
            raise RuntimeError(f'insufficient obs{count} source templates')
        for index, source in enumerate(paths):
            output = args.output/f'obs{count}'/f'map_{index:03d}.npz'
            seed = args.seed+10000*count+index
            try:
                metadata = generate_map(source, output, seed=seed, steps=args.steps,
                                        max_attempts=args.max_attempts,
                                        max_scene_attempts=args.max_scene_attempts)
                manifest['maps'].append({'output':str(output.resolve()), 'count':count,
                                         'index': index, **metadata})
                print(f'obs{count} map {index:03d}: accepted; attempts {metadata["attempts_per_target"]}', flush=True)
            except (RuntimeError, ValueError) as error:
                manifest['failures'].append({'source':str(source), 'count':count, 'index':index, 'error':str(error)})
                print(f'FAILED: {error}', flush=True)
            (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if manifest['failures']:
        raise SystemExit(f'{len(manifest["failures"])} maps failed; see manifest.json')


if __name__ == '__main__':
    main()
