"""Paired frozen-test evaluation after completed CWVL-VOshape training.

A failed run is recoverable by selecting a fresh output directory. Existing
outputs are never resumed or overwritten, including incomplete outputs.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from simple_boat.nonuniform.evaluation.frozen_inputs import ROOT, MAP_ROOT, resolve_arms
from simple_boat.nonuniform.evaluation.records import sha256
from simple_boat.nonuniform.run_external import resolve_external, code_hashes
from simple_boat.nonuniform.evaluation.colregs import true_episode_series
from simple_boat.evaluation.colregs_event_compliance import (
    EvaluationConfig, evaluate_episode, event_rates,
)

METHODS = ('cwvl', 'drl_vo', 'cwvl_vo_shape')


def verify_training(run_dir):
    run_dir = Path(run_dir).resolve()
    marker_path = run_dir/'completion.json'
    marker = json.loads(marker_path.read_text(encoding='utf-8'))
    if marker.get('complete') is not True or int(marker.get('actual_timesteps',0)) < 5_000_000:
        raise ValueError('formal training is incomplete')
    result = dict(completion_path=str(marker_path), completion_sha256=sha256(marker_path),
                  training_seed=0, checkpoint_selection='best independent validation strict success')
    for key, relative in (('checkpoint','best_model/best_model.zip'),
                          ('vec_normalize','best_model/vec_normalize_best.pkl')):
        path = run_dir/relative
        digest = sha256(path)
        if marker.get('artifacts',{}).get(relative) != digest:
            raise ValueError(f'completed training artifact hash mismatch: {relative}')
        result[key] = str(path)
        result[key+'_sha256'] = digest
    from .selection import select_checkpoint
    result.update(select_checkpoint(run_dir))
    return result


def validate_cells(rows, counts, map_names):
    """Validate complete Cartesian coverage and the paired random/cache identity."""
    names = map_names if isinstance(map_names, dict) else {c:map_names for c in counts}
    expected = {(m,c,p) for c in counts for p in names[c] for m in METHODS}
    actual = [(r['method'],int(r['obstacles']),r['experiment_map']) for r in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('incomplete or duplicate evaluation cells')
    for count in counts:
        for name in names[count]:
            paired = [r for r in rows if int(r['obstacles'])==count and r['experiment_map']==name]
            for key in ('seed','kf_cache_sha256','burst_start_step'):
                if len({str(r[key]) for r in paired}) != 1:
                    raise ValueError(f'paired identity mismatch for {count}/{name}/{key}')


def safety_outcome(row):
    """Apply identical endpoint and all-episode clearance definitions to every arm."""
    reason = str(row['reason']).strip().lower()
    collision = reason in {'collision','static_obs','dynamic_obs','out_of_bounds'}
    timeout = reason in {'max_steps','scenario_end','timeout'}
    if reason not in {'goal_reached','controller_failure'} and not collision and not timeout:
        raise ValueError(f'unexpected terminal reason: {reason}')
    clearance = float(row['min_actual_distance'])
    if not np.isfinite(clearance):
        raise ValueError('nonfinite episode minimum clearance')
    return dict(strict_success=int(reason=='goal_reached' and not collision and clearance>=2),
                collision=int(collision), unsafe_near_miss=int(not collision and clearance<2),
                timeout=int(timeout))


def write_csv(path, rows, fallback=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys([*fallback, *(k for r in rows for k in r)]))
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=lambda x: x.item() if isinstance(x,np.generic) else str(x)), encoding='utf-8')


def summaries(rows, events):
    results = []
    for method in METHODS:
        for label, counts in (('main_3_6',range(3,7)),('ood_7_10',range(7,11))):
            group = [r for r in rows if r['method']==method and r['obstacles'] in counts]
            ev = [e for e in events if e['method']==method and e['obstacles'] in counts]
            if not group:
                continue
            result = dict(method=method, split=label, episodes=len(group))
            for key in ('strict_success','collision','unsafe_near_miss','timeout'):
                result[key+'_count'] = sum(int(r[key]) for r in group)
                result[key+'_rate'] = result[key+'_count']/len(group)
            result['colregs'] = {rule:event_rates(ev,rule) for rule in ('combined','rule14','rule15')}
            results.append(result)
    return results


def run_evaluation(run_dir, output_dir, counts, episodes, device='cpu'):
    if not counts or len(set(counts)) != len(counts) or any(c not in range(3,11) for c in counts) or episodes<=0:
        raise ValueError('counts must be unique 3..10 and episodes positive')
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError('evaluation output already exists; choose a fresh output directory')
    new_arm = verify_training(run_dir)
    selections, identities = {}, {}
    sources = code_hashes()
    for path in (Path(__file__), ROOT/'simple_boat/evaluation/colregs_event_compliance.py', ROOT/'scripts/model_loading.py'):
        sources[str(path.relative_to(ROOT))] = sha256(path)
    for count in counts:
        maps = sorted((MAP_ROOT/f'obs{count}').glob('map_*.npz'))[:episodes]
        if len(maps) != episodes:
            raise ValueError(f'expected {episodes} frozen maps for obs{count}')
        old = resolve_arms(count)['cwvl']
        drl = resolve_external(count)['drl_vo']
        # The original nonuniform test cache and noise/burst settings are shared.
        common = copy.deepcopy(drl['env_kwargs'])
        common.update(kf_cache_mode='read_strict', filter_execution_mode='precomputed',
                      civo_enabled=False, civo_shield_enabled=False)
        if not Path(common['kf_cache_dir']).is_dir():
            raise FileNotFoundError(common['kf_cache_dir'])
        selections[count] = dict(cwvl=old, drl_vo=drl, cwvl_vo_shape=copy.deepcopy(new_arm))
        for arm in selections[count].values():
            arm['env_kwargs'] = copy.deepcopy(common)
        identities[count] = []
        for path in maps:
            with np.load(path, allow_pickle=False) as data:
                source = Path(str(data['source_path'].item()))
            identities[count].append(dict(path=str(path.resolve()), name=path.name,
                sha256=sha256(path), source_path=str(source), source_sha256=sha256(source),
                seed=int(path.stem.split('_')[-1])))
    config = EvaluationConfig()
    manifest = dict(complete=False, methods=list(METHODS), counts=counts, maps=identities,
                    arms=selections, sources_sha256=sources, scoring=asdict(config),
                    deterministic=True, normalization='frozen', expected_cells=len(counts)*episodes*len(METHODS),
                    seed_rule='integer map filename suffix; same seed for all methods',
                    censoring='unresolved goal_reached events only', resume=False)
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir/'manifest.json',manifest)
    from scripts.model_loading import load_unified_policy
    from scripts.eval_helpers import load_vn
    from simple_boat.nonuniform.evaluate import run_one_episode
    from simple_boat.nonuniform import eval_drl_vo
    loaded = {}
    rows, events = [], []
    for count in counts:
        for method in METHODS:
            arm = selections[count][method]
            pair = (arm['checkpoint'],arm['vec_normalize'])
            # Recheck artifacts immediately before policy loading.
            for key in ('checkpoint','vec_normalize'):
                if sha256(arm[key]) != arm[key+'_sha256']:
                    raise ValueError(f'model provenance changed: {method}/{key}')
            if pair not in loaded:
                loaded[pair] = ((eval_drl_vo.DQN.load(pair[0], device=device), eval_drl_vo.BoxVecNormalize(Path(pair[1])))
                    if method=='drl_vo' else (load_unified_policy(pair[0],device=device), load_vn(pair[1],missing_ok=False)))
            model, vn = loaded[pair]
            kwargs = copy.deepcopy(arm['env_kwargs'])
            kwargs['grid_map'] = np.zeros((32,32),dtype=np.uint8)
            for identity in identities[count]:
                path = Path(identity['path']); seed = identity['seed']
                if sha256(path) != identity['sha256']:
                    raise ValueError('frozen map hash mismatch')
                if method=='drl_vo':
                    source=dict(env_kwargs=kwargs,scenario_dir=kwargs['scenario_dir'],kf_cache_dir=kwargs['kf_cache_dir'],max_episode_steps=kwargs['max_episode_steps'])
                    row=eval_drl_vo.run_episode(model=model,vn=vn,config=arm['config'],source=source,map_path=path,seed=seed)
                    steps=row.pop('_step_rows')
                else:
                    row=run_one_episode(model=model,vn=vn,map_path=path,env_kwargs=kwargs,seed=seed,deterministic=True,max_steps=int(kwargs['max_episode_steps']))
                    steps=row.pop('_latency_rows')
                if not row['kf_cache_hit']:
                    raise ValueError('evaluation requires original test cache hit')
                row.update(safety_outcome(row))
                series=true_episode_series(steps,path,expected_steps=row['steps'])
                current=evaluate_episode(series,method,count,config,terminal_reason=str(row['reason']))
                folder=output_dir/f'obs{count}'/method
                step_path=folder/'steps'/f'{path.stem}.csv'
                event_path=folder/'events'/f'{path.stem}.csv'
                write_csv(step_path,steps)
                write_csv(event_path,current,('map','seed','method','obstacles','rule','valid_primary','compliant','censored'))
                row.update(method=method,obstacles=count,experiment_map=path.name,seed=seed,
                           map_sha256=identity['sha256'],kf_cache_sha256=sha256(row['kf_cache_path']),
                           steps_sha256=sha256(step_path),events_sha256=sha256(event_path),
                           **event_rates(current))
                rows.append(row);events.extend(current)
                write_csv(output_dir/'episodes.csv',rows)
                print(f'[paired-eval] obs{count} {method} {path.name} {row["reason"]}',flush=True)
    validate_cells(rows,counts,{c:[m['name'] for m in identities[c]] for c in counts})
    for count in counts:
        for identity in identities[count]:
            for key, digest_key in (('path','sha256'),('source_path','source_sha256')):
                if sha256(identity[key]) != identity[digest_key]:
                    raise ValueError('map identity changed during evaluation')
        for arm in selections[count].values():
            for key in ('checkpoint','vec_normalize'):
                if sha256(arm[key]) != arm[key+'_sha256']:
                    raise ValueError('model identity changed during evaluation')
    for row in rows:
        if sha256(row['kf_cache_path']) != row['kf_cache_sha256']:
            raise ValueError('cache identity changed during evaluation')
    for name,digest in sources.items():
        if sha256(ROOT/name) != digest:
            raise ValueError(f'evaluation source changed during execution: {name}')
    write_csv(output_dir/'events.csv',events,('map','seed','method','obstacles','rule','valid_primary','compliant','censored'))
    write_json(output_dir/'summary.json',summaries(rows,events))
    manifest.update(complete=True, completed_cells=len(rows),
                    output_sha256={p.name:sha256(p) for p in (output_dir/'episodes.csv',output_dir/'events.csv',output_dir/'summary.json')})
    write_json(output_dir/'manifest.json',manifest)
    write_json(output_dir/'completion.json',dict(complete=True,completed_cells=len(rows),manifest_sha256=sha256(output_dir/'manifest.json')))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=ROOT/'runs/cwvl_vo_shaping_v1/cwvl_vo_shape_seed0')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'results/cwvl_vo_shaping_v1/evaluation')
    parser.add_argument('--counts',nargs='+',type=int,default=list(range(3,11)))
    parser.add_argument('--episodes',type=int,default=20)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    import torch
    torch.set_num_threads(1)
    run_evaluation(args.run_dir,args.output_dir,args.counts,args.episodes,args.device)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
