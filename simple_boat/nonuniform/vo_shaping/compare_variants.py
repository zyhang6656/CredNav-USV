"""Paired PPO, Hetero PPO and CWVL comparison with identical VOshape training reward.

Fresh output only. Default protocol: 160 frozen maps x three methods = 480 cells.
"""
from __future__ import annotations
import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import yaml
from simple_boat.nonuniform.evaluation.frozen_inputs import ROOT, MAP_ROOT
from simple_boat.nonuniform.evaluation.records import sha256
from simple_boat.nonuniform.run_external import resolve_external, code_hashes
from simple_boat.evaluation.colregs_event_compliance import EvaluationConfig, evaluate_episode, event_rates
from simple_boat.nonuniform.evaluation.colregs import true_episode_series
from .evaluate import safety_outcome, write_csv, write_json, verify_training

METHODS = ('ppo_vo_shape', 'hetero_ppo_vo_shape', 'cwvl_vo_shape')
ALGORITHMS = dict(zip(METHODS, (('ppo','mse'), ('hetero_ppo','hetero'), ('cwvl','cwvl'))))
MOTION_DEFINITIONS = {
    'window': 'post-step samples with step * dt > 2.0 s; initial 2 s excluded for every motion metric',
    'reverse_fraction': 'count(ship_u < -0.05 m/s) / motion_samples; body-frame signed surge',
    'low_speed_fraction': 'count(ship_u < 0.2 m/s) / motion_samples; includes reverse, not absolute speed',
    'yaw_rate_change_rms_rad_s': 'sqrt(sum((r[k]-r[k-1])**2)/yaw_change_pairs), rad/s',
    'yaw_acceleration_rms_rad_s2': 'sqrt(sum(((r[k]-r[k-1])/dt)**2)/yaw_change_pairs), rad/s^2; lower is smoother',
    'yaw_pairs': 'adjacent post-step samples both strictly after 2 s; no pair crosses the exclusion boundary',
    'aggregation': 'pool sample counts and squared differences across episodes; empty denominators are null',
}


def motion_metrics(rows, dt):
    dt = float(dt)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('motion dt must be finite and positive')
    if [int(r['step']) for r in rows] != list(range(1,len(rows)+1)):
        raise ValueError('motion records must have contiguous steps beginning at 1')
    values = np.asarray([[float(r['ship_u']),float(r['ship_r'])] for r in rows],dtype=float).reshape(-1,2)
    if not np.isfinite(values).all():
        raise ValueError('motion states must be finite')
    selected = values[np.arange(1,len(rows)+1)*dt > 2.0]
    n = len(selected)
    changes = np.diff(selected[:,1])
    pairs = len(changes)
    ss = float(np.dot(changes,changes))
    reverse = int(np.count_nonzero(selected[:,0] < -.05))
    low = int(np.count_nonzero(selected[:,0] < .2))
    return dict(motion_samples=n,reverse_samples=reverse,low_speed_samples=low,
        reverse_fraction=reverse/n if n else None,low_speed_fraction=low/n if n else None,
        motion_excluded_initial_seconds=2.0,motion_dt_seconds=dt,
        yaw_change_pairs=pairs,yaw_rate_change_sum_squares=ss,
        yaw_acceleration_sum_squares=ss/dt**2,
        yaw_rate_change_rms_rad_s=(ss/pairs)**.5 if pairs else None,
        yaw_acceleration_rms_rad_s2=(ss/pairs)**.5/dt if pairs else None)


def verify_variant_training(run_dir, method):
    from .pipeline import verify_completion
    run_dir = Path(run_dir).resolve()
    verify_completion(run_dir, 5_000_000)
    result = verify_training(run_dir)
    manifest_path = run_dir/'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    resolved_path = run_dir/'resolved_config.yaml'
    config = yaml.safe_load(resolved_path.read_text(encoding='utf-8'))
    config_path = Path(manifest['config_source'])
    if not config_path.is_absolute():
        config_path = ROOT/config_path
    if sha256(config_path) != manifest['config_sha256'] or sha256(resolved_path) != manifest['resolved_config_sha256']:
        raise ValueError('training config provenance hash mismatch')
    if config.get('algo') != ALGORITHMS[method][0] or manifest.get('seed') != 0 or manifest.get('smoke') is not False:
        raise ValueError('training algorithm/seed/formal provenance mismatch')
    expected = dict(direction_weight=1.8, vo_weight=1.0, horizon=12.0, response_time=0.0)
    if config.get('vo_shaping') != expected or manifest.get('vo_shaping') != expected:
        raise ValueError('VOshape reward mismatch')
    result.update(algorithm=config['algo'],config=config,
        manifest_path=str(manifest_path),manifest_sha256=sha256(manifest_path),
        config_path=str(config_path.resolve()),config_sha256=sha256(config_path),
        resolved_config_path=str(resolved_path),resolved_config_sha256=sha256(resolved_path))
    return result


def verify_shared_protocol(arms):
    # Run names and algorithm identity are allowed differences; runtime metadata
    # (e.g. smoke flag) is checked independently during artifact verification.
    reference = arms['cwvl_vo_shape']['config']
    for method in METHODS:
        config = arms[method]['config']
        for key in ('data','env','noise','cache','trust','reward','ppo','eval','features','civo','rc_colregs','colregs_training','vo_shaping'):
            if config.get(key) != reference.get(key):
                raise ValueError(f'training protocol mismatch: {method}/{key}')


def validate_cells(rows, counts, map_names):
    expected={(m,c,p) for c in counts for p in map_names[c] for m in METHODS}
    actual=[(r['method'],int(r['obstacles']),r['experiment_map']) for r in rows]
    if len(actual)!=len(set(actual)) or set(actual)!=expected:
        raise ValueError('incomplete or duplicate evaluation cells')
    for c in counts:
        for p in map_names[c]:
            paired=[r for r in rows if int(r['obstacles'])==c and r['experiment_map']==p]
            for key in ('seed','map_sha256','kf_cache_sha256','burst_start_step'):
                if len({str(r[key]) for r in paired})!=1:
                    raise ValueError(f'paired identity mismatch: {c}/{p}/{key}')


def summaries(rows, events, methods=METHODS):
    results=[]
    for method in methods:
        for label,counts in (('main_3_6',range(3,7)),('ood_7_10',range(7,11)),('all_3_10',range(3,11))):
            group=[r for r in rows if r['method']==method and int(r['obstacles']) in counts]
            if not group:
                continue
            result=dict(method=method,split=label,episodes=len(group))
            for key in ('strict_success','collision','unsafe_near_miss','timeout'):
                result[key+'_count']=sum(int(r[key]) for r in group)
                result[key+'_rate']=result[key+'_count']/len(group)
            ev=[e for e in events if e['method']==method and int(e['obstacles']) in counts]
            result['colregs']={rule:event_rates(ev,rule) for rule in ('combined','rule14','rule15')}
            for key in ('motion_samples','reverse_samples','low_speed_samples','yaw_change_pairs','yaw_rate_change_sum_squares','yaw_acceleration_sum_squares'):
                result[key]=sum(r[key] for r in group)
            for prefix in ('reverse','low_speed'):
                result[prefix+'_fraction']=result[prefix+'_samples']/result['motion_samples'] if result['motion_samples'] else None
            for prefix,unit in (('yaw_rate_change','rad_s'),('yaw_acceleration','rad_s2')):
                result[prefix+'_rms_'+unit]=(result[prefix+'_sum_squares']/result['yaw_change_pairs'])**.5 if result['yaw_change_pairs'] else None
            results.append(result)
    return results


def comparison_markdown(summary):
    def fmt(value):
        return 'N/A' if value is None else f'{value:.4f}'
    lines=['# Identical VOshape reward comparison','',
        'Single training seed (0); descriptive paired-map results, not a multi-seed significance claim.',
        'Strict success: goal reached with episode minimum true clearance >= 2 m. COLREGS denominators exclude ineligible/censored events.',
        '', '| Split | Method | Episodes | Success | Collision | Near miss | Timeout | COLREGS eligible | Compliance | Reverse | Low speed | Samples | Yaw change RMS (rad/s) | Yaw acceleration RMS (rad/s^2) | Pairs |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        ev=r['colregs']['combined']
        values=[r['split'],r['method'],str(r['episodes']),*[fmt(r[k+'_rate']) for k in ('strict_success','collision','unsafe_near_miss','timeout')],str(ev['eligible_events']),fmt(ev['compliance_rate']),fmt(r['reverse_fraction']),fmt(r['low_speed_fraction']),str(r['motion_samples']),fmt(r['yaw_rate_change_rms_rad_s']),fmt(r['yaw_acceleration_rms_rad_s2']),str(r['yaw_change_pairs'])]
        lines.append('| '+' | '.join(values)+' |')
    lines.extend(['','## Motion definitions','',*[f'- **{k}**: {v}' for k,v in MOTION_DEFINITIONS.items()]])
    return '\n'.join(lines)+'\n'


def run_evaluation(run_dirs, output_dir, counts, episodes, device='cpu', map_root=MAP_ROOT, cache_dirs=None):
    if not counts or len(set(counts)) != len(counts) or any(c not in range(3,11) for c in counts) or episodes<=0:
        raise ValueError('counts must be unique 3..10 and episodes positive')
    output_dir = Path(output_dir).resolve()
    map_root = Path(map_root).resolve()
    if output_dir.exists():
        raise FileExistsError('evaluation output already exists; choose a fresh output directory')
    output_dir.mkdir(parents=True, exist_ok=False)
    arms = {method: verify_variant_training(run_dirs[method], method) for method in METHODS}
    verify_shared_protocol(arms)
    selections, identities = {}, {}
    sources = code_hashes()
    for path in (Path(__file__), ROOT/'simple_boat/evaluation/colregs_event_compliance.py', ROOT/'scripts/model_loading.py'):
        sources[str(path.relative_to(ROOT))] = sha256(path)
    for count in counts:
        maps = sorted((map_root/f'obs{count}').glob('map_*.npz'))[:episodes]
        if len(maps) != episodes:
            raise ValueError(f'expected {episodes} frozen maps for obs{count}')
        drl = resolve_external(count)['drl_vo']
        # The original nonuniform test cache and noise/burst settings are shared.
        common = copy.deepcopy(drl['env_kwargs'])
        common.update(kf_cache_mode='read_write', filter_execution_mode='precomputed',
                      kf_cache_dir=str(output_dir/'kf_cache'/f'obs{count}'/'nonuniform_otter_v1'),
                      civo_enabled=False, civo_shield_enabled=False)
        Path(common['kf_cache_dir']).mkdir(parents=True, exist_ok=True)
        if cache_dirs is not None:
            common.update(kf_cache_dir=str(cache_dirs[count]), kf_cache_mode='read_strict')
            if not Path(common['kf_cache_dir']).is_dir():
                raise FileNotFoundError(common['kf_cache_dir'])
        selections[count] = copy.deepcopy(arms)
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
                    censoring='unresolved goal_reached events only', resume=False, motion_definitions=MOTION_DEFINITIONS)
    write_json(output_dir/'manifest.json',manifest)
    from scripts.model_loading import load_unified_policy
    from scripts.eval_helpers import load_vn
    from simple_boat.nonuniform.evaluate import run_one_episode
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
                model = load_unified_policy(pair[0], device=device)
                if model._value_loss_type != ALGORITHMS[method][1]:
                    raise ValueError(f'checkpoint algorithm mismatch: {method}')
                loaded[pair] = (model, load_vn(pair[1], missing_ok=False))
            model, vn = loaded[pair]
            kwargs = copy.deepcopy(arm['env_kwargs'])
            kwargs['grid_map'] = np.zeros((32,32),dtype=np.uint8)
            for identity in identities[count]:
                path = Path(identity['path']); seed = identity['seed']
                if sha256(path) != identity['sha256']:
                    raise ValueError('frozen map hash mismatch')
                row=run_one_episode(model=model,vn=vn,map_path=path,env_kwargs=kwargs,seed=seed,deterministic=True,max_steps=int(kwargs['max_episode_steps']))
                steps=row.pop('_latency_rows')
                row.update(motion_metrics(steps, float(kwargs['dt'])))
                if (map_root == MAP_ROOT or cache_dirs is not None) and not row['kf_cache_hit']:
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
    summary = summaries(rows,events)
    write_json(output_dir/'summary.json',summary)
    write_csv(output_dir/'summary.csv',[{k:v for k,v in item.items() if k!='colregs'} for item in summary])
    (output_dir/'comparison.md').write_text(comparison_markdown(summary),encoding='utf-8')
    for method in METHODS:
        if verify_variant_training(run_dirs[method], method) != arms[method]:
            raise ValueError('training provenance changed during evaluation')
    manifest.update(complete=True, completed_cells=len(rows),
                    output_sha256={p.name:sha256(p) for p in (output_dir/'episodes.csv',output_dir/'events.csv',output_dir/'summary.json',output_dir/'summary.csv',output_dir/'comparison.md')})
    write_json(output_dir/'manifest.json',manifest)
    write_json(output_dir/'completion.json',dict(complete=True,completed_cells=len(rows),manifest_sha256=sha256(output_dir/'manifest.json')))
    return rows


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ppo-run-dir',type=Path,default=ROOT/'runs/training/ppo_vo_shape_seed0')
    parser.add_argument('--hetero-run-dir',type=Path,default=ROOT/'runs/training/hetero_ppo_vo_shape_seed0')
    parser.add_argument('--cwvl-run-dir',type=Path,default=ROOT/'runs/training/cwvl_vo_shape_seed0')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'results/vo_shaping_comparison_v1/evaluation')
    parser.add_argument('--counts',nargs='+',type=int,default=list(range(3,11)))
    parser.add_argument('--episodes',type=int,default=20)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--map-root',type=Path,default=MAP_ROOT)
    args=parser.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    run_evaluation(dict(zip(METHODS,(args.ppo_run_dir,args.hetero_run_dir,args.cwvl_run_dir))),args.output_dir,args.counts,args.episodes,args.device,args.map_root)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
