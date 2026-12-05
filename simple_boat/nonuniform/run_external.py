"""Frozen external baselines on shared nonuniform maps; never trains/selects weights."""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import yaml
from simple_boat.nonuniform.evaluation.frozen_inputs import ROOT, MAP_ROOT, RESULT_ROOT, resolve_arms
from simple_boat.nonuniform.evaluation.records import sha256, write_csv

METHODS = ('drl_vo', 'lag_u', 'colregs_mpcc')

def resolve_external(count):
    base = resolve_arms(count)['cwvl']
    provenance = ROOT / 'docs/private/drl_vo_lag_u_selection_provenance_20260803.json'
    selections = json.loads(provenance.read_text())['selections']
    low = count if count % 2 else count - 1
    kwargs = copy.deepcopy(base['env_kwargs'])
    kwargs.pop('kf_cache_dirs', None)
    kwargs.update(scenario_dir=str(MAP_ROOT / f'obs{count}'), load_on_reset=False,
        render_mode=False, filter_execution_mode='precomputed', kf_cache_mode='read_strict',
        kf_cache_dir=str(RESULT_ROOT / f'groups/obs{low}_{low+1}/ekf_cache/obs{count}'),
        trust_mode='oracle_tmse', civo_enabled=False, civo_shield_enabled=False)
    result = {}
    for method, cfgname in zip(METHODS, ('dqn_vo_baseline','lag_u_baseline','colregs_mpc_baseline')):
        config_path = ROOT / f'configs/experiments/{cfgname}.yaml'
        arm = dict(env_kwargs=copy.deepcopy(kwargs), config=yaml.safe_load(config_path.read_text()),
                   config_path=str(config_path), config_sha256=sha256(config_path),
                   base_config_source=base['config_source'], base_config_sha256=base['config_source_sha256'],
                   training_seed=0, normalization='frozen', checkpoint_selection='retained seed0 artifact; fixed before nonuniform evaluation')
        if method != 'colregs_mpcc':
            selection = next(x for x in selections if x['method']==method and x['train_seed']==0)
            for dest, src in [('checkpoint','model'),('vec_normalize','vecnormalize')]:
                if selection[src]:
                    path = Path(selection[src]); digest = sha256(path)
                    if digest != selection[src+'_sha256']:
                        raise ValueError(f'frozen artifact hash mismatch: {path}')
                    arm[dest], arm[dest+'_sha256'] = str(path), digest
            arm.update(selection_provenance=str(provenance), selection_provenance_sha256=sha256(provenance))
        result[method] = arm
    return result

def episode_extras(env, steps):
    from simple_boat.nonuniform.evaluate import filter_replay_metrics
    return dict(filter_replay_metrics(env,last_step=steps),
        burst_start_step=int(getattr(env.noise_injector,'_burst_start_step',-1)),
        kf_cache_path=str(env._kf_cache_path or ''), kf_cache_hit=bool(env._kf_cache_hit),
        controller_failure=0)

def map_identity(path):
    with np.load(path, allow_pickle=False) as data:
        source = str(data['source_path'].item())
    return dict(path=str(path), sha256=sha256(path), source_path=source)


def verified_rows(folder, rows):
    seen = set()
    for row in rows:
        name = row['experiment_map']
        if name in seen: raise ValueError('duplicate completed episode')
        seen.add(name)
        path = folder / 'steps' / (Path(name).stem+'.csv')
        if not path.is_file() or sha256(path) != row['steps_sha256']:
            raise ValueError(f'trajectory hash mismatch: {name}')
        if row.get('kf_cache_path'):
            cache = Path(row['kf_cache_path'])
            if not cache.is_file() or sha256(cache) != row['kf_cache_sha256']:
                raise ValueError(f'cache hash mismatch: {name}')
        with path.open(newline='') as f: steps=list(csv.DictReader(f))
        if [int(x['step']) for x in steps] != list(range(1,int(row['steps'])+1)):
            raise ValueError(f'trajectory step sequence mismatch: {name}')
    return rows

_LOADED = {}
def evaluate_job(job):
    import torch
    torch.set_num_threads(1)
    method, count, arm, path, seed = job
    kwargs=copy.deepcopy(arm['env_kwargs'])
    kwargs['grid_map']=np.zeros((32,32), dtype=np.uint8)
    source=dict(env_kwargs=kwargs,scenario_dir=kwargs['scenario_dir'],
                kf_cache_dir=kwargs['kf_cache_dir'],max_episode_steps=kwargs['max_episode_steps'])
    config=copy.deepcopy(arm['config'])
    start=time.perf_counter()
    if method=='drl_vo':
        from simple_boat.nonuniform import eval_drl_vo as adapter
        if method not in _LOADED:
            _LOADED[method]=(adapter.DQN.load(arm['checkpoint'], device='cpu'), adapter.BoxVecNormalize(Path(arm['vec_normalize'])))
        model,vn=_LOADED[method]
        row=adapter.run_episode(model=model,vn=vn,config=config,source=source,map_path=path,seed=seed)
    elif method=='lag_u':
        from simple_boat.nonuniform import eval_lag_u as adapter
        if method not in _LOADED:
            _LOADED[method]=adapter.load_model(Path(arm['checkpoint']),torch.device('cpu'))
        actor,reward,cost,checkpoint_config=_LOADED[method]
        config['lag_u']=checkpoint_config['lag_u']
        row=adapter.run_episode(actor=actor,reward_critic=reward,cost_critic=cost,device=torch.device('cpu'),
            config=config,source=source,map_path=path,seed=seed)
    else:
        from simple_boat.nonuniform import eval_colregs_mpcc as adapter
        # Each worker keeps its compiled solvers across maps. The episode
        # reset discards roles, warm starts and held actions from the last map.
        key = (method, json.dumps(config.get('colregs_mpc', config.get('controller', {})), sort_keys=True))
        if key not in _LOADED:
            _LOADED[key] = adapter.COLREGSMPCBaseline.from_config(config)
        controller = _LOADED[key]
        controller.reset_episode()
        row=adapter.run_episode(controller=controller,config=config,source=source,map_path=path,seed=seed)
    with np.load(path,allow_pickle=False) as data: template=Path(str(data['source_path'].item())).name
    row.update(method=method,obstacles=count,experiment_map=path.name,template_map=template,
               success=int(row.pop('raw_success')),elapsed_s=time.perf_counter()-start)
    row['kf_cache_sha256']=sha256(row['kf_cache_path'])
    return row

def code_hashes():
    # Include only execution dependencies so reporting/rendering edits do not invalidate runs.
    paths=[Path(__file__),*(ROOT/'simple_boat/nonuniform').glob('eval_*.py')]
    paths += [ROOT / p for p in ('simple_boat/nonuniform/environment.py','simple_boat/nonuniform/evaluate.py',
       'simple_boat/nonuniform/run_pilot.py','scripts/eval_helpers.py','scripts/eval_transfer.py',
       'simple_boat/envs/dqn_vo_baseline.py','simple_boat/envs/lag_u_baseline.py','simple_boat/envs/colregs_mpc_baseline.py',
       'simple_boat/envs/filter_trust.py','simple_boat/envs/noise_models.py','simple_boat/envs/dynamics.py')]
    paths += [p for p in (ROOT/'simple_boat/nonuniform').glob('*.py') if p.name in ('motion.py','ekf.py','dynamics.py')]
    return {str(p.relative_to(ROOT)):sha256(p) for p in paths}

def run_count(count, episodes, map_start, methods, workers, result_root):
    arms=resolve_external(count)
    all_maps=sorted((MAP_ROOT/f'obs{count}').glob('map_*.npz'))
    maps=all_maps[map_start:map_start+episodes]
    if len(maps)!=episodes: raise ValueError('not enough requested maps')
    rows_all=[]
    for method in methods:
        arm=arms[method]
        folder=result_root/'pilot'/f'obs{count}'/method
        folder.mkdir(parents=True,exist_ok=True)
        identity=dict(method=method,obstacles=count,arm=arm,code_sha256=code_hashes(),
                      maps=[map_identity(p) for p in all_maps])
        manifest_path=folder/'manifest.json'
        rows=[]
        if manifest_path.exists():
            previous=json.loads(manifest_path.read_text())
            if previous['identity']!=identity: raise ValueError(f'resume identity mismatch: {folder}')
            if (folder/'episodes.csv').exists():
                with (folder/'episodes.csv').open(newline='') as f: rows=verified_rows(folder,list(csv.DictReader(f)))
        elif (folder/'episodes.csv').exists():
            raise ValueError('episodes exist without verified manifest')
        def save_manifest():
            manifest=dict(identity=identity, method=method,obstacles=count,arm=arm,maps=identity['maps'],
                episodes=len(rows),requested_episodes=episodes,map_start=map_start,
                complete=len(rows)==len(all_maps),completed_maps=[r['experiment_map'] for r in rows])
            manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        save_manifest()
        completed={r['experiment_map'] for r in rows}
        jobs=[(method,count,arm,p,int(p.stem.split('_')[-1])) for p in maps if p.name not in completed]
        def save(row):
            step_rows=row.pop('_step_rows')
            path=folder/'steps'/(Path(row['experiment_map']).stem+'.csv')
            write_csv(path,step_rows)
            row['steps_sha256']=sha256(path)
            rows.append(row);rows.sort(key=lambda x:x['experiment_map'])
            write_csv(folder/'episodes.csv',rows);save_manifest()
            print(f"obs{count} {method} {row['experiment_map']} {row['reason']} {row['elapsed_s']:.1f}s",flush=True)
        if workers>1 and jobs:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for future in as_completed([pool.submit(evaluate_job,j) for j in jobs]): save(future.result())
        else:
            for job in jobs: save(evaluate_job(job))
        rows_all.extend(rows)
    return rows_all

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--counts',nargs='+',type=int,default=list(range(3,11)))
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--episodes',type=int,default=20)
    p.add_argument('--map-start',type=int,default=0)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--result-root',type=Path,default=RESULT_ROOT/'extended')
    a=p.parse_args()
    if a.episodes<=0 or a.workers<=0 or a.map_start<0 or any(c not in range(3,11) for c in a.counts): p.error('invalid episode/count/worker selection')
    for count in a.counts: run_count(count,a.episodes,a.map_start,a.methods,a.workers,a.result_root)

if __name__=='__main__': main()
