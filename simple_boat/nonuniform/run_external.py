"""Episode adapters for the three external controllers."""
import copy
import json
import time
from pathlib import Path

import numpy as np

from simple_boat.nonuniform.evaluation.records import sha256


def episode_extras(env, steps):
    from simple_boat.nonuniform.evaluate import filter_replay_metrics
    return dict(filter_replay_metrics(env,last_step=steps),
        burst_start_step=int(getattr(env.noise_injector,'_burst_start_step',-1)),
        kf_cache_path=str(env._kf_cache_path or ''), kf_cache_hit=bool(env._kf_cache_hit),
        controller_failure=0)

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
        from simple_boat.nonuniform.evaluation import drl_vo as adapter
        if method not in _LOADED:
            _LOADED[method]=(adapter.DQN.load(arm['checkpoint'], device='cpu'), adapter.BoxVecNormalize(Path(arm['vec_normalize'])))
        model,vn=_LOADED[method]
        row=adapter.run_episode(model=model,vn=vn,config=config,source=source,map_path=path,seed=seed)
    elif method=='lag_u':
        from simple_boat.nonuniform.evaluation import lag_u as adapter
        if method not in _LOADED:
            _LOADED[method]=adapter.load_model(Path(arm['checkpoint']),torch.device('cpu'))
        actor,reward,cost,checkpoint_config=_LOADED[method]
        config['lag_u']=checkpoint_config['lag_u']
        row=adapter.run_episode(actor=actor,reward_critic=reward,cost_critic=cost,device=torch.device('cpu'),
            config=config,source=source,map_path=path,seed=seed)
    else:
        from simple_boat.nonuniform.evaluation import colregs_mpcc as adapter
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
