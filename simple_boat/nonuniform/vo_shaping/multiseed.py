"""Configure and train PPO policies for seeds 0 through 4."""
import argparse
import copy
import json
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import yaml
ROOT = Path(__file__).resolve().parents[3]

ALGOS=('ppo','hetero_ppo','cwvl')
OUT=ROOT/'runs/multiseed/configuration'
RUNS=ROOT/'runs/multiseed'

def canonical(algo):
    if algo not in ALGOS:raise ValueError(algo)
    return ROOT/('configs/training/cwvl.yaml' if algo=='cwvl' else f'configs/training/{algo}.yaml')

def schedule():return [(s,a) for s in range(1,5) for a in ALGOS]

def config_for(algo,seed):
    if seed not in range(1,5):raise ValueError('new seeds must be 1..4')
    c=yaml.safe_load(canonical(algo).read_text(encoding='utf-8'))
    c['experiment_name']=f'training_{algo}_seed{seed}'
    c['run']=dict(run_root=str(RUNS.relative_to(ROOT)),run_tag=f'{algo}_vo_shape_seed{seed}')
    return c

def run_dir(algo,seed):
    if seed:return RUNS/f'{algo}_vo_shape_seed{seed}'
    return ROOT/(f'runs/training/cwvl_vo_shape_seed0' if algo=='cwvl' else f'runs/training/{algo}_vo_shape_seed0')

def mean_sd(values):
    if len(values)!=5 or not np.isfinite(values).all():raise ValueError('five finite seed values required')
    return float(np.mean(values)),float(np.std(values,ddof=1))

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'configs').mkdir(exist_ok=True)
    jobs=[]
    for seed,algo in schedule():
        p=OUT/'configs'/f'{algo}_seed{seed}.yaml'; c=config_for(algo,seed)
        if p.exists() and yaml.safe_load(p.read_text())!=c:raise ValueError(f'changed configuration: {p}')
        p.write_text(yaml.safe_dump(c,sort_keys=False),encoding='utf-8')
        jobs.append(dict(seed=seed,algorithm=algo,run_dir=str(run_dir(algo,seed)),config=str(p)))
    (OUT/'jobs.json').write_text(json.dumps(jobs,indent=2),encoding='utf-8')
    return jobs

def train_one(algo,seed,in_process=False):
    """Train one method and seed in its own output directory."""
    from . import train as legacy
    from .train_variants import fast_validate_data_counts,fast_validate_cache_audits
    from simple_boat.envs.unified_ppo_trainer import UnifiedPPOTrainer
    path=OUT/'configs'/f'{algo}_seed{seed}.yaml'
    expected=config_for(algo,seed)
    def validate(c,seed=seed):
        if c!=expected or seed not in range(1,5):raise ValueError('multiseed contract mismatch')
        projected=copy.deepcopy(c);projected.pop('vo_shaping')
        baseline=yaml.safe_load((ROOT/f'configs/reference/{algo}.yaml').read_text())
        for key in ('experiment_name','run','colregs_training'):projected[key]=baseline[key]
        legacy._BASE_VALIDATE(projected,0)
    legacy.validate_config=validate
    legacy.REFERENCE_CONFIG=ROOT/f'configs/reference/{algo}.yaml'
    target=run_dir(algo,seed)
    original_eval=legacy.VOShapeEvalCallback._on_step
    def eval_timed(self):
        due=self.n_calls % self.eval_freq==0
        started=time.perf_counter();result=original_eval(self)
        if due:
            with (target/'phase_timing.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(dict(phase='validation',seconds=time.perf_counter()-started,timesteps=self.num_timesteps))+'\n')
        return result
    legacy.VOShapeEvalCallback._on_step=eval_timed
    # Wall-clock measurements include CUDA synchronization and evaluation within rollout.
    for method in ('collect_rollouts','train'):
        original=getattr(UnifiedPPOTrainer,method)
        def timed(self,*a,_original=original,_phase=method,**kw):
            import torch
            if self.device.type=='cuda':torch.cuda.synchronize()
            start=time.perf_counter()
            result=_original(self,*a,**kw)
            if self.device.type=='cuda':torch.cuda.synchronize()
            with (target/'phase_timing.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(dict(phase=_phase,seconds=time.perf_counter()-start,timesteps=self.num_timesteps))+'\n')
            return result
        setattr(UnifiedPPOTrainer,method,timed)
    sys.argv=[sys.argv[0],'--config',str(path),'--seed',str(seed),'--no-tensorboard']
    if in_process:sys.argv.append('--in-process')
    with legacy.adapt_trainer() as base:
        base.validate_data_counts=fast_validate_data_counts
        base.validate_cache_audits=fast_validate_cache_audits
        result=base.main()
    if result not in (None,0):raise RuntimeError('training failed')
    metadata_path=target/'manifest.json'
    if metadata_path.exists():
        metadata=json.loads(metadata_path.read_text(encoding='utf-8'))
        metadata.update(multiseed_entrypoint='simple_boat/nonuniform/vo_shaping/multiseed.py',
                        phase_timing='phase_timing.jsonl',training_seed=seed)
        metadata_path.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    legacy.finalize_run(target)
