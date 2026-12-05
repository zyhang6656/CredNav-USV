"""Explicit opt-in five-seed orchestration. Default command only prepares files."""
import argparse
import copy
import json
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import yaml
from .pipeline import ROOT, ExclusiveLock, run_child, verify_completion, verify_evaluation

ALGOS=('ppo','hetero_ppo','cwvl')
OUT=ROOT/'results/vo_shaping_multiseed_late_validation_best'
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
    """Isolated process adapter; original seed-0 modules remain unchanged."""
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

def evaluate(seed, output_dir=None, episodes=20, map_root=None, cache_dirs=None):
    from . import compare_variants as comparison
    from .pipeline import sha256
    # Explicit multiseed verification, without relaxing the original seed-0 entry.
    def verifier(directory,method):
        from .evaluate import verify_training
        directory=Path(directory);algo=method.removesuffix('_vo_shape')
        verify_completion(directory,5000000)
        m=json.loads((directory/'manifest.json').read_text())
        c=yaml.safe_load((directory/'resolved_config.yaml').read_text())
        if m['seed']!=seed or m['smoke'] or c['algo']!=algo:raise ValueError('seed/algorithm mismatch')
        expected=config_for(algo,seed) if seed else yaml.safe_load(canonical(algo).read_text())
        for k,v in expected.items():
            if c.get(k)!=v:raise ValueError(f'configuration mismatch {k}')
        result=verify_training(directory)
        result.update(config=c,training_seed=seed,manifest_sha256=sha256(directory/'manifest.json'))
        return result
    comparison.verify_variant_training=verifier
    options={}
    if map_root is not None: options['map_root']=map_root
    if cache_dirs is not None: options['cache_dirs']=cache_dirs
    comparison.run_evaluation({f'{a}_vo_shape':run_dir(a,seed) for a in ALGOS},output_dir or OUT/f'seed{seed}'/'evaluation',list(range(3,11)),episodes,**options)

def flatten(d,prefix=''):
    result={}
    for k,v in d.items():
        key=prefix+k
        if isinstance(v,dict):result.update(flatten(v,key+'.'))
        elif isinstance(v,(int,float)) and not isinstance(v,bool):result[key]=float(v)
    return result

def aggregate():
    from .evaluate import write_csv
    tables=[]
    for seed in range(5):
        directory=OUT/f'seed{seed}'/'evaluation';verify_evaluation(directory)
        tables.append(json.loads((directory/'summary.json').read_text()))
    rows=[]
    for method in (f'{a}_vo_shape' for a in ALGOS):
        for split in ('main_3_6','ood_7_10','all_3_10'):
            entries=[flatten(next(x for x in table if x['method']==method and x['split']==split)) for table in tables]
            for metric in sorted(set.intersection(*(set(x) for x in entries))):
                values=[x[metric] for x in entries];mean,sd=mean_sd(values)
                rows.append(dict(method=method,split=split,metric=metric,mean=mean,sd=sd,n_seeds=5,
                                 **{f'seed{s}':v for s,v in enumerate(values)},display=f'{mean:.6g} ({sd:.6g})'))
    write_csv(OUT/'five_seed_mean_sd.csv',rows)
    return rows

def run(restart_incomplete=False,in_process=False):
    jobs=prepare();stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    with ExclusiveLock(OUT/'pipeline.lock'):
        for job in jobs:
            directory=Path(job['run_dir'])
            if directory.exists():
                try:verify_completion(directory,5000000)
                except (ValueError,FileNotFoundError):
                    if not restart_incomplete:raise RuntimeError(f'Incomplete run preserved: {directory}; use --restart-incomplete to archive and restart this task')
                    if directory.resolve().parent!=RUNS.resolve():raise ValueError('archive outside run root')
                    directory.rename(directory.with_name(directory.name+'_interrupted_'+stamp))
                else:continue
            s=job['seed'];a=job['algorithm']
            command=[sys.executable,'-u','-m','simple_boat.nonuniform.vo_shaping.multiseed','train-one','--seed',str(s),'--algo',a]
            if in_process:command.append('--in-process')
            run_child(command,OUT/f'{stamp}_{s}_{a}.log',OUT/'status.json',f'{s}/{a}')
            verify_completion(directory,5000000)
        for seed in range(5):
            d=OUT/f'seed{seed}'/'evaluation'
            if d.exists():
                try:verify_evaluation(d)
                except (ValueError,FileNotFoundError):
                    if not restart_incomplete:raise
                    if d.resolve().parent.parent!=OUT.resolve():raise ValueError('archive outside results root')
                    d.rename(d.with_name('evaluation_interrupted_'+stamp))
                else:continue
            d.parent.mkdir(parents=True,exist_ok=True)
            run_child([sys.executable,'-u','-m','simple_boat.nonuniform.vo_shaping.multiseed','evaluate','--seed',str(seed)],OUT/f'{stamp}_eval{seed}.log',OUT/'status.json',f'evaluate/{seed}')
        aggregate()
        for seed in range(5):
            d=OUT/f'seed{seed}'/'critic'
            run_child([sys.executable,'-u','-m','scripts.reviewer_nonuniform_critic_eval','--manifest',str(OUT/f'seed{seed}'/'evaluation'/'manifest.json'),'--output',str(d)],OUT/f'{stamp}_critic{seed}.log',OUT/'status.json',f'critic/{seed}')
        aggregate_critic()

def aggregate_critic():
    from .evaluate import write_csv
    summaries=[]
    for seed in range(5):
        d=OUT/f'seed{seed}'/'critic'
        protocol=json.loads((d/'protocol.json').read_text())
        if not protocol['complete'] or protocol['episodes']!=96:raise ValueError('incomplete critic evaluation')
        summaries.append(json.loads((d/'summary.json').read_text()))
    rows=[]
    for method in (f'{a}_vo_shape' for a in ALGOS):
        for metric in ('mse','low_mse','high_mse','low_fraction'):
            values=[s[method][metric] for s in summaries];mean,sd=mean_sd(values)
            rows.append(dict(method=method,metric=metric,mean=mean,sd=sd,display=f'{mean:.6g} ({sd:.6g})',**{f'seed{i}':v for i,v in enumerate(values)}))
    write_csv(OUT/'five_seed_critic_mean_sd.csv',rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run','train-one','evaluate','aggregate'],default='prepare',nargs='?')
    p.add_argument('--seed',type=int);p.add_argument('--algo',choices=ALGOS);p.add_argument('--restart-incomplete',action='store_true');p.add_argument('--in-process',action='store_true');a=p.parse_args()
    if a.command=='prepare':print(json.dumps(prepare(),indent=2))
    elif a.command=='run':run(a.restart_incomplete,a.in_process)
    elif a.command=='train-one':train_one(a.algo,a.seed,a.in_process)
    elif a.command=='evaluate':evaluate(a.seed)
    else:aggregate();aggregate_critic()

if __name__=='__main__':main()
