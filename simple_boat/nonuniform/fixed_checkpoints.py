"""Fixed-checkpoint full200 evaluation and seed-paired statistics."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from scipy.stats import ttest_rel
from scripts.eval_helpers import load_vn
from scripts.model_loading import load_unified_policy
from .baseline_queue import REFERENCE
from .evaluate import run_one_episode
from simple_boat.nonuniform.evaluation.frozen_inputs import ROOT
from simple_boat.nonuniform.evaluation.records import sha256
from .vo_shaping.evaluate import safety_outcome, write_csv
from .vo_shaping.multiseed import run_dir
from .vo_shaping.pipeline import ExclusiveLock
from .vo_shaping.compare_variants import ALGORITHMS

OUT = ROOT / 'results/nonuniform_fixed_checkpoint_full200'
METHODS = ('cwvl','ppo','hetero_ppo')
STEPS = (4000000,4500000,5000000)
KEYS = ('success_pct','collision_pct','timeout_pct','clearance_m','success_speed_mps','success_length_m')

@lru_cache(maxsize=1)
def reference():
    return json.loads((REFERENCE/'manifest.json').read_text())

def files(method,seed,step):
    folder=run_dir(method,seed)/'checkpoints'
    return folder/f'checkpoint_{step}.zip',folder/f'vecnormalize_{step}.pkl'

@lru_cache(maxsize=1)
def load(method,seed,step):
    torch.set_num_threads(1)
    ck,vn=files(method,seed,step)
    model=load_unified_policy(str(ck),device='cpu')
    assert model._value_loss_type==ALGORITHMS[method+'_vo_shape'][1]
    return model,load_vn(str(vn),missing_ok=False)

def evaluate(job):
    method,seed,step,n=job
    dest=OUT/f'{step}/{method}_seed{seed}/obs{n}.csv'
    if dest.exists(): return
    model,vn=load(method,seed,step)
    r=reference()
    kw=dict(r['arms'][str(n)]['ppo_vo_shape']['env_kwargs'],grid_map=np.zeros((32,32),dtype=np.uint8))
    assert kw['kf_cache_mode']=='read_strict' and kw['filter_execution_mode']=='precomputed'
    items=r['maps'][str(n)]
    assert [i['seed'] for i in items]==list(range(200))
    rows=[]
    for item in items:
        path=Path(item['path'])
        assert sha256(path)==item['sha256']
        result=run_one_episode(model=model,vn=vn,map_path=path,env_kwargs=kw,seed=item['seed'],
                               deterministic=True,max_steps=kw['max_episode_steps'])
        assert result['kf_cache_hit']
        rows.append(dict(map=item['name'],seed=item['seed'],**safety_outcome(result),
                         **{k:result[k] for k in ('steps','path_length','min_actual_distance')}))
    tmp=dest.with_suffix('.tmp')
    write_csv(tmp,rows)
    tmp.replace(dest)
    print(job,flush=True)

def timings():
    import ctypes
    from scripts.figure2_cbf_vo_protocol import configure_timing_process
    from scripts.build_latency_breakdown import COMPONENTS
    proc=ctypes.windll.kernel32
    proc.GetCurrentProcess.restype=ctypes.c_void_p
    proc.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
    proc.GetPriorityClass.argtypes=[ctypes.c_void_p]
    proc.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    proc.GetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
    configure_timing_process()
    for step in STEPS:
        for m in METHODS:
            model,vn=load(m,0,step)
            dest=OUT/f'{step}/{m}_seed0/online_latency.csv'
            if dest.exists():continue
            rows=[]
            for n in range(3,11):
                kw=dict(reference()['arms'][str(n)]['ppo_vo_shape']['env_kwargs'],filter_execution_mode='online_exact',grid_map=np.zeros((32,32),dtype=np.uint8))
                for item in reference()['maps'][str(n)][:20]:
                    row=run_one_episode(model=model,vn=vn,map_path=Path(item['path']),env_kwargs=kw,seed=item['seed'],deterministic=True,max_steps=kw['max_episode_steps'])
                    samples=row['_latency_rows']
                    assert row['kf_cache_hit'] and all(s['cache_exact_match'] for s in samples)
                    a=np.array([[s[k] for k in (*COMPONENTS,'control_total_ms')] for s in samples])
                    assert np.isfinite(a).all() and a.min()>=0 and a[:,0].sum()>0 and np.allclose(a[:,:-1].sum(1),a[:,-1],rtol=0,atol=1e-9)
                    rows.append(dict(n=n,seed=item['seed'],steps=len(a),total=a[:,-1].sum()))
            tmp=dest.with_suffix('.tmp');write_csv(tmp,rows);tmp.replace(dest)

def read(p):
    with p.open() as f:return list(csv.DictReader(f))

def statistics():
    seeds=[];summary=[];tests=[]
    for split,counts in [('main_3_6',range(3,7)),('ood_7_10',range(7,11)),('all_3_10',range(3,11))]:
        for step in STEPS:
            by_method={}
            for m in METHODS:
                matrix=[]
                for seed in range(5):
                    d=OUT/f'{step}/{m}_seed{seed}'
                    rows=[row for n in counts for row in read(d/f'obs{n}.csv')]
                    assert len(rows)==200*len(counts)
                    good=[r for r in rows if int(r['strict_success'])]
                    v=[*[100*np.mean([int(r[k]) for r in rows]) for k in ('strict_success','collision','timeout')],
                       np.mean([float(r['min_actual_distance']) for r in rows]),
                       np.mean([float(r['path_length'])/(0.1*int(r['steps'])) for r in good]),
                       np.mean([float(r['path_length']) for r in good])]
                    seeds.append(dict(split=split,step=step,method=m,seed=seed,**dict(zip(KEYS,v))))
                    matrix.append(v)
                a=by_method[m]=np.array(matrix)
                row=dict(split=split,step=step,method=m)
                for k,col in zip(KEYS,a.T):
                    row[k]=f'{col.mean():.3f} ({col.std(ddof=1):.3f})'
                timing=OUT/f'{step}/{m}_seed0/online_latency.csv'
                if timing.exists():
                    t=[x for x in read(timing) if int(x['n']) in counts]
                    row['latency_ms']=sum(float(x['total']) for x in t)/sum(int(x['steps']) for x in t)
                summary.append(row)
            for m in METHODS[1:]:
                for j,(k,sign) in enumerate(zip(KEYS,(1,-1,-1,1,1,-1))):
                    d=by_method['cwvl'][:,j]-by_method[m][:,j]
                    p=ttest_rel(sign*by_method['cwvl'][:,j],sign*by_method[m][:,j],alternative='greater').pvalue if np.any(d) else 1.
                    tests.append(dict(split=split,step=step,baseline=m,metric=k,delta=d.mean(),p=p,stars='**' if p<.01 else '*' if p<.05 else ''))
    for name,rows in [('by_seed',seeds),('comparison',summary),('paired_tests',tests)]:write_csv(OUT/f'{name}.csv',rows)

def main():
    with ExclusiveLock(OUT/'queue.lock'):
        for step in STEPS:
            for m in METHODS:
                for seed in range(5):
                    assert all(p.is_file() for p in files(m,seed,step))
        jobs=[(m,s,t,n) for counts in (range(3,7), range(7,11))
              for t in STEPS for m in METHODS for s in range(5) for n in counts
              if not (OUT/f'{t}/{m}_seed{s}/obs{n}.csv').is_file()]
        with ProcessPoolExecutor(max_workers=6) as pool:
            for _ in pool.map(evaluate,jobs): pass
        statistics()
        timings()
        statistics()

if __name__=='__main__':main()
