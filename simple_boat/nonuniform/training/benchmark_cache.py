"""Compare lossless replay storage and warm-filesystem read latency; not training FPS."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from . import cache


def legacy_load(path):
    with np.load(path, allow_pickle=False) as data:
        json.loads(str(data['metadata_json']))
        arrays = tuple(data[k] for k in ('dyn_hat_world', 'dyn_tk', 'dyn_P_world'))
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError('nonfinite reference')
    return tuple([a[i].copy() for i in range(len(a))] for a in arrays)


def timing(fn, repeats=15):
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        fn()
        samples.append((perf_counter()-start)*1000)
    return median(samples)


def benchmark(root, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for count in range(3, 7):
        low = count if count % 2 else count-1
        folder = root / f'groups/obs{low}_{low+1}/ekf_cache/obs{count}'
        paths = sorted(folder.rglob('*.npz'))[:4]
        if len(paths) != 4:
            raise ValueError(f'need four reference caches: {folder}')
        for index, path in enumerate(paths):
            source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as data:
                metadata = cache.compact_metadata(json.loads(str(data['metadata_json'])))
                arrays = tuple(data[k] for k in ('dyn_hat_world', 'dyn_tk', 'dyn_P_world'))
            row = dict(obstacles=count, source=str(path.resolve()), source_sha256=source_hash,
                       legacy_bytes=path.stat().st_size, legacy_load_ms=timing(lambda:legacy_load(path)))
            for compressed in (False, True):
                name = 'compressed' if compressed else 'packed'
                target = output / f'obs{count}_{index}_{name}.npz'
                cache.write_entry(target,metadata,*arrays,compressed=compressed)
                cache.clear_memory_cache()
                actual = cache.load_entry(target,metadata)
                for a, ref in zip(actual,arrays):
                    assert a.tobytes() == np.ascontiguousarray(ref[:,:metadata['replay_T']]).tobytes()
                def uncached():
                    cache.clear_memory_cache()
                    return cache.load_entry(target,metadata)
                row[name+'_bytes'] = target.stat().st_size
                row[name+'_load_ms'] = timing(uncached)
                row[name+'_memory_hit_ms'] = timing(lambda:cache.load_entry(target,metadata))
            assert hashlib.sha256(path.read_bytes()).hexdigest() == source_hash
            rows.append(row)
    totals = {k:sum(r[k] for r in rows) for k in ('legacy_bytes','packed_bytes','compressed_bytes')}
    totals.update({k:median(r[k] for r in rows) for k in rows[0] if k.endswith('_ms')})
    result = dict(samples=len(rows), exact_float32_bytes=True, totals=totals, samples_detail=rows,
                  scope='513-frame storage versus 1025-frame reference; filesystem warmed; LRU cleared for load timings; not cold-disk or full training throughput')
    (output/'benchmark.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(totals,indent=2))


def rollout_benchmark(output):
    from .environment import USVEnvTraining
    from simple_boat.nonuniform.evaluation.frozen_inputs import resolve_arms
    from scripts.eval_helpers import load_scenario_into_env
    rows = []
    for count in range(3, 7):
        kwargs = dict(resolve_arms(count)['cwvl']['env_kwargs'])
        kwargs.update(grid_map=np.zeros((32,32),dtype=np.uint8),load_on_reset=False,
                      render_mode=False,max_episode_steps=512,filter_execution_mode='precomputed',
                      kf_cache_dir=str(output/'rollout'/'nonuniform_otter_v1'/f'obs{count}'),kf_cache_mode='read_write',
                      civo_enabled=False,civo_shield_enabled=False)
        kwargs.pop('kf_cache_dirs',None)
        path = Path(f'simple_boat/assets/nonuniform_otter_v1/obs{count}/map_000.npz')
        a=USVEnvTraining(**kwargs,compact_cache=False)
        b=USVEnvTraining(**kwargs)
        for env in (a,b):
            load_scenario_into_env(env,path)
            env.reset(seed=0)
            env.kf_cache_mode='read_strict'
        oa,_=a.reset(seed=0)
        ob,_=b.reset(seed=0)
        for key in oa:
            assert oa[key].tobytes()==ob[key].tobytes(),key
        for key in ('dyn_hat_world','dyn_tk','dyn_P_world'):
            for old,new in zip(getattr(a,key),getattr(b,key)):
                assert np.asarray(old[:513]).tobytes()==new.tobytes(),key
        # Zero propulsion preserves a long episode when targets do not hit the start.
        elapsed=[0.,0.]
        for step in range(512):
            values=[]
            for i,env in enumerate((a,b)):
                start=perf_counter()
                values.append(env.step(np.array([0.,0.],dtype=np.float32)))
                elapsed[i]+=perf_counter()-start
            va,vb=values
            for key in va[0]:
                assert va[0][key].tobytes()==vb[0][key].tobytes(),(count,step,key)
            assert va[1:4]==vb[1:4],(count,step,'reward/done')
            if va[2] or va[3]:
                break
        row=dict(obstacles=count,steps=step+1,exact=True,legacy_step_seconds=elapsed[0],
                 compact_step_seconds=elapsed[1],legacy_reset_ms=timing(lambda:a.reset(seed=0),5),
                 compact_reset_ms=timing(lambda:b.reset(seed=0),5))
        rows.append(row)
        a.close();b.close()
    (output/'rollout_benchmark.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print(json.dumps(rows,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('results/nonuniform_otter_v1'))
    parser.add_argument('--output',type=Path,default=Path('results/nonuniform_training_v1/cache_benchmark'))
    parser.add_argument('--rollout',action='store_true')
    args=parser.parse_args()
    benchmark(args.root,args.output)
    if args.rollout:
        rollout_benchmark(args.output)
