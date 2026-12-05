"""Strict, resumable conversion of legacy training templates using frozen motion.

Never skip failed templates, relax clearance, or select by model performance.
Each map has an atomic receipt; manifest status complete is required to train.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from ..generate_maps import ASSETS, generate_map, initial_states_from_template


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(path):
    path = Path(path)
    digest = hashlib.sha256()
    with np.load(path, allow_pickle=False) as z:
        trajectory = z['dyn_traj']
        if trajectory.ndim != 3 or trajectory.shape[2] != 4 or len(trajectory) < 513:
            raise ValueError(f'invalid source trajectory: {path}')
        count = trajectory.shape[1]
        if 'dyn_seeds' not in z or z['dyn_seeds'].shape != (count,):
            raise ValueError(f'missing source noise seeds: {path}')
        # Only these source values affect generated geometry. Noise seeds and
        # redundant legacy future trajectories cannot disguise source leakage.
        values = [(k, z[k]) for k in ('grid','init_pos','init_psi','goal')]
        values.append(('initial_states', initial_states_from_template(trajectory)))
        for key, value in values:
            arr = np.array(value, dtype='<f8', copy=True)
            if not np.all(np.isfinite(arr)): raise ValueError(f'nonfinite source geometry: {path}')
            arr[arr == 0] = 0.0
            if key == 'initial_states':
                arr = np.array(sorted(arr.tolist()), dtype='<f8')
            digest.update(key.encode());digest.update(str(arr.shape).encode())
            digest.update(arr.tobytes())
    return dict(source_path=str(path.resolve()),source_sha256=sha256(path),
                template_sha256=digest.hexdigest(),count=int(count))


def audit_splits(splits):
    seen = {}; overlaps = []; records = {}
    for split, paths in splits.items():
        records[split] = []
        for path in paths:
            info = fingerprint(path);records[split].append(info)
            key = info['template_sha256']
            for previous_split, previous in seen.get(key, []):
                if previous_split != split:
                    overlaps.append(dict(first_split=previous_split,first=previous['source_path'],
                                         second_split=split,second=info['source_path'],
                                         template_sha256=key,
                                         exact_file=previous['source_sha256']==info['source_sha256']))
            seen.setdefault(key, []).append((split,info))
    if overlaps:
        error = ValueError(f'source overlap: {len(overlaps)} cross-split duplicates')
        error.overlaps = overlaps
        error.records = records
        raise error
    return records


def code_hashes():
    base=Path(__file__).resolve().parents[1]
    return {name:sha256(base/name) for name in ('generate_maps.py','motion.py','dynamics.py')}


def make_task(source, output, *, split, index, seed, steps=1025,
              max_attempts=200,max_scene_attempts=10):
    if steps < 513:
        raise ValueError('training requires at least 513 samples')
    return dict(**fingerprint(source),output=str(Path(output).resolve()),split=split,
                index=int(index),seed=int(seed),steps=int(steps),max_attempts=int(max_attempts),
                max_scene_attempts=int(max_scene_attempts),code_hashes=code_hashes())


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value,indent=2,sort_keys=True),encoding='utf-8')
    os.replace(temporary,path)


def convert_one(task):
    source=Path(task['source_path']);out=Path(task['output'])
    if sha256(source)!=task['source_sha256'] or code_hashes()!=task['code_hashes']:
        raise ValueError('source or frozen generator identity changed')
    receipt=out.with_suffix('.receipt.json')
    if receipt.exists():
        result=json.loads(receipt.read_text(encoding='utf-8'))
        if result['task'] != task:
            raise ValueError(f'resume identity mismatch: {out}')
        if not out.exists() or sha256(out)!=result['output_sha256']:
            raise ValueError(f'resume output hash mismatch: {out}')
        return result
    if out.exists():
        raise ValueError(f'output without integrity receipt: {out}')
    out.parent.mkdir(parents=True,exist_ok=True)
    temporary=out.with_name(out.stem+'.partial.npz')
    try:
        metadata=generate_map(source,temporary,seed=task['seed'],steps=task['steps'],
                              max_attempts=task['max_attempts'],
                              max_scene_attempts=task['max_scene_attempts'])
        result=dict(status='complete',task=task,metadata=metadata,output_sha256=sha256(temporary))
        os.replace(temporary,out)
        atomic_json(receipt,result)
        return result
    finally:
        if temporary.exists():
            temporary.unlink()


def discover_sources(assets=ASSETS, validation_dir=None):
    assets=Path(assets)
    train=[]
    template_root = assets / 'nonuniform_training_v1' / 'source_templates'
    local_templates = []
    for count in range(3, 7):
        shared = sorted((assets / f'nav{count}_new_map').glob('*.npz'))
        local = sorted((template_root / 'train' / f'obs{count}').glob('*.npz'))
        if len(shared) + len(local) != 1000 or len({p.name for p in shared + local}) != 1000:
            raise ValueError(f'obs{count}: expected 1000 distinct train source names')
        train.extend(shared)
        local_templates.extend(local)
    train.extend(local_templates)
    validation_dir=Path(validation_dir) if validation_dir else assets/'mixed_eval3_6_new_map_20260707'
    val=sorted(validation_dir.glob('*.npz'))
    if len(val)!=800:
        raise ValueError(f'expected 800 val sources, found {len(val)}')
    manifest=json.loads((assets/'nonuniform_otter_v1/manifest.json').read_text(encoding='utf-8'))
    test=[Path(row['source_path']) for row in manifest['maps']]
    if len(test)!=160:
        raise ValueError('expected 160 frozen test sources')
    for row,path in zip(manifest['maps'],test):
        if sha256(path)!=row['source_sha256']:
            raise ValueError(f'frozen test source hash changed: {path}')
    return dict(train=train,val=val,test=test)


def generate_validation_template(task):
    """Fresh legacy geometry with unchanged timing/type distributions.

    Independent seed per scene makes scheduling/resuming order irrelevant.
    Geometrically invalid proposals retry exactly as the original generator;
    exhausted budgets fail the requested index instead of reducing its count.
    """
    import random
    from ...map_generator import Generate_training_new as legacy
    out=Path(task['output']);out.parent.mkdir(parents=True,exist_ok=True)
    receipt=out.with_suffix('.template.json')
    identity=dict(task,generator_sha256=sha256(legacy.__file__))
    if receipt.exists():
        result=json.loads(receipt.read_text(encoding='utf-8'))
        if result['identity'] != identity:
            raise ValueError('fresh template identity mismatch')
        if not out.exists() or sha256(out)!=result['output_sha256']:
            raise ValueError('fresh template output hash mismatch')
        return result
    if out.exists(): raise ValueError('fresh template without receipt')
    random.seed(task['seed']);np.random.seed(task['seed'])
    generator=legacy.LongInteractionSceneGenerator(n_obs=task['count'])
    for attempt in range(task['max_scene_attempts']):
        scene=generator._generate_one_scene()
        if scene is not None: break
    else:
        raise RuntimeError(f"fresh geometry scene budget exhausted: {task}")
    trajectory=np.stack(scene['obstacle_trajectories'],axis=1).astype(np.float32)
    if trajectory.shape!=(640,task['count'],4): raise ValueError('fresh geometry count mismatch')
    temporary=out.with_name(out.stem+'.partial.npz')
    try:
        np.savez_compressed(temporary,grid=scene['grid'],init_pos=scene['usv_start'],
            init_psi=np.float32(scene['usv_psi']),goal=scene['usv_goal'],dyn_traj=trajectory,
            dyn_seeds=np.array([o['seed'] for o in scene['obstacles']],dtype=np.int32),
            **legacy.LongInteractionSceneGenerator.build_metadata(scene))
        result=dict(identity=identity,output_sha256=sha256(temporary),scene_attempts=attempt+1,
                    selection='fresh geometry only; unchanged legacy timing and type distributions')
        os.replace(temporary,out);atomic_json(receipt,result)
        return result
    finally:
        if temporary.exists(): temporary.unlink()


def prepare_fresh_validation(directory, *, workers=4, seed=2026101500):
    directory=Path(directory)
    tasks=[dict(output=str((directory/f'fresh_val_obs{count}_{index:03d}.npz').resolve()),
                count=count,index=index,seed=seed+count*1000+index,max_scene_attempts=100)
           for count in range(3,7) for index in range(200)]
    manifest=dict(status='incomplete',expected_maps=800,maps=[],failures=[])
    path=directory/'templates_manifest.json';atomic_json(path,manifest)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(generate_validation_template,task):task for task in tasks}
        for future in as_completed(futures):
            try: manifest['maps'].append(future.result())
            except Exception as error:
                manifest['failures'].append(dict(task=futures[future],error=str(error)))
            atomic_json(path,manifest)
            print(f"fresh geometry {len(manifest['maps'])+len(manifest['failures'])}/800; failures {len(manifest['failures'])}",flush=True)
    manifest['status']='failed' if manifest['failures'] else 'complete';atomic_json(path,manifest)
    if manifest['failures']: raise ValueError('fresh geometry failures block conversion')


def validate_dataset(directory):
    """Full integrity and leakage gate used by every training entry."""
    directory=Path(directory)
    manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('status')!='complete' or manifest.get('failures'):
        raise ValueError('dataset is not complete')
    rows=manifest['maps']
    if manifest['expected_maps']!=4800 or len(rows)!=4800:
        raise ValueError('dataset requires 4000 train and 800 validation maps')
    counts={};splits={'train':[],'val':[]};tasks=[]
    for row in rows:
        task=row['task'];tasks.append(task)
        key=(task['split'],task['count']);counts[key]=counts.get(key,0)+1
        if key[0] not in splits: raise ValueError('invalid dataset split')
        splits[key[0]].append(Path(task['source_path']))
        if not Path(task['output']).is_file() or not Path(task['output']).with_suffix('.receipt.json').is_file():
            raise ValueError('dataset output or integrity receipt missing')
        checked=convert_one(task)  # Existing receipt: reads and checks only.
        if checked!=row: raise ValueError('map manifest/receipt identity mismatch')
    expected={**{('train',n):1000 for n in range(3,7)},
              **{('val',n):200 for n in range(3,7)}}
    if counts!=expected: raise ValueError(f'dataset density count mismatch: {counts}')
    tasks.sort(key=lambda task:(task['split'],task['index']))
    identity=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest()
    if identity!=manifest['identity_sha256']: raise ValueError('dataset manifest identity mismatch')
    test_manifest=json.loads((ASSETS/'nonuniform_otter_v1/manifest.json').read_text(encoding='utf-8'))
    splits['test']=[Path(row['source_path']) for row in test_manifest['maps']]
    for row,path in zip(test_manifest['maps'],splits['test']):
        if sha256(path)!=row['source_sha256']: raise ValueError('frozen test source changed')
    audit_splits(splits)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=ASSETS)
    parser.add_argument('--validation-dir',type=Path)
    parser.add_argument('--output',type=Path,default=ASSETS/'nonuniform_training_v1')
    parser.add_argument('--seed',type=int,default=20261015)
    parser.add_argument('--steps',type=int,default=1025)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--max-attempts',type=int,default=200)
    parser.add_argument('--max-scene-attempts',type=int,default=10)
    parser.add_argument('--audit-only',action='store_true')
    parser.add_argument('--fresh-validation',action='store_true',help='Generate approved 800 independent legacy templates')
    parser.add_argument('--template-seed',type=int,default=2026101500)
    args=parser.parse_args()
    if args.workers<1: parser.error('workers must be positive')
    if args.fresh_validation:
        if args.validation_dir is None: args.validation_dir=args.output/'source_templates'/'val'
        prepare_fresh_validation(args.validation_dir,workers=args.workers,seed=args.template_seed)
    sources=discover_sources(args.assets,args.validation_dir)
    try:
        records=audit_splits(sources)
    except ValueError as error:
        atomic_json(args.output/'source_audit.json',dict(status='failed',error=str(error),
                    overlaps=getattr(error,'overlaps',[])))
        raise SystemExit(str(error))
    atomic_json(args.output/'source_audit.json',dict(status='complete',records=records))
    if args.audit_only: return
    tasks=[]
    for split in ('train','val'):
        for index, info in enumerate(records[split]):
            source=Path(info['source_path'])
            directory=args.output/split
            if split=='train': directory=directory/f"obs{info['count']}"
            tasks.append(make_task(source,directory/source.name,split=split,index=index,
                seed=args.seed+(0 if split=='train' else 100000)+index,steps=args.steps,
                max_attempts=args.max_attempts,max_scene_attempts=args.max_scene_attempts))
    identity=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest()
    manifest_path=args.output/'manifest.json'
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text(encoding='utf-8'))
        if old['identity_sha256']!=identity:
            raise SystemExit('manifest identity mismatch; use a separate output directory')
    manifest=dict(version='nonuniform_training_v1',status='incomplete',identity_sha256=identity,
                  expected_maps=len(tasks),maps=[],failures=[],selection='all templates; geometry only')
    atomic_json(manifest_path,manifest)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(convert_one,task):task for task in tasks}
        for future in as_completed(futures):
            task=futures[future]
            try: manifest['maps'].append(future.result())
            except Exception as error:
                manifest['failures'].append(dict(task=task,error=f'{type(error).__name__}: {error}'))
            manifest['maps'].sort(key=lambda r:(r['task']['split'],r['task']['index']))
            manifest['failures'].sort(key=lambda r:(r['task']['split'],r['task']['index']))
            atomic_json(manifest_path,manifest)
            print(f"processed {len(manifest['maps'])+len(manifest['failures'])}/{len(tasks)}; failures {len(manifest['failures'])}",flush=True)
    manifest['status']='failed' if manifest['failures'] else 'complete'
    atomic_json(manifest_path,manifest)
    if manifest['failures']: raise SystemExit('conversion failures block training; inspect manifest.json')


if __name__=='__main__':
    main()
