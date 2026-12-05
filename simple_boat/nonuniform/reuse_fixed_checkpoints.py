"""Materialize identical validation-best runs after verifying the inference inputs and map pairing."""
import csv
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results'
OUT = RESULTS / 'nonuniform_fixed_checkpoint_full200'

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def main():
    ref = RESULTS/'vo_shaping_multiseed_full200/seed1'
    maps = json.loads((ref/'manifest.json').read_text())['maps']
    pairs = {(r['obstacles'],r['experiment_map']):r for r in read(ref/'episodes.csv') if r['method']=='ppo_vo_shape'}
    methods={'CWVL':'cwvl','MSE-PPO':'ppo','Hetero-PPO':'hetero_ppo'}
    audit=[]
    for record in read(RESULTS/'vo_shaping_multiseed_full200/checkpoint_validation_5seed.csv'):
        t=record['timestep']
        if record['selected_best']!='1' or t not in ('4000000','4500000','5000000'):continue
        seed=record['seed']; m=methods[record['method']]
        ck=ROOT/record['checkpoint']; best=ck.parents[1]/'best_model'
        with zipfile.ZipFile(ck) as z, zipfile.ZipFile(best/'best_model.zip') as y:
            weights=z.read('policy.pth')
            assert weights==y.read('policy.pth')
        vn=(ck.parent/f'vecnormalize_{t}.pkl').read_bytes()
        assert vn==(best/'vec_normalize_best.pkl').read_bytes()
        base=RESULTS/(f'vo_shaping_multiseed_full200/seed{seed}' if seed!='0' else 'vo_shaping_comparison_v1/full200_merged')
        src=base/'episodes.csv'
        rows=[r for r in read(src) if r['method']==m+'_vo_shape']
        assert len(rows)==1600
        if any(r['kf_cache_hit'].lower()!='true' for r in rows):continue
        for n in range(3,11):
            group=sorted([r for r in rows if int(r['obstacles'])==n],key=lambda r:int(r['seed']))
            assert len(group)==len(maps[str(n)])==200
            for r,item in zip(group,maps[str(n)]):
                p=pairs[str(n),item['name']]
                assert (r['experiment_map'],int(r['seed']),r['map_sha256'])==(item['name'],item['seed'],item['sha256'])
                assert r['kf_cache_hit'].lower()=='true' and all(r[k]==p[k] for k in ('kf_cache_sha256','burst_start_step'))
            dest=OUT/t/f'{m}_seed{seed}'/f'obs{n}.csv'
            if not dest.exists():
                dest.parent.mkdir(parents=True,exist_ok=True)
                tmp=dest.with_suffix('.verified.tmp')
                with tmp.open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=['map','seed','strict_success','collision','unsafe_near_miss','timeout','steps','path_length','min_actual_distance'],extrasaction='ignore')
                    w.writeheader();w.writerows(group)
                tmp.replace(dest)
        audit.append(dict(method=m,seed=seed,timestep=t,episodes=len(rows),source=str(src),policy_sha256=hashlib.sha256(weights).hexdigest(),normalizer_sha256=hashlib.sha256(vn).hexdigest()))
    (OUT/'verified_reuse.json').write_text(json.dumps(audit,indent=2))
    print('Verified',len(audit),'runs;',sum(x['episodes'] for x in audit),'episodes')

if __name__=='__main__':main()

