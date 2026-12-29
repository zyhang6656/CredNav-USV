"""Compare critic predictions with sampled discounted returns."""
import copy
import json
import pickle
from pathlib import Path
import numpy as np
import torch
from simple_boat.nonuniform.evaluation.records import sha256 as sha
from scripts.common.model_loader import load_unified_policy
from scripts.common.evaluation import load_scenario_into_env
from simple_boat.nonuniform.environment import USVEnvMinimal
from simple_boat.nonuniform.training.environment import USVEnvTraining
from simple_boat.nonuniform.vo_shaping.reward import VOShapeReward
from simple_boat.nonuniform.vo_shaping.evaluate import write_csv

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/critic'

def returns(rewards,gamma):
    result=np.zeros(len(rewards)); tail=0.
    for i in reversed(range(len(rewards))):
        tail=float(rewards[i])+gamma*tail; result[i]=tail
    return result

def main():
    import argparse
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--maps-per-count',type=int,default=4)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args();OUT=args.output
    torch.set_num_threads(1); OUT.mkdir(parents=True,exist_ok=True)
    source=args.manifest
    manifest=json.loads(source.read_text(encoding='utf-8'))
    rows=[]; protocol=dict(complete=False,source_sha256=sha(source),counts=[3,4,5,6],maps_per_count=args.maps_per_count,repeats=2,
        selection='First requested maps per target count',
        reference='Own stochastic policy finite-episode MC; zero terminal/time-limit tail',
        units='Reward units: normalized critic multiplied by frozen reward standard deviation',models={})
    for method in manifest['methods']:
        arm=manifest['arms']['3'][method]
        for key in ('checkpoint','vec_normalize'):
            assert sha(arm[key])==arm[key+'_sha256']
        model=load_unified_policy(arm['checkpoint'],device=args.device); policy=model.policy;policy.set_training_mode(False)
        with open(arm['vec_normalize'],'rb') as f: vn=pickle.load(f)
        vn.training=False
        scale=float(np.sqrt(vn.ret_rms.var+vn.epsilon)) if vn.norm_reward else 1.
        protocol['models'][method]=dict(checkpoint=arm['checkpoint'],sha256=sha(arm['checkpoint']),reward_scale=scale)
        for count in range(3,7):
            config=manifest['arms'][str(count)][method]
            for identity in manifest['maps'][str(count)][:args.maps_per_count]:
                for rep in range(2):
                    destination=OUT/f'{method}_obs{count}_{identity["seed"]}_{rep}.npz'
                    if destination.exists():
                        with np.load(destination) as z: row=json.loads(str(z['row'].item()))
                        rows.append(row); continue
                    kwargs=copy.deepcopy(config['env_kwargs']);kwargs['grid_map']=np.zeros((32,32),dtype=np.uint8)
                    kwargs.update(config['config']['reward'])
                    kwargs.update(rc_colregs_enabled=True,rc_colregs_reward_weight=0.)
                    env=USVEnvMinimal(**kwargs)
                    try:
                        path=Path(identity['path']); assert sha(path)==identity['sha256']
                        load_scenario_into_env(env,path);obs,_=env.reset(seed=identity['seed'])
                        assert env._kf_cache_hit
                        shaper=VOShapeReward(config['config']['vo_shaping'])
                        torch.manual_seed(20261105+100*count+2*identity['seed']+rep)
                        values=[];rewards=[];trust=[];clipped=0
                        while True:
                            normalized=vn.normalize_obs(copy.deepcopy(obs));tensor,_=policy.obs_to_tensor(normalized)
                            with torch.no_grad():
                                a,v,_=policy(tensor,deterministic=False)
                            values.append(float(v.item())*scale);trust.append(float(env._last_t_min))
                            action=np.clip(a.cpu().numpy()[0],env.action_space.low,env.action_space.high)
                            obs,r,term,trunc,info=env.step(action)
                            shaped=shaper.update(env.ship_state[:5],USVEnvTraining._estimated_world_targets(env),env.dt,env.R_usv+env.dyn_radius)
                            r=float(r+shaped['r_vo_shape_total']);rewards.append(r)
                            clipped+=int(vn.norm_reward and abs(r/scale)>vn.clip_reward)
                            if term or trunc:break
                        mc=returns(rewards,model.gamma);errors=(np.asarray(values)-mc)**2;lo=np.asarray(trust)<.9
                        row=dict(method=method,count=count,map=identity['name'],repeat=rep,n=len(errors),
                            mse=float(errors.mean()),low_mse=float(errors[lo].mean()) if lo.any() else None,
                            high_mse=float(errors[~lo].mean()) if (~lo).any() else None,
                            low_fraction=float(lo.mean()),return_raw=float(sum(rewards)),clipped_rewards=clipped,
                            truncated=bool(trunc),reason=str(info.get('reason')))
                        temporary=destination.with_suffix('.part.npz')
                        np.savez_compressed(temporary,row=json.dumps(row),value=values,mc=mc,reward=rewards,trust=trust)
                        temporary.replace(destination)
                        rows.append(row)
                    finally:env.close()
                print(f'[nonuniform critic] {method} obs{count} {identity["name"]}',flush=True)
        write_csv(OUT/'episodes.csv',rows)
    summary={}
    for method in manifest['methods']:
        group=[r for r in rows if r['method']==method]
        summary[method]={k:float(np.mean([r[k] for r in group if r[k] is not None])) for k in ('mse','low_mse','high_mse','low_fraction')}
        summary[method].update(episodes=len(group),truncated=sum(r['truncated'] for r in group),clipped_rewards=sum(r['clipped_rewards'] for r in group))
    protocol.update(complete=True,episodes=len(rows),code_sha256=sha(__file__))
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
