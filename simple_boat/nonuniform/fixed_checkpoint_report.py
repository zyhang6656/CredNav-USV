"""Compare completed fixed-budget runs with the validation-selected full200 results."""
import csv
import time
from pathlib import Path
import numpy as np
from scipy.stats import ttest_rel
from simple_boat.nonuniform.fixed_checkpoints import OUT, ROOT, METHODS, STEPS, KEYS, read


def stats(rows):
    good = [r for r in rows if int(r['strict_success'])]
    return [*[100*np.mean([int(r[k]) for r in rows]) for k in ('strict_success','collision','timeout')],
            np.mean([float(r['min_actual_distance']) for r in rows]),
            np.mean([float(r['path_length'])/(.1*int(r['steps'])) for r in good]),
            np.mean([float(r['path_length']) for r in good])]


def main():
    old = {m:[] for m in METHODS}
    for seed in range(5):
        src = ROOT/'results'/(f'vo_shaping_multiseed_full200/seed{seed}' if seed else 'vo_shaping_comparison_v1/full200_merged')
        rows=read(src/'episodes.csv')
        for m in METHODS:
            group=[r for r in rows if r['method']==m+'_vo_shape' and 3<=int(r['obstacles'])<=6]
            assert len(group)==800
            old[m].append(stats(group))
    while True:
        chunks=list(OUT.glob('[0-9]*/*_seed*/obs*.csv'))
        content=['# 固定 checkpoint 对照（3–6 个障碍物）','',
                 '每个 seed 使用相同的 800 张测试图。括号内为五个训练 seed 的样本标准差。延迟为 seed 0 在线计时，单位 ms/步。','',
                 '| 选模 | 方法 | 严格成功率 % ↑ | 碰撞率 % ↓ | 超时率 % ↓ | 最小距离 m ↑ | 成功速度 m/s ↑ | 成功路径 m ↓ | 平均延迟 ms ↓ |',
                 '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        sig=[]; seeds=[]
        for step in (0,*STEPS):
            vals={m:[] for m in METHODS}
            if step==0: vals=old
            else:
                paths=[OUT/f'{step}/{m}_seed{s}/obs{n}.csv' for m in METHODS for s in range(5) for n in range(3,7)]
                if not all(p.exists() for p in paths):continue
                for m in METHODS:
                    for s in range(5):
                        rows=[r for n in range(3,7) for r in read(OUT/f'{step}/{m}_seed{s}/obs{n}.csv')]
                        assert len(rows)==800
                        vals[m].append(stats(rows))
            for m in METHODS:
                label={'ppo':'MSE-PPO','hetero_ppo':'Hetero-PPO','cwvl':'CWVL'}[m]
                budget=f'{step//10000} 万' if step else '验证最优'
                a=np.array(vals[m]); seeds.append([budget,label,*[f'{v:.3f}' for v in a[:,0]]])
                cells=[]
                for k,(metric,sign) in enumerate(zip(KEYS,[1,-1,-1,1,1,-1])):
                    star=''
                    if m!='cwvl':
                        d=np.array(vals['cwvl'])[:,k]-a[:,k]
                        p=ttest_rel(sign*np.array(vals['cwvl'])[:,k],sign*a[:,k],alternative='greater').pvalue if np.any(d) else 1.
                        star='**' if p<.01 else '*' if p<.05 else ''
                        sig.append([budget,label,metric,f'{np.mean(d):.4f}',f'{p:.6f}',star or '—'])
                    cells.append(f'{a[:,k].mean():.3f} ({a[:,k].std(ddof=1):.3f})'+('<sup>'+star+'</sup>' if star else ''))
                timing=OUT/f'{step}/{m}_seed0/online_latency.csv'
                latency='待计时'
                if not step:
                    base=ROOT/'results/nonuniform_online_exact_seed0_20maps'/m
                    latency=f"{np.concatenate([np.load(f)[:,-1] for n in range(3,7) for f in (base/f'obs{n}').glob('*.npy')]).mean():.3f}"
                elif timing.is_file():
                    t=[r for r in read(timing) if int(r['n'])<=6]
                    latency=f"{sum(float(x['total']) for x in t)/sum(int(x['steps']) for x in t):.3f}"
                content.append('| '+' | '.join([budget,label,*cells,latency])+' |')
        for title,header,data in [('各 seed 严格成功率（%）',['选模','方法',*[f'Seed {i}' for i in range(5)]],seeds),
                                  ('CWVL 相对基线的配对结果',['选模','基线','指标','CWVL − 基线','单侧 p','标记'],sig)]:
            content+=['','## '+title,'','| '+' | '.join(header)+' |','|'+'---|'*len(header)]
            content+=['| '+' | '.join(line)+' |' for line in data]
        content+=['','星号沿用前表的单侧配对 t 检验（5 对 seed，未对方法、指标和三个节点做联合校正）。']
        tmp=OUT/'comparison_report.tmp'
        tmp.write_text('\n'.join(content)+'\n',encoding='utf-8')
        tmp.replace(OUT/'comparison_report.md')
        if len(chunks)==360 and len(list(OUT.glob('[0-9]*/*_seed0/online_latency.csv')))==9:return
        time.sleep(60)


if __name__=='__main__':main()
