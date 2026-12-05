"""Validate and report all seven frozen methods on the paired nonuniform maps."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .report import METHODS as BASE_METHODS, LABELS as BASE_LABELS, METRICS, _basename, _integer, _write_csv

METHODS = (*BASE_METHODS, 'drl_vo', 'lag_u', 'colregs_mpcc')
LABELS = {**BASE_LABELS, 'drl_vo': 'DRL-VO', 'lag_u': 'Lag-U', 'colregs_mpcc': 'COLREGS-MPCC'}


def load_results(root, *, expected_counts=tuple(range(3, 11)), maps_per_count=20):
    root = Path(root)
    all_rows = []
    for count in expected_counts:
        reference = None
        for method in METHODS:
            if method in BASE_METHODS:
                folders = list((root / 'groups').glob(f'*/pilot/obs{count}'))
                if len(folders) != 1:
                    raise ValueError(f'expected one base folder for obs{count}')
                folder, target = folders[0], folders[0] / method
            else:
                folder = target = root / 'extended' / 'pilot' / f'obs{count}' / method
            manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
            if not (manifest.get('complete') is True and manifest.get('episodes') == maps_per_count
                    and manifest.get('obstacles') == count):
                raise ValueError(f'incomplete manifest: {folder}')
            maps = {_basename(item['path']): (_basename(item['source_path']), item['sha256'])
                    for item in manifest['maps']}
            if len(maps) != maps_per_count or len(manifest['maps']) != maps_per_count:
                raise ValueError(f'invalid map manifest: {folder}')
            with (target / 'episodes.csv').open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) != maps_per_count:
                raise ValueError(f'incomplete episodes: {target}')
            paired = {}
            for row in rows:
                name = row['experiment_map']
                if name in paired or name not in maps or row['template_map'] != maps[name][0]:
                    raise ValueError(f'invalid episode map: {target}')
                if row['method'] != method or _integer(row['obstacles'], 'obstacles') != count:
                    raise ValueError(f'invalid cell label: {target}')
                for metric in METRICS:
                    row[metric] = _integer(row[metric], metric)
                    if row[metric] not in (0, 1):
                        raise ValueError(f'invalid outcome: {target}/{metric}')
                if row['strict_success'] and any(row[m] for m in METRICS[1:]):
                    raise ValueError(f'success and failure overlap: {target}')
                paired[name] = (row['template_map'], maps[name][1], _integer(row['seed'], 'seed'),
                                str(Path(row['kf_cache_path']).resolve()).casefold(),
                                _integer(row['burst_start_step'], 'burst_start_step'))
                row['obstacles'] = count
                all_rows.append(row)
            if reference is not None and paired != reference:
                raise ValueError(f'unpaired map, seed, cache or burst: {target}')
            reference = paired
    return all_rows


def summarize(rows, method, count=None):
    result = dict(method=method, episodes=len(rows))
    if count is not None:
        result['obstacles'] = count
    for metric in METRICS:
        result[f'{metric}_count'] = sum(row[metric] for row in rows)
        result[f'{metric}_rate'] = result[f'{metric}_count'] / len(rows)
    if method == 'colregs_mpcc':
        result['solver_failed_steps'] = sum(int(r.get('colregs_mpc_solver_failed_steps') or 0) for r in rows)
        result['solver_failed_step_rate'] = result['solver_failed_steps'] / sum(int(r['steps']) for r in rows)
    return result


def build_report(root, *, expected_counts=tuple(range(3, 11)), maps_per_count=20):
    counts = tuple(expected_counts)
    if not counts or len(set(counts)) != len(counts) or maps_per_count < 1:
        raise ValueError('counts must be unique and maps_per_count positive')
    rows = load_results(root, expected_counts=counts, maps_per_count=maps_per_count)
    density = [summarize([r for r in rows if r['method'] == m and r['obstacles'] == c], m, c)
               for c in counts for m in METHODS]
    overall = [summarize([r for r in rows if r['method'] == m], m) for m in METHODS]
    out = Path(root) / 'extended'
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / 'all_episodes.csv', rows)
    _write_csv(out / 'by_density.csv', density)
    _write_csv(out / 'overall.csv', overall)
    lines = ['# 七种方法的非匀速地图评估', '',
             f'每档 {maps_per_count} 张地图，共 {len(rows)} 回合。使用既有 seed0 权重和冻结归一化；未重新训练。'
             '各方法逐地图核对模板、地图哈希、回合种子、EKF 缓存路径与噪声突发时刻。', '',
             '目标船采用受约束 Otter 动力学，触边瞬间永久停止；估计器为 CTRA EKF，'
             '仍以 oracle 误差外积作为经验 TMSE 代理。DRL-VO 对应请求中的 DLR-VO。', '',
             '严格成功要求到达目标且最小实际间距至少 2 m；碰撞沿用环境口径，含越界和静态碰撞。'
             '超时、碰撞和控制器失败按各原始评估器标志汇总，不推定三者互斥。', '',
             '| 障碍物数量 | ' + ' | '.join(LABELS[m] for m in METHODS) + ' |',
             '|---|' + '---:|' * len(METHODS)]
    lookup = {(r['obstacles'], r['method']): r for r in density}
    for c in counts:
        lines.append(f'| obs{c} | ' + ' | '.join(
            f'{lookup[c,m]["strict_success_count"]}/{maps_per_count} ({lookup[c,m]["strict_success_rate"]:.0%})'
            for m in METHODS) + ' |')
    for c in counts:
        lines += ['', f'## obs{c}：{c} 艘目标船', '',
                  '| 方法 | 严格成功 | 碰撞 | 超时 | 未达安全间距 | 控制器失败 |',
                  '|---|---:|---:|---:|---:|---:|']
        for m in METHODS:
            r = lookup[c, m]
            lines.append('| ' + LABELS[m] + ' | ' + ' | '.join(
                f'{r[metric+"_count"]}/{maps_per_count} ({r[metric+"_rate"]:.0%})' for metric in METRICS) + ' |')
        mpcc = lookup[c, 'colregs_mpcc']
        lines += ['', f'COLREGS-MPCC 求解失败标记共 {mpcc["solver_failed_steps"]} 步'
                  f'（占其全部仿真步 {mpcc["solver_failed_step_rate"]:.1%}），沿用原控制器回退。'
                  '这不是终止性控制器失败，逐回合明细另见 all_episodes.csv。']
    lines += ['', '这是固定 seed0、每档前 20 张地图的首轮评估。动力学与估计器同时改变，'
              '不能单独归因于非匀速运动。未用结果挑选动画：统一使用 obs10/map_000.npz，'
              '动画保留真实失败结局，目标船显示地图真值。elapsed_s 包含缓存和调度开销，不作为公平在线耗时比较。', '']
    (out / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    return dict(episodes=rows, by_density=density, overall=overall)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/nonuniform_otter_v1'))
    args = parser.parse_args()
    build_report(args.root)
